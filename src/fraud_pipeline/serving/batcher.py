"""Asynchronous dynamic batching for high-throughput ONNX inference.

Incoming single-row requests are queued and coalesced by a background worker
into one tensor evaluation, bounded by a max batch size and a tight time window
(default 5ms). This amortizes per-call ONNX overhead across concurrent requests
without materially increasing tail latency.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence

import numpy as np

from fraud_pipeline.logging_utils import get_logger

logger = get_logger(__name__)


class DynamicBatcher:
    """Coalesce concurrent inference requests into batched evaluations.

    Args:
        predict_fn: Callable ``(x: np.ndarray) -> np.ndarray`` returning one
            probability per input row. Executed in a worker thread so it never
            blocks the event loop.
        max_batch_size: Maximum rows per batched evaluation.
        batch_timeout_ms: Max time to wait accumulating a batch before flushing.
    """

    def __init__(
        self,
        predict_fn: Callable[[np.ndarray], np.ndarray],
        max_batch_size: int = 32,
        batch_timeout_ms: float = 5.0,
    ) -> None:
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be >= 1")
        self._predict_fn = predict_fn
        self.max_batch_size = max_batch_size
        self.batch_timeout = batch_timeout_ms / 1000.0
        self._queue: asyncio.Queue | None = None
        self._task: asyncio.Task | None = None
        self._running = False
        # Observability: largest batch coalesced so far.
        self.max_observed_batch = 0

    async def start(self) -> None:
        """Start the background batching worker on the current event loop."""

        if self._running:
            return
        self._queue = asyncio.Queue()
        self._running = True
        self._task = asyncio.create_task(self._worker())

    async def stop(self) -> None:
        """Stop the worker and cancel any in-flight wait."""

        self._running = False
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

    async def submit(self, features: Sequence[float] | np.ndarray) -> float:
        """Submit one feature row and await its fraud probability."""

        if self._queue is None:
            raise RuntimeError("DynamicBatcher not started")
        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()
        await self._queue.put((np.asarray(features, dtype=np.float32), future))
        return float(await future)

    async def _worker(self) -> None:
        assert self._queue is not None
        loop = asyncio.get_running_loop()
        while self._running:
            try:
                first = await self._queue.get()
            except asyncio.CancelledError:
                break

            batch = [first]
            deadline = loop.time() + self.batch_timeout
            while len(batch) < self.max_batch_size:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    break
                try:
                    item = await asyncio.wait_for(self._queue.get(), remaining)
                except (TimeoutError, asyncio.TimeoutError):
                    break
                except asyncio.CancelledError:  # pragma: no cover - shutdown race
                    batch and self._fail_batch(batch, asyncio.CancelledError())
                    return
                batch.append(item)

            await self._run_batch(batch)

    async def _run_batch(self, batch: list[tuple[np.ndarray, asyncio.Future]]) -> None:
        self.max_observed_batch = max(self.max_observed_batch, len(batch))
        inputs = np.stack([features for features, _ in batch])
        try:
            probs = await asyncio.to_thread(self._predict_fn, inputs)
            probs = np.asarray(probs).reshape(-1)
            for (_, future), prob in zip(batch, probs, strict=True):
                if not future.done():
                    future.set_result(float(prob))
        except Exception as exc:  # noqa: BLE001 - propagate to all waiters
            logger.exception("Batched inference failed")
            self._fail_batch(batch, exc)

    @staticmethod
    def _fail_batch(batch: list[tuple[np.ndarray, asyncio.Future]], exc: BaseException) -> None:
        for _, future in batch:
            if not future.done():
                future.set_exception(exc)


__all__ = ["DynamicBatcher"]
