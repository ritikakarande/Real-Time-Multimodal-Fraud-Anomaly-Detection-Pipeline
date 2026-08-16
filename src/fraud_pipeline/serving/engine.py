"""Thread-safe ONNX Runtime inference engine for the tabular fraud model.

The engine lazily constructs an ``onnxruntime.InferenceSession`` (guarded by a
lock so concurrent workers build it once) and exposes a simple batched
``predict_proba``. A ``predict_fn`` can be injected to bypass ONNX entirely,
which keeps the serving stack unit-testable without a model binary.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np

from fraud_pipeline.logging_utils import get_logger

logger = get_logger(__name__)


class ONNXInferenceEngine:
    """Manage an ONNX Runtime session and run batched probability inference.

    Args:
        model_path: Path to the ``.onnx`` model. May be ``None`` when a
            ``predict_fn`` is supplied.
        providers: ONNX Runtime execution providers.
        predict_fn: Optional injected callable ``(x: np.ndarray) -> np.ndarray``
            returning P(fraud) per row; used in tests to avoid a real session.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        providers: list[str] | None = None,
        predict_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self.model_path = Path(model_path) if model_path else None
        self.providers = providers or ["CPUExecutionProvider"]
        self._predict_fn = predict_fn
        self._session = None
        self._input_name: str | None = None
        self._lock = threading.Lock()

    @property
    def is_ready(self) -> bool:
        """Whether the engine can serve (injected fn, live session, or a file)."""

        if self._predict_fn is not None or self._session is not None:
            return True
        return self.model_path is not None and self.model_path.exists()

    def _ensure_session(self) -> None:
        if self._session is not None:
            return
        with self._lock:
            if self._session is not None:  # pragma: no cover - race guard
                return
            if self.model_path is None or not self.model_path.exists():
                raise FileNotFoundError(f"ONNX model not found at {self.model_path}")
            import onnxruntime as ort

            self._session = ort.InferenceSession(str(self.model_path), providers=self.providers)
            self._input_name = self._session.get_inputs()[0].name
            logger.info("Loaded ONNX model from %s", self.model_path)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Return P(fraud) for each row of ``x`` (shape ``(n,)``)."""

        arr = np.asarray(x, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]

        if self._predict_fn is not None:
            return np.asarray(self._predict_fn(arr), dtype=np.float32).reshape(-1)

        self._ensure_session()
        outputs = self._session.run(None, {self._input_name: arr})
        # Output 0 is the label; output 1 is the [P(neg), P(pos)] matrix.
        return np.asarray(outputs[1])[:, 1].astype(np.float32)


__all__ = ["ONNXInferenceEngine"]
