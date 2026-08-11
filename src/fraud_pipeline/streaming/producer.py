"""Synthetic transaction event generator and Kafka producer.

``TransactionGenerator`` fabricates realistic transaction payloads and is fully
decoupled from Kafka so it can be unit-tested without a broker. The
``TransactionProducer`` wraps ``confluent_kafka.Producer`` and supports adjustable
throughput and a configurable destination topic. The Kafka client is imported
lazily so importing this module never requires ``confluent-kafka`` to be present
(useful in test and CI environments).
"""

from __future__ import annotations

import random
import time
import uuid
from collections.abc import Callable
from datetime import timedelta
from typing import TYPE_CHECKING, Any

from fraud_pipeline.logging_utils import get_logger
from fraud_pipeline.schemas import MERCHANT_CATEGORIES, Transaction, utcnow

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Iterator

logger = get_logger(__name__)


class TransactionGenerator:
    """Produce pseudo-random but realistic :class:`Transaction` events.

    Args:
        num_users: Size of the synthetic user population.
        num_devices: Size of the synthetic device pool.
        seed: Optional RNG seed for deterministic output (used by tests).
        fraud_rate: Fraction of events drawn from a high-amount "anomalous"
            distribution, giving downstream models a signal to learn.
    """

    _REVIEW_SNIPPETS: tuple[str, ...] = (
        "great service, fast delivery",
        "item not as described",
        "would buy again",
        "unauthorized charge, disputing",
        "smooth checkout experience",
        "never received the product",
        "excellent quality",
        "suspicious activity on my card",
    )

    def __init__(
        self,
        num_users: int = 1000,
        num_devices: int = 2500,
        seed: int | None = None,
        fraud_rate: float = 0.02,
    ) -> None:
        if num_users < 1 or num_devices < 1:
            raise ValueError("num_users and num_devices must be >= 1")
        if not 0.0 <= fraud_rate <= 1.0:
            raise ValueError("fraud_rate must be in [0, 1]")
        self.num_users = num_users
        self.num_devices = num_devices
        self.fraud_rate = fraud_rate
        self._rng = random.Random(seed)

    def _random_ip(self) -> str:
        return ".".join(str(self._rng.randint(1, 254)) for _ in range(4))

    def generate(self) -> Transaction:
        """Generate a single validated transaction event."""

        is_fraud = self._rng.random() < self.fraud_rate
        if is_fraud:
            amount = round(self._rng.uniform(800.0, 5000.0), 2)
        else:
            amount = round(self._rng.uniform(1.0, 400.0), 2)

        user_idx = self._rng.randint(0, self.num_users - 1)
        device_idx = self._rng.randint(0, self.num_devices - 1)
        # Small jitter so successive events have monotonically varied timestamps.
        ts = utcnow() - timedelta(seconds=self._rng.randint(0, 5))

        return Transaction(
            transaction_id=str(uuid.UUID(int=self._rng.getrandbits(128))),
            user_id=f"user_{user_idx:05d}",
            amount=amount,
            currency="USD",
            timestamp=ts,
            ip_address=self._random_ip(),
            device_id=f"device_{device_idx:05d}",
            merchant_category=self._rng.choice(MERCHANT_CATEGORIES),
            review_text=self._rng.choice(self._REVIEW_SNIPPETS),
        )

    def generate_batch(self, n: int) -> list[Transaction]:
        """Generate a list of ``n`` transactions."""

        if n < 0:
            raise ValueError("n must be non-negative")
        return [self.generate() for _ in range(n)]

    def stream(self, max_events: int | None = None) -> Iterator[Transaction]:
        """Yield transactions indefinitely (or up to ``max_events``)."""

        produced = 0
        while max_events is None or produced < max_events:
            yield self.generate()
            produced += 1


class TransactionProducer:
    """Publish :class:`Transaction` events to a Kafka topic.

    Args:
        bootstrap_servers: Kafka bootstrap servers, e.g. ``"localhost:9092"``.
        topic: Destination topic name.
        client_id: Optional producer client id.
        extra_config: Additional librdkafka configuration overrides.
        producer_factory: Injection point for tests; called with the resolved
            config dict and must return an object exposing ``produce``, ``poll``
            and ``flush`` (the ``confluent_kafka.Producer`` interface).
    """

    def __init__(
        self,
        bootstrap_servers: str,
        topic: str,
        client_id: str = "fraud-pipeline-producer",
        extra_config: dict[str, Any] | None = None,
        producer_factory: Callable[[dict[str, Any]], Any] | None = None,
    ) -> None:
        self.bootstrap_servers = bootstrap_servers
        self.topic = topic
        self._config: dict[str, Any] = {
            "bootstrap.servers": bootstrap_servers,
            "client.id": client_id,
            "linger.ms": 5,
            "enable.idempotence": True,
        }
        if extra_config:
            self._config.update(extra_config)
        self._producer_factory = producer_factory
        self._producer: Any | None = None

    def _get_producer(self) -> Any:
        if self._producer is None:
            if self._producer_factory is not None:
                self._producer = self._producer_factory(self._config)
            else:  # pragma: no cover - requires a real broker/library
                from confluent_kafka import Producer

                self._producer = Producer(self._config)
        return self._producer

    def produce(self, transaction: Transaction) -> None:
        """Publish one transaction, keyed by ``user_id`` for partition affinity."""

        producer = self._get_producer()
        producer.produce(
            topic=self.topic,
            key=transaction.user_id.encode("utf-8"),
            value=transaction.to_kafka_value(),
        )
        # Serve delivery callbacks without blocking.
        producer.poll(0)

    def run(
        self,
        generator: TransactionGenerator,
        rate_per_sec: float = 10.0,
        max_events: int | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> int:
        """Continuously generate and publish events at ``rate_per_sec``.

        Args:
            generator: Source of synthetic transactions.
            rate_per_sec: Target throughput; ``<= 0`` means no throttling.
            max_events: Stop after this many events (``None`` runs forever).
            sleep: Injectable sleep function (tests pass a no-op).

        Returns:
            The number of events produced.
        """

        interval = 1.0 / rate_per_sec if rate_per_sec and rate_per_sec > 0 else 0.0
        count = 0
        for txn in generator.stream(max_events=max_events):
            self.produce(txn)
            count += 1
            if interval:
                sleep(interval)
        self.flush()
        logger.info("Produced %d transactions to topic '%s'", count, self.topic)
        return count

    def flush(self, timeout: float = 10.0) -> None:
        """Block until all buffered messages are delivered."""

        if self._producer is not None:
            self._producer.flush(timeout)


__all__ = ["TransactionGenerator", "TransactionProducer"]
