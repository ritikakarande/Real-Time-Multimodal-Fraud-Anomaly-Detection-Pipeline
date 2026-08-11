"""Kafka consumer that ingests transactions into the Feast online store.

The consumer reads transaction events from Kafka, maintains lightweight running
aggregates per user, and pushes the resulting feature vectors to Feast's online
store via ``store.push(...)`` so they are immediately available for low-latency
inference.

Both the Kafka client and Feast are imported lazily, keeping the module
importable (and unit-testable with mocks) without those services running.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from fraud_pipeline.logging_utils import get_logger
from fraud_pipeline.schemas import Transaction

logger = get_logger(__name__)

# Feature names must match the stream feature view schema in
# ``fraud_pipeline.feature_store.definitions``.
ONLINE_FEATURE_COLUMNS = (
    "user_id",
    "event_timestamp",
    "txn_count_30d",
    "avg_amount_30d",
    "last_amount",
)


@dataclass
class _UserState:
    count: int = 0
    total_amount: float = 0.0
    last_amount: float = 0.0


@dataclass
class OnlineFeatureAggregator:
    """Maintain per-user streaming aggregates for online serving.

    This is a bounded in-memory approximation of the batch aggregates
    (transaction count and average amount) refreshed on every event, which is
    what a real-time serving layer needs between offline materializations.
    """

    _state: dict[str, _UserState] = field(default_factory=lambda: defaultdict(_UserState))

    def update(self, txn: Transaction) -> dict[str, Any]:
        """Fold ``txn`` into the user's running aggregates and return a row."""

        state = self._state[txn.user_id]
        state.count += 1
        state.total_amount += txn.amount
        state.last_amount = txn.amount

        return {
            "user_id": txn.user_id,
            "event_timestamp": txn.timestamp,
            "txn_count_30d": state.count,
            "avg_amount_30d": round(state.total_amount / state.count, 4),
            "last_amount": txn.amount,
        }

    def as_dataframe(self, txn: Transaction) -> pd.DataFrame:
        """Return a single-row DataFrame of features for ``txn``."""

        return pd.DataFrame([self.update(txn)], columns=list(ONLINE_FEATURE_COLUMNS))


class FeatureIngestionConsumer:
    """Consume transactions from Kafka and push online features to Feast.

    Args:
        bootstrap_servers: Kafka bootstrap servers.
        topic: Source topic to subscribe to.
        group_id: Kafka consumer group id.
        store: A Feast ``FeatureStore`` (or compatible mock). When ``None`` it is
            lazily constructed from ``repo_path``.
        repo_path: Feast repository path used to build the store lazily.
        push_source_name: Name of the Feast ``PushSource`` to push into.
        consumer_factory: Injection point for tests; returns an object exposing
            the ``confluent_kafka.Consumer`` interface.
    """

    def __init__(
        self,
        bootstrap_servers: str,
        topic: str,
        group_id: str = "fraud-pipeline",
        store: Any | None = None,
        repo_path: str = "feature_store",
        push_source_name: str = "user_stats_push_source",
        consumer_factory: Callable[[dict[str, Any]], Any] | None = None,
    ) -> None:
        self.bootstrap_servers = bootstrap_servers
        self.topic = topic
        self.group_id = group_id
        self.repo_path = repo_path
        self.push_source_name = push_source_name
        self._store = store
        self._consumer_factory = consumer_factory
        self._consumer: Any | None = None
        self.aggregator = OnlineFeatureAggregator()

    # -- lazy resource accessors ------------------------------------------------
    def _get_store(self) -> Any:
        if self._store is None:  # pragma: no cover - requires a Feast repo
            from feast import FeatureStore

            self._store = FeatureStore(repo_path=self.repo_path)
        return self._store

    def _get_consumer(self) -> Any:
        if self._consumer is None:
            config = {
                "bootstrap.servers": self.bootstrap_servers,
                "group.id": self.group_id,
                "auto.offset.reset": "latest",
                "enable.auto.commit": True,
            }
            if self._consumer_factory is not None:
                self._consumer = self._consumer_factory(config)
            else:  # pragma: no cover - requires a real broker/library
                from confluent_kafka import Consumer

                self._consumer = Consumer(config)
            self._consumer.subscribe([self.topic])
        return self._consumer

    # -- core processing --------------------------------------------------------
    def process_message(self, raw: bytes | str) -> pd.DataFrame:
        """Parse a raw Kafka value into a one-row online feature DataFrame."""

        txn = Transaction.from_json(raw)
        return self.aggregator.as_dataframe(txn)

    def push_features(self, features: pd.DataFrame) -> None:
        """Push a feature DataFrame to the Feast online store."""

        from feast.data_source import PushMode

        store = self._get_store()
        store.push(self.push_source_name, features, to=PushMode.ONLINE)

    def handle(self, raw: bytes | str) -> pd.DataFrame:
        """Process a single message end-to-end and push its features online."""

        features = self.process_message(raw)
        self.push_features(features)
        return features

    def run(self, max_messages: int | None = None, poll_timeout: float = 1.0) -> int:
        """Poll Kafka and ingest features until ``max_messages`` is reached."""

        consumer = self._get_consumer()
        processed = 0
        try:
            while max_messages is None or processed < max_messages:
                msg = consumer.poll(poll_timeout)
                if msg is None:
                    continue
                if msg.error() is not None:
                    logger.warning("Kafka consumer error: %s", msg.error())
                    continue
                self.handle(msg.value())
                processed += 1
        finally:
            consumer.close()
        logger.info("Ingested %d transactions into the online store", processed)
        return processed


def read_online_features(
    store: Any,
    user_ids: list[str],
    features: list[str] | None = None,
) -> dict[str, list[Any]]:
    """Retrieve online feature vectors for a set of users from Feast.

    Args:
        store: A Feast ``FeatureStore`` (or compatible mock).
        user_ids: Entity keys to fetch.
        features: Fully-qualified feature references. Defaults to the stream
            feature view's aggregate features.

    Returns:
        The online feature response as a column-oriented dict.
    """

    if features is None:
        features = [
            "user_transaction_stats_stream:txn_count_30d",
            "user_transaction_stats_stream:avg_amount_30d",
            "user_transaction_stats_stream:last_amount",
        ]
    entity_rows = [{"user_id": uid} for uid in user_ids]
    response = store.get_online_features(features=features, entity_rows=entity_rows)
    return response.to_dict()


__all__ = [
    "FeatureIngestionConsumer",
    "OnlineFeatureAggregator",
    "read_online_features",
    "ONLINE_FEATURE_COLUMNS",
]
