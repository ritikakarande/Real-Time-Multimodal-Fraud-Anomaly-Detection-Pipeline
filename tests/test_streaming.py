"""Phase 2 verification: streaming ingestion, schemas, and Feast definitions."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock

import pandas as pd
import pytest
from pydantic import ValidationError

from fraud_pipeline.schemas import MERCHANT_CATEGORIES, Transaction
from fraud_pipeline.streaming.consumer import (
    FeatureIngestionConsumer,
    OnlineFeatureAggregator,
    read_online_features,
)
from fraud_pipeline.streaming.producer import TransactionGenerator, TransactionProducer


def _make_txn(**overrides) -> Transaction:
    base = dict(
        transaction_id="txn-1",
        user_id="user_00001",
        amount=42.5,
        currency="usd",
        timestamp=datetime(2026, 8, 10, 12, 0, 0, tzinfo=timezone.utc),
        ip_address="203.0.113.7",
        device_id="device_00007",
        merchant_category="grocery",
        review_text="great service",
    )
    base.update(overrides)
    return Transaction(**base)


# ---------------------------------------------------------------------------
# Schema: serialization & validation
# ---------------------------------------------------------------------------
def test_transaction_json_roundtrip() -> None:
    txn = _make_txn()
    restored = Transaction.from_json(txn.to_json())
    assert restored == txn


def test_transaction_kafka_value_is_bytes_and_parses_back() -> None:
    txn = _make_txn()
    value = txn.to_kafka_value()
    assert isinstance(value, bytes)
    assert Transaction.from_json(value) == txn


def test_currency_is_normalized_to_upper() -> None:
    assert _make_txn(currency="eur").currency == "EUR"


def test_naive_timestamp_becomes_utc_aware() -> None:
    txn = _make_txn(timestamp=datetime(2026, 1, 1, 0, 0, 0))
    assert txn.timestamp.tzinfo is not None
    assert txn.timestamp.utcoffset().total_seconds() == 0


def test_negative_amount_is_rejected() -> None:
    with pytest.raises(ValidationError):
        _make_txn(amount=-1.0)


def test_invalid_ip_is_rejected() -> None:
    with pytest.raises(ValidationError):
        _make_txn(ip_address="999.999.1.1")


def test_unknown_extra_field_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Transaction(
            transaction_id="t",
            user_id="u",
            amount=1.0,
            ip_address="10.0.0.1",
            device_id="d",
            merchant_category="grocery",
            surprise="boom",
        )


# ---------------------------------------------------------------------------
# Synthetic generator
# ---------------------------------------------------------------------------
def test_generator_produces_valid_transactions() -> None:
    gen = TransactionGenerator(seed=7)
    txn = gen.generate()
    assert isinstance(txn, Transaction)
    assert txn.amount > 0
    assert txn.merchant_category in MERCHANT_CATEGORIES


def test_generate_batch_length() -> None:
    gen = TransactionGenerator(seed=7)
    batch = gen.generate_batch(25)
    assert len(batch) == 25
    assert all(isinstance(t, Transaction) for t in batch)


def test_generator_is_deterministic_with_seed() -> None:
    a = TransactionGenerator(seed=123).generate()
    b = TransactionGenerator(seed=123).generate()
    assert a == b


def test_generator_stream_respects_max_events() -> None:
    gen = TransactionGenerator(seed=1)
    assert len(list(gen.stream(max_events=10))) == 10


# ---------------------------------------------------------------------------
# Producer (mock Kafka)
# ---------------------------------------------------------------------------
def test_producer_publishes_encoded_message() -> None:
    fake = MagicMock()
    producer = TransactionProducer(
        bootstrap_servers="localhost:9092",
        topic="transactions",
        producer_factory=lambda cfg: fake,
    )
    txn = _make_txn()
    producer.produce(txn)

    fake.produce.assert_called_once()
    _, kwargs = fake.produce.call_args
    assert kwargs["topic"] == "transactions"
    assert kwargs["key"] == b"user_00001"
    assert kwargs["value"] == txn.to_kafka_value()
    fake.poll.assert_called_once_with(0)


def test_producer_run_publishes_all_events_and_flushes() -> None:
    fake = MagicMock()
    producer = TransactionProducer(
        bootstrap_servers="localhost:9092",
        topic="transactions",
        producer_factory=lambda cfg: fake,
    )
    gen = TransactionGenerator(seed=3)

    count = producer.run(gen, rate_per_sec=0, max_events=5, sleep=lambda _s: None)

    assert count == 5
    assert fake.produce.call_count == 5
    fake.flush.assert_called_once()


# ---------------------------------------------------------------------------
# Online feature aggregation & consumer (mock Feast store)
# ---------------------------------------------------------------------------
def test_aggregator_tracks_running_stats() -> None:
    agg = OnlineFeatureAggregator()
    agg.update(_make_txn(amount=100.0))
    row = agg.update(_make_txn(amount=200.0))
    assert row["txn_count_30d"] == 2
    assert row["avg_amount_30d"] == 150.0
    assert row["last_amount"] == 200.0


def test_consumer_handle_pushes_online_features() -> None:
    from feast.data_source import PushMode

    store = MagicMock()
    consumer = FeatureIngestionConsumer(
        bootstrap_servers="localhost:9092",
        topic="transactions",
        store=store,
        push_source_name="user_stats_push_source",
    )

    consumer.handle(_make_txn(amount=100.0).to_kafka_value())
    consumer.handle(_make_txn(amount=300.0).to_kafka_value())

    assert store.push.call_count == 2
    args, kwargs = store.push.call_args  # last call
    assert args[0] == "user_stats_push_source"
    frame = args[1]
    assert isinstance(frame, pd.DataFrame)
    assert kwargs["to"] == PushMode.ONLINE
    assert frame["txn_count_30d"].iloc[0] == 2
    assert frame["avg_amount_30d"].iloc[0] == 200.0


def test_consumer_run_consumes_from_mock_kafka() -> None:
    store = MagicMock()

    class FakeMessage:
        def __init__(self, value: bytes) -> None:
            self._value = value

        def error(self):
            return None

        def value(self) -> bytes:
            return self._value

    gen = TransactionGenerator(seed=9)
    messages = [FakeMessage(gen.generate().to_kafka_value()) for _ in range(3)]

    fake_consumer = MagicMock()
    fake_consumer.poll.side_effect = messages

    consumer = FeatureIngestionConsumer(
        bootstrap_servers="localhost:9092",
        topic="transactions",
        store=store,
        consumer_factory=lambda cfg: fake_consumer,
    )

    processed = consumer.run(max_messages=3)

    assert processed == 3
    assert store.push.call_count == 3
    fake_consumer.subscribe.assert_called_once_with(["transactions"])
    fake_consumer.close.assert_called_once()


def test_read_online_features_queries_store() -> None:
    response = MagicMock()
    response.to_dict.return_value = {
        "user_id": ["user_00001"],
        "txn_count_30d": [4],
        "avg_amount_30d": [123.0],
        "last_amount": [50.0],
    }
    store = MagicMock()
    store.get_online_features.return_value = response

    result = read_online_features(store, ["user_00001"])

    assert result["txn_count_30d"] == [4]
    _, kwargs = store.get_online_features.call_args
    assert kwargs["entity_rows"] == [{"user_id": "user_00001"}]
    assert any("txn_count_30d" in f for f in kwargs["features"])


# ---------------------------------------------------------------------------
# Feast definitions
# ---------------------------------------------------------------------------
def test_feast_definitions_are_well_formed() -> None:
    from fraud_pipeline.feature_store.definitions import (
        FEAST_OBJECTS,
        user,
        user_stats_push_source,
        user_transaction_stats,
        user_transaction_stats_stream,
    )

    assert user.join_key == "user_id"
    assert user_transaction_stats.name == "user_transaction_stats"

    stream_features = {f.name for f in user_transaction_stats_stream.features}
    assert {"txn_count_30d", "avg_amount_30d", "last_amount"} <= stream_features

    # The stream view is fed by the push source used by the consumer.
    assert user_stats_push_source.name == "user_stats_push_source"
    assert len(FEAST_OBJECTS) == 5
