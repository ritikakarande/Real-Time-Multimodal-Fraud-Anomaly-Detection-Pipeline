"""Feast object definitions: entity, batch and stream feature views.

These are imported by ``feature_store/definitions.py`` inside the Feast repo so
that ``feast apply`` can register them. Keeping the canonical definitions in the
Python package (rather than the repo directory) lets application code import the
same objects the store is built from.
"""

from __future__ import annotations

from datetime import timedelta

from feast import Entity, FeatureView, Field, FileSource, PushSource, ValueType
from feast.types import Float32, Int64

# ---------------------------------------------------------------------------
# Entity
# ---------------------------------------------------------------------------
user = Entity(
    name="user",
    join_keys=["user_id"],
    value_type=ValueType.STRING,
    description="A payer/account holder identified by user_id.",
)

# ---------------------------------------------------------------------------
# Offline (batch) source — Parquet, materialized by the training/ETL jobs.
# Paths are resolved by Feast relative to the feature repository directory.
# ---------------------------------------------------------------------------
user_stats_batch_source = FileSource(
    name="user_stats_batch_source",
    path="data/user_features.parquet",
    timestamp_field="event_timestamp",
    created_timestamp_column="created",
)

# ---------------------------------------------------------------------------
# Batch feature view — historical 30-day user aggregates.
# ---------------------------------------------------------------------------
user_transaction_stats = FeatureView(
    name="user_transaction_stats",
    entities=[user],
    ttl=timedelta(days=30),
    schema=[
        Field(name="txn_count_30d", dtype=Int64),
        Field(name="avg_amount_30d", dtype=Float32),
    ],
    source=user_stats_batch_source,
    online=True,
    description="Rolling 30-day transaction count and average amount per user.",
)

# ---------------------------------------------------------------------------
# Push source + stream feature view — real-time online ingestion.
# The streaming consumer calls ``store.push('user_stats_push_source', df)`` to
# update these features on every event.
# ---------------------------------------------------------------------------
user_stats_push_source = PushSource(
    name="user_stats_push_source",
    batch_source=user_stats_batch_source,
)

user_transaction_stats_stream = FeatureView(
    name="user_transaction_stats_stream",
    entities=[user],
    ttl=timedelta(days=1),
    schema=[
        Field(name="txn_count_30d", dtype=Int64),
        Field(name="avg_amount_30d", dtype=Float32),
        Field(name="last_amount", dtype=Float32),
    ],
    source=user_stats_push_source,
    online=True,
    description="Real-time user aggregates pushed from the Kafka consumer.",
)

# Convenience collection consumed by the Feast repo's definitions module.
FEAST_OBJECTS = [
    user,
    user_stats_batch_source,
    user_transaction_stats,
    user_stats_push_source,
    user_transaction_stats_stream,
]

__all__ = [
    "user",
    "user_stats_batch_source",
    "user_transaction_stats",
    "user_stats_push_source",
    "user_transaction_stats_stream",
    "FEAST_OBJECTS",
]
