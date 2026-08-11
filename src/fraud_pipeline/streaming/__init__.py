"""Kafka streaming components: synthetic event production and feature ingestion."""

from __future__ import annotations

from fraud_pipeline.streaming.consumer import FeatureIngestionConsumer, OnlineFeatureAggregator
from fraud_pipeline.streaming.producer import TransactionGenerator, TransactionProducer

__all__ = [
    "TransactionGenerator",
    "TransactionProducer",
    "FeatureIngestionConsumer",
    "OnlineFeatureAggregator",
]
