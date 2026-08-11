"""Pydantic schemas for streaming transaction events.

These models are the single source of truth for the payloads that flow through
Kafka and into the Feast online store. They validate every event at the edge
so malformed data fails fast instead of corrupting downstream features.
"""

from __future__ import annotations

import ipaddress
from datetime import datetime, timezone

from pydantic import BaseModel, ConfigDict, Field, field_validator

# Realistic merchant categories used by both the generator and validation.
MERCHANT_CATEGORIES: tuple[str, ...] = (
    "grocery",
    "electronics",
    "travel",
    "restaurant",
    "fuel",
    "entertainment",
    "healthcare",
    "apparel",
    "digital_goods",
    "money_transfer",
)


def utcnow() -> datetime:
    """Return a timezone-aware UTC ``datetime`` (seconds precision)."""

    return datetime.now(tz=timezone.utc).replace(microsecond=0)


class Transaction(BaseModel):
    """A single financial transaction event.

    The schema mirrors the multimodal nature of the pipeline: structured fields
    (amount, merchant) alongside free-text (``review_text``) that downstream
    models embed for anomaly detection.
    """

    model_config = ConfigDict(extra="forbid")

    transaction_id: str = Field(..., min_length=1)
    user_id: str = Field(..., min_length=1)
    amount: float = Field(..., gt=0, description="Transaction amount, must be positive.")
    currency: str = Field(default="USD", min_length=3, max_length=3)
    timestamp: datetime = Field(default_factory=utcnow)
    ip_address: str
    device_id: str = Field(..., min_length=1)
    merchant_category: str
    review_text: str = ""

    @field_validator("ip_address")
    @classmethod
    def _validate_ip(cls, value: str) -> str:
        # Raises ValueError (surfaced by pydantic) for anything that is not a
        # valid IPv4/IPv6 address.
        ipaddress.ip_address(value)
        return value

    @field_validator("currency")
    @classmethod
    def _normalize_currency(cls, value: str) -> str:
        return value.upper()

    @field_validator("timestamp")
    @classmethod
    def _ensure_tz_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    def to_json(self) -> str:
        """Serialize to a compact JSON string."""

        return self.model_dump_json()

    def to_kafka_value(self) -> bytes:
        """Serialize to UTF-8 bytes suitable for a Kafka message value."""

        return self.to_json().encode("utf-8")

    @classmethod
    def from_json(cls, payload: str | bytes) -> Transaction:
        """Deserialize and validate a JSON string or bytes payload."""

        if isinstance(payload, (bytes, bytearray)):
            payload = payload.decode("utf-8")
        return cls.model_validate_json(payload)


__all__ = ["Transaction", "MERCHANT_CATEGORIES", "utcnow"]
