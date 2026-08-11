"""Feast repository entrypoint.

``feast apply`` discovers feature objects declared at module scope in the repo
directory. We keep the canonical definitions in the installed package and simply
re-export them here so both the store and application code share one source of
truth.
"""

from __future__ import annotations

from fraud_pipeline.feature_store.definitions import (  # noqa: F401
    user,
    user_stats_batch_source,
    user_stats_push_source,
    user_transaction_stats,
    user_transaction_stats_stream,
)
