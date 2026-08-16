"""Lightweight, dependency-free drift simulation for the demo dashboard.

This powers the ``POST /demo/simulate-drift`` endpoint. It fabricates a
reference vs. shifted-current feature batch and computes per-feature two-sample
Kolmogorov-Smirnov p-values using only numpy, so it runs in the slim serving
image (no pandas / scipy / evidently required at request time).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from fraud_pipeline.features import TABULAR_FEATURE_COLUMNS

# Features shifted when simulating drift (the "amount" family).
_DRIFTED = {"amount", "avg_amount_30d", "amount_to_avg_ratio", "log_amount"}


def _kolmogorov(x: float) -> float:
    """Survival function of the Kolmogorov distribution (asymptotic KS p-value)."""

    if x < 1e-3:
        return 1.0
    total = 0.0
    for k in range(1, 101):
        total += (-1) ** (k - 1) * np.exp(-2.0 * k * k * x * x)
    return float(min(1.0, max(0.0, 2.0 * total)))


def _ks_2samp(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Two-sample KS statistic and asymptotic p-value (numpy-only)."""

    a = np.sort(np.asarray(a, dtype=float))
    b = np.sort(np.asarray(b, dtype=float))
    n1, n2 = len(a), len(b)
    combined = np.concatenate([a, b])
    cdf1 = np.searchsorted(a, combined, side="right") / n1
    cdf2 = np.searchsorted(b, combined, side="right") / n2
    d = float(np.max(np.abs(cdf1 - cdf2)))
    en = np.sqrt(n1 * n2 / (n1 + n2))
    p = _kolmogorov((en + 0.12 + 0.11 / en) * d)
    return d, p


def _sample_features(rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
    avg_amount = rng.uniform(20.0, 300.0, size=n)
    txn_count = rng.poisson(20, size=n) + 1
    amount = avg_amount * rng.uniform(0.2, 2.0, size=n)
    return {
        "amount": amount,
        "txn_count_30d": txn_count.astype(float),
        "avg_amount_30d": avg_amount,
        "amount_to_avg_ratio": amount / (avg_amount + 1e-6),
        "log_amount": np.log1p(amount),
        "merchant_code": rng.integers(0, 10, size=n).astype(float),
    }


def simulate_drift(
    intensity: float = 3.0,
    n: int = 1500,
    seed: int | None = None,
    p_value_threshold: float = 0.05,
) -> dict[str, Any]:
    """Generate a drifted batch and summarise the drift.

    Args:
        intensity: Strength of the injected shift (larger => more drift).
        n: Rows per sample.
        seed: Optional RNG seed.
        p_value_threshold: Threshold below which a feature counts as drifted.
    """

    intensity = max(0.0, float(intensity))
    rng = np.random.default_rng(seed)
    reference = _sample_features(rng, n)
    current = _sample_features(rng, n)

    # Inject drift into the amount-family features.
    scale = 1.0 + 2.0 * intensity
    current["amount"] = current["amount"] * scale + 200.0 * intensity
    current["avg_amount_30d"] = current["avg_amount_30d"] + 40.0 * intensity
    current["amount_to_avg_ratio"] = current["amount"] / (current["avg_amount_30d"] + 1e-6)
    current["log_amount"] = np.log1p(current["amount"])

    feature_p_values: dict[str, float] = {}
    features: list[dict[str, Any]] = []
    for name in TABULAR_FEATURE_COLUMNS:
        _, p = _ks_2samp(reference[name], current[name])
        p = round(p, 6)
        feature_p_values[name] = p
        features.append(
            {
                "name": name,
                "p_value": p,
                "drifted": p < p_value_threshold,
                "reference_mean": round(float(np.mean(reference[name])), 4),
                "current_mean": round(float(np.mean(current[name])), 4),
            }
        )

    drifted = [f["name"] for f in features if f["drifted"]]
    n_features = len(TABULAR_FEATURE_COLUMNS)
    share = round(len(drifted) / n_features, 6)

    # Histogram of the amount feature (reference vs current) for the dashboard.
    ref_amt, cur_amt = reference["amount"], current["amount"]
    lo = float(min(ref_amt.min(), cur_amt.min()))
    hi = float(max(ref_amt.max(), cur_amt.max()))
    bins = np.linspace(lo, hi, 21)
    ref_counts, _ = np.histogram(ref_amt, bins=bins)
    cur_counts, _ = np.histogram(cur_amt, bins=bins)
    centers = (bins[:-1] + bins[1:]) / 2
    amount_hist = [
        {"bin": round(float(c), 1), "reference": int(r), "current": int(cu)}
        for c, r, cu in zip(centers, ref_counts, cur_counts, strict=True)
    ]

    return {
        "n_features": n_features,
        "drifted_features_count": len(drifted),
        "dataset_drift_share": share,
        "dataset_drift": share > 0.5,
        "feature_p_values": feature_p_values,
        "drifted_features": drifted,
        "prediction_drift": None,
        "features": features,
        "distributions": {"amount": amount_hist},
    }


__all__ = ["simulate_drift"]
