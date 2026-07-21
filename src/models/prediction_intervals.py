"""Finite-sample prediction interval helpers for Phase 4C.1 research."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class FiniteSampleQuantile:
    value: float
    rank: int
    requested_rank: int
    residual_count: int
    limited_by_small_sample: bool


def finite_sample_absolute_residual_quantile(
    scores: Iterable[float],
    *,
    nominal_coverage: float,
) -> FiniteSampleQuantile:
    """Select the conformal-style order statistic without interpolation."""

    if not 0 < nominal_coverage < 1:
        raise ValueError("nominal_coverage must be strictly between 0 and 1")
    values = [float(value) for value in scores]
    if not values:
        raise ValueError("At least one calibration score is required")
    if any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("Calibration scores must be finite and non-negative")

    residual_count = len(values)
    requested_rank = math.ceil((residual_count + 1) * nominal_coverage)
    rank = min(requested_rank, residual_count)
    ordered = sorted(values)
    return FiniteSampleQuantile(
        value=ordered[rank - 1],
        rank=rank,
        requested_rank=requested_rank,
        residual_count=residual_count,
        limited_by_small_sample=requested_rank > residual_count,
    )


def symmetric_interval(*, point_prediction: float, quantile_value: float) -> tuple[float, float]:
    if not math.isfinite(point_prediction):
        raise ValueError("point_prediction must be finite")
    if not math.isfinite(quantile_value) or quantile_value < 0:
        raise ValueError("quantile_value must be finite and non-negative")
    return point_prediction - quantile_value, point_prediction + quantile_value


def beat_interval_to_revenue(
    *,
    guidance_midpoint: float,
    lower_beat_pct: float,
    upper_beat_pct: float,
) -> tuple[float, float]:
    if not math.isfinite(guidance_midpoint) or guidance_midpoint <= 0:
        raise ValueError("guidance_midpoint must be finite and positive")
    if lower_beat_pct > upper_beat_pct:
        raise ValueError("lower_beat_pct must not exceed upper_beat_pct")
    return (
        guidance_midpoint * (1 + lower_beat_pct),
        guidance_midpoint * (1 + upper_beat_pct),
    )


def classify_interval_outcome(
    *, actual: float, lower: float, upper: float
) -> tuple[bool, str, float]:
    if lower > upper:
        raise ValueError("lower must not exceed upper")
    if actual < lower:
        return False, "below_lower", lower - actual
    if actual > upper:
        return False, "above_upper", actual - upper
    return True, "covered", 0.0


def winkler_interval_score(
    *,
    actual: float,
    lower: float,
    upper: float,
    alpha: float,
) -> float:
    """Return the Winkler interval score; lower values are better."""

    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between 0 and 1")
    if lower > upper:
        raise ValueError("lower must not exceed upper")
    width = upper - lower
    if actual < lower:
        return width + (2 / alpha) * (lower - actual)
    if actual > upper:
        return width + (2 / alpha) * (actual - upper)
    return width


def build_prediction_intervals(*_args, **_kwargs):
    """Compatibility entry point; orchestration lives in the Phase 4C.1 module."""

    from src.backtesting.phase4c1_prediction_intervals import run_phase4c1_interval_study

    return run_phase4c1_interval_study(*_args, **_kwargs)
