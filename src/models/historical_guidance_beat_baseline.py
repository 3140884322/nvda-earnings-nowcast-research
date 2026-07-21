"""Historical guidance beat baseline for NVIDIA phase 2B."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, localcontext
from typing import Iterable

import math

import pandas as pd


AVAILABLE_STATUS = "available"
INSUFFICIENT_HISTORY_STATUS = "insufficient_history"


@dataclass(frozen=True)
class HistoricalGuidanceBeatCalculation:
    """Pure calculation shared by the v1.0 backtest and v1.1 current forecast."""

    historical_beat_pct: float | Decimal
    point_forecast: float | Decimal
    history_quarters: int


def calculate_historical_guidance_beat(
    *,
    historical_guidance_midpoints: Iterable[float | Decimal],
    historical_actual_revenues: Iterable[float | Decimal],
    target_guidance_midpoint: float | Decimal,
) -> HistoricalGuidanceBeatCalculation:
    """Return a simple historical beat mean and its revenue forecast.

    Decimal inputs stay Decimal for v1.1. Numeric pandas inputs retain the
    original v1.0 floating-point calculation path so accepted backtests do not
    change from this refactor.
    """

    guidance_values = list(historical_guidance_midpoints)
    actual_values = list(historical_actual_revenues)
    if not guidance_values or len(guidance_values) != len(actual_values):
        raise ValueError("Historical guidance and actual values must be non-empty and aligned")

    use_decimal = isinstance(target_guidance_midpoint, Decimal) or any(
        isinstance(value, Decimal) for value in guidance_values + actual_values
    )
    if use_decimal:
        guidance_decimal = [Decimal(str(value)) for value in guidance_values]
        actual_decimal = [Decimal(str(value)) for value in actual_values]
        target_decimal = Decimal(str(target_guidance_midpoint))
        if any(value == 0 for value in guidance_decimal):
            raise ValueError("Historical guidance midpoint cannot be zero")
        with localcontext() as context:
            context.prec = 28
            beat_values = [
                (actual - guidance) / guidance
                for guidance, actual in zip(guidance_decimal, actual_decimal, strict=True)
            ]
            historical_beat_pct = sum(beat_values, Decimal("0")) / Decimal(
                len(beat_values)
            )
            point_forecast = target_decimal * (Decimal("1") + historical_beat_pct)
    else:
        history_guidance = pd.Series(guidance_values, dtype="float64")
        history_actual = pd.Series(actual_values, dtype="float64")
        if (history_guidance == 0).any():
            raise ValueError("Historical guidance midpoint cannot be zero")
        historical_beat_pct = (
            (history_actual - history_guidance) / history_guidance
        ).mean()
        point_forecast = float(target_guidance_midpoint) * (1 + historical_beat_pct)

    return HistoricalGuidanceBeatCalculation(
        historical_beat_pct=historical_beat_pct,
        point_forecast=point_forecast,
        history_quarters=len(guidance_values),
    )


def _coerce_bool_series(series: pd.Series, *, column: str) -> pd.Series:
    if series.dtype == bool:
        return series
    mapped = series.astype(str).str.strip().str.lower().map(
        {"true": True, "false": False}
    )
    if mapped.isna().any():
        raise ValueError(f"Unable to parse boolean values in column: {column}")
    return mapped.astype(bool)


def _history_candidates(
    sorted_df: pd.DataFrame,
    *,
    position: int,
    forecast_as_of: pd.Timestamp,
    actual_available_at: pd.Series,
) -> pd.DataFrame:
    earlier_rows = sorted_df.iloc[:position].copy()
    if earlier_rows.empty:
        return earlier_rows
    return earlier_rows.loc[
        actual_available_at.loc[earlier_rows.index] <= forecast_as_of
    ].copy()


def add_historical_guidance_beat_baseline(
    df: pd.DataFrame,
    *,
    min_history_quarters: int = 3,
) -> pd.DataFrame:
    """Add an expanding historical guidance-beat baseline.

    For row t, the historical average only uses prior rows whose
    `actual_available_at` is earlier than or equal to `forecast_as_of_date`.
    The inclusive comparison handles date-level NVIDIA earnings releases where
    the prior-quarter actual and next-quarter guidance appear in the same
    official document.
    """

    if min_history_quarters < 1:
        raise ValueError("min_history_quarters must be at least 1")
    required_columns: Iterable[str] = (
        "guidance_midpoint",
        "actual_revenue",
        "actual_available_at",
        "forecast_as_of_date",
        "beat_guidance_midpoint",
        "beat_guidance_high",
    )
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    result = df.copy()
    guidance_midpoint = pd.to_numeric(result["guidance_midpoint"], errors="raise")
    actual_revenue = pd.to_numeric(result["actual_revenue"], errors="raise")
    if guidance_midpoint.isna().any() or actual_revenue.isna().any():
        raise ValueError("guidance_midpoint and actual_revenue must be present")
    if (guidance_midpoint == 0).any() or (actual_revenue == 0).any():
        raise ValueError("zero guidance or actual revenue makes percentage logic undefined")

    actual_available_at = pd.to_datetime(result["actual_available_at"], utc=True)
    forecast_as_of = pd.to_datetime(result["forecast_as_of_date"], utc=True)
    beat_midpoint = _coerce_bool_series(
        result["beat_guidance_midpoint"], column="beat_guidance_midpoint"
    )
    beat_high = _coerce_bool_series(result["beat_guidance_high"], column="beat_guidance_high")

    result["historical_beat_forecast"] = math.nan
    result["historical_beat_pct_used"] = math.nan
    result["history_quarters_used"] = 0
    result["historical_beat_error"] = math.nan
    result["historical_beat_absolute_error"] = math.nan
    result["historical_beat_absolute_percentage_error"] = math.nan
    result["historical_beat_status"] = INSUFFICIENT_HISTORY_STATUS
    result["empirical_probability_above_midpoint"] = math.nan
    result["empirical_probability_above_high"] = math.nan

    for position, index in enumerate(result.index):
        history = _history_candidates(
            result,
            position=position,
            forecast_as_of=forecast_as_of.loc[index],
            actual_available_at=actual_available_at,
        )
        history_count = len(history)
        result.loc[index, "history_quarters_used"] = history_count
        if history_count < min_history_quarters:
            continue

        history_guidance = guidance_midpoint.loc[history.index]
        history_actual = actual_revenue.loc[history.index]
        calculation = calculate_historical_guidance_beat(
            historical_guidance_midpoints=history_guidance,
            historical_actual_revenues=history_actual,
            target_guidance_midpoint=guidance_midpoint.loc[index],
        )
        historical_beat_pct = calculation.historical_beat_pct
        forecast = calculation.point_forecast
        error = forecast - actual_revenue.loc[index]

        result.loc[index, "historical_beat_pct_used"] = historical_beat_pct
        result.loc[index, "historical_beat_forecast"] = forecast
        result.loc[index, "historical_beat_error"] = error
        result.loc[index, "historical_beat_absolute_error"] = abs(error)
        result.loc[index, "historical_beat_absolute_percentage_error"] = (
            abs(error) / actual_revenue.loc[index]
        )
        result.loc[index, "historical_beat_status"] = AVAILABLE_STATUS
        result.loc[index, "empirical_probability_above_midpoint"] = (
            beat_midpoint.loc[history.index].mean()
        )
        result.loc[index, "empirical_probability_above_high"] = beat_high.loc[
            history.index
        ].mean()

    return result
