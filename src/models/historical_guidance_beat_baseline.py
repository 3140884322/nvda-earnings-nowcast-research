"""Historical guidance beat baseline for NVIDIA phase 2B."""

from __future__ import annotations

from typing import Iterable

import math

import pandas as pd


AVAILABLE_STATUS = "available"
INSUFFICIENT_HISTORY_STATUS = "insufficient_history"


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
        historical_beat_pct = ((history_actual - history_guidance) / history_guidance).mean()
        forecast = guidance_midpoint.loc[index] * (1 + historical_beat_pct)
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
