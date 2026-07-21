"""Guidance midpoint baseline for NVIDIA phase 2B."""

from __future__ import annotations

import pandas as pd


def _numeric_series(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        raise ValueError(f"Missing required column: {column}")
    series = pd.to_numeric(df[column], errors="raise")
    if series.isna().any():
        raise ValueError(f"Missing numeric values in column: {column}")
    return series


def add_guidance_midpoint_baseline(df: pd.DataFrame) -> pd.DataFrame:
    """Add forecast/error columns for the pure guidance-midpoint baseline.

    Error is defined as forecast minus actual revenue. Negative bias therefore
    means the baseline under-forecast actual revenue.
    """

    result = df.copy()
    guidance_midpoint = _numeric_series(result, "guidance_midpoint")
    actual_revenue = _numeric_series(result, "actual_revenue")
    if (actual_revenue == 0).any():
        raise ValueError("actual_revenue contains zero; percentage error is undefined")

    result["midpoint_forecast"] = guidance_midpoint
    result["midpoint_error"] = result["midpoint_forecast"] - actual_revenue
    result["midpoint_absolute_error"] = result["midpoint_error"].abs()
    result["midpoint_absolute_percentage_error"] = (
        result["midpoint_absolute_error"] / actual_revenue
    )
    return result


def fit_guidance_baseline(df: pd.DataFrame, *_args, **_kwargs) -> pd.DataFrame:
    """Backward-compatible phase 1 entry point."""

    return add_guidance_midpoint_baseline(df)
