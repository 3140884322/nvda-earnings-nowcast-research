"""Deterministic forecast metrics for simple baselines."""

from __future__ import annotations

import math
from typing import Iterable

import pandas as pd


def _to_numeric_series(values: Iterable[float] | pd.Series, *, name: str) -> pd.Series:
    series = pd.Series(values, dtype="float64", name=name)
    if series.isna().any():
        raise ValueError(f"{name} contains missing values")
    return series


def compute_forecast_metrics(
    *,
    actual: Iterable[float] | pd.Series,
    forecast: Iterable[float] | pd.Series,
) -> dict[str, float]:
    """Compute MAE, MAPE, RMSE, and bias.

    Error is forecast minus actual. MAPE is returned as a decimal fraction.
    """

    actual_series = _to_numeric_series(actual, name="actual")
    forecast_series = _to_numeric_series(forecast, name="forecast")
    if len(actual_series) != len(forecast_series):
        raise ValueError("actual and forecast must have the same length")
    if actual_series.empty:
        raise ValueError("at least one observation is required")
    if (actual_series == 0).any():
        raise ValueError("actual contains zero; MAPE is undefined")

    error = forecast_series - actual_series
    absolute_error = error.abs()
    return {
        "count": float(len(actual_series)),
        "mae": float(absolute_error.mean()),
        "mape": float((absolute_error / actual_series.abs()).mean()),
        "rmse": float(math.sqrt((error.pow(2)).mean())),
        "mean_error_bias": float(error.mean()),
    }


def compute_metrics(*, actual: Iterable[float] | pd.Series, forecast: Iterable[float] | pd.Series):
    """Backward-compatible wrapper around `compute_forecast_metrics`."""

    return compute_forecast_metrics(actual=actual, forecast=forecast)
