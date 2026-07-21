"""Read-only dashboard metrics derived from validated Phase 4 outputs."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.reporting.dashboard_data_loader import DashboardData, primary_point_predictions


@dataclass(frozen=True)
class ResearchOverview:
    historical_quarters: int
    oos_quarters: int
    best_point_model: str
    best_revenue_mae: float
    midpoint_revenue_mae: float
    interval_conclusion: str
    leakage_checks_passed: bool
    reproduction_matched: int
    latest_actual_available_at: str


@dataclass(frozen=True)
class CurrentForecastStatus:
    available: bool
    reason_key: str


def point_model_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    primary = primary_point_predictions(predictions)
    rows: list[dict[str, float | int | str]] = []
    for model_name, subset in primary.groupby("model_name", sort=False):
        revenue_error = pd.to_numeric(subset["revenue_error"], errors="raise")
        beat_error = pd.to_numeric(subset["beat_pct_error"], errors="raise")
        actual = pd.to_numeric(subset["actual_revenue"], errors="raise")
        rows.append(
            {
                "model_name": model_name,
                "oos_rows": len(subset),
                "revenue_mae": float(revenue_error.abs().mean()),
                "revenue_mape": float((revenue_error.abs() / actual.abs()).mean()),
                "revenue_rmse": float((revenue_error.pow(2).mean()) ** 0.5),
                "revenue_bias": float(revenue_error.mean()),
                "beat_pct_mae": float(beat_error.abs().mean()),
            }
        )
    return pd.DataFrame(rows)


def point_segment_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    primary = primary_point_predictions(predictions)
    rows: list[dict[str, float | int | str]] = []
    for segment, subset in primary.groupby("oos_segment", sort=False):
        for model_name, model_rows in subset.groupby("model_name", sort=False):
            error = pd.to_numeric(model_rows["revenue_error"], errors="raise")
            actual = pd.to_numeric(model_rows["actual_revenue"], errors="raise")
            rows.append(
                {
                    "segment": segment,
                    "model_name": model_name,
                    "oos_rows": len(model_rows),
                    "revenue_mae": float(error.abs().mean()),
                    "revenue_mape": float((error.abs() / actual.abs()).mean()),
                    "revenue_bias": float(error.mean()),
                }
            )
    return pd.DataFrame(rows)


def interval_conclusion(metrics: pd.DataFrame) -> str:
    full = metrics[metrics["segment"] == "all_10"]
    if full.empty:
        raise ValueError("Full-sample interval metrics are unavailable")
    max_selected = pd.to_numeric(full["maximum_score_selected_folds"], errors="raise")
    if (max_selected >= 5).any():
        return "research_inconclusive"
    return "research_promising"


def build_overview(data: DashboardData) -> ResearchOverview:
    metrics = point_model_metrics(data.phase4b5_predictions)
    best = metrics.sort_values("revenue_mae").iloc[0]
    midpoint = metrics[metrics["model_name"] == "Guidance Midpoint Baseline"].iloc[0]
    included = data.lineage[data.lineage["included"].astype(str).str.lower().eq("true")]
    asof_safe = bool(
        (
            pd.to_datetime(included["published_at"], utc=True)
            <= pd.to_datetime(included["forecast_as_of_date"], utc=True)
        ).all()
    )
    latest_actual = pd.to_datetime(
        data.guidance_actuals["actual_available_at"], utc=True, errors="raise"
    ).max()
    return ResearchOverview(
        historical_quarters=len(data.guidance_actuals),
        oos_quarters=int(best["oos_rows"]),
        best_point_model=str(best["model_name"]),
        best_revenue_mae=float(best["revenue_mae"]),
        midpoint_revenue_mae=float(midpoint["revenue_mae"]),
        interval_conclusion=interval_conclusion(data.phase4c1_metrics),
        leakage_checks_passed=asof_safe,
        reproduction_matched=int(data.reproduction["reproduction_status"].eq("matched").sum()),
        latest_actual_available_at=latest_actual.date().isoformat(),
    )


def current_forecast_status(data: DashboardData) -> CurrentForecastStatus:
    candidates = data.guidance_actuals[
        data.guidance_actuals["guidance_midpoint"].notna()
        & data.guidance_actuals["forecast_as_of_date"].notna()
        & data.guidance_actuals["actual_revenue"].isna()
    ] if "forecast_as_of_date" in data.guidance_actuals.columns else pd.DataFrame()
    if candidates.empty:
        return CurrentForecastStatus(available=False, reason_key="current_unavailable")
    return CurrentForecastStatus(available=False, reason_key="current_unavailable")


def format_optional_number(value: object, *, digits: int = 3, suffix: str = "") -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{float(value):.{digits}f}{suffix}"
