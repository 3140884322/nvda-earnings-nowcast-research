"""Strict time-ordered evaluation for phase 2B guidance baselines."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.backtesting.metrics import compute_forecast_metrics
from src.models.guidance_baseline import add_guidance_midpoint_baseline
from src.models.historical_guidance_beat_baseline import (
    AVAILABLE_STATUS,
    add_historical_guidance_beat_baseline,
)


REQUIRED_BASELINE_INPUT_COLUMNS = [
    "target_fiscal_year",
    "target_fiscal_quarter",
    "target_period_end",
    "guidance_published_at",
    "guidance_midpoint",
    "guidance_high",
    "actual_revenue",
    "actual_available_at",
    "beat_guidance_midpoint",
    "beat_guidance_high",
    "data_status",
]

BASELINE_OUTPUT_COLUMNS = [
    "target_fiscal_year",
    "target_fiscal_quarter",
    "target_period_end",
    "guidance_midpoint",
    "guidance_high",
    "actual_revenue",
    "midpoint_forecast",
    "midpoint_error",
    "midpoint_absolute_error",
    "midpoint_absolute_percentage_error",
    "historical_beat_forecast",
    "historical_beat_pct_used",
    "history_quarters_used",
    "historical_beat_error",
    "historical_beat_absolute_error",
    "historical_beat_absolute_percentage_error",
    "historical_beat_status",
    "empirical_probability_above_midpoint",
    "empirical_probability_above_high",
    "actual_ir_published_at",
    "actual_sec_filed_at",
    "actual_available_at",
    "actual_available_source",
    "forecast_as_of_date",
    "data_status",
]


def _quarter_number(value: str) -> int:
    text = str(value).strip().upper()
    if text not in {"Q1", "Q2", "Q3", "Q4"}:
        raise ValueError(f"Invalid fiscal quarter: {value!r}")
    return int(text[1])


def validate_baseline_input(df: pd.DataFrame) -> None:
    missing = [column for column in REQUIRED_BASELINE_INPUT_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if df.empty:
        raise ValueError("Baseline input dataset is empty")

    duplicated = df.duplicated(["target_fiscal_year", "target_fiscal_quarter"])
    if duplicated.any():
        raise ValueError("Each target fiscal quarter must be unique")

    invalid_status = set(df["data_status"]) - {"validated"}
    if invalid_status:
        raise ValueError(
            "Only validated rows may enter baseline calculations; "
            f"found {sorted(invalid_status)}"
        )

    for column in ["guidance_midpoint", "guidance_high", "actual_revenue"]:
        values = pd.to_numeric(df[column], errors="raise")
        if values.isna().any():
            raise ValueError(f"Missing numeric values in column: {column}")
        if (values == 0).any():
            raise ValueError(f"Column contains zero values: {column}")

    for column in ["target_period_end", "guidance_published_at", "actual_available_at"]:
        dates = pd.to_datetime(df[column], utc=True)
        if dates.isna().any():
            raise ValueError(f"Missing datetime values in column: {column}")


def prepare_guidance_actuals(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and sort source data in target-quarter order."""

    validate_baseline_input(df)
    result = df.copy()
    result["_target_period_end_sort"] = pd.to_datetime(
        result["target_period_end"], utc=True
    )
    result["_target_fiscal_quarter_sort"] = result["target_fiscal_quarter"].map(
        _quarter_number
    )
    result = result.sort_values(
        ["_target_period_end_sort", "target_fiscal_year", "_target_fiscal_quarter_sort"]
    )
    result = result.drop(columns=["_target_period_end_sort", "_target_fiscal_quarter_sort"])
    return result.reset_index(drop=True)


def build_baseline_predictions(
    guidance_actuals: pd.DataFrame,
    *,
    min_history_quarters: int = 3,
) -> pd.DataFrame:
    """Build midpoint and historical-beat predictions without random splits."""

    sorted_actuals = prepare_guidance_actuals(guidance_actuals)
    predictions = add_guidance_midpoint_baseline(sorted_actuals)
    predictions["forecast_as_of_date"] = predictions["guidance_published_at"]
    predictions = add_historical_guidance_beat_baseline(
        predictions,
        min_history_quarters=min_history_quarters,
    )
    return predictions[BASELINE_OUTPUT_COLUMNS].copy()


def load_guidance_actuals(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


def save_baseline_predictions(predictions: pd.DataFrame, path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_path, index=False)


def _improvement_fraction(baseline_value: float, candidate_value: float) -> float | None:
    if baseline_value == 0:
        return None
    return (baseline_value - candidate_value) / baseline_value


def evaluate_baselines(predictions: pd.DataFrame) -> dict[str, Any]:
    """Evaluate baselines on all rows and on the same fair-comparison subset."""

    midpoint_all = compute_forecast_metrics(
        actual=predictions["actual_revenue"],
        forecast=predictions["midpoint_forecast"],
    )
    comparable = predictions.loc[
        predictions["historical_beat_status"] == AVAILABLE_STATUS
    ].copy()
    if comparable.empty:
        raise ValueError("No rows have enough history for Historical Beat evaluation")

    midpoint_comparable = compute_forecast_metrics(
        actual=comparable["actual_revenue"],
        forecast=comparable["midpoint_forecast"],
    )
    historical_beat = compute_forecast_metrics(
        actual=comparable["actual_revenue"],
        forecast=comparable["historical_beat_forecast"],
    )
    return {
        "midpoint_all": midpoint_all,
        "midpoint_comparable": midpoint_comparable,
        "historical_beat": historical_beat,
        "historical_available_quarters": int(len(comparable)),
        "historical_mae_improvement_pct": _improvement_fraction(
            midpoint_comparable["mae"], historical_beat["mae"]
        ),
        "historical_mape_improvement_pct": _improvement_fraction(
            midpoint_comparable["mape"], historical_beat["mape"]
        ),
    }


def build_history_diagnostics(
    predictions: pd.DataFrame,
    *,
    min_history_quarters: int = 3,
) -> pd.DataFrame:
    """Explain which prior quarters were available for each forecast row."""

    rows: list[dict[str, Any]] = []
    ordered = predictions.reset_index(drop=True).copy()
    available_dates = pd.to_datetime(ordered["actual_available_at"], utc=True)
    forecast_dates = pd.to_datetime(ordered["forecast_as_of_date"], utc=True)

    for position, row in ordered.iterrows():
        forecast_as_of = forecast_dates.loc[position]
        prior = ordered.iloc[:position]
        available_prior = prior.loc[
            available_dates.loc[prior.index] <= forecast_as_of
        ]
        excluded_prior = prior.loc[
            available_dates.loc[prior.index] > forecast_as_of
        ]
        excluded_labels = [
            f"FY{int(excluded['target_fiscal_year'])} {excluded['target_fiscal_quarter']}"
            for _, excluded in excluded_prior.iterrows()
        ]
        if excluded_labels:
            exclusion_reason = "actual_available_at_after_forecast_as_of"
        elif len(available_prior) < min_history_quarters:
            exclusion_reason = (
                f"insufficient_history_available_{len(available_prior)}_of_"
                f"{min_history_quarters}"
            )
        else:
            exclusion_reason = "none"

        rows.append(
            {
                "target_fiscal_year": row["target_fiscal_year"],
                "target_fiscal_quarter": row["target_fiscal_quarter"],
                "forecast_as_of_date": row["forecast_as_of_date"],
                "history_quarters_available": int(len(available_prior)),
                "history_quarters_used": int(row["history_quarters_used"]),
                "historical_beat_status": row["historical_beat_status"],
                "excluded_history_quarters": ", ".join(excluded_labels) or "none",
                "exclusion_reason": exclusion_reason,
            }
        )

    return pd.DataFrame(rows)


def build_and_evaluate_from_csv(
    *,
    input_csv: str | Path,
    output_csv: str | Path,
    min_history_quarters: int = 3,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    guidance_actuals = load_guidance_actuals(input_csv)
    predictions = build_baseline_predictions(
        guidance_actuals,
        min_history_quarters=min_history_quarters,
    )
    save_baseline_predictions(predictions, output_csv)
    evaluation = evaluate_baselines(predictions)
    return predictions, evaluation
