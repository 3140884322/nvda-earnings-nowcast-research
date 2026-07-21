"""Phase 4B.6 leakage audit for extended-sample results."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.backtesting.phase4a_walkforward import (
    PRIMARY_ALPHA,
    PRIMARY_MODEL_NAMES,
    _metric_row,
    _primary_filter,
    prepare_phase4a_dataset,
    quarter_label,
)
from src.backtesting.phase4b5_extended_ridge import (
    EARLY_OOS_QUARTERS,
    EXPECTED_OOS_QUARTERS,
    LATE_OOS_QUARTERS,
)


HISTORICAL_MODEL_NAME = "Historical Guidance Beat Baseline"
MIDPOINT_MODEL_NAME = "Guidance Midpoint Baseline"
RIDGE_B_MODEL_NAME = "Ridge Model B"


@dataclass(frozen=True)
class Phase4B6AuditResult:
    historical_beat_fold_audit: pd.DataFrame
    segment_metrics: pd.DataFrame
    historical_influence: pd.DataFrame
    median_diagnostic: dict[str, Any]
    experiment_comparison: pd.DataFrame
    ridge_b_segment_diagnostics: pd.DataFrame


def _primary_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    primary = predictions[_primary_filter(predictions)].copy()
    primary["test_quarter"] = primary.apply(quarter_label, axis=1)
    if "oos_segment" not in primary.columns:
        primary["oos_segment"] = primary["test_quarter"].map(segment_for_quarter)
    return primary


def segment_for_quarter(quarter: str) -> str:
    if quarter in EARLY_OOS_QUARTERS:
        return "early_new_4"
    if quarter in LATE_OOS_QUARTERS:
        return "phase4a_original_6"
    return "outside_phase4b5_oos"


def _labels(rows: pd.DataFrame) -> list[str]:
    return [quarter_label(row) for _, row in rows.iterrows()]


def _format_float_list(values: pd.Series) -> str:
    return ";".join(f"{float(value):.12g}" for value in values)


def _format_text_list(values: pd.Series) -> str:
    return ";".join(str(value) for value in values)


def build_historical_beat_fold_audit(
    *,
    modeling_df: pd.DataFrame,
    phase4b5_predictions: pd.DataFrame,
) -> pd.DataFrame:
    """Reconstruct the exact prior-quarter history behind each Historical Beat OOS row."""

    ordered = prepare_phase4a_dataset(modeling_df)
    historical = phase4b5_predictions[
        phase4b5_predictions["model_name"] == HISTORICAL_MODEL_NAME
    ].copy()
    historical["test_quarter"] = historical.apply(quarter_label, axis=1)
    historical = historical[historical["test_quarter"].isin(EXPECTED_OOS_QUARTERS)]
    if sorted(historical["test_quarter"].tolist()) != EXPECTED_OOS_QUARTERS:
        raise ValueError("Historical Beat audit requires all 10 fixed Phase 4B.5 OOS quarters")

    rows: list[dict[str, Any]] = []
    available_dates = pd.to_datetime(ordered["actual_available_at"], utc=True, errors="raise")
    forecast_dates = pd.to_datetime(ordered["forecast_as_of_date"], utc=True, errors="raise")
    by_key = {
        (int(row["target_fiscal_year"]), row["target_fiscal_quarter"]): position
        for position, row in ordered.iterrows()
    }
    for _, prediction in historical.iterrows():
        key = (int(prediction["target_fiscal_year"]), prediction["target_fiscal_quarter"])
        target_position = by_key[key]
        target_row = ordered.iloc[target_position]
        forecast_as_of = pd.to_datetime(target_row["forecast_as_of_date"], utc=True)
        prior = ordered.iloc[:target_position].copy()
        available = prior.loc[available_dates.loc[prior.index] <= forecast_as_of].copy()
        history_labels = _labels(available)
        future_labels = _labels(
            ordered.iloc[target_position + 1 :][
                pd.to_datetime(
                    ordered.iloc[target_position + 1 :]["actual_available_at"],
                    utc=True,
                    errors="raise",
                )
                <= forecast_as_of
            ]
        )
        target_in_history = quarter_label(target_row) in history_labels
        mean_value = float(pd.to_numeric(available["guidance_beat_pct"], errors="raise").mean())
        if not math.isclose(
            mean_value,
            float(prediction["predicted_guidance_beat_pct"]),
            rel_tol=0,
            abs_tol=1e-12,
        ):
            raise ValueError(f"Historical Beat mean mismatch for {quarter_label(target_row)}")
        if int(prediction["train_rows"]) != len(available):
            raise ValueError(f"Historical Beat history count mismatch for {quarter_label(target_row)}")

        rows.append(
            {
                "target_fiscal_year": int(target_row["target_fiscal_year"]),
                "target_fiscal_quarter": target_row["target_fiscal_quarter"],
                "forecast_as_of_date": target_row["forecast_as_of_date"],
                "history_quarters_used": int(len(available)),
                "history_quarter_list": ";".join(history_labels),
                "history_actual_available_dates": _format_text_list(available["actual_available_at"]),
                "historical_beat_pct_values": _format_float_list(available["guidance_beat_pct"]),
                "historical_beat_pct_used": mean_value,
                "predicted_guidance_beat_pct": float(prediction["predicted_guidance_beat_pct"]),
                "predicted_actual_revenue": float(prediction["predicted_actual_revenue"]),
                "actual_guidance_beat_pct": float(prediction["actual_guidance_beat_pct"]),
                "revenue_error": float(prediction["revenue_error"]),
                "target_quarter_in_history": bool(target_in_history),
                "future_quarters_in_history": ";".join(future_labels) or "none",
                "all_history_actual_available_by_forecast": bool(
                    (pd.to_datetime(available["actual_available_at"], utc=True) <= forecast_as_of).all()
                ),
                "simple_expanding_mean_verified": True,
                "full_sample_mean_used": False,
            }
        )
    result = pd.DataFrame(rows)
    result["_sort"] = result["target_fiscal_year"].astype(int) * 10 + result[
        "target_fiscal_quarter"
    ].str[1].astype(int)
    return result.sort_values("_sort").drop(columns="_sort").reset_index(drop=True)


def _metric_row_for_segment(
    *,
    model_name: str,
    segment: str,
    subset: pd.DataFrame,
) -> dict[str, Any]:
    alpha = PRIMARY_ALPHA if model_name.startswith("Ridge") else None
    row = _metric_row(model_name, alpha, subset)
    row["segment"] = segment
    row["quarter_list"] = ";".join(subset["test_quarter"].tolist())
    return row


def build_segment_metrics(phase4b5_predictions: pd.DataFrame) -> pd.DataFrame:
    primary = _primary_predictions(phase4b5_predictions)
    rows: list[dict[str, Any]] = []
    for segment, quarters in [
        ("early_new_4", EARLY_OOS_QUARTERS),
        ("phase4a_original_6", LATE_OOS_QUARTERS),
    ]:
        segment_rows = primary[primary["test_quarter"].isin(quarters)]
        midpoint = segment_rows[segment_rows["model_name"] == MIDPOINT_MODEL_NAME]
        midpoint_metric = _metric_row_for_segment(
            model_name=MIDPOINT_MODEL_NAME,
            segment=segment,
            subset=midpoint,
        )
        rows.append(midpoint_metric)
        for model_name in [name for name in PRIMARY_MODEL_NAMES if name != MIDPOINT_MODEL_NAME]:
            metric = _metric_row_for_segment(
                model_name=model_name,
                segment=segment,
                subset=segment_rows[segment_rows["model_name"] == model_name],
            )
            rows.append(metric)
    result = pd.DataFrame(rows)
    output: list[pd.DataFrame] = []
    for segment, group in result.groupby("segment", sort=False):
        group = group.reset_index(drop=True)
        midpoint = group[group["model_name"] == MIDPOINT_MODEL_NAME].iloc[0]
        group["revenue_mae_improvement_vs_midpoint"] = (
            midpoint["revenue_mae"] - group["revenue_mae"]
        ) / midpoint["revenue_mae"]
        group["revenue_mape_improvement_vs_midpoint"] = (
            midpoint["revenue_mape"] - group["revenue_mape"]
        ) / midpoint["revenue_mape"]
        group["revenue_rmse_improvement_vs_midpoint"] = (
            midpoint["revenue_rmse"] - group["revenue_rmse"]
        ) / midpoint["revenue_rmse"]
        output.append(group)
    return pd.concat(output, ignore_index=True)


def build_model_influence(
    *,
    phase4b5_predictions: pd.DataFrame,
    model_name: str,
) -> pd.DataFrame:
    primary = _primary_predictions(phase4b5_predictions)
    primary = primary[primary["test_quarter"].isin(EXPECTED_OOS_QUARTERS)]
    midpoint = primary[primary["model_name"] == MIDPOINT_MODEL_NAME][
        ["test_quarter", "revenue_absolute_error"]
    ].rename(columns={"revenue_absolute_error": "midpoint_absolute_error"})
    model = primary[primary["model_name"] == model_name][
        ["test_quarter", "revenue_absolute_error"]
    ].rename(columns={"revenue_absolute_error": "model_absolute_error"})
    merged = model.merge(midpoint, on="test_quarter", validate="one_to_one")
    full_midpoint_mae = float(merged["midpoint_absolute_error"].mean())
    full_model_mae = float(merged["model_absolute_error"].mean())
    full_improvement = (full_midpoint_mae - full_model_mae) / full_midpoint_mae
    merged["mae_improvement_contribution"] = (
        merged["midpoint_absolute_error"] - merged["model_absolute_error"]
    )
    positive_total = float(
        merged.loc[
            merged["mae_improvement_contribution"] > 0,
            "mae_improvement_contribution",
        ].sum()
    )
    rows: list[dict[str, Any]] = []
    for _, row in merged.iterrows():
        excluded_quarter = str(row["test_quarter"])
        without = merged[merged["test_quarter"] != excluded_quarter]
        midpoint_without = float(without["midpoint_absolute_error"].mean())
        model_without = float(without["model_absolute_error"].mean())
        improvement_without = (midpoint_without - model_without) / midpoint_without
        contribution = float(row["mae_improvement_contribution"])
        rows.append(
            {
                "model_name": model_name,
                "test_quarter": excluded_quarter,
                "oos_segment": segment_for_quarter(excluded_quarter),
                "midpoint_absolute_error": float(row["midpoint_absolute_error"]),
                "model_absolute_error": float(row["model_absolute_error"]),
                "mae_improvement_contribution": contribution,
                "positive_contribution_share": contribution / positive_total
                if positive_total > 0 and contribution > 0
                else 0.0,
                "full_midpoint_mae": full_midpoint_mae,
                "full_model_mae": full_model_mae,
                "full_mae_improvement_pct": full_improvement,
                "midpoint_mae_without_quarter": midpoint_without,
                "model_mae_without_quarter": model_without,
                "mae_improvement_pct_without_quarter": improvement_without,
                "mae_improvement_direction_reversed": bool(
                    full_improvement > 0 and improvement_without <= 0
                ),
            }
        )
    return pd.DataFrame(rows)


def build_median_beat_diagnostic(
    *,
    audit_df: pd.DataFrame,
    phase4b5_predictions: pd.DataFrame,
) -> dict[str, Any]:
    primary = _primary_predictions(phase4b5_predictions)
    midpoint = primary[primary["model_name"] == MIDPOINT_MODEL_NAME][
        ["test_quarter", "revenue_absolute_error"]
    ]
    rows: list[dict[str, Any]] = []
    for _, audit in audit_df.iterrows():
        quarter = f"FY{int(audit['target_fiscal_year'])} {audit['target_fiscal_quarter']}"
        values = [
            float(value)
            for value in str(audit["historical_beat_pct_values"]).split(";")
            if value
        ]
        median = float(pd.Series(values).median())
        pred = primary[primary["test_quarter"] == quarter].iloc[0]
        predicted_revenue = float(pred["guidance_midpoint"]) * (1 + median)
        error = predicted_revenue - float(pred["actual_revenue"])
        rows.append(
            {
                "test_quarter": quarter,
                "median_beat_pct": median,
                "predicted_actual_revenue": predicted_revenue,
                "revenue_error": error,
                "revenue_absolute_error": abs(error),
                "actual_revenue": float(pred["actual_revenue"]),
            }
        )
    diagnostic = pd.DataFrame(rows)
    midpoint_mae = float(midpoint["revenue_absolute_error"].mean())
    median_mae = float(diagnostic["revenue_absolute_error"].mean())
    return {
        "median_rows": len(diagnostic),
        "median_revenue_mae": median_mae,
        "midpoint_revenue_mae": midpoint_mae,
        "median_mae_improvement_vs_midpoint": (midpoint_mae - median_mae) / midpoint_mae,
        "median_revenue_mape": float(
            (diagnostic["revenue_absolute_error"] / diagnostic["actual_revenue"].abs()).mean()
        ),
        "median_direction_matches_mean_model": median_mae < midpoint_mae,
        "median_rows_json": diagnostic.to_json(orient="records"),
    }


def _experiment_metric_from_predictions(
    *,
    predictions: pd.DataFrame,
    experiment_name: str,
) -> dict[str, Any]:
    hist = predictions[predictions["model_name"] == HISTORICAL_MODEL_NAME].copy()
    err = pd.to_numeric(hist["revenue_error"], errors="raise")
    abs_err = err.abs()
    actual = pd.to_numeric(hist["actual_revenue"], errors="raise")
    midpoint = predictions[predictions["model_name"] == MIDPOINT_MODEL_NAME].copy()
    midpoint_abs = pd.to_numeric(midpoint["revenue_absolute_error"], errors="raise")
    return {
        "experiment": experiment_name,
        "historical_beat_oos_rows": int(len(hist)),
        "historical_beat_revenue_mae": float(abs_err.mean()),
        "historical_beat_revenue_mape": float((abs_err / actual.abs()).mean()),
        "historical_beat_revenue_rmse": float((err.pow(2).mean()) ** 0.5),
        "historical_beat_revenue_bias": float(err.mean()),
        "midpoint_revenue_mae_same_rows": float(midpoint_abs.mean()),
    }


def build_experiment_comparison(
    *,
    phase2b_predictions: pd.DataFrame,
    phase4a_predictions: pd.DataFrame,
    phase4b5_predictions: pd.DataFrame,
    phase4a_dataset: pd.DataFrame,
    phase4b5_dataset: pd.DataFrame,
) -> pd.DataFrame:
    phase2b_available = phase2b_predictions[
        phase2b_predictions["historical_beat_status"] == "available"
    ].copy()
    phase2b_as_predictions = pd.DataFrame(
        {
            "model_name": [MIDPOINT_MODEL_NAME] * len(phase2b_available)
            + [HISTORICAL_MODEL_NAME] * len(phase2b_available),
            "actual_revenue": pd.concat(
                [phase2b_available["actual_revenue"], phase2b_available["actual_revenue"]],
                ignore_index=True,
            ),
            "revenue_error": pd.concat(
                [
                    phase2b_available["midpoint_error"],
                    phase2b_available["historical_beat_error"],
                ],
                ignore_index=True,
            ),
            "revenue_absolute_error": pd.concat(
                [
                    phase2b_available["midpoint_absolute_error"],
                    phase2b_available["historical_beat_absolute_error"],
                ],
                ignore_index=True,
            ),
        }
    )
    rows = [
        _experiment_metric_from_predictions(
            predictions=phase2b_as_predictions,
            experiment_name="Phase 2B",
        ),
        _experiment_metric_from_predictions(
            predictions=phase4a_predictions,
            experiment_name="Phase 4A",
        ),
        _experiment_metric_from_predictions(
            predictions=phase4b5_predictions,
            experiment_name="Phase 4B.5",
        ),
    ]
    comparison = pd.DataFrame(rows)
    comparison["data_range"] = [
        "FY2022 Q4-FY2027 Q1",
        f"{quarter_label(phase4a_dataset.iloc[0])}-{quarter_label(phase4a_dataset.iloc[-1])}",
        f"{quarter_label(phase4b5_dataset.iloc[0])}-{quarter_label(phase4b5_dataset.iloc[-1])}",
    ]
    comparison["min_history_or_train"] = [3, 6, 8]
    comparison["oos_quarters"] = [
        "FY2023 Q3-FY2027 Q1 historical-available subset",
        "FY2025 Q4-FY2027 Q1",
        "FY2024 Q4-FY2027 Q1",
    ]
    comparison["history_mean_basis"] = [
        "simple expanding mean using all prior actual_available_at <= forecast_as_of",
        "simple expanding mean within frozen 12-quarter dataset",
        "simple expanding mean within extended 18-quarter dataset",
    ]
    return comparison


def build_ridge_b_segment_diagnostics(
    *,
    segment_metrics: pd.DataFrame,
    fold_diagnostics: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    ridge_b_metrics = segment_metrics[segment_metrics["model_name"] == RIDGE_B_MODEL_NAME]
    ridge_b_folds = fold_diagnostics[
        (fold_diagnostics["model_name"] == RIDGE_B_MODEL_NAME)
        & (pd.to_numeric(fold_diagnostics["alpha"], errors="coerce") == PRIMARY_ALPHA)
    ].copy()
    for segment in ["early_new_4", "phase4a_original_6"]:
        metrics_row = ridge_b_metrics[ridge_b_metrics["segment"] == segment].iloc[0]
        folds = ridge_b_folds[ridge_b_folds["oos_segment"] == segment]
        coefficients = [
            float(eval_dict["amzn_aws_growth"])
            for eval_dict in folds["coefficients"].map(json.loads)
        ]
        rows.append(
            {
                "segment": segment,
                "test_rows": int(metrics_row["test_rows"]),
                "revenue_mae": float(metrics_row["revenue_mae"]),
                "revenue_mape": float(metrics_row["revenue_mape"]),
                "revenue_bias": float(metrics_row["revenue_bias"]),
                "revenue_mae_improvement_vs_midpoint": float(
                    metrics_row["revenue_mae_improvement_vs_midpoint"]
                ),
                "aws_coefficient_min": min(coefficients),
                "aws_coefficient_max": max(coefficients),
                "aws_coefficient_all_negative": all(value < 0 for value in coefficients),
            }
        )
    return pd.DataFrame(rows)


def run_phase4b6_audit(
    *,
    phase4b5_dataset: pd.DataFrame,
    phase4b5_predictions: pd.DataFrame,
    phase4b5_fold_diagnostics: pd.DataFrame,
    phase2b_predictions: pd.DataFrame,
    phase4a_dataset: pd.DataFrame,
    phase4a_predictions: pd.DataFrame,
) -> Phase4B6AuditResult:
    audit = build_historical_beat_fold_audit(
        modeling_df=phase4b5_dataset,
        phase4b5_predictions=phase4b5_predictions,
    )
    segment_metrics = build_segment_metrics(phase4b5_predictions)
    influence = build_model_influence(
        phase4b5_predictions=phase4b5_predictions,
        model_name=HISTORICAL_MODEL_NAME,
    )
    median = build_median_beat_diagnostic(
        audit_df=audit,
        phase4b5_predictions=phase4b5_predictions,
    )
    comparison = build_experiment_comparison(
        phase2b_predictions=phase2b_predictions,
        phase4a_predictions=phase4a_predictions,
        phase4b5_predictions=phase4b5_predictions,
        phase4a_dataset=prepare_phase4a_dataset(phase4a_dataset),
        phase4b5_dataset=prepare_phase4a_dataset(phase4b5_dataset),
    )
    ridge_b = build_ridge_b_segment_diagnostics(
        segment_metrics=segment_metrics,
        fold_diagnostics=phase4b5_fold_diagnostics,
    )
    return Phase4B6AuditResult(
        historical_beat_fold_audit=audit,
        segment_metrics=segment_metrics,
        historical_influence=influence,
        median_diagnostic=median,
        experiment_comparison=comparison,
        ridge_b_segment_diagnostics=ridge_b,
    )
