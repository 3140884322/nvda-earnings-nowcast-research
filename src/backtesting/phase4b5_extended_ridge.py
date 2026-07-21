"""Phase 4B.5 fixed Ridge replication on the extended historical sample."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.backtesting.phase4a_walkforward import (
    FORBIDDEN_FEATURE_COLUMNS,
    PRIMARY_ALPHA,
    PRIMARY_MODEL_NAMES,
    RIDGE_MODEL_SPECS,
    SENSITIVITY_ALPHAS,
    _metric_row,
    _primary_filter,
    coefficient_stability,
    common_test_quarters,
    evaluate_alpha_sensitivity,
    evaluate_primary_models,
    prepare_phase4a_dataset,
    quarter_label,
    run_phase4a_experiment,
    validate_model_specs,
    validate_phase4a_lineage,
)
from src.datasets.phase4b1_extension import (
    ExtensionReadiness,
    assess_extension_readiness,
    consecutive_quarter_labels,
    is_consecutive_quarter_series,
)


MIN_TRAIN_QUARTERS = 8
EXPECTED_INPUT_QUARTERS = [
    "FY2022 Q4",
    "FY2023 Q1",
    "FY2023 Q2",
    "FY2023 Q3",
    "FY2023 Q4",
    "FY2024 Q1",
    "FY2024 Q2",
    "FY2024 Q3",
    "FY2024 Q4",
    "FY2025 Q1",
    "FY2025 Q2",
    "FY2025 Q3",
    "FY2025 Q4",
    "FY2026 Q1",
    "FY2026 Q2",
    "FY2026 Q3",
    "FY2026 Q4",
    "FY2027 Q1",
]
EXPECTED_OOS_QUARTERS = [
    "FY2024 Q4",
    "FY2025 Q1",
    "FY2025 Q2",
    "FY2025 Q3",
    "FY2025 Q4",
    "FY2026 Q1",
    "FY2026 Q2",
    "FY2026 Q3",
    "FY2026 Q4",
    "FY2027 Q1",
]
EARLY_OOS_QUARTERS = [
    "FY2024 Q4",
    "FY2025 Q1",
    "FY2025 Q2",
    "FY2025 Q3",
]
LATE_OOS_QUARTERS = [
    "FY2025 Q4",
    "FY2026 Q1",
    "FY2026 Q2",
    "FY2026 Q3",
    "FY2026 Q4",
    "FY2027 Q1",
]
PHASE4A_FROZEN_OOS_QUARTERS = LATE_OOS_QUARTERS
ALLOWED_FEATURES = ["msft_azure_growth_reported", "amzn_aws_growth"]
BAD_EXTRACTION_METHODS = {"imputed", "forward_fill", "backfill", "zero_fill"}


@dataclass(frozen=True)
class Phase4B5Result:
    predictions: pd.DataFrame
    fold_diagnostics: pd.DataFrame
    metrics: pd.DataFrame
    segment_metrics: pd.DataFrame
    sensitivity_metrics: pd.DataFrame
    coefficient_stability: pd.DataFrame
    quarter_influence: pd.DataFrame
    detrended_relationship: pd.DataFrame
    readiness: ExtensionReadiness
    replication_gate: dict[str, Any]


def _segment_for_quarter(quarter: str) -> str:
    if quarter in EARLY_OOS_QUARTERS:
        return "early_new_4"
    if quarter in LATE_OOS_QUARTERS:
        return "phase4a_original_6"
    return "outside_phase4b5_oos"


def _primary_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    result = predictions[_primary_filter(predictions)].copy()
    result["test_quarter"] = result.apply(quarter_label, axis=1)
    return result


def _add_rmse_improvement(metrics: pd.DataFrame) -> pd.DataFrame:
    result = metrics.copy()
    midpoint = result[result["model_name"] == "Guidance Midpoint Baseline"].iloc[0]
    result["revenue_mae_improvement_vs_midpoint"] = (
        midpoint["revenue_mae"] - result["revenue_mae"]
    ) / midpoint["revenue_mae"]
    result["revenue_mape_improvement_vs_midpoint"] = (
        midpoint["revenue_mape"] - result["revenue_mape"]
    ) / midpoint["revenue_mape"]
    result["revenue_rmse_improvement_vs_midpoint"] = (
        midpoint["revenue_rmse"] - result["revenue_rmse"]
    ) / midpoint["revenue_rmse"]
    return result


def _is_missing_text(value: object) -> bool:
    return str(value).strip().lower() in {"", "nan", "nat", "none"}


def validate_phase4b5_input(
    *,
    dataset: pd.DataFrame,
    lineage: pd.DataFrame | None = None,
) -> ExtensionReadiness:
    """Validate the fixed Phase 4B.5 sample before running any model."""

    validate_model_specs(RIDGE_MODEL_SPECS)
    used_features = {feature for features in RIDGE_MODEL_SPECS.values() for feature in features}
    leaked = used_features & FORBIDDEN_FEATURE_COLUMNS
    if leaked:
        raise ValueError(f"Forbidden target-derived fields in Ridge feature set: {sorted(leaked)}")

    ordered = prepare_phase4a_dataset(dataset)
    labels = consecutive_quarter_labels(ordered)
    if len(ordered) != 18:
        raise ValueError(f"Phase 4B.5 requires exactly 18 quarters; found {len(ordered)}")
    if labels != EXPECTED_INPUT_QUARTERS:
        raise ValueError(f"Unexpected Phase 4B.5 input quarters: {labels}")
    if not is_consecutive_quarter_series(labels):
        raise ValueError("Phase 4B.5 input quarters are not continuous")
    if ordered.duplicated(["target_fiscal_year", "target_fiscal_quarter"]).any():
        raise ValueError("Phase 4B.5 input contains duplicate target quarters")
    for column in ALLOWED_FEATURES:
        missing = ordered[column].isna()
        if missing.any():
            missing_labels = [
                labels[index] for index, is_missing in enumerate(missing.tolist()) if is_missing
            ]
            raise ValueError(f"{column} must be available 18/18; missing {missing_labels}")

    readiness = assess_extension_readiness(
        ordered,
        min_rows=18,
        min_train_quarters=MIN_TRAIN_QUARTERS,
        min_oos_quarters=10,
    )
    if not readiness.meets_data_threshold:
        raise ValueError(f"Phase 4B.5 data threshold failed: {readiness.blocking_reasons}")

    if lineage is None:
        return readiness

    validate_phase4a_lineage(lineage)
    required = [
        "target_fiscal_year",
        "target_fiscal_quarter",
        "feature_name",
        "published_at",
        "forecast_as_of_date",
        "source_snapshot",
        "exact_source_text",
        "extraction_method",
        "included",
    ]
    missing_columns = [column for column in required if column not in lineage.columns]
    if missing_columns:
        raise ValueError(f"Missing Phase 4B.5 lineage columns: {missing_columns}")

    cloud = lineage[lineage["feature_name"].isin(ALLOWED_FEATURES)].copy()
    included = cloud[cloud["included"].astype(str).str.lower() == "true"].copy()
    expected_pairs = {(label, feature) for label in labels for feature in ALLOWED_FEATURES}
    observed_pairs = {
        (
            f"FY{int(row['target_fiscal_year'])} {row['target_fiscal_quarter']}",
            row["feature_name"],
        )
        for _, row in included.iterrows()
    }
    if observed_pairs != expected_pairs:
        missing_pairs = sorted(expected_pairs - observed_pairs)
        extra_pairs = sorted(observed_pairs - expected_pairs)
        raise ValueError(
            f"Included cloud lineage does not match 18x2 expectation; "
            f"missing={missing_pairs}, extra={extra_pairs}"
        )
    if included.duplicated(["target_fiscal_year", "target_fiscal_quarter", "feature_name"]).any():
        raise ValueError("Included cloud lineage contains duplicate target-feature rows")

    for column in ["published_at", "source_snapshot", "exact_source_text", "extraction_method"]:
        if included[column].map(_is_missing_text).any():
            raise ValueError(f"Included cloud lineage contains missing {column}")
    if included["extraction_method"].astype(str).str.lower().isin(BAD_EXTRACTION_METHODS).any():
        raise ValueError("Included cloud lineage contains imputed or filled extraction methods")
    published = pd.to_datetime(included["published_at"], utc=True, errors="raise")
    forecast = pd.to_datetime(included["forecast_as_of_date"], utc=True, errors="raise")
    if (published > forecast).any():
        raise ValueError("Included cloud lineage contains future-published data")
    return readiness


def assert_phase4b5_oos(predictions: pd.DataFrame) -> list[str]:
    quarters = common_test_quarters(predictions)
    if quarters != EXPECTED_OOS_QUARTERS:
        raise ValueError(f"Unexpected Phase 4B.5 OOS quarters: {quarters}")
    return quarters


def add_phase4b5_segments(predictions: pd.DataFrame) -> pd.DataFrame:
    result = predictions.copy()
    result["test_quarter"] = result.apply(quarter_label, axis=1)
    result["oos_segment"] = result["test_quarter"].map(_segment_for_quarter)
    return result


def add_diagnostic_segments(diagnostics: pd.DataFrame) -> pd.DataFrame:
    result = diagnostics.copy()
    result["oos_segment"] = result["test_quarter"].map(_segment_for_quarter)
    return result


def evaluate_phase4b5_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    return _add_rmse_improvement(evaluate_primary_models(predictions))


def evaluate_segment_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    primary = _primary_predictions(predictions)
    rows: list[dict[str, Any]] = []
    for segment_name, quarters in [
        ("early_new_4", EARLY_OOS_QUARTERS),
        ("phase4a_original_6", LATE_OOS_QUARTERS),
    ]:
        segment_rows = primary[primary["test_quarter"].isin(quarters)]
        if segment_rows.empty:
            continue
        for model_name in PRIMARY_MODEL_NAMES:
            subset = segment_rows[segment_rows["model_name"] == model_name]
            alpha = PRIMARY_ALPHA if model_name.startswith("Ridge") else None
            metric = _metric_row(model_name, alpha, subset)
            metric["segment"] = segment_name
            rows.append(metric)
    if not rows:
        return pd.DataFrame()
    result = pd.DataFrame(rows)
    output: list[pd.DataFrame] = []
    for segment, group in result.groupby("segment", sort=False):
        output.append(_add_rmse_improvement(group.reset_index(drop=True)))
    return pd.concat(output, ignore_index=True)


def evaluate_alpha_sensitivity_with_improvement(predictions: pd.DataFrame) -> pd.DataFrame:
    result = evaluate_alpha_sensitivity(predictions)
    midpoint_metrics = evaluate_primary_models(predictions)
    midpoint = midpoint_metrics[
        midpoint_metrics["model_name"] == "Guidance Midpoint Baseline"
    ].iloc[0]
    result["revenue_mae_improvement_vs_midpoint"] = (
        midpoint["revenue_mae"] - result["revenue_mae"]
    ) / midpoint["revenue_mae"]
    result["revenue_mape_improvement_vs_midpoint"] = (
        midpoint["revenue_mape"] - result["revenue_mape"]
    ) / midpoint["revenue_mape"]
    result["revenue_rmse_improvement_vs_midpoint"] = (
        midpoint["revenue_rmse"] - result["revenue_rmse"]
    ) / midpoint["revenue_rmse"]
    return result


def build_quarter_influence(predictions: pd.DataFrame) -> pd.DataFrame:
    primary = _primary_predictions(predictions)
    primary = primary[primary["test_quarter"].isin(EXPECTED_OOS_QUARTERS)]
    midpoint = primary[primary["model_name"] == "Guidance Midpoint Baseline"][
        ["test_quarter", "revenue_absolute_error"]
    ].rename(columns={"revenue_absolute_error": "midpoint_absolute_error"})
    midpoint_full_mae = float(midpoint["midpoint_absolute_error"].mean())
    rows: list[dict[str, Any]] = []
    for model_name in [name for name in PRIMARY_MODEL_NAMES if name != "Guidance Midpoint Baseline"]:
        model_rows = primary[primary["model_name"] == model_name][
            ["test_quarter", "revenue_absolute_error"]
        ].rename(columns={"revenue_absolute_error": "model_absolute_error"})
        merged = model_rows.merge(midpoint, on="test_quarter", validate="one_to_one")
        full_model_mae = float(merged["model_absolute_error"].mean())
        full_improvement_pct = (midpoint_full_mae - full_model_mae) / midpoint_full_mae
        merged["mae_improvement_contribution"] = (
            merged["midpoint_absolute_error"] - merged["model_absolute_error"]
        )
        positive_total = float(
            merged.loc[
                merged["mae_improvement_contribution"] > 0,
                "mae_improvement_contribution",
            ].sum()
        )
        for _, row in merged.iterrows():
            excluded = str(row["test_quarter"])
            without = merged[merged["test_quarter"] != excluded]
            model_without = float(without["model_absolute_error"].mean())
            midpoint_without = float(without["midpoint_absolute_error"].mean())
            improvement_without = (midpoint_without - model_without) / midpoint_without
            contribution = float(row["mae_improvement_contribution"])
            rows.append(
                {
                    "model_name": model_name,
                    "test_quarter": excluded,
                    "oos_segment": _segment_for_quarter(excluded),
                    "midpoint_absolute_error": float(row["midpoint_absolute_error"]),
                    "model_absolute_error": float(row["model_absolute_error"]),
                    "mae_improvement_contribution": contribution,
                    "positive_contribution_share": contribution / positive_total
                    if positive_total > 0 and contribution > 0
                    else 0.0,
                    "full_midpoint_mae": midpoint_full_mae,
                    "full_model_mae": full_model_mae,
                    "full_mae_improvement_pct": full_improvement_pct,
                    "midpoint_mae_without_quarter": midpoint_without,
                    "model_mae_without_quarter": model_without,
                    "mae_improvement_pct_without_quarter": improvement_without,
                    "mae_improvement_direction_reversed": bool(
                        full_improvement_pct > 0 and improvement_without <= 0
                    ),
                }
            )
    return pd.DataFrame(rows)


def _safe_corr(left: pd.Series, right: pd.Series) -> float:
    left_num = pd.to_numeric(left, errors="coerce")
    right_num = pd.to_numeric(right, errors="coerce")
    mask = left_num.notna() & right_num.notna()
    if int(mask.sum()) < 3:
        return math.nan
    if left_num[mask].std(ddof=0) == 0 or right_num[mask].std(ddof=0) == 0:
        return math.nan
    return float(left_num[mask].corr(right_num[mask]))


def _detrended_residuals(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    index = pd.Series(range(len(numeric)), index=numeric.index, dtype="float64")
    mask = numeric.notna()
    if int(mask.sum()) < 3:
        return pd.Series([math.nan] * len(numeric), index=numeric.index)
    slope, intercept = pd.Series(index[mask]).cov(numeric[mask]) / index[mask].var(), 0.0
    intercept = float(numeric[mask].mean() - slope * index[mask].mean())
    return numeric - (slope * index + intercept)


def build_detrended_relationship(dataset: pd.DataFrame) -> pd.DataFrame:
    ordered = prepare_phase4a_dataset(dataset)
    target = ordered["guidance_beat_pct"]
    target_resid = _detrended_residuals(target)
    rows: list[dict[str, Any]] = []
    for feature in ALLOWED_FEATURES:
        feature_resid = _detrended_residuals(ordered[feature])
        rows.append(
            {
                "feature_name": feature,
                "raw_correlation_with_guidance_beat_pct": _safe_corr(ordered[feature], target),
                "detrended_correlation_with_guidance_beat_pct": _safe_corr(
                    feature_resid,
                    target_resid,
                ),
                "diagnostic_only": True,
            }
        )
    return pd.DataFrame(rows)


def _row_value(df: pd.DataFrame, model_name: str, column: str, *, segment: str | None = None) -> float:
    subset = df[df["model_name"] == model_name]
    if segment is not None:
        subset = subset[subset["segment"] == segment]
    if subset.empty:
        return math.nan
    return float(subset.iloc[0][column])


def judge_phase4b5_replication(
    *,
    metrics: pd.DataFrame,
    segment_metrics: pd.DataFrame,
    stability: pd.DataFrame,
    quarter_influence: pd.DataFrame,
    sensitivity_metrics: pd.DataFrame,
) -> dict[str, Any]:
    ridge_b = metrics[metrics["model_name"] == "Ridge Model B"].iloc[0]
    midpoint = metrics[metrics["model_name"] == "Guidance Midpoint Baseline"].iloc[0]
    ridge_c = metrics[metrics["model_name"] == "Ridge Model C"].iloc[0]
    best_single_mae = metrics[metrics["model_name"].isin(["Ridge Model A", "Ridge Model B"])][
        "revenue_mae"
    ].min()
    best_single_mape = metrics[metrics["model_name"].isin(["Ridge Model A", "Ridge Model B"])][
        "revenue_mape"
    ].min()

    early_mae_improvement = _row_value(
        segment_metrics,
        "Ridge Model B",
        "revenue_mae_improvement_vs_midpoint",
        segment="early_new_4",
    )
    early_mape_improvement = _row_value(
        segment_metrics,
        "Ridge Model B",
        "revenue_mape_improvement_vs_midpoint",
        segment="early_new_4",
    )
    late_mae_improvement = _row_value(
        segment_metrics,
        "Ridge Model B",
        "revenue_mae_improvement_vs_midpoint",
        segment="phase4a_original_6",
    )
    late_mape_improvement = _row_value(
        segment_metrics,
        "Ridge Model B",
        "revenue_mape_improvement_vs_midpoint",
        segment="phase4a_original_6",
    )

    ridge_b_stability = stability[
        (stability["model_name"] == "Ridge Model B")
        & (stability["feature_name"] == "amzn_aws_growth")
    ]
    aws_sign_flips = int(ridge_b_stability["sign_flips"].iloc[0]) if not ridge_b_stability.empty else 999
    aws_coefficient_min = (
        float(ridge_b_stability["coefficient_min"].iloc[0])
        if not ridge_b_stability.empty
        else math.nan
    )
    aws_coefficient_max = (
        float(ridge_b_stability["coefficient_max"].iloc[0])
        if not ridge_b_stability.empty
        else math.nan
    )

    ridge_b_influence = quarter_influence[quarter_influence["model_name"] == "Ridge Model B"]
    leave_one_out_reverses = bool(
        ridge_b_influence["mae_improvement_direction_reversed"].any()
    )
    positive_total = float(
        ridge_b_influence.loc[
            ridge_b_influence["mae_improvement_contribution"] > 0,
            "mae_improvement_contribution",
        ].sum()
    )
    top_positive_shares = (
        ridge_b_influence.sort_values("positive_contribution_share", ascending=False)[
            "positive_contribution_share"
        ]
        .head(2)
        .sum()
    )
    improvement_concentrated = bool(positive_total > 0 and float(top_positive_shares) > 0.75)

    ridge_b_alpha = sensitivity_metrics[sensitivity_metrics["model_name"] == "Ridge Model B"]
    sensitivity_reverses = bool(
        (
            ridge_b_alpha["revenue_mae_improvement_vs_midpoint"].fillna(-math.inf) <= 0
        ).any()
    )

    midpoint_bias_abs = abs(float(midpoint["revenue_bias"]))
    ridge_b_bias_abs = abs(float(ridge_b["revenue_bias"]))
    bias_not_worse = (
        ridge_b_bias_abs <= midpoint_bias_abs * 1.10
        if midpoint_bias_abs > 0
        else ridge_b_bias_abs <= 0.10
    )
    model_c_overfit = bool(
        float(ridge_c["revenue_mae"]) > float(best_single_mae) * 1.20
        or float(ridge_c["revenue_mape"]) > float(best_single_mape) * 1.20
    )

    checks = {
        "common_oos_count_is_10": int(ridge_b["test_rows"]) == 10,
        "full_mae_improvement_at_least_5pct": float(
            ridge_b["revenue_mae_improvement_vs_midpoint"]
        )
        >= 0.05,
        "full_mape_improvement_at_least_5pct": float(
            ridge_b["revenue_mape_improvement_vs_midpoint"]
        )
        >= 0.05,
        "early_mae_not_worse_more_than_5pct": early_mae_improvement >= -0.05,
        "early_mape_not_worse_more_than_5pct": early_mape_improvement >= -0.05,
        "late_mae_improves": late_mae_improvement > 0,
        "late_mape_improves": late_mape_improvement > 0,
        "bias_not_materially_worse": bias_not_worse,
        "leave_one_out_does_not_reverse": not leave_one_out_reverses,
        "improvement_not_concentrated_in_one_or_two_quarters": not improvement_concentrated,
        "aws_coefficients_not_frequently_flipping": aws_sign_flips <= 1,
        "alpha_sensitivity_does_not_reverse": not sensitivity_reverses,
        "model_c_no_clear_overfit": not model_c_overfit,
    }
    replicated = all(checks.values())
    return {
        "ridge_b_mae_improvement_vs_midpoint": float(
            ridge_b["revenue_mae_improvement_vs_midpoint"]
        ),
        "ridge_b_mape_improvement_vs_midpoint": float(
            ridge_b["revenue_mape_improvement_vs_midpoint"]
        ),
        "ridge_b_rmse_improvement_vs_midpoint": float(
            ridge_b["revenue_rmse_improvement_vs_midpoint"]
        ),
        "ridge_b_bias": float(ridge_b["revenue_bias"]),
        "midpoint_bias": float(midpoint["revenue_bias"]),
        "early_mae_improvement_vs_midpoint": float(early_mae_improvement),
        "early_mape_improvement_vs_midpoint": float(early_mape_improvement),
        "late_mae_improvement_vs_midpoint": float(late_mae_improvement),
        "late_mape_improvement_vs_midpoint": float(late_mape_improvement),
        "aws_coefficient_sign_flips": aws_sign_flips,
        "aws_coefficient_min": aws_coefficient_min,
        "aws_coefficient_max": aws_coefficient_max,
        "leave_one_out_reverses": leave_one_out_reverses,
        "top_two_positive_contribution_share": float(top_positive_shares),
        "model_c_overfit_flag": model_c_overfit,
        "alpha_sensitivity_reverses": sensitivity_reverses,
        "checks": checks,
        "replicated": replicated,
        "conclusion_statement": (
            "The AWS-growth Ridge model shows preliminary but exploratory incremental value on the extended sample."
            if replicated
            else "The AWS-growth Ridge result did not replicate reliably on the extended historical sample."
        ),
    }


def run_phase4b5_experiment(
    *,
    dataset: pd.DataFrame,
    lineage: pd.DataFrame | None = None,
) -> Phase4B5Result:
    readiness = validate_phase4b5_input(dataset=dataset, lineage=lineage)
    result = run_phase4a_experiment(
        modeling_df=dataset,
        lineage_df=lineage,
        min_train_quarters=MIN_TRAIN_QUARTERS,
    )
    assert_phase4b5_oos(result.predictions)
    predictions = add_phase4b5_segments(result.predictions)
    fold_diagnostics = add_diagnostic_segments(result.fold_diagnostics)
    metrics = evaluate_phase4b5_metrics(predictions)
    segment_metrics = evaluate_segment_metrics(predictions)
    sensitivity_metrics = evaluate_alpha_sensitivity_with_improvement(predictions)
    stability = coefficient_stability(fold_diagnostics)
    quarter_influence = build_quarter_influence(predictions)
    detrended = build_detrended_relationship(dataset)
    gate = judge_phase4b5_replication(
        metrics=metrics,
        segment_metrics=segment_metrics,
        stability=stability,
        quarter_influence=quarter_influence,
        sensitivity_metrics=sensitivity_metrics,
    )
    return Phase4B5Result(
        predictions=predictions,
        fold_diagnostics=fold_diagnostics,
        metrics=metrics,
        segment_metrics=segment_metrics,
        sensitivity_metrics=sensitivity_metrics,
        coefficient_stability=stability,
        quarter_influence=quarter_influence,
        detrended_relationship=detrended,
        readiness=readiness,
        replication_gate=gate,
    )
