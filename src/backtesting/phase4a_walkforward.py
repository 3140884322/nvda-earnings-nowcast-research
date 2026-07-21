"""Phase 4A expanding-window Ridge feasibility experiment."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.models.ridge_nowcast import fit_predict_ridge_fold


TARGET_COLUMN = "guidance_beat_pct"
PRIMARY_ALPHA = 1.0
SENSITIVITY_ALPHAS = [0.1, 1.0, 10.0]
RIDGE_MODEL_SPECS = {
    "Ridge Model A": ["msft_azure_growth_reported"],
    "Ridge Model B": ["amzn_aws_growth"],
    "Ridge Model C": ["msft_azure_growth_reported", "amzn_aws_growth"],
}
PRIMARY_MODEL_NAMES = [
    "Guidance Midpoint Baseline",
    "Historical Guidance Beat Baseline",
    "Ridge Model A",
    "Ridge Model B",
    "Ridge Model C",
]
FORBIDDEN_FEATURE_COLUMNS = {
    "actual_revenue",
    "guidance_beat_amount",
    "guidance_beat_pct",
    "actual_guidance_beat_pct",
    "beat_guidance_midpoint",
    "beat_guidance_high",
    "guidance_midpoint",
    "guidance_high",
}


@dataclass(frozen=True)
class Phase4AResult:
    predictions: pd.DataFrame
    fold_diagnostics: pd.DataFrame
    metrics: pd.DataFrame
    sensitivity_metrics: pd.DataFrame
    coefficient_stability: pd.DataFrame
    leave_one_out_mae: pd.DataFrame
    improvement_contributions: pd.DataFrame
    feasibility: dict[str, Any]


def _quarter_number(value: str) -> int:
    text = str(value).strip().upper()
    if text not in {"Q1", "Q2", "Q3", "Q4"}:
        raise ValueError(f"Invalid fiscal quarter: {value!r}")
    return int(text[1])


def quarter_label(row: pd.Series) -> str:
    return f"FY{int(row['target_fiscal_year'])} {row['target_fiscal_quarter']}"


def prepare_phase4a_dataset(df: pd.DataFrame) -> pd.DataFrame:
    required = [
        "target_fiscal_year",
        "target_fiscal_quarter",
        "target_period_end",
        "forecast_as_of_date",
        "actual_revenue",
        "guidance_midpoint",
        "guidance_high",
        "guidance_beat_pct",
        "historical_beat_forecast",
        "historical_beat_pct_used",
        "history_quarters_used",
        "historical_beat_status",
        *sorted({feature for features in RIDGE_MODEL_SPECS.values() for feature in features}),
    ]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing Phase 4A input columns: {missing}")
    if df.duplicated(["target_fiscal_year", "target_fiscal_quarter"]).any():
        raise ValueError("Each target fiscal quarter must be unique")

    result = df.copy()
    result["_target_period_end_sort"] = pd.to_datetime(
        result["target_period_end"], utc=True, errors="coerce"
    )
    result["_target_fiscal_quarter_sort"] = result["target_fiscal_quarter"].map(
        _quarter_number
    )
    result = result.sort_values(
        ["_target_period_end_sort", "target_fiscal_year", "_target_fiscal_quarter_sort"]
    )
    result = result.drop(columns=["_target_period_end_sort", "_target_fiscal_quarter_sort"])
    return result.reset_index(drop=True)


def validate_model_specs(model_specs: dict[str, list[str]] = RIDGE_MODEL_SPECS) -> None:
    unexpected = {
        feature for features in model_specs.values() for feature in features
    } & FORBIDDEN_FEATURE_COLUMNS
    if unexpected:
        raise ValueError(f"Forbidden target/guidance fields in Ridge features: {sorted(unexpected)}")
    expected = {
        "Ridge Model A": ["msft_azure_growth_reported"],
        "Ridge Model B": ["amzn_aws_growth"],
        "Ridge Model C": ["msft_azure_growth_reported", "amzn_aws_growth"],
    }
    if model_specs != expected:
        raise ValueError("Phase 4A Ridge model features are fixed by protocol")


def validate_phase4a_lineage(lineage_df: pd.DataFrame) -> None:
    required = ["published_at", "forecast_as_of_date", "included"]
    missing = [column for column in required if column not in lineage_df.columns]
    if missing:
        raise ValueError(f"Missing lineage columns: {missing}")
    included = lineage_df["included"].astype(str).str.lower() == "true"
    published_text = (
        lineage_df["published_at"].fillna("").astype(str).str.strip().str.lower()
    )
    has_published_at = ~published_text.isin({"", "nan", "nat", "none"})
    dated = lineage_df[included & has_published_at].copy()
    if dated.empty:
        return
    published = pd.to_datetime(dated["published_at"], utc=True, errors="coerce")
    forecast = pd.to_datetime(dated["forecast_as_of_date"], utc=True, errors="coerce")
    if (published.isna() | forecast.isna() | (published > forecast)).any():
        raise ValueError("Phase 4A lineage contains included future data")


def _prediction_row(
    *,
    test_row: pd.Series,
    model_name: str,
    train_start_quarter: str,
    train_end_quarter: str,
    train_rows: int,
    alpha: float | None,
    predicted_guidance_beat_pct: float | None,
    prediction_status: str,
) -> dict[str, Any]:
    actual_revenue = float(test_row["actual_revenue"])
    guidance_midpoint = float(test_row["guidance_midpoint"])
    guidance_high = float(test_row["guidance_high"])
    actual_beat_pct = float(test_row[TARGET_COLUMN])
    predicted_actual = (
        guidance_midpoint * (1 + predicted_guidance_beat_pct)
        if predicted_guidance_beat_pct is not None and not pd.isna(predicted_guidance_beat_pct)
        else math.nan
    )
    revenue_error = predicted_actual - actual_revenue if pd.notna(predicted_actual) else math.nan
    beat_error = (
        predicted_guidance_beat_pct - actual_beat_pct
        if predicted_guidance_beat_pct is not None and not pd.isna(predicted_guidance_beat_pct)
        else math.nan
    )
    return {
        "target_fiscal_year": int(test_row["target_fiscal_year"]),
        "target_fiscal_quarter": test_row["target_fiscal_quarter"],
        "forecast_as_of_date": test_row["forecast_as_of_date"],
        "actual_revenue": actual_revenue,
        "guidance_midpoint": guidance_midpoint,
        "actual_guidance_beat_pct": actual_beat_pct,
        "model_name": model_name,
        "train_start_quarter": train_start_quarter,
        "train_end_quarter": train_end_quarter,
        "train_rows": int(train_rows),
        "alpha": alpha if alpha is not None else math.nan,
        "predicted_guidance_beat_pct": predicted_guidance_beat_pct
        if predicted_guidance_beat_pct is not None
        else math.nan,
        "predicted_actual_revenue": predicted_actual,
        "revenue_error": revenue_error,
        "revenue_absolute_error": abs(revenue_error) if pd.notna(revenue_error) else math.nan,
        "revenue_ape": abs(revenue_error) / actual_revenue if pd.notna(revenue_error) else math.nan,
        "beat_pct_error": beat_error,
        "beat_pct_absolute_error": abs(beat_error) if pd.notna(beat_error) else math.nan,
        "predicted_above_midpoint": bool(predicted_actual > guidance_midpoint)
        if pd.notna(predicted_actual)
        else pd.NA,
        "actual_above_midpoint": bool(actual_revenue > guidance_midpoint),
        "predicted_above_high": bool(predicted_actual > guidance_high)
        if pd.notna(predicted_actual)
        else pd.NA,
        "actual_above_high": bool(actual_revenue > guidance_high),
        "prediction_status": prediction_status,
    }


def _diagnostic_row(
    *,
    model_name: str,
    test_row: pd.Series,
    train_df: pd.DataFrame,
    feature_names: list[str],
    alpha: float,
    prediction_status: str,
    prediction: float | None = None,
    feature_means: dict[str, float] | None = None,
    feature_stds: dict[str, float] | None = None,
    coefficients: dict[str, float] | None = None,
    intercept: float | None = None,
    train_target_mean: float | None = None,
    train_target_std: float | None = None,
) -> dict[str, Any]:
    return {
        "model_name": model_name,
        "test_quarter": quarter_label(test_row),
        "train_rows": int(len(train_df)),
        "feature_names": json.dumps(feature_names),
        "feature_means": json.dumps(feature_means or {}),
        "feature_stds": json.dumps(feature_stds or {}),
        "coefficients": json.dumps(coefficients or {}),
        "intercept": intercept if intercept is not None else math.nan,
        "alpha": alpha,
        "train_target_mean": train_target_mean if train_target_mean is not None else math.nan,
        "train_target_std": train_target_std if train_target_std is not None else math.nan,
        "prediction": prediction if prediction is not None else math.nan,
        "prediction_status": prediction_status,
        "train_start_quarter": quarter_label(train_df.iloc[0]) if not train_df.empty else "",
        "train_end_quarter": quarter_label(train_df.iloc[-1]) if not train_df.empty else "",
    }


def _ridge_unavailable_reason(
    train_df: pd.DataFrame,
    test_row: pd.Series,
    feature_names: list[str],
) -> str | None:
    train_features = train_df[feature_names].apply(pd.to_numeric, errors="coerce")
    test_features = pd.DataFrame([test_row[feature_names]]).apply(
        pd.to_numeric, errors="coerce"
    )
    target = pd.to_numeric(train_df[TARGET_COLUMN], errors="coerce")
    if train_features.isna().any().any():
        return "unavailable_missing_train_feature"
    if test_features.isna().any().any():
        return "unavailable_missing_test_feature"
    if target.isna().any():
        return "unavailable_missing_train_target"
    return None


def build_walkforward_predictions(
    modeling_df: pd.DataFrame,
    *,
    min_train_quarters: int = 6,
    model_specs: dict[str, list[str]] = RIDGE_MODEL_SPECS,
    alphas: list[float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    validate_model_specs(model_specs)
    if min_train_quarters < 2:
        raise ValueError("min_train_quarters must be at least 2")
    alpha_values = alphas or SENSITIVITY_ALPHAS
    if PRIMARY_ALPHA not in alpha_values:
        raise ValueError("Primary alpha=1.0 must be included")

    df = prepare_phase4a_dataset(modeling_df)
    if len(df) <= min_train_quarters:
        raise ValueError("Not enough rows for a walk-forward test set")

    prediction_rows: list[dict[str, Any]] = []
    diagnostic_rows: list[dict[str, Any]] = []
    forecast_dates = pd.to_datetime(df["forecast_as_of_date"], utc=True, errors="raise")

    for test_position in range(min_train_quarters, len(df)):
        train_df = df.iloc[:test_position].copy()
        test_row = df.iloc[test_position].copy()
        train_end_date = forecast_dates.iloc[:test_position].max()
        test_date = forecast_dates.iloc[test_position]
        if not train_end_date < test_date:
            raise ValueError("Walk-forward fold violates train < test forecast_as_of_date")

        train_start = quarter_label(train_df.iloc[0])
        train_end = quarter_label(train_df.iloc[-1])

        prediction_rows.append(
            _prediction_row(
                test_row=test_row,
                model_name="Guidance Midpoint Baseline",
                train_start_quarter="",
                train_end_quarter="",
                train_rows=0,
                alpha=None,
                predicted_guidance_beat_pct=0.0,
                prediction_status="available",
            )
        )
        historical_available = (
            str(test_row["historical_beat_status"]) == "available"
            and pd.notna(test_row["historical_beat_pct_used"])
            and pd.notna(test_row["historical_beat_forecast"])
        )
        historical_rows = int(test_row["history_quarters_used"])
        historical_train = train_df.tail(historical_rows) if historical_rows else train_df.iloc[0:0]
        prediction_rows.append(
            _prediction_row(
                test_row=test_row,
                model_name="Historical Guidance Beat Baseline",
                train_start_quarter=quarter_label(historical_train.iloc[0])
                if not historical_train.empty
                else "",
                train_end_quarter=quarter_label(historical_train.iloc[-1])
                if not historical_train.empty
                else "",
                train_rows=historical_rows,
                alpha=None,
                predicted_guidance_beat_pct=float(test_row["historical_beat_pct_used"])
                if historical_available
                else None,
                prediction_status="available" if historical_available else "unavailable",
            )
        )

        for model_name, feature_names in model_specs.items():
            for alpha in alpha_values:
                unavailable = _ridge_unavailable_reason(train_df, test_row, feature_names)
                if unavailable:
                    prediction_rows.append(
                        _prediction_row(
                            test_row=test_row,
                            model_name=model_name,
                            train_start_quarter=train_start,
                            train_end_quarter=train_end,
                            train_rows=len(train_df),
                            alpha=alpha,
                            predicted_guidance_beat_pct=None,
                            prediction_status=unavailable,
                        )
                    )
                    diagnostic_rows.append(
                        _diagnostic_row(
                            model_name=model_name,
                            test_row=test_row,
                            train_df=train_df,
                            feature_names=feature_names,
                            alpha=alpha,
                            prediction_status=unavailable,
                        )
                    )
                    continue

                fit = fit_predict_ridge_fold(
                    train_df=train_df,
                    test_row=test_row,
                    feature_names=feature_names,
                    target_column=TARGET_COLUMN,
                    alpha=alpha,
                    fit_intercept=True,
                )
                prediction_rows.append(
                    _prediction_row(
                        test_row=test_row,
                        model_name=model_name,
                        train_start_quarter=train_start,
                        train_end_quarter=train_end,
                        train_rows=len(train_df),
                        alpha=alpha,
                        predicted_guidance_beat_pct=fit.prediction,
                        prediction_status="available",
                    )
                )
                diagnostic_rows.append(
                    _diagnostic_row(
                        model_name=model_name,
                        test_row=test_row,
                        train_df=train_df,
                        feature_names=feature_names,
                        alpha=alpha,
                        prediction=fit.prediction,
                        feature_means=fit.feature_means,
                        feature_stds=fit.feature_stds,
                        coefficients=fit.coefficients,
                        intercept=fit.intercept,
                        train_target_mean=fit.train_target_mean,
                        train_target_std=fit.train_target_std,
                        prediction_status="available",
                    )
                )

    return pd.DataFrame(prediction_rows), pd.DataFrame(diagnostic_rows)


def _metric_row(model_name: str, alpha: float | None, subset: pd.DataFrame) -> dict[str, Any]:
    if subset.empty:
        raise ValueError(f"No predictions to evaluate for {model_name}")
    revenue_error = pd.to_numeric(subset["revenue_error"], errors="raise")
    revenue_abs = revenue_error.abs()
    beat_error = pd.to_numeric(subset["beat_pct_error"], errors="raise")
    actual = pd.to_numeric(subset["actual_revenue"], errors="raise")
    if (actual == 0).any():
        raise ValueError("actual_revenue contains zero; MAPE is undefined")
    return {
        "model_name": model_name,
        "alpha": alpha if alpha is not None else math.nan,
        "test_rows": int(len(subset)),
        "revenue_mae": float(revenue_abs.mean()),
        "revenue_mape": float((revenue_abs / actual.abs()).mean()),
        "revenue_rmse": float((revenue_error.pow(2).mean()) ** 0.5),
        "revenue_bias": float(revenue_error.mean()),
        "beat_pct_mae": float(beat_error.abs().mean()),
        "beat_pct_rmse": float((beat_error.pow(2).mean()) ** 0.5),
        "beat_pct_bias": float(beat_error.mean()),
        "above_midpoint_accuracy": float(
            (
                subset["predicted_above_midpoint"].astype(bool)
                == subset["actual_above_midpoint"].astype(bool)
            ).mean()
        ),
        "above_high_accuracy": float(
            (
                subset["predicted_above_high"].astype(bool)
                == subset["actual_above_high"].astype(bool)
            ).mean()
        ),
    }


def _primary_filter(predictions: pd.DataFrame) -> pd.Series:
    alpha = pd.to_numeric(predictions["alpha"], errors="coerce")
    return (
        predictions["model_name"].isin(PRIMARY_MODEL_NAMES)
        & (
            predictions["model_name"].isin(
                ["Guidance Midpoint Baseline", "Historical Guidance Beat Baseline"]
            )
            | (alpha == PRIMARY_ALPHA)
        )
        & (predictions["prediction_status"] == "available")
    )


def common_test_quarters(predictions: pd.DataFrame) -> list[str]:
    primary = predictions[_primary_filter(predictions)].copy()
    primary["test_quarter"] = primary.apply(quarter_label, axis=1)
    counts = primary.groupby("test_quarter")["model_name"].nunique()
    return sorted(counts[counts == len(PRIMARY_MODEL_NAMES)].index.tolist())


def evaluate_primary_models(predictions: pd.DataFrame) -> pd.DataFrame:
    quarters = common_test_quarters(predictions)
    if not quarters:
        raise ValueError("No common available test quarters for fair comparison")
    primary = predictions[_primary_filter(predictions)].copy()
    primary["test_quarter"] = primary.apply(quarter_label, axis=1)
    primary = primary[primary["test_quarter"].isin(quarters)]
    rows = []
    for model_name in PRIMARY_MODEL_NAMES:
        subset = primary[primary["model_name"] == model_name]
        alpha_value = PRIMARY_ALPHA if model_name.startswith("Ridge") else None
        rows.append(_metric_row(model_name, alpha_value, subset))
    metrics = pd.DataFrame(rows)
    midpoint = metrics[metrics["model_name"] == "Guidance Midpoint Baseline"].iloc[0]
    metrics["revenue_mae_improvement_vs_midpoint"] = (
        midpoint["revenue_mae"] - metrics["revenue_mae"]
    ) / midpoint["revenue_mae"]
    metrics["revenue_mape_improvement_vs_midpoint"] = (
        midpoint["revenue_mape"] - metrics["revenue_mape"]
    ) / midpoint["revenue_mape"]
    return metrics


def evaluate_alpha_sensitivity(predictions: pd.DataFrame) -> pd.DataFrame:
    ridge = predictions[
        predictions["model_name"].isin(RIDGE_MODEL_SPECS)
        & (predictions["prediction_status"] == "available")
    ].copy()
    rows = []
    for (model_name, alpha), subset in ridge.groupby(["model_name", "alpha"]):
        rows.append(_metric_row(model_name, float(alpha), subset))
    return pd.DataFrame(rows).sort_values(["model_name", "alpha"]).reset_index(drop=True)


def coefficient_stability(fold_diagnostics: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    available = fold_diagnostics[
        (fold_diagnostics["prediction_status"] == "available")
        & (pd.to_numeric(fold_diagnostics["alpha"]) == PRIMARY_ALPHA)
    ]
    for model_name, group in available.groupby("model_name"):
        parsed = [json.loads(value) for value in group["coefficients"]]
        feature_names = sorted({feature for coeffs in parsed for feature in coeffs})
        for feature in feature_names:
            values = [float(coeffs[feature]) for coeffs in parsed if feature in coeffs]
            signs = [1 if value > 0 else -1 if value < 0 else 0 for value in values]
            sign_flips = sum(
                1
                for left, right in zip(signs, signs[1:])
                if left != 0 and right != 0 and left != right
            )
            rows.append(
                {
                    "model_name": model_name,
                    "feature_name": feature,
                    "folds": len(values),
                    "sign_sequence": json.dumps(signs),
                    "sign_flips": sign_flips,
                    "coefficient_min": min(values),
                    "coefficient_max": max(values),
                    "coefficient_mean": sum(values) / len(values),
                    "coefficient_range": max(values) - min(values),
                }
            )
    return pd.DataFrame(rows)


def leave_one_test_quarter_out_mae(predictions: pd.DataFrame) -> pd.DataFrame:
    quarters = common_test_quarters(predictions)
    primary = predictions[_primary_filter(predictions)].copy()
    primary["test_quarter"] = primary.apply(quarter_label, axis=1)
    primary = primary[primary["test_quarter"].isin(quarters)]
    rows: list[dict[str, Any]] = []
    for model_name in PRIMARY_MODEL_NAMES:
        model_rows = primary[primary["model_name"] == model_name]
        for quarter in quarters:
            subset = model_rows[model_rows["test_quarter"] != quarter]
            rows.append(
                {
                    "model_name": model_name,
                    "excluded_quarter": quarter,
                    "remaining_rows": int(len(subset)),
                    "revenue_mae_without_quarter": float(
                        subset["revenue_absolute_error"].mean()
                    ),
                }
            )
    return pd.DataFrame(rows)


def improvement_contributions(predictions: pd.DataFrame) -> pd.DataFrame:
    quarters = common_test_quarters(predictions)
    primary = predictions[_primary_filter(predictions)].copy()
    primary["test_quarter"] = primary.apply(quarter_label, axis=1)
    primary = primary[primary["test_quarter"].isin(quarters)]
    midpoint = primary[primary["model_name"] == "Guidance Midpoint Baseline"][
        ["test_quarter", "revenue_absolute_error"]
    ].rename(columns={"revenue_absolute_error": "midpoint_absolute_error"})
    rows: list[dict[str, Any]] = []
    for model_name in [name for name in PRIMARY_MODEL_NAMES if name != "Guidance Midpoint Baseline"]:
        subset = primary[primary["model_name"] == model_name].merge(
            midpoint, on="test_quarter", how="left"
        )
        for _, row in subset.iterrows():
            rows.append(
                {
                    "model_name": model_name,
                    "test_quarter": row["test_quarter"],
                    "midpoint_absolute_error": float(row["midpoint_absolute_error"]),
                    "model_absolute_error": float(row["revenue_absolute_error"]),
                    "mae_improvement_contribution": float(
                        row["midpoint_absolute_error"] - row["revenue_absolute_error"]
                    ),
                }
            )
    return pd.DataFrame(rows)


def judge_feasibility(
    *,
    metrics: pd.DataFrame,
    stability: pd.DataFrame,
    contributions: pd.DataFrame,
) -> dict[str, Any]:
    midpoint = metrics[metrics["model_name"] == "Guidance Midpoint Baseline"].iloc[0]
    ridge_metrics = metrics[metrics["model_name"].str.startswith("Ridge")].copy()
    best = ridge_metrics.sort_values(["revenue_mae", "revenue_mape"]).iloc[0]
    best_name = str(best["model_name"])
    contribution_subset = contributions[contributions["model_name"] == best_name]
    total_improvement = float(contribution_subset["mae_improvement_contribution"].sum())
    positive = contribution_subset[contribution_subset["mae_improvement_contribution"] > 0]
    single_quarter_dominated = False
    if total_improvement > 0 and not positive.empty:
        single_quarter_dominated = (
            float(positive["mae_improvement_contribution"].max()) / total_improvement
            > 0.75
        )
    best_stability = stability[stability["model_name"] == best_name]
    frequent_flips = bool((best_stability["sign_flips"] >= 2).any()) if not best_stability.empty else True
    bias_worse = abs(float(best["revenue_bias"])) > abs(float(midpoint["revenue_bias"])) * 1.10
    c_metrics = metrics[metrics["model_name"] == "Ridge Model C"].iloc[0]
    a_b_best_mae = metrics[metrics["model_name"].isin(["Ridge Model A", "Ridge Model B"])][
        "revenue_mae"
    ].min()
    model_c_overfit = bool(float(c_metrics["revenue_mae"]) > float(a_b_best_mae) * 1.25)
    thresholds_met = bool(
        float(best["revenue_mae_improvement_vs_midpoint"]) >= 0.05
        and float(best["revenue_mape_improvement_vs_midpoint"]) >= 0.05
        and not bias_worse
        and not frequent_flips
        and not single_quarter_dominated
        and not model_c_overfit
    )
    return {
        "best_ridge_model": best_name,
        "best_ridge_revenue_mae": float(best["revenue_mae"]),
        "best_ridge_revenue_mape": float(best["revenue_mape"]),
        "best_ridge_mae_improvement_vs_midpoint": float(
            best["revenue_mae_improvement_vs_midpoint"]
        ),
        "best_ridge_mape_improvement_vs_midpoint": float(
            best["revenue_mape_improvement_vs_midpoint"]
        ),
        "bias_worse_than_midpoint_threshold": bias_worse,
        "frequent_coefficient_sign_flips": frequent_flips,
        "single_quarter_dominated": single_quarter_dominated,
        "model_c_overfit_flag": model_c_overfit,
        "thresholds_met": thresholds_met,
        "required_negative_statement": (
            "The external-feature Ridge model did not reliably outperform the Guidance Midpoint Baseline."
            if not thresholds_met
            else ""
        ),
    }


def run_phase4a_experiment(
    *,
    modeling_df: pd.DataFrame,
    lineage_df: pd.DataFrame | None = None,
    min_train_quarters: int = 6,
) -> Phase4AResult:
    validate_model_specs()
    if lineage_df is not None:
        validate_phase4a_lineage(lineage_df)
    predictions, diagnostics = build_walkforward_predictions(
        modeling_df,
        min_train_quarters=min_train_quarters,
        model_specs=RIDGE_MODEL_SPECS,
        alphas=SENSITIVITY_ALPHAS,
    )
    metrics = evaluate_primary_models(predictions)
    sensitivity = evaluate_alpha_sensitivity(predictions)
    stability = coefficient_stability(diagnostics)
    loo = leave_one_test_quarter_out_mae(predictions)
    contributions = improvement_contributions(predictions)
    feasibility = judge_feasibility(
        metrics=metrics,
        stability=stability,
        contributions=contributions,
    )
    return Phase4AResult(
        predictions=predictions,
        fold_diagnostics=diagnostics,
        metrics=metrics,
        sensitivity_metrics=sensitivity,
        coefficient_stability=stability,
        leave_one_out_mae=loo,
        improvement_contributions=contributions,
        feasibility=feasibility,
    )
