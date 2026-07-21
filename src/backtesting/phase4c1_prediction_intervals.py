"""Nested expanding residual calibration for Phase 4C.1 interval research."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.backtesting.phase4a_walkforward import PRIMARY_ALPHA, prepare_phase4a_dataset, quarter_label
from src.backtesting.phase4b5_extended_ridge import (
    EARLY_OOS_QUARTERS,
    EXPECTED_OOS_QUARTERS,
    LATE_OOS_QUARTERS,
    MIN_TRAIN_QUARTERS,
    validate_phase4b5_input,
)
from src.models.prediction_intervals import (
    beat_interval_to_revenue,
    classify_interval_outcome,
    finite_sample_absolute_residual_quantile,
    symmetric_interval,
    winkler_interval_score,
)
from src.models.ridge_nowcast import fit_predict_ridge_fold


INNER_MIN_TRAIN_QUARTERS = 4
NOMINAL_COVERAGES = (0.80, 0.90)
MIDPOINT_MODEL_NAME = "Guidance Midpoint Baseline"
HISTORICAL_MODEL_NAME = "Historical Guidance Beat Baseline"
RIDGE_B_MODEL_NAME = "Ridge Model B"
CENTER_MODEL_NAMES = (MIDPOINT_MODEL_NAME, HISTORICAL_MODEL_NAME, RIDGE_B_MODEL_NAME)
RIDGE_B_FEATURES = ["amzn_aws_growth"]


@dataclass(frozen=True)
class Phase4C1Result:
    prediction_intervals: pd.DataFrame
    calibration_diagnostics: pd.DataFrame
    interval_metrics: pd.DataFrame
    research_classification: dict[str, str]
    outer_point_reproduction_rows: int


def _labels(df: pd.DataFrame) -> list[str]:
    return [quarter_label(row) for _, row in df.iterrows()]


def _json(values: Any) -> str:
    return json.dumps(values, separators=(",", ":"), sort_keys=True)


def _available_history(rows: pd.DataFrame, *, forecast_as_of: object) -> pd.DataFrame:
    cutoff = pd.to_datetime(forecast_as_of, utc=True, errors="raise")
    available = pd.to_datetime(rows["actual_available_at"], utc=True, errors="raise")
    return rows.loc[available <= cutoff].copy()


def _point_prediction(
    *,
    model_name: str,
    train_df: pd.DataFrame,
    test_row: pd.Series,
) -> tuple[float, dict[str, Any]]:
    test_forecast = pd.to_datetime(test_row["forecast_as_of_date"], utc=True, errors="raise")
    train_forecasts = pd.to_datetime(train_df["forecast_as_of_date"], utc=True, errors="raise")
    if not train_df.empty and not bool((train_forecasts < test_forecast).all()):
        raise ValueError("Prediction fold includes a non-prior forecast_as_of_date")

    available_train = _available_history(train_df, forecast_as_of=test_forecast)
    if len(available_train) != len(train_df):
        raise ValueError("Prediction fold contains a target unavailable at its forecast cutoff")

    if model_name == MIDPOINT_MODEL_NAME:
        return 0.0, {"train_rows": 0, "feature_means": {}, "feature_stds": {}}
    if model_name == HISTORICAL_MODEL_NAME:
        target = pd.to_numeric(available_train["guidance_beat_pct"], errors="raise")
        if target.empty:
            raise ValueError("Historical Beat requires prior available targets")
        return float(target.mean()), {
            "train_rows": len(available_train),
            "feature_means": {},
            "feature_stds": {},
        }
    if model_name == RIDGE_B_MODEL_NAME:
        fit = fit_predict_ridge_fold(
            train_df=available_train,
            test_row=test_row,
            feature_names=RIDGE_B_FEATURES,
            target_column="guidance_beat_pct",
            alpha=PRIMARY_ALPHA,
            fit_intercept=True,
        )
        return fit.prediction, {
            "train_rows": len(available_train),
            "feature_means": fit.feature_means,
            "feature_stds": fit.feature_stds,
            "coefficients": fit.coefficients,
            "intercept": fit.intercept,
        }
    raise ValueError(f"Unsupported Phase 4C.1 center model: {model_name}")


def _inner_residuals(
    *,
    outer_train: pd.DataFrame,
    outer_test_row: pd.Series,
    model_name: str,
) -> tuple[list[float], list[dict[str, Any]]]:
    outer_cutoff = pd.to_datetime(
        outer_test_row["forecast_as_of_date"], utc=True, errors="raise"
    )
    residuals: list[float] = []
    fold_details: list[dict[str, Any]] = []
    for inner_test_position in range(INNER_MIN_TRAIN_QUARTERS, len(outer_train)):
        inner_train = outer_train.iloc[:inner_test_position].copy()
        inner_test = outer_train.iloc[inner_test_position].copy()
        inner_actual_available = pd.to_datetime(
            inner_test["actual_available_at"], utc=True, errors="raise"
        )
        if inner_actual_available > outer_cutoff:
            continue
        prediction, fit_details = _point_prediction(
            model_name=model_name,
            train_df=inner_train,
            test_row=inner_test,
        )
        actual = float(inner_test["guidance_beat_pct"])
        residual = actual - prediction
        residuals.append(residual)
        fold_details.append(
            {
                "inner_test_quarter": quarter_label(inner_test),
                "inner_train_quarters": _labels(inner_train),
                "inner_train_rows": len(inner_train),
                "inner_test_actual_available_at": str(inner_test["actual_available_at"]),
                "outer_forecast_as_of_date": str(outer_test_row["forecast_as_of_date"]),
                "prediction": prediction,
                "actual_guidance_beat_pct": actual,
                "signed_residual": residual,
                "absolute_score": abs(residual),
                "feature_means": fit_details.get("feature_means", {}),
                "feature_stds": fit_details.get("feature_stds", {}),
                "coefficients": fit_details.get("coefficients", {}),
                "alpha": PRIMARY_ALPHA if model_name == RIDGE_B_MODEL_NAME else None,
                "feature_names": RIDGE_B_FEATURES if model_name == RIDGE_B_MODEL_NAME else [],
                "scaler_fit_scope": "inner_train_only"
                if model_name == RIDGE_B_MODEL_NAME
                else "not_applicable",
            }
        )
    expected_count = len(outer_train) - INNER_MIN_TRAIN_QUARTERS
    if len(residuals) != expected_count:
        raise ValueError(
            f"Expected {expected_count} inner OOS residuals for {quarter_label(outer_test_row)}; "
            f"found {len(residuals)}"
        )
    return residuals, fold_details


def _segment_name(quarter: str) -> str:
    if quarter in EARLY_OOS_QUARTERS:
        return "early_4"
    if quarter in LATE_OOS_QUARTERS:
        return "late_6"
    raise ValueError(f"Unexpected outer OOS quarter: {quarter}")


def _interval_row(
    *,
    test_row: pd.Series,
    model_name: str,
    point_prediction: float,
    outer_train_rows: int,
    nominal_coverage: float,
    residuals: list[float],
) -> dict[str, Any]:
    alpha = 1 - nominal_coverage
    quantile = finite_sample_absolute_residual_quantile(
        [abs(value) for value in residuals], nominal_coverage=nominal_coverage
    )
    maximum_score = max(abs(value) for value in residuals)
    quantile_is_max_score = math.isclose(
        quantile.value, maximum_score, rel_tol=0, abs_tol=1e-15
    )
    lower_beat, upper_beat = symmetric_interval(
        point_prediction=point_prediction,
        quantile_value=quantile.value,
    )
    guidance_midpoint = float(test_row["guidance_midpoint"])
    point_revenue = guidance_midpoint * (1 + point_prediction)
    lower_revenue, upper_revenue = beat_interval_to_revenue(
        guidance_midpoint=guidance_midpoint,
        lower_beat_pct=lower_beat,
        upper_beat_pct=upper_beat,
    )
    actual_revenue = float(test_row["actual_revenue"])
    covered, miss_direction, miss_distance = classify_interval_outcome(
        actual=actual_revenue,
        lower=lower_revenue,
        upper=upper_revenue,
    )
    quarter = quarter_label(test_row)
    return {
        "target_fiscal_year": int(test_row["target_fiscal_year"]),
        "target_fiscal_quarter": test_row["target_fiscal_quarter"],
        "forecast_as_of_date": test_row["forecast_as_of_date"],
        "test_quarter": quarter,
        "oos_segment": _segment_name(quarter),
        "model_name": model_name,
        "nominal_coverage": nominal_coverage,
        "alpha": alpha,
        "outer_train_rows": outer_train_rows,
        "inner_min_train_quarters": INNER_MIN_TRAIN_QUARTERS,
        "calibration_residual_count": len(residuals),
        "quantile_rank": quantile.rank,
        "quantile_requested_rank": quantile.requested_rank,
        "quantile_value": quantile.value,
        "quantile_limited_by_small_sample": quantile.limited_by_small_sample,
        "quantile_is_max_score": quantile_is_max_score,
        "point_predicted_guidance_beat_pct": point_prediction,
        "lower_guidance_beat_pct": lower_beat,
        "upper_guidance_beat_pct": upper_beat,
        "guidance_midpoint": guidance_midpoint,
        "point_predicted_revenue": point_revenue,
        "lower_revenue": lower_revenue,
        "upper_revenue": upper_revenue,
        "actual_revenue": actual_revenue,
        "covered": covered,
        "miss_direction": miss_direction,
        "miss_distance": miss_distance,
        "interval_width": upper_revenue - lower_revenue,
        "interval_score": winkler_interval_score(
            actual=actual_revenue,
            lower=lower_revenue,
            upper=upper_revenue,
            alpha=alpha,
        ),
        "prediction_status": "available",
    }


def _diagnostic_row(
    *,
    outer_train: pd.DataFrame,
    outer_test_row: pd.Series,
    model_name: str,
    nominal_coverage: float,
    residuals: list[float],
    fold_details: list[dict[str, Any]],
    quantile_value: float,
    quantile_rank: int,
    quantile_requested_rank: int,
    quantile_limited: bool,
    quantile_is_max_score: bool,
) -> dict[str, Any]:
    outer_quarter = quarter_label(outer_test_row)
    inner_quarters = [detail["inner_test_quarter"] for detail in fold_details]
    outer_train_quarters = _labels(outer_train)
    all_inner_prior = all(
        detail["inner_test_quarter"] not in detail["inner_train_quarters"]
        and set(detail["inner_train_quarters"]).isdisjoint(
            EXPECTED_OOS_QUARTERS[EXPECTED_OOS_QUARTERS.index(outer_quarter) :]
        )
        for detail in fold_details
    )
    source_valid = all(
        pd.to_datetime(detail["inner_test_actual_available_at"], utc=True)
        <= pd.to_datetime(outer_test_row["forecast_as_of_date"], utc=True)
        for detail in fold_details
    )
    leakage_free = (
        outer_quarter not in inner_quarters
        and set(inner_quarters).isdisjoint(
            EXPECTED_OOS_QUARTERS[EXPECTED_OOS_QUARTERS.index(outer_quarter) :]
        )
        and all_inner_prior
        and source_valid
    )
    return {
        "outer_test_quarter": outer_quarter,
        "model_name": model_name,
        "nominal_coverage": nominal_coverage,
        "outer_train_quarters": _json(outer_train_quarters),
        "inner_test_quarters": _json(inner_quarters),
        "inner_residual_values": _json(residuals),
        "inner_absolute_scores": _json([abs(value) for value in residuals]),
        "inner_fold_details": _json(fold_details),
        "calibration_residual_count": len(residuals),
        "selected_quantile": quantile_value,
        "quantile_rank": quantile_rank,
        "quantile_requested_rank": quantile_requested_rank,
        "quantile_limited_by_small_sample": quantile_limited,
        "quantile_is_max_score": quantile_is_max_score,
        "source_as_of_valid": source_valid,
        "outer_test_in_calibration": outer_quarter in inner_quarters,
        "future_outer_quarter_in_calibration": bool(
            set(inner_quarters).intersection(
                EXPECTED_OOS_QUARTERS[EXPECTED_OOS_QUARTERS.index(outer_quarter) + 1 :]
            )
        ),
        "inner_oos_verified": all_inner_prior,
        "ridge_scaler_scope": "each_inner_train_only"
        if model_name == RIDGE_B_MODEL_NAME
        else "not_applicable",
        "leakage_check_status": "passed" if leakage_free else "failed",
    }


def build_nested_prediction_intervals(
    dataset: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered = prepare_phase4a_dataset(dataset)
    interval_rows: list[dict[str, Any]] = []
    diagnostic_rows: list[dict[str, Any]] = []
    for outer_test_position in range(MIN_TRAIN_QUARTERS, len(ordered)):
        outer_train = ordered.iloc[:outer_test_position].copy()
        outer_test = ordered.iloc[outer_test_position].copy()
        outer_actual_available = pd.to_datetime(
            outer_train["actual_available_at"], utc=True, errors="raise"
        )
        outer_cutoff = pd.to_datetime(
            outer_test["forecast_as_of_date"], utc=True, errors="raise"
        )
        if not bool((outer_actual_available <= outer_cutoff).all()):
            raise ValueError("Outer training target was not available by forecast_as_of_date")

        for model_name in CENTER_MODEL_NAMES:
            point_prediction, _ = _point_prediction(
                model_name=model_name,
                train_df=outer_train,
                test_row=outer_test,
            )
            residuals, fold_details = _inner_residuals(
                outer_train=outer_train,
                outer_test_row=outer_test,
                model_name=model_name,
            )
            for nominal_coverage in NOMINAL_COVERAGES:
                interval = _interval_row(
                    test_row=outer_test,
                    model_name=model_name,
                    point_prediction=point_prediction,
                    outer_train_rows=len(outer_train),
                    nominal_coverage=nominal_coverage,
                    residuals=residuals,
                )
                interval_rows.append(interval)
                diagnostic_rows.append(
                    _diagnostic_row(
                        outer_train=outer_train,
                        outer_test_row=outer_test,
                        model_name=model_name,
                        nominal_coverage=nominal_coverage,
                        residuals=residuals,
                        fold_details=fold_details,
                        quantile_value=float(interval["quantile_value"]),
                        quantile_rank=int(interval["quantile_rank"]),
                        quantile_requested_rank=int(interval["quantile_requested_rank"]),
                        quantile_limited=bool(
                            interval["quantile_limited_by_small_sample"]
                        ),
                        quantile_is_max_score=bool(interval["quantile_is_max_score"]),
                    )
                )
    intervals = pd.DataFrame(interval_rows)
    diagnostics = pd.DataFrame(diagnostic_rows)
    if sorted(intervals["test_quarter"].unique().tolist()) != EXPECTED_OOS_QUARTERS:
        raise ValueError("Phase 4C.1 outer OOS quarters do not match the fixed protocol")
    if not diagnostics["leakage_check_status"].eq("passed").all():
        raise ValueError("Phase 4C.1 nested calibration leakage check failed")
    return intervals, diagnostics


def evaluate_interval_metrics(intervals: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    segments = {
        "all_10": EXPECTED_OOS_QUARTERS,
        "early_4": EARLY_OOS_QUARTERS,
        "late_6": LATE_OOS_QUARTERS,
    }
    for segment, quarters in segments.items():
        for model_name in CENTER_MODEL_NAMES:
            for nominal_coverage in NOMINAL_COVERAGES:
                subset = intervals[
                    (intervals["model_name"] == model_name)
                    & (intervals["nominal_coverage"] == nominal_coverage)
                    & (intervals["test_quarter"].isin(quarters))
                ].copy()
                covered = subset["covered"].astype(bool)
                missed = subset[~covered]
                rows.append(
                    {
                        "segment": segment,
                        "model_name": model_name,
                        "nominal_coverage": nominal_coverage,
                        "test_rows": len(subset),
                        "quarter_list": ";".join(subset["test_quarter"].tolist()),
                        "empirical_coverage_count": int(covered.sum()),
                        "empirical_coverage_total": len(subset),
                        "empirical_coverage_pct": float(covered.mean()),
                        "mean_interval_width": float(subset["interval_width"].mean()),
                        "median_interval_width": float(subset["interval_width"].median()),
                        "mean_interval_score": float(subset["interval_score"].mean()),
                        "lower_miss_count": int((subset["miss_direction"] == "below_lower").sum()),
                        "upper_miss_count": int((subset["miss_direction"] == "above_upper").sum()),
                        "mean_miss_distance": float(missed["miss_distance"].mean())
                        if not missed.empty
                        else 0.0,
                        "small_sample_limited_folds": int(
                            subset["quantile_limited_by_small_sample"].astype(bool).sum()
                        ),
                        "maximum_score_selected_folds": int(
                            subset["quantile_is_max_score"].astype(bool).sum()
                        ),
                    }
                )
    return pd.DataFrame(rows)


def classify_research_result(
    *,
    intervals: pd.DataFrame,
    diagnostics: pd.DataFrame,
    metrics: pd.DataFrame,
) -> dict[str, str]:
    classifications: dict[str, str] = {}
    leakage = not diagnostics["leakage_check_status"].eq("passed").all()
    invalid_bounds = bool(
        (intervals["lower_revenue"] > intervals["point_predicted_revenue"]).any()
        or (intervals["point_predicted_revenue"] > intervals["upper_revenue"]).any()
    )
    for model_name in CENTER_MODEL_NAMES:
        full = metrics[(metrics["segment"] == "all_10") & (metrics["model_name"] == model_name)]
        by_coverage = full.set_index("nominal_coverage")
        count_80 = int(by_coverage.loc[0.80, "empirical_coverage_count"])
        count_90 = int(by_coverage.loc[0.90, "empirical_coverage_count"])
        model_intervals = intervals[intervals["model_name"] == model_name]
        misses = model_intervals[model_intervals["miss_direction"] != "covered"]
        one_sided_misses = len(misses) > 1 and misses["miss_direction"].nunique() == 1
        segment_metrics = metrics[
            (metrics["model_name"] == model_name)
            & (metrics["segment"].isin(["early_4", "late_6"]))
        ]
        segment_failed = bool((segment_metrics["empirical_coverage_count"] == 0).any())
        maximum_score_folds = int(
            full["maximum_score_selected_folds"].max()
        )
        maximum_score_dominated = maximum_score_folds >= 5
        finite = bool(
            model_intervals[
                ["lower_revenue", "upper_revenue", "interval_width", "interval_score"]
            ]
            .apply(lambda column: column.map(math.isfinite))
            .all()
            .all()
        )
        if leakage or invalid_bounds or not finite or count_80 < 5 or count_90 < 6:
            classification = "research_failed"
        elif (
            count_80 >= 7
            and count_90 >= 8
            and not one_sided_misses
            and not segment_failed
            and not maximum_score_dominated
        ):
            classification = "research_promising"
        else:
            classification = "research_inconclusive"
        classifications[model_name] = classification
    return classifications


def validate_outer_point_reproduction(
    *, intervals: pd.DataFrame, phase4b5_predictions: pd.DataFrame
) -> int:
    expected = phase4b5_predictions[
        phase4b5_predictions["model_name"].isin(CENTER_MODEL_NAMES)
    ].copy()
    alpha = pd.to_numeric(expected.get("alpha"), errors="coerce")
    expected = expected[
        ~expected["model_name"].eq(RIDGE_B_MODEL_NAME) | alpha.eq(PRIMARY_ALPHA)
    ]
    expected["test_quarter"] = expected.apply(quarter_label, axis=1)
    expected = expected[expected["test_quarter"].isin(EXPECTED_OOS_QUARTERS)]
    observed = intervals.drop_duplicates(["test_quarter", "model_name"])
    merged = observed.merge(
        expected[["test_quarter", "model_name", "predicted_guidance_beat_pct"]],
        on=["test_quarter", "model_name"],
        validate="one_to_one",
    )
    difference = (
        merged["point_predicted_guidance_beat_pct"]
        - merged["predicted_guidance_beat_pct"]
    ).abs()
    if len(merged) != 30 or float(difference.max()) > 1e-12:
        raise ValueError("Phase 4C.1 outer centers do not reproduce Phase 4B.5 primary points")
    return len(merged)


def run_phase4c1_interval_study(
    *,
    dataset: pd.DataFrame,
    lineage: pd.DataFrame | None = None,
    phase4b5_predictions: pd.DataFrame | None = None,
) -> Phase4C1Result:
    validate_phase4b5_input(dataset=dataset, lineage=lineage)
    intervals, diagnostics = build_nested_prediction_intervals(dataset)
    metrics = evaluate_interval_metrics(intervals)
    reproduction_rows = 0
    if phase4b5_predictions is not None:
        reproduction_rows = validate_outer_point_reproduction(
            intervals=intervals,
            phase4b5_predictions=phase4b5_predictions,
        )
    classification = classify_research_result(
        intervals=intervals,
        diagnostics=diagnostics,
        metrics=metrics,
    )
    return Phase4C1Result(
        prediction_intervals=intervals,
        calibration_diagnostics=diagnostics,
        interval_metrics=metrics,
        research_classification=classification,
        outer_point_reproduction_rows=reproduction_rows,
    )
