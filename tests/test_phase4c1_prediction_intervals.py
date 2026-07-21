from __future__ import annotations

import inspect
import json
from pathlib import Path

import pandas as pd
import pytest

from scripts import build_phase4c1_prediction_intervals
from src.backtesting import phase4c1_prediction_intervals
from src.backtesting.phase4c1_prediction_intervals import (
    CENTER_MODEL_NAMES,
    EXPECTED_OOS_QUARTERS,
    INNER_MIN_TRAIN_QUARTERS,
    NOMINAL_COVERAGES,
    RIDGE_B_FEATURES,
    build_nested_prediction_intervals,
    run_phase4c1_interval_study,
)
from src.datasets.phase4b1_extension import reproduce_phase4a_predictions
from src.models.prediction_intervals import (
    beat_interval_to_revenue,
    classify_interval_outcome,
    finite_sample_absolute_residual_quantile,
    symmetric_interval,
    winkler_interval_score,
)


ROOT = Path(__file__).resolve().parents[1]


def _dataset() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/processed/nvda_modeling_dataset_phase4b1.csv")


def _lineage() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/processed/nvda_phase4b1_lineage.csv")


def _phase4b5_predictions() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/processed/nvda_phase4b5_walkforward_predictions.csv")


@pytest.fixture(scope="module")
def phase4c1_result():
    return run_phase4c1_interval_study(
        dataset=_dataset(),
        lineage=_lineage(),
        phase4b5_predictions=_phase4b5_predictions(),
    )


def test_outer_oos_is_exactly_ten_fixed_quarters(phase4c1_result):
    assert phase4c1_result.prediction_intervals["test_quarter"].drop_duplicates().tolist() == EXPECTED_OOS_QUARTERS


def test_outer_test_is_not_in_calibration_residuals(phase4c1_result):
    diagnostics = phase4c1_result.calibration_diagnostics
    assert not diagnostics["outer_test_in_calibration"].astype(bool).any()
    for _, row in diagnostics.iterrows():
        assert row["outer_test_quarter"] not in json.loads(row["inner_test_quarters"])


def test_future_outer_quarters_are_not_in_calibration_residuals(phase4c1_result):
    diagnostics = phase4c1_result.calibration_diagnostics
    assert not diagnostics["future_outer_quarter_in_calibration"].astype(bool).any()


def test_inner_test_is_not_in_its_own_training_set(phase4c1_result):
    for payload in phase4c1_result.calibration_diagnostics["inner_fold_details"]:
        for detail in json.loads(payload):
            assert detail["inner_test_quarter"] not in detail["inner_train_quarters"]


def test_inner_residuals_are_true_oos_prediction_errors(phase4c1_result):
    for _, row in phase4c1_result.calibration_diagnostics.iterrows():
        details = json.loads(row["inner_fold_details"])
        residuals = json.loads(row["inner_residual_values"])
        expected = [detail["actual_guidance_beat_pct"] - detail["prediction"] for detail in details]
        assert residuals == pytest.approx(expected)
    assert phase4c1_result.calibration_diagnostics["inner_oos_verified"].astype(bool).all()


def test_historical_beat_inner_predictions_use_only_earlier_available_actuals(phase4c1_result):
    diagnostics = phase4c1_result.calibration_diagnostics
    historical = diagnostics[diagnostics["model_name"] == "Historical Guidance Beat Baseline"]
    assert historical["source_as_of_valid"].astype(bool).all()
    for payload in historical["inner_fold_details"]:
        for detail in json.loads(payload):
            assert len(detail["inner_train_quarters"]) == detail["inner_train_rows"]


def test_ridge_scaler_is_fit_on_each_inner_training_fold_only(phase4c1_result):
    diagnostics = phase4c1_result.calibration_diagnostics
    first = diagnostics[
        (diagnostics["model_name"] == "Ridge Model B")
        & (diagnostics["nominal_coverage"] == 0.80)
    ].iloc[0]
    detail = json.loads(first["inner_fold_details"])[0]
    ordered = _dataset().iloc[:4]
    expected_mean = ordered["amzn_aws_growth"].mean()
    full_outer_mean = _dataset().iloc[:8]["amzn_aws_growth"].mean()
    assert detail["feature_means"]["amzn_aws_growth"] == pytest.approx(expected_mean)
    assert detail["feature_means"]["amzn_aws_growth"] != pytest.approx(full_outer_mean)
    assert detail["scaler_fit_scope"] == "inner_train_only"


def test_alpha_and_ridge_feature_are_fixed(phase4c1_result):
    assert RIDGE_B_FEATURES == ["amzn_aws_growth"]
    ridge = phase4c1_result.calibration_diagnostics[
        phase4c1_result.calibration_diagnostics["model_name"] == "Ridge Model B"
    ]
    for payload in ridge["inner_fold_details"]:
        for detail in json.loads(payload):
            assert detail["alpha"] == 1.0
            assert detail["feature_names"] == RIDGE_B_FEATURES


def test_calibration_residual_counts_increase_from_four_to_thirteen(phase4c1_result):
    counts = phase4c1_result.prediction_intervals[
        (phase4c1_result.prediction_intervals["model_name"] == CENTER_MODEL_NAMES[0])
        & (phase4c1_result.prediction_intervals["nominal_coverage"] == NOMINAL_COVERAGES[0])
    ]["calibration_residual_count"].tolist()
    assert INNER_MIN_TRAIN_QUARTERS == 4
    assert counts == list(range(4, 14))


def test_finite_sample_quantile_rank_formula_is_exact():
    selected = finite_sample_absolute_residual_quantile(
        [0.01, 0.02, 0.03, 0.04, 0.05], nominal_coverage=0.80
    )
    assert selected.requested_rank == 5
    assert selected.rank == 5
    assert selected.value == pytest.approx(0.05)
    assert not selected.limited_by_small_sample


def test_small_sample_rank_uses_maximum_and_is_flagged():
    selected = finite_sample_absolute_residual_quantile(
        [0.01, 0.04, 0.02, 0.03], nominal_coverage=0.90
    )
    assert selected.requested_rank == 5
    assert selected.rank == 4
    assert selected.value == pytest.approx(0.04)
    assert selected.limited_by_small_sample


def test_only_fixed_80_and_90_percent_intervals_are_built(phase4c1_result):
    intervals = phase4c1_result.prediction_intervals
    assert set(intervals["nominal_coverage"]) == {0.80, 0.90}
    assert len(intervals) == 60


def test_maximum_score_selection_is_audited_and_makes_result_inconclusive(phase4c1_result):
    intervals = phase4c1_result.prediction_intervals
    first_90 = intervals[
        (intervals["model_name"] == CENTER_MODEL_NAMES[0])
        & (intervals["nominal_coverage"] == 0.90)
    ]
    assert first_90["quantile_is_max_score"].astype(bool).all()
    assert set(phase4c1_result.research_classification.values()) == {
        "research_inconclusive"
    }


def test_symmetric_beat_interval_is_calculated_correctly():
    lower, upper = symmetric_interval(point_prediction=0.05, quantile_value=0.02)
    assert lower == pytest.approx(0.03)
    assert upper == pytest.approx(0.07)


def test_revenue_interval_conversion_is_correct():
    lower, upper = beat_interval_to_revenue(
        guidance_midpoint=100.0, lower_beat_pct=0.03, upper_beat_pct=0.07
    )
    assert lower == pytest.approx(103.0)
    assert upper == pytest.approx(107.0)


def test_lower_point_upper_order_is_valid_for_every_row(phase4c1_result):
    intervals = phase4c1_result.prediction_intervals
    assert (intervals["lower_revenue"] <= intervals["point_predicted_revenue"]).all()
    assert (intervals["point_predicted_revenue"] <= intervals["upper_revenue"]).all()


@pytest.mark.parametrize(
    ("actual", "expected_covered", "expected_direction", "expected_distance"),
    [
        (105.0, True, "covered", 0.0),
        (99.0, False, "below_lower", 2.0),
        (109.0, False, "above_upper", 2.0),
    ],
)
def test_covered_and_miss_direction_are_correct(
    actual, expected_covered, expected_direction, expected_distance
):
    covered, direction, distance = classify_interval_outcome(
        actual=actual, lower=101.0, upper=107.0
    )
    assert covered is expected_covered
    assert direction == expected_direction
    assert distance == pytest.approx(expected_distance)


@pytest.mark.parametrize(
    ("actual", "expected"),
    [(105.0, 6.0), (99.0, 26.0), (109.0, 26.0)],
)
def test_winkler_interval_score_formula(actual, expected):
    assert winkler_interval_score(
        actual=actual, lower=101.0, upper=107.0, alpha=0.20
    ) == pytest.approx(expected)


def test_modifying_future_actual_does_not_change_past_intervals():
    base, _ = build_nested_prediction_intervals(_dataset())
    mutated = _dataset()
    mutated.loc[mutated.index[-1], "actual_revenue"] = 999.0
    mutated.loc[mutated.index[-1], "guidance_beat_pct"] = 9.99
    changed, _ = build_nested_prediction_intervals(mutated)
    keep = base["test_quarter"] != "FY2027 Q1"
    columns = ["lower_revenue", "upper_revenue", "point_predicted_revenue"]
    pd.testing.assert_frame_equal(
        base.loc[keep, columns].reset_index(drop=True),
        changed.loc[keep, columns].reset_index(drop=True),
    )


def test_modifying_future_feature_does_not_change_past_intervals():
    base, _ = build_nested_prediction_intervals(_dataset())
    mutated = _dataset()
    mutated.loc[mutated.index[-1], "amzn_aws_growth"] = 9.99
    changed, _ = build_nested_prediction_intervals(mutated)
    keep = base["test_quarter"] != "FY2027 Q1"
    columns = ["lower_revenue", "upper_revenue", "point_predicted_revenue"]
    pd.testing.assert_frame_equal(
        base.loc[keep, columns].reset_index(drop=True),
        changed.loc[keep, columns].reset_index(drop=True),
    )


def test_phase4b5_outer_points_reproduce_exactly(phase4c1_result):
    assert phase4c1_result.outer_point_reproduction_rows == 30


def test_phase4a_frozen_predictions_still_reproduce_exactly():
    reproduction = reproduce_phase4a_predictions(
        phase3c_modeling_df=pd.read_csv(
            ROOT / "data/processed/nvda_modeling_dataset_phase4a_frozen.csv"
        ),
        old_phase4a_predictions_df=pd.read_csv(
            ROOT / "data/processed/nvda_phase4a_walkforward_predictions.csv"
        ),
    )
    assert len(reproduction) == 66
    assert reproduction["reproduction_status"].eq("matched").all()
    assert reproduction["max_abs_diff"].max() <= 1e-10


def test_interval_metrics_include_all_and_fixed_segments(phase4c1_result):
    metrics = phase4c1_result.interval_metrics
    assert set(metrics["segment"]) == {"all_10", "early_4", "late_6"}
    assert len(metrics) == 18
    assert set(metrics[metrics["segment"] == "early_4"]["test_rows"]) == {4}
    assert set(metrics[metrics["segment"] == "late_6"]["test_rows"]) == {6}


def test_default_pytest_remains_offline(monkeypatch):
    def fail_network(*_args, **_kwargs):
        raise AssertionError("network should not be used in default pytest")

    monkeypatch.setattr("requests.sessions.Session.request", fail_network)
    result = run_phase4c1_interval_study(dataset=_dataset())
    assert len(result.prediction_intervals) == 60


def test_no_random_split_or_shuffle_is_used():
    source = "\n".join(
        [
            inspect.getsource(phase4c1_prediction_intervals),
            inspect.getsource(build_phase4c1_prediction_intervals),
        ]
    )
    assert "train_test_split" not in source
    assert "random_state" not in source
    assert ".sample(" not in source
    assert "shuffle" not in source


def test_phase4c1_does_not_save_production_model_files():
    assert not list((ROOT / "data/processed").glob("*phase4c1*.joblib"))
    assert not list((ROOT / "data/processed").glob("*phase4c1*.pkl"))


def test_phase4c1_report_has_no_trading_recommendation_language():
    report = (ROOT / "docs/phase4c1_small_sample_interval_report.md").read_text()
    assert "买入" not in report
    assert "卖出" not in report
    assert "call option" not in report.lower()
    assert "put option" not in report.lower()
    assert "production calibrated" in report
