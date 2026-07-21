from __future__ import annotations

import inspect
import json
from pathlib import Path

import pandas as pd
import pytest

from scripts import build_phase4b5_extended_ridge_replication
from src.backtesting import phase4b5_extended_ridge
from src.backtesting.phase4a_walkforward import (
    FORBIDDEN_FEATURE_COLUMNS,
    PRIMARY_ALPHA,
    PRIMARY_MODEL_NAMES,
    RIDGE_MODEL_SPECS,
    build_walkforward_predictions,
    common_test_quarters,
    prepare_phase4a_dataset,
    validate_model_specs,
)
from src.backtesting.phase4b5_extended_ridge import (
    EARLY_OOS_QUARTERS,
    EXPECTED_INPUT_QUARTERS,
    EXPECTED_OOS_QUARTERS,
    LATE_OOS_QUARTERS,
    MIN_TRAIN_QUARTERS,
    build_quarter_influence,
    run_phase4b5_experiment,
    validate_phase4b5_input,
)
from src.datasets.phase4b1_extension import reproduce_phase4a_predictions


ROOT = Path(__file__).resolve().parents[1]


def _dataset() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/processed/nvda_modeling_dataset_phase4b1.csv")


def _lineage() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/processed/nvda_phase4b1_lineage.csv")


def _phase4a_frozen() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/processed/nvda_modeling_dataset_phase4a_frozen.csv")


def _phase4a_predictions() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/processed/nvda_phase4a_walkforward_predictions.csv")


@pytest.fixture(scope="module")
def phase4b5_result():
    return run_phase4b5_experiment(dataset=_dataset(), lineage=_lineage())


def _primary_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    alpha = pd.to_numeric(predictions["alpha"], errors="coerce")
    return predictions[
        predictions["model_name"].isin(
            ["Guidance Midpoint Baseline", "Historical Guidance Beat Baseline"]
        )
        | (predictions["model_name"].str.startswith("Ridge") & (alpha == PRIMARY_ALPHA))
    ].copy()


def test_phase4b5_input_is_eighteen_consecutive_unique_quarters():
    df = prepare_phase4a_dataset(_dataset())
    labels = [f"FY{int(row['target_fiscal_year'])} {row['target_fiscal_quarter']}" for _, row in df.iterrows()]

    assert labels == EXPECTED_INPUT_QUARTERS
    assert not df.duplicated(["target_fiscal_year", "target_fiscal_quarter"]).any()
    assert validate_phase4b5_input(dataset=df, lineage=_lineage()).row_count == 18


def test_phase4b5_requires_azure_and_aws_eighteen_of_eighteen():
    readiness = validate_phase4b5_input(dataset=_dataset(), lineage=_lineage())

    assert readiness.azure_coverage == 18
    assert readiness.aws_coverage == 18
    assert readiness.joint_feature_coverage == 18
    assert readiness.eligible_oos_quarters == 10


def test_phase4b5_oos_quarters_are_exactly_ten_fixed_quarters(phase4b5_result):
    assert common_test_quarters(phase4b5_result.predictions) == EXPECTED_OOS_QUARTERS


def test_phase4b5_min_train_is_fixed_to_eight(phase4b5_result):
    assert MIN_TRAIN_QUARTERS == 8
    primary = phase4b5_result.fold_diagnostics[
        pd.to_numeric(phase4b5_result.fold_diagnostics["alpha"]) == PRIMARY_ALPHA
    ]

    assert sorted(primary["train_rows"].unique().tolist()) == list(range(8, 18))


def test_phase4b5_primary_alpha_is_fixed_to_one(phase4b5_result):
    assert PRIMARY_ALPHA == 1.0
    ridge_metrics = phase4b5_result.metrics[
        phase4b5_result.metrics["model_name"].str.startswith("Ridge")
    ]

    assert set(ridge_metrics["alpha"]) == {1.0}


def test_each_fold_uses_only_past_forecast_dates():
    df = prepare_phase4a_dataset(_dataset())
    forecast_dates = pd.to_datetime(df["forecast_as_of_date"], utc=True)

    for test_position in range(MIN_TRAIN_QUARTERS, len(df)):
        assert forecast_dates.iloc[:test_position].max() < forecast_dates.iloc[test_position]


def test_phase4b5_scaler_is_fit_on_training_fold_only(phase4b5_result):
    first = phase4b5_result.fold_diagnostics[
        (phase4b5_result.fold_diagnostics["model_name"] == "Ridge Model B")
        & (pd.to_numeric(phase4b5_result.fold_diagnostics["alpha"]) == PRIMARY_ALPHA)
    ].iloc[0]
    means = json.loads(first["feature_means"])
    df = prepare_phase4a_dataset(_dataset())

    train_mean = df.iloc[:MIN_TRAIN_QUARTERS]["amzn_aws_growth"].mean()
    full_mean = df["amzn_aws_growth"].mean()
    assert means["amzn_aws_growth"] == pytest.approx(train_mean)
    assert means["amzn_aws_growth"] != pytest.approx(full_mean)


def test_all_models_use_same_common_oos_quarters(phase4b5_result):
    primary = _primary_predictions(phase4b5_result.predictions)

    for model_name in PRIMARY_MODEL_NAMES:
        model_quarters = sorted(primary[primary["model_name"] == model_name]["test_quarter"])
        assert model_quarters == EXPECTED_OOS_QUARTERS


def test_ridge_feature_sets_remain_fixed():
    assert RIDGE_MODEL_SPECS == {
        "Ridge Model A": ["msft_azure_growth_reported"],
        "Ridge Model B": ["amzn_aws_growth"],
        "Ridge Model C": ["msft_azure_growth_reported", "amzn_aws_growth"],
    }
    validate_model_specs(RIDGE_MODEL_SPECS)


def test_target_derived_fields_are_not_in_feature_matrix():
    used = {feature for features in RIDGE_MODEL_SPECS.values() for feature in features}

    assert FORBIDDEN_FEATURE_COLUMNS.isdisjoint(used)


def test_guidance_midpoint_baseline_reconstruction_is_exact(phase4b5_result):
    midpoint = phase4b5_result.predictions[
        phase4b5_result.predictions["model_name"] == "Guidance Midpoint Baseline"
    ]

    assert set(midpoint["predicted_guidance_beat_pct"]) == {0.0}
    assert midpoint["predicted_actual_revenue"].round(10).equals(
        midpoint["guidance_midpoint"].round(10)
    )


def test_historical_beat_does_not_use_current_or_future_quarter(phase4b5_result):
    historical = phase4b5_result.predictions[
        phase4b5_result.predictions["model_name"] == "Historical Guidance Beat Baseline"
    ]

    assert historical["prediction_status"].eq("available").all()
    assert historical["train_rows"].min() >= MIN_TRAIN_QUARTERS
    assert (historical["train_end_quarter"] != historical["test_quarter"]).all()


def test_early_and_late_oos_segments_are_fixed(phase4b5_result):
    primary = _primary_predictions(phase4b5_result.predictions)
    segment_map = primary.drop_duplicates("test_quarter").set_index("test_quarter")["oos_segment"]

    assert segment_map.loc[EARLY_OOS_QUARTERS].tolist() == ["early_new_4"] * 4
    assert segment_map.loc[LATE_OOS_QUARTERS].tolist() == ["phase4a_original_6"] * 6


def test_quarter_improvement_contribution_formula(phase4b5_result):
    influence = phase4b5_result.quarter_influence
    first = influence[influence["model_name"] == "Ridge Model B"].iloc[0]

    assert first["mae_improvement_contribution"] == pytest.approx(
        first["midpoint_absolute_error"] - first["model_absolute_error"]
    )


def test_leave_one_quarter_out_influence_formula(phase4b5_result):
    influence = build_quarter_influence(phase4b5_result.predictions)
    row = influence[influence["model_name"] == "Ridge Model B"].iloc[0]
    expected = (
        row["midpoint_mae_without_quarter"] - row["model_mae_without_quarter"]
    ) / row["midpoint_mae_without_quarter"]

    assert row["mae_improvement_pct_without_quarter"] == pytest.approx(expected)


def test_alpha_sensitivity_is_not_used_to_replace_primary_alpha(phase4b5_result):
    sensitivity = phase4b5_result.sensitivity_metrics

    assert set(sensitivity["alpha"]) == {0.1, 1.0, 10.0}
    assert "不用于事后挑选 alpha" in (
        ROOT / "docs/phase4b5_extended_ridge_replication_report.md"
    ).read_text()


def test_phase4a_frozen_predictions_still_reproduce_exactly():
    reproduction = reproduce_phase4a_predictions(
        phase3c_modeling_df=_phase4a_frozen(),
        old_phase4a_predictions_df=_phase4a_predictions(),
    )

    assert len(reproduction) == 66
    assert set(reproduction["reproduction_status"]) == {"matched"}
    assert reproduction["max_abs_diff"].max() <= 1e-10


def test_modifying_future_actual_does_not_change_past_phase4b5_predictions():
    base_predictions, _ = build_walkforward_predictions(_dataset(), min_train_quarters=MIN_TRAIN_QUARTERS)
    mutated = _dataset()
    mutated.loc[mutated.index[-1], "actual_revenue"] = 999.0
    mutated.loc[mutated.index[-1], "guidance_beat_pct"] = 9.99
    changed_predictions, _ = build_walkforward_predictions(mutated, min_train_quarters=MIN_TRAIN_QUARTERS)

    base_past = base_predictions[base_predictions["target_fiscal_quarter"] != "Q1"]
    changed_past = changed_predictions[changed_predictions["target_fiscal_quarter"] != "Q1"]
    pd.testing.assert_series_equal(
        base_past["predicted_actual_revenue"].reset_index(drop=True),
        changed_past["predicted_actual_revenue"].reset_index(drop=True),
        check_names=False,
    )


def test_modifying_future_feature_does_not_change_past_phase4b5_predictions():
    base_predictions, _ = build_walkforward_predictions(_dataset(), min_train_quarters=MIN_TRAIN_QUARTERS)
    mutated = _dataset()
    mutated.loc[mutated.index[-1], "amzn_aws_growth"] = 9.99
    changed_predictions, _ = build_walkforward_predictions(mutated, min_train_quarters=MIN_TRAIN_QUARTERS)

    base_past = base_predictions[base_predictions["target_fiscal_quarter"] != "Q1"]
    changed_past = changed_predictions[changed_predictions["target_fiscal_quarter"] != "Q1"]
    pd.testing.assert_series_equal(
        base_past["predicted_actual_revenue"].reset_index(drop=True),
        changed_past["predicted_actual_revenue"].reset_index(drop=True),
        check_names=False,
    )


def test_phase4b5_default_pytest_does_not_use_network(monkeypatch):
    def fail_network(*_args, **_kwargs):
        raise AssertionError("network should not be used in default pytest")

    monkeypatch.setattr("requests.sessions.Session.request", fail_network)

    readiness = validate_phase4b5_input(dataset=_dataset(), lineage=_lineage())
    assert readiness.meets_data_threshold


def test_phase4b5_does_not_save_production_model_files():
    source = "\n".join(
        [
            inspect.getsource(phase4b5_extended_ridge),
            inspect.getsource(build_phase4b5_extended_ridge_replication),
        ]
    )

    assert "joblib" not in source
    assert "pickle" not in source
    assert not list((ROOT / "data/processed").glob("*phase4b5*.joblib"))
    assert not list((ROOT / "data/processed").glob("*phase4b5*.pkl"))


def test_phase4b5_report_has_no_trading_recommendation_language():
    text = (ROOT / "docs/phase4b5_extended_ridge_replication_report.md").read_text()

    assert "买入" not in text
    assert "卖出" not in text
    assert "call option" not in text.lower()
    assert "put option" not in text.lower()


def test_phase4b5_no_random_split_or_shuffle_is_used():
    source = "\n".join(
        [
            inspect.getsource(phase4b5_extended_ridge),
            inspect.getsource(build_phase4b5_extended_ridge_replication),
        ]
    )

    assert "train_test_split" not in source
    assert "random_state" not in source
    assert ".sample(" not in source
    assert "shuffle" not in source


def test_included_cloud_lineage_is_official_dated_and_not_imputed():
    lineage = _lineage()
    included = lineage[
        lineage["feature_name"].isin(["msft_azure_growth_reported", "amzn_aws_growth"])
        & (lineage["included"].astype(str).str.lower() == "true")
    ].copy()

    assert len(included) == 36
    assert included["source_snapshot"].astype(str).str.len().min() > 0
    assert included["exact_source_text"].astype(str).str.len().min() > 0
    assert not included["extraction_method"].str.lower().isin(
        {"imputed", "forward_fill", "backfill", "zero_fill"}
    ).any()
    assert (
        pd.to_datetime(included["published_at"], utc=True)
        <= pd.to_datetime(included["forecast_as_of_date"], utc=True)
    ).all()
