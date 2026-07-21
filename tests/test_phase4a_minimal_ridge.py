from __future__ import annotations

import inspect
import json
from pathlib import Path

import pandas as pd
import pytest

from scripts import build_phase4a_minimal_ridge
from src.backtesting import phase4a_walkforward
from src.backtesting.phase4a_walkforward import (
    PRIMARY_ALPHA,
    PRIMARY_MODEL_NAMES,
    RIDGE_MODEL_SPECS,
    _metric_row,
    build_walkforward_predictions,
    common_test_quarters,
    evaluate_primary_models,
    prepare_phase4a_dataset,
    run_phase4a_experiment,
    validate_model_specs,
    validate_phase4a_lineage,
)


ROOT = Path(__file__).resolve().parents[1]


def _modeling_df() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/processed/nvda_modeling_dataset_phase4a_frozen.csv")


def _lineage_df() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/processed/nvda_phase3c_lineage.csv")


@pytest.fixture(scope="module")
def phase4a_result():
    return run_phase4a_experiment(
        modeling_df=_modeling_df(),
        lineage_df=_lineage_df(),
        min_train_quarters=6,
    )


def _primary_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    alpha = pd.to_numeric(predictions["alpha"], errors="coerce")
    return predictions[
        predictions["model_name"].isin(
            ["Guidance Midpoint Baseline", "Historical Guidance Beat Baseline"]
        )
        | (predictions["model_name"].str.startswith("Ridge") & (alpha == PRIMARY_ALPHA))
    ].copy()


def test_each_test_quarter_uses_only_previous_training_quarters(phase4a_result):
    diagnostics = phase4a_result.fold_diagnostics
    primary = diagnostics[pd.to_numeric(diagnostics["alpha"]) == PRIMARY_ALPHA]

    assert list(primary.groupby("test_quarter")["train_rows"].first()) == [6, 7, 8, 9, 10, 11]


def test_fold_dates_are_strictly_train_before_test():
    df = prepare_phase4a_dataset(_modeling_df())
    forecast_dates = pd.to_datetime(df["forecast_as_of_date"], utc=True)

    for test_position in range(6, len(df)):
        assert forecast_dates.iloc[:test_position].max() < forecast_dates.iloc[test_position]


def test_modifying_future_actual_does_not_change_past_predictions():
    base_predictions, _ = build_walkforward_predictions(_modeling_df(), min_train_quarters=6)
    mutated = _modeling_df()
    mutated.loc[mutated.index[-1], "actual_revenue"] = 999.0
    mutated.loc[mutated.index[-1], "guidance_beat_pct"] = 9.99
    changed_predictions, _ = build_walkforward_predictions(mutated, min_train_quarters=6)

    base_past = base_predictions[base_predictions["target_fiscal_quarter"] != "Q1"]
    changed_past = changed_predictions[changed_predictions["target_fiscal_quarter"] != "Q1"]
    pd.testing.assert_series_equal(
        base_past["predicted_actual_revenue"].reset_index(drop=True),
        changed_past["predicted_actual_revenue"].reset_index(drop=True),
        check_names=False,
    )


def test_modifying_future_feature_does_not_change_past_predictions():
    base_predictions, _ = build_walkforward_predictions(_modeling_df(), min_train_quarters=6)
    mutated = _modeling_df()
    mutated.loc[mutated.index[-1], "amzn_aws_growth"] = 9.99
    changed_predictions, _ = build_walkforward_predictions(mutated, min_train_quarters=6)

    base_past = base_predictions[base_predictions["target_fiscal_quarter"] != "Q1"]
    changed_past = changed_predictions[changed_predictions["target_fiscal_quarter"] != "Q1"]
    pd.testing.assert_series_equal(
        base_past["predicted_actual_revenue"].reset_index(drop=True),
        changed_past["predicted_actual_revenue"].reset_index(drop=True),
        check_names=False,
    )


def test_standard_scaler_is_fit_on_training_fold_only(phase4a_result):
    diagnostics = phase4a_result.fold_diagnostics
    first = diagnostics[
        (diagnostics["model_name"] == "Ridge Model A")
        & (pd.to_numeric(diagnostics["alpha"]) == PRIMARY_ALPHA)
    ].iloc[0]
    means = json.loads(first["feature_means"])
    df = prepare_phase4a_dataset(_modeling_df())

    train_mean = df.iloc[:6]["msft_azure_growth_reported"].mean()
    full_mean = df["msft_azure_growth_reported"].mean()
    assert means["msft_azure_growth_reported"] == pytest.approx(train_mean)
    assert means["msft_azure_growth_reported"] != pytest.approx(full_mean)


def test_target_fields_are_not_in_ridge_feature_matrix():
    forbidden = phase4a_walkforward.FORBIDDEN_FEATURE_COLUMNS
    used = {feature for features in RIDGE_MODEL_SPECS.values() for feature in features}

    assert forbidden.isdisjoint(used)


def test_guidance_midpoint_is_not_ridge_input_feature():
    used = {feature for features in RIDGE_MODEL_SPECS.values() for feature in features}

    assert "guidance_midpoint" not in used


def test_three_ridge_models_use_fixed_predefined_features():
    assert RIDGE_MODEL_SPECS == {
        "Ridge Model A": ["msft_azure_growth_reported"],
        "Ridge Model B": ["amzn_aws_growth"],
        "Ridge Model C": ["msft_azure_growth_reported", "amzn_aws_growth"],
    }
    validate_model_specs(RIDGE_MODEL_SPECS)


def test_primary_alpha_is_fixed_at_one(phase4a_result):
    assert PRIMARY_ALPHA == 1.0
    ridge_primary = phase4a_result.metrics[
        phase4a_result.metrics["model_name"].str.startswith("Ridge")
    ]
    assert set(ridge_primary["alpha"]) == {1.0}


def test_no_random_split_or_shuffle_is_used():
    sources = "\n".join(
        [
            inspect.getsource(phase4a_walkforward),
            inspect.getsource(build_phase4a_minimal_ridge),
        ]
    )

    assert "train_test_split" not in sources
    assert "random_state" not in sources
    assert ".sample(" not in sources
    assert "shuffle" not in sources


def test_all_primary_models_use_same_test_quarters(phase4a_result):
    quarters = common_test_quarters(phase4a_result.predictions)
    primary = _primary_predictions(phase4a_result.predictions)
    primary["test_quarter"] = primary["target_fiscal_year"].map(lambda year: f"FY{int(year)}") + " " + primary[
        "target_fiscal_quarter"
    ]

    assert quarters == [
        "FY2025 Q4",
        "FY2026 Q1",
        "FY2026 Q2",
        "FY2026 Q3",
        "FY2026 Q4",
        "FY2027 Q1",
    ]
    for model_name in PRIMARY_MODEL_NAMES:
        assert sorted(primary[primary["model_name"] == model_name]["test_quarter"]) == quarters


def test_missing_feature_marks_fold_unavailable_without_zero_fill():
    df = _modeling_df()
    df.loc[6, "msft_azure_growth_reported"] = pd.NA
    predictions, _diagnostics = build_walkforward_predictions(df, min_train_quarters=6)
    first_a = predictions[
        (predictions["model_name"] == "Ridge Model A")
        & (pd.to_numeric(predictions["alpha"], errors="coerce") == PRIMARY_ALPHA)
    ].iloc[0]

    assert first_a["prediction_status"] == "unavailable_missing_test_feature"
    assert pd.isna(first_a["predicted_guidance_beat_pct"])
    assert pd.isna(first_a["predicted_actual_revenue"])


def test_predicted_revenue_reconstruction_formula(phase4a_result):
    available = phase4a_result.predictions[
        phase4a_result.predictions["prediction_status"] == "available"
    ]
    expected = available["guidance_midpoint"] * (
        1 + available["predicted_guidance_beat_pct"]
    )

    assert available["predicted_actual_revenue"].round(9).equals(expected.round(9))


def test_metric_calculations_are_correct():
    subset = pd.DataFrame(
        {
            "actual_revenue": [10.0, 20.0],
            "revenue_error": [1.0, -2.0],
            "beat_pct_error": [0.1, -0.2],
            "predicted_above_midpoint": [True, False],
            "actual_above_midpoint": [True, True],
            "predicted_above_high": [False, False],
            "actual_above_high": [False, True],
        }
    )

    metrics = _metric_row("fixture", None, subset)

    assert metrics["revenue_mae"] == pytest.approx(1.5)
    assert metrics["revenue_mape"] == pytest.approx(((1 / 10) + (2 / 20)) / 2)
    assert metrics["revenue_rmse"] == pytest.approx(((1**2 + 2**2) / 2) ** 0.5)
    assert metrics["revenue_bias"] == pytest.approx(-0.5)
    assert metrics["beat_pct_mae"] == pytest.approx(0.15)
    assert metrics["beat_pct_bias"] == pytest.approx(-0.05)


def test_future_lineage_is_rejected_before_experiment():
    lineage = _lineage_df()
    mutated = lineage.copy()
    first_included = mutated[mutated["included"].astype(str).str.lower() == "true"].index[0]
    mutated.loc[first_included, "published_at"] = "2099-01-01T00:00:00+00:00"

    with pytest.raises(ValueError, match="future data"):
        validate_phase4a_lineage(mutated)


def test_default_pytest_does_not_use_network(monkeypatch):
    def fail_network(*_args, **_kwargs):
        raise AssertionError("network should not be used in default pytest")

    monkeypatch.setattr("requests.sessions.Session.request", fail_network)

    predictions, diagnostics = build_walkforward_predictions(
        _modeling_df(),
        min_train_quarters=6,
    )

    assert len(predictions) == 66
    assert len(diagnostics) == 54


def test_phase4a_does_not_create_production_model_files_or_serializers():
    source = inspect.getsource(build_phase4a_minimal_ridge)

    assert "joblib" not in source
    assert "pickle" not in source
    assert "to_pickle" not in source
    assert "production_model" not in source
    assert not list((ROOT / "data/processed").glob("*phase4a*.pkl"))
    assert not list((ROOT / "data/processed").glob("*phase4a*.joblib"))


def test_phase4a_report_does_not_contain_trading_recommendations():
    report = (ROOT / "docs/phase4a_minimal_model_report.md").read_text()

    assert "买入" not in report
    assert "卖出" not in report
    assert "call option" not in report.lower()
    assert "put option" not in report.lower()


def test_evaluate_primary_models_uses_common_subset(phase4a_result):
    metrics = evaluate_primary_models(phase4a_result.predictions)

    assert set(metrics["model_name"]) == set(PRIMARY_MODEL_NAMES)
    assert set(metrics["test_rows"]) == {6}
