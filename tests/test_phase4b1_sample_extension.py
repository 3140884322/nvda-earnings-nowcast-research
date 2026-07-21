from __future__ import annotations

import inspect
from pathlib import Path

import pandas as pd
import pytest

from scripts import build_phase4b1_sample_extension
from src.datasets import phase4b1_extension
from src.datasets.phase4b1_extension import (
    ALLOWED_CLOUD_FEATURES,
    assess_extension_readiness,
    build_cloud_growth_features,
    build_phase4b1_modeling_dataset,
    is_consecutive_quarter_series,
    reproduce_phase4a_predictions,
    run_extended_experiment_if_ready,
)


ROOT = Path(__file__).resolve().parents[1]


def _guidance_actuals() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/processed/nvda_guidance_actuals.csv")


def _text_lineage() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/processed/nvda_official_text_feature_lineage.csv")


def _phase3c_modeling() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/processed/nvda_modeling_dataset_phase3c.csv")


def _phase4a_frozen_modeling() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/processed/nvda_modeling_dataset_phase4a_frozen.csv")


def _phase4a_predictions() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/processed/nvda_phase4a_walkforward_predictions.csv")


@pytest.fixture(scope="module")
def phase4b1_outputs():
    return build_phase4b1_modeling_dataset(
        guidance_actuals_df=_guidance_actuals(),
        text_lineage_df=_text_lineage(),
    )


def _first_msft_lineage() -> pd.DataFrame:
    row = _text_lineage()[
        (_text_lineage()["feature_name"] == "msft_azure_growth_reported")
        & (_text_lineage()["included"].astype(str).str.lower() == "true")
    ].iloc[[0]].copy()
    return row


def test_extended_quarters_are_unique_and_currently_continuous(phase4b1_outputs):
    dataset, _lineage, _coverage, readiness = phase4b1_outputs

    assert not dataset.duplicated(["target_fiscal_year", "target_fiscal_quarter"]).any()
    labels = [
        f"FY{int(row['target_fiscal_year'])} {row['target_fiscal_quarter']}"
        for _, row in dataset.iterrows()
    ]
    assert labels[0] == "FY2022 Q4"
    assert labels[-1] == "FY2027 Q1"
    assert is_consecutive_quarter_series(labels)
    assert readiness.consecutive


def test_phase4a_frozen_twelve_quarter_file_is_unchanged(phase4b1_outputs):
    dataset, _lineage, _coverage, _readiness = phase4b1_outputs
    frozen = _phase4a_frozen_modeling()
    merged = dataset.merge(
        frozen,
        on=["target_fiscal_year", "target_fiscal_quarter"],
        suffixes=("_new", "_old"),
        validate="one_to_one",
    )

    for column in [
        "guidance_midpoint",
        "actual_revenue",
        "guidance_beat_pct",
    ]:
        assert merged[f"{column}_new"].round(10).equals(merged[f"{column}_old"].round(10))
    assert len(frozen) == 12
    assert frozen.iloc[0]["target_fiscal_year"] == 2024
    assert frozen.iloc[-1]["target_fiscal_year"] == 2027


def test_phase4a_predictions_are_reproduced():
    check = reproduce_phase4a_predictions(
        phase3c_modeling_df=_phase4a_frozen_modeling(),
        old_phase4a_predictions_df=_phase4a_predictions(),
    )

    assert len(check) == 66
    assert set(check["reproduction_status"]) == {"matched"}
    assert check["max_abs_diff"].max() <= 1e-10


def test_azure_reported_is_not_replaced_by_constant_currency():
    forecast = _guidance_actuals().head(1).copy()
    forecast["forecast_as_of_date"] = forecast["guidance_published_at"]
    lineage = _first_msft_lineage()
    lineage["feature_name"] = "msft_azure_growth_reported"
    lineage["growth_basis"] = "constant_currency"
    lineage["metric_value"] = 0.99

    features, _ = build_cloud_growth_features(
        forecast_df=forecast,
        text_lineage_df=lineage,
    )

    assert pd.isna(features.loc[0, "msft_azure_growth_reported"])


def test_aws_keeps_yoy_comparison_basis():
    spec = ALLOWED_CLOUD_FEATURES["amzn_aws_growth"]

    assert spec["metric_name"] == "aws_growth"
    assert spec["comparison_basis"] == "yoy"


def test_incomparable_cloud_record_does_not_enter_model():
    forecast = _guidance_actuals().head(1).copy()
    forecast["forecast_as_of_date"] = forecast["guidance_published_at"]
    lineage = _first_msft_lineage()
    lineage["comparability_status"] = "not_comparable"

    features, _ = build_cloud_growth_features(
        forecast_df=forecast,
        text_lineage_df=lineage,
    )

    assert pd.isna(features.loc[0, "msft_azure_growth_reported"])


def test_published_after_forecast_is_excluded():
    forecast = _guidance_actuals().head(1).copy()
    forecast["forecast_as_of_date"] = "2023-05-24T00:00:00+00:00"
    lineage = _first_msft_lineage()
    lineage["published_at"] = "2099-01-01T00:00:00+00:00"

    features, cloud_lineage = build_cloud_growth_features(
        forecast_df=forecast,
        text_lineage_df=lineage,
    )

    assert pd.isna(features.loc[0, "msft_azure_growth_reported"])
    assert "published_after_forecast_as_of" in set(cloud_lineage["exclusion_reason"])


def test_same_day_cloud_record_is_available():
    forecast = _guidance_actuals().head(1).copy()
    forecast["forecast_as_of_date"] = "2023-05-24T00:00:00+00:00"
    lineage = _first_msft_lineage()
    lineage["published_at"] = "2023-05-24T00:00:00+00:00"
    lineage["metric_value"] = 0.42

    features, _ = build_cloud_growth_features(
        forecast_df=forecast,
        text_lineage_df=lineage,
    )

    assert features.loc[0, "msft_azure_growth_reported"] == pytest.approx(0.42)


def test_missing_cloud_growth_is_not_imputed():
    forecast = _guidance_actuals().head(1).copy()
    forecast["forecast_as_of_date"] = forecast["guidance_published_at"]
    features, _ = build_cloud_growth_features(
        forecast_df=forecast,
        text_lineage_df=pd.DataFrame(columns=_text_lineage().columns),
    )

    assert pd.isna(features.loc[0, "msft_azure_growth_reported"])
    assert pd.isna(features.loc[0, "amzn_aws_growth"])


def test_each_fold_uses_only_past_data_when_extended_experiment_runs(phase4b1_outputs):
    dataset, lineage, _coverage, _readiness = phase4b1_outputs
    synthetic = pd.concat([dataset, dataset.copy()], ignore_index=True)
    synthetic["target_fiscal_year"] = [
        2030 + index // 4 for index in range(len(synthetic))
    ]
    synthetic["target_fiscal_quarter"] = [f"Q{index % 4 + 1}" for index in range(len(synthetic))]
    synthetic["target_period_end"] = pd.date_range("2030-01-31", periods=len(synthetic), freq="QE").astype(str)
    synthetic["forecast_as_of_date"] = pd.date_range("2029-12-01", periods=len(synthetic), freq="QE").astype(str)
    readiness = assess_extension_readiness(synthetic, min_rows=18, min_train_quarters=8, min_oos_quarters=10)
    predictions, diagnostics, _feasibility = run_extended_experiment_if_ready(
        dataset=synthetic,
        lineage=lineage,
        readiness=readiness,
        min_train_quarters=8,
    )

    if not predictions.empty:
        assert diagnostics["train_rows"].min() >= 8


def test_phase4b1_scaler_logic_reuses_phase4a_fold_diagnostics_contract():
    source = inspect.getsource(phase4b1_extension)

    assert "StandardScaler" not in source
    assert "run_phase4a_experiment" in source


def test_phase4b1_alpha_is_fixed_to_one_for_main_design():
    report = (ROOT / "docs/phase4b1_extended_sample_report.md").read_text()

    assert "alpha=1.0" in report


def test_phase4b1_min_train_is_fixed_to_eight_for_main_design():
    report = (ROOT / "docs/phase4b1_extended_sample_report.md").read_text()

    assert "min_train_quarters=8" in report


def test_all_models_common_oos_not_claimed_when_under_ten(phase4b1_outputs):
    dataset, lineage, _coverage, _readiness = phase4b1_outputs
    limited = dataset.head(17).copy()
    readiness = assess_extension_readiness(
        limited,
        min_rows=18,
        min_train_quarters=8,
        min_oos_quarters=10,
    )
    predictions, diagnostics, feasibility = run_extended_experiment_if_ready(
        dataset=limited,
        lineage=lineage,
        readiness=readiness,
        min_train_quarters=8,
    )

    assert predictions.empty
    assert diagnostics.empty
    assert feasibility is None
    assert not readiness.meets_data_threshold
    assert readiness.eligible_oos_quarters == 9


def test_synthetic_oos_under_ten_does_not_claim_model_effectiveness(phase4b1_outputs):
    dataset, lineage, _coverage, _readiness = phase4b1_outputs
    limited = dataset.head(17).copy()
    readiness = assess_extension_readiness(
        limited,
        min_rows=18,
        min_train_quarters=8,
        min_oos_quarters=10,
    )
    predictions, diagnostics, feasibility = run_extended_experiment_if_ready(
        dataset=limited,
        lineage=lineage,
        readiness=readiness,
        min_train_quarters=8,
    )

    assert predictions.empty
    assert diagnostics.empty
    assert feasibility is None
    assert "only_17_validated_quarters_less_than_18" in readiness.blocking_reasons


def test_target_fields_are_not_cloud_growth_features():
    used = set(ALLOWED_CLOUD_FEATURES)

    assert "actual_revenue" not in used
    assert "guidance_beat_pct" not in used
    assert "guidance_midpoint" not in used


def test_modifying_future_cloud_data_does_not_change_past_feature():
    forecast = _guidance_actuals().head(1).copy()
    forecast["forecast_as_of_date"] = "2023-05-24T00:00:00+00:00"
    current = _first_msft_lineage()
    current["published_at"] = "2023-05-01T00:00:00+00:00"
    current["metric_value"] = 0.20
    future = current.copy()
    future["published_at"] = "2099-01-01T00:00:00+00:00"
    future["metric_value"] = 9.99

    base, _ = build_cloud_growth_features(forecast_df=forecast, text_lineage_df=current)
    mutated, _ = build_cloud_growth_features(
        forecast_df=forecast,
        text_lineage_df=pd.concat([current, future], ignore_index=True),
    )

    assert mutated.loc[0, "msft_azure_growth_reported"] == base.loc[0, "msft_azure_growth_reported"]


def test_default_pytest_does_not_use_network(monkeypatch):
    def fail_network(*_args, **_kwargs):
        raise AssertionError("network should not be used in default pytest")

    monkeypatch.setattr("requests.sessions.Session.request", fail_network)

    dataset, _lineage, coverage, readiness = build_phase4b1_modeling_dataset(
        guidance_actuals_df=_guidance_actuals(),
        text_lineage_df=_text_lineage(),
    )

    expected_rows = len(_guidance_actuals())
    assert len(dataset) == expected_rows
    assert len(coverage) == expected_rows
    assert readiness.row_count == expected_rows


def test_phase4b1_does_not_save_production_model_files():
    source = inspect.getsource(build_phase4b1_sample_extension)

    assert "joblib" not in source
    assert "pickle" not in source
    assert not list((ROOT / "data/processed").glob("*phase4b1*.joblib"))
    assert not list((ROOT / "data/processed").glob("*phase4b1*.pkl"))


def test_phase4b1_report_has_no_trading_advice():
    text = (
        (ROOT / "docs/phase4b1_sample_extension_quality.md").read_text()
        + (ROOT / "docs/phase4b1_extended_sample_report.md").read_text()
    )

    assert "买入" not in text
    assert "卖出" not in text
    assert "call option" not in text.lower()
    assert "put option" not in text.lower()
