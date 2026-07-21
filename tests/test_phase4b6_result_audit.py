from __future__ import annotations

import inspect
from pathlib import Path

import pandas as pd
import pytest

from scripts import build_phase4b6_result_audit
from src.backtesting import phase4b6_result_audit
from src.backtesting.phase4b6_result_audit import (
    HISTORICAL_MODEL_NAME,
    build_historical_beat_fold_audit,
    build_model_influence,
    build_segment_metrics,
    run_phase4b6_audit,
)


ROOT = Path(__file__).resolve().parents[1]


def _phase4b5_dataset() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/processed/nvda_modeling_dataset_phase4b1.csv")


def _phase4b5_predictions() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/processed/nvda_phase4b5_walkforward_predictions.csv")


def _phase4b5_fold_diagnostics() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/processed/nvda_phase4b5_fold_diagnostics.csv")


def _phase2b_predictions() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/processed/nvda_baseline_predictions.csv")


def _phase4a_dataset() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/processed/nvda_modeling_dataset_phase4a_frozen.csv")


def _phase4a_predictions() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/processed/nvda_phase4a_walkforward_predictions.csv")


def _audit_csv() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/processed/phase4b6_historical_beat_fold_audit.csv")


@pytest.fixture(scope="module")
def phase4b6_result():
    return run_phase4b6_audit(
        phase4b5_dataset=_phase4b5_dataset(),
        phase4b5_predictions=_phase4b5_predictions(),
        phase4b5_fold_diagnostics=_phase4b5_fold_diagnostics(),
        phase2b_predictions=_phase2b_predictions(),
        phase4a_dataset=_phase4a_dataset(),
        phase4a_predictions=_phase4a_predictions(),
    )


def test_historical_beat_audit_has_ten_fixed_oos_rows(phase4b6_result):
    audit = phase4b6_result.historical_beat_fold_audit

    assert len(audit) == 10
    assert audit["history_quarters_used"].tolist() == list(range(8, 18))


def test_historical_beat_history_does_not_contain_target_quarter():
    audit = _audit_csv()

    for _, row in audit.iterrows():
        target = f"FY{int(row['target_fiscal_year'])} {row['target_fiscal_quarter']}"
        assert target not in row["history_quarter_list"].split(";")
    assert not audit["target_quarter_in_history"].astype(bool).any()


def test_historical_beat_history_does_not_contain_future_quarters():
    audit = _audit_csv()

    assert set(audit["future_quarters_in_history"]) == {"none"}


def test_actual_available_dates_are_filtered_by_forecast_as_of():
    audit = _audit_csv()

    for _, row in audit.iterrows():
        forecast = pd.to_datetime(row["forecast_as_of_date"], utc=True)
        actual_dates = pd.to_datetime(row["history_actual_available_dates"].split(";"), utc=True)
        assert (actual_dates <= forecast).all()
    assert audit["all_history_actual_available_by_forecast"].astype(bool).all()


def test_historical_beat_expanding_mean_is_calculated_from_listed_values():
    audit = _audit_csv()

    for _, row in audit.iterrows():
        values = pd.Series([float(value) for value in row["historical_beat_pct_values"].split(";")])
        assert row["historical_beat_pct_used"] == pytest.approx(values.mean())
        assert row["predicted_guidance_beat_pct"] == pytest.approx(values.mean())


def test_full_sample_mean_is_not_used_for_oos_prediction():
    audit = _audit_csv()
    full_mean = _phase4b5_dataset()["guidance_beat_pct"].mean()
    first = audit.iloc[0]

    assert not audit["full_sample_mean_used"].astype(bool).any()
    assert first["historical_beat_pct_used"] != pytest.approx(full_mean)


def test_phase4b6_segment_metrics_split_early_four_and_late_six():
    metrics = pd.read_csv(ROOT / "data/processed/phase4b6_segment_metrics.csv")

    assert set(metrics["segment"]) == {"early_new_4", "phase4a_original_6"}
    assert set(metrics[metrics["segment"] == "early_new_4"]["test_rows"]) == {4}
    assert set(metrics[metrics["segment"] == "phase4a_original_6"]["test_rows"]) == {6}


def test_historical_beat_is_better_than_midpoint_in_both_segments():
    metrics = pd.read_csv(ROOT / "data/processed/phase4b6_segment_metrics.csv")
    historical = metrics[metrics["model_name"] == HISTORICAL_MODEL_NAME]

    assert (historical["revenue_mae_improvement_vs_midpoint"] > 0).all()
    assert (historical["revenue_mape_improvement_vs_midpoint"] > 0).all()


def test_phase2b_4a_4b5_configuration_difference_is_reported(phase4b6_result):
    comparison = phase4b6_result.experiment_comparison.set_index("experiment")

    assert comparison.loc["Phase 2B", "min_history_or_train"] == 3
    assert comparison.loc["Phase 4A", "min_history_or_train"] == 6
    assert comparison.loc["Phase 4B.5", "min_history_or_train"] == 8
    assert "FY2024 Q2-FY2027 Q1" in comparison.loc["Phase 4A", "data_range"]
    assert "FY2022 Q4-FY2027 Q1" in comparison.loc["Phase 4B.5", "data_range"]


def test_single_quarter_influence_formula_for_historical_beat():
    influence = build_model_influence(
        phase4b5_predictions=_phase4b5_predictions(),
        model_name=HISTORICAL_MODEL_NAME,
    )
    first = influence.iloc[0]
    expected_contribution = (
        first["midpoint_absolute_error"] - first["model_absolute_error"]
    )
    expected_without = (
        first["midpoint_mae_without_quarter"] - first["model_mae_without_quarter"]
    ) / first["midpoint_mae_without_quarter"]

    assert first["mae_improvement_contribution"] == pytest.approx(expected_contribution)
    assert first["mae_improvement_pct_without_quarter"] == pytest.approx(expected_without)


def test_phase4b6_default_pytest_does_not_use_network(monkeypatch):
    def fail_network(*_args, **_kwargs):
        raise AssertionError("network should not be used in default pytest")

    monkeypatch.setattr("requests.sessions.Session.request", fail_network)

    audit = build_historical_beat_fold_audit(
        modeling_df=_phase4b5_dataset(),
        phase4b5_predictions=_phase4b5_predictions(),
    )
    assert len(audit) == 10


def test_phase4b6_does_not_train_new_models():
    source = "\n".join(
        [
            inspect.getsource(phase4b6_result_audit),
            inspect.getsource(build_phase4b6_result_audit),
        ]
    )

    assert "fit_predict_ridge_fold" not in source
    assert "run_phase4a_experiment" not in source
    assert "run_phase4b5_experiment" not in source
    assert "StandardScaler" not in source
    assert "Ridge(" not in source


def test_phase4b6_does_not_generate_prediction_interval_or_production_model_files():
    assert not list((ROOT / "data/processed").glob("*phase4b6*interval*"))
    assert not list((ROOT / "data/processed").glob("*phase4b6*.joblib"))
    assert not list((ROOT / "data/processed").glob("*phase4b6*.pkl"))


def test_phase4b6_report_states_no_productionization_or_trading_advice():
    text = (ROOT / "docs/phase4b6_result_audit_report.md").read_text()

    assert "未重新选择模型" in text
    assert "未调参" in text
    assert "未保存生产模型" in text
    assert "买入" not in text
    assert "卖出" not in text


def test_build_segment_metrics_matches_written_csv(phase4b6_result):
    rebuilt = build_segment_metrics(_phase4b5_predictions())
    written = pd.read_csv(ROOT / "data/processed/phase4b6_segment_metrics.csv")

    pd.testing.assert_series_equal(
        rebuilt["revenue_mae"].round(12),
        written["revenue_mae"].round(12),
        check_names=False,
    )
