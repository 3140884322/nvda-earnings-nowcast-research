from __future__ import annotations

import inspect
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

import app
from src.reporting import (
    dashboard_charts,
    dashboard_data_loader,
    dashboard_i18n,
    dashboard_lineage,
    dashboard_metrics,
)
from src.reporting.dashboard_charts import cloud_growth_chart, interval_chart
from src.reporting.dashboard_data_loader import (
    DashboardDataError,
    EXPECTED_POINT_MODELS,
    load_dashboard_data,
    primary_point_predictions,
    validate_dashboard_data,
)
from src.reporting.dashboard_i18n import LANGUAGES, TRANSLATIONS, translate, validate_translations
from src.reporting.dashboard_lineage import as_of_safe_lineage, query_lineage
from src.reporting.dashboard_metrics import (
    build_overview,
    current_forecast_status,
    format_optional_number,
    interval_conclusion,
    point_model_metrics,
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def dashboard_data():
    return load_dashboard_data(ROOT)


def test_dashboard_data_loading_is_offline(monkeypatch):
    def fail_network(*_args, **_kwargs):
        raise AssertionError("Dashboard must not access the network")

    monkeypatch.setattr("requests.sessions.Session.request", fail_network)
    data = load_dashboard_data(ROOT)
    assert len(data.guidance_actuals) == 18


def test_missing_dashboard_input_file_raises_clear_error(tmp_path):
    with pytest.raises(DashboardDataError, match="missing"):
        load_dashboard_data(tmp_path)


def test_version_inconsistent_guidance_rows_raise(dashboard_data):
    broken = replace(dashboard_data, guidance_actuals=dashboard_data.guidance_actuals.iloc[:-1])
    with pytest.raises(DashboardDataError, match="18 rows"):
        validate_dashboard_data(broken)


def test_version_inconsistent_model_names_raise(dashboard_data):
    predictions = dashboard_data.phase4b5_predictions.copy()
    predictions.loc[predictions.index[0], "model_name"] = "Unexpected Model"
    broken = replace(dashboard_data, phase4b5_predictions=predictions)
    with pytest.raises(DashboardDataError, match="model names"):
        validate_dashboard_data(broken)


def test_dashboard_validates_eighteen_unique_historical_quarters(dashboard_data):
    actuals = dashboard_data.guidance_actuals
    assert len(actuals) == 18
    assert not actuals.duplicated(["target_fiscal_year", "target_fiscal_quarter"]).any()
    assert actuals.iloc[0]["target_fiscal_year"] == 2022
    assert actuals.iloc[-1]["target_fiscal_year"] == 2027


def test_dashboard_validates_ten_common_oos_quarters(dashboard_data):
    primary = primary_point_predictions(dashboard_data.phase4b5_predictions)
    assert len(primary) == 50
    assert set(primary["model_name"]) == EXPECTED_POINT_MODELS
    assert primary.groupby("model_name")["test_quarter"].nunique().eq(10).all()


def test_dashboard_point_metrics_match_accepted_results(dashboard_data):
    metrics = point_model_metrics(dashboard_data.phase4b5_predictions).set_index("model_name")
    assert metrics.loc["Historical Guidance Beat Baseline", "revenue_mae"] == pytest.approx(
        0.688486796643901
    )
    assert metrics.loc["Guidance Midpoint Baseline", "revenue_mae"] == pytest.approx(2.3153)
    assert metrics.loc["Ridge Model B", "revenue_mape"] == pytest.approx(0.036747, abs=1e-6)


def test_historical_beat_is_labeled_best_point_model(dashboard_data):
    overview = build_overview(dashboard_data)
    assert overview.best_point_model == "Historical Guidance Beat Baseline"
    assert overview.best_revenue_mae == pytest.approx(0.688486796643901)


def test_prediction_interval_is_research_inconclusive(dashboard_data):
    assert interval_conclusion(dashboard_data.phase4c1_metrics) == "research_inconclusive"
    assert build_overview(dashboard_data).interval_conclusion == "research_inconclusive"


def test_one_hundred_percent_coverage_is_not_described_as_production_calibration():
    for language in LANGUAGES:
        warning = translate(language, "interval_warning")
        assert "100%" in warning
        if language == "English":
            assert "does not prove production calibration" in warning
        else:
            assert "不能证明已经达到生产校准" in warning


def test_current_quarter_without_validated_row_is_unavailable(dashboard_data):
    status = current_forecast_status(dashboard_data)
    assert not status.available
    assert status.reason_key == "current_unavailable"
    assert "unavailable" in translate("English", status.reason_key).lower()


def test_missing_values_render_as_dash_not_zero():
    assert format_optional_number(None) == "—"
    assert format_optional_number(float("nan")) == "—"


def test_chart_drops_missing_cloud_value_instead_of_zero_fill(dashboard_data):
    modeling = dashboard_data.modeling_dataset.copy()
    modeling.loc[modeling.index[0], "msft_azure_growth_reported"] = float("nan")
    figure = cloud_growth_chart(
        modeling,
        dashboard_data.phase4b5_predictions,
        language="English",
    )
    azure_trace = figure.data[0]
    assert len(azure_trace.y) == 17
    assert 0.0 not in list(azure_trace.y)


def test_lineage_query_returns_only_selected_quarter_and_feature(dashboard_data):
    result = query_lineage(
        dashboard_data.lineage,
        target_fiscal_year=2027,
        target_fiscal_quarter="Q1",
        feature_name="amzn_aws_growth",
    )
    assert not result.empty
    assert set(result["target_fiscal_year"]) == {2027}
    assert set(result["target_fiscal_quarter"]) == {"Q1"}
    assert set(result["feature_name"]) == {"amzn_aws_growth"}


def test_as_of_violating_lineage_is_not_displayed(dashboard_data):
    future = dashboard_data.lineage.iloc[[0]].copy()
    future["target_fiscal_year"] = 2099
    future["target_fiscal_quarter"] = "Q1"
    future["feature_name"] = "amzn_aws_growth"
    future["published_at"] = "2099-03-01T00:00:00+00:00"
    future["forecast_as_of_date"] = "2099-02-01T00:00:00+00:00"
    combined = pd.concat([dashboard_data.lineage, future], ignore_index=True)
    result = query_lineage(
        combined,
        target_fiscal_year=2099,
        target_fiscal_quarter="Q1",
        feature_name="amzn_aws_growth",
    )
    assert result.empty


def test_all_included_lineage_is_as_of_safe(dashboard_data):
    included = dashboard_data.lineage[
        dashboard_data.lineage["included"].astype(str).str.lower().eq("true")
    ]
    safe = as_of_safe_lineage(included)
    assert len(safe) == len(included) == 54


def test_english_and_chinese_copy_have_complete_matching_keys():
    validate_translations()
    assert set(TRANSLATIONS["English"]) == set(TRANSLATIONS["中文"])
    assert all(TRANSLATIONS[language][key].strip() for language in LANGUAGES for key in TRANSLATIONS[language])


def test_required_dashboard_messages_are_localized():
    required = [
        "page_title",
        "disclaimer_1",
        "current_unavailable",
        "interval_warning",
        "aws_warning",
        "limitations",
        "load_error",
    ]
    for language in LANGUAGES:
        for key in required:
            assert translate(language, key)


def test_interval_chart_contains_bounds_point_and_actual(dashboard_data):
    figure = interval_chart(
        dashboard_data.phase4c1_intervals,
        model_name="Historical Guidance Beat Baseline",
        nominal_coverage=0.8,
        language="中文",
    )
    assert len(figure.data) == 4
    assert all(len(trace.x) == 10 for trace in figure.data)


def test_dashboard_does_not_contain_recommendation_labels():
    source = "\n".join(
        [
            inspect.getsource(app),
            inspect.getsource(dashboard_i18n),
            inspect.getsource(dashboard_metrics),
        ]
    )
    assert "推荐买入" not in source
    assert "看涨" not in source
    assert "目标价" not in source
    assert "buy recommendation" not in source.lower()


def test_dashboard_does_not_trigger_model_training():
    source = "\n".join(
        [
            inspect.getsource(app),
            inspect.getsource(dashboard_data_loader),
            inspect.getsource(dashboard_metrics),
            inspect.getsource(dashboard_charts),
            inspect.getsource(dashboard_lineage),
        ]
    )
    assert "fit_predict_ridge_fold" not in source
    assert "run_phase4a_experiment" not in source
    assert "run_phase4b5_experiment" not in source
    assert "StandardScaler" not in source
    assert "Ridge(" not in source


def test_dashboard_does_not_save_production_model_files():
    assert not list((ROOT / "data/processed").glob("*phase5a*.joblib"))
    assert not list((ROOT / "data/processed").glob("*phase5a*.pkl"))


def test_dashboard_phase4a_reproduction_still_passes(dashboard_data):
    assert len(dashboard_data.reproduction) == 66
    assert dashboard_data.reproduction["reproduction_status"].eq("matched").all()
    assert dashboard_data.reproduction["max_abs_diff"].max() <= 1e-10
