from __future__ import annotations

import inspect
from pathlib import Path

import pandas as pd
import pytest

from scripts import build_phase3c_unified_features
from src.features import phase3c_unified_feature_builder
from src.features.phase3c_unified_feature_builder import (
    CANDIDATE_FEATURES,
    build_feature_bundles,
    build_unified_phase3c_dataset,
    classify_feature_eligibility,
)
from src.validation.phase3c_validation import validate_phase3c_outputs


ROOT = Path(__file__).resolve().parents[1]


def _phase3c_inputs() -> dict[str, pd.DataFrame]:
    return {
        "guidance_actuals_df": pd.read_csv(ROOT / "data/processed/nvda_guidance_actuals.csv"),
        "baseline_predictions_df": pd.read_csv(
            ROOT / "data/processed/nvda_baseline_predictions.csv"
        ),
        "structured_features_df": pd.read_csv(
            ROOT / "data/processed/nvda_external_features_structured.csv"
        ),
        "structured_lineage_df": pd.read_csv(
            ROOT / "data/processed/nvda_external_feature_lineage.csv"
        ),
        "official_text_features_df": pd.read_csv(
            ROOT / "data/processed/nvda_official_text_features.csv"
        ),
        "official_text_lineage_df": pd.read_csv(
            ROOT / "data/processed/nvda_official_text_feature_lineage.csv"
        ),
    }


@pytest.fixture(scope="module")
def phase3c_outputs():
    inputs = _phase3c_inputs()
    return build_unified_phase3c_dataset(**inputs)


def _selected_lineage_index(df: pd.DataFrame, *, feature_name: str, target_quarter: str = "Q2"):
    selected = df[
        (df["target_fiscal_year"] == 2024)
        & (df["target_fiscal_quarter"] == target_quarter)
        & (df["feature_name"] == feature_name)
        & (df["included"].astype(str).str.lower() == "true")
    ]
    assert len(selected) == 1
    return selected.index[0]


def _target_row(df: pd.DataFrame, fiscal_year: int = 2024, fiscal_quarter: str = "Q2") -> pd.Series:
    selected = df[
        (df["target_fiscal_year"] == fiscal_year)
        & (df["target_fiscal_quarter"] == fiscal_quarter)
    ]
    assert len(selected) == 1
    return selected.iloc[0]


def test_four_input_tables_join_to_guidance_actual_rows(phase3c_outputs):
    modeling, _inventory, _lineage, _diagnostics = phase3c_outputs

    assert len(modeling) == len(_phase3c_inputs()["guidance_actuals_df"])


def test_each_target_quarter_is_unique(phase3c_outputs):
    modeling, _inventory, _lineage, _diagnostics = phase3c_outputs

    assert not modeling.duplicated(["target_fiscal_year", "target_fiscal_quarter"]).any()


def test_one_to_many_lineage_does_not_cause_row_inflation(phase3c_outputs):
    modeling, _inventory, lineage, _diagnostics = phase3c_outputs

    assert len(lineage) > len(modeling)
    assert len(modeling) == len(_phase3c_inputs()["guidance_actuals_df"])


def test_guidance_beat_amount_is_actual_less_midpoint(phase3c_outputs):
    modeling, _inventory, _lineage, _diagnostics = phase3c_outputs
    expected = modeling["actual_revenue"] - modeling["guidance_midpoint"]

    assert modeling["guidance_beat_amount"].round(9).equals(expected.round(9))


def test_guidance_beat_pct_is_actual_less_midpoint_over_midpoint(phase3c_outputs):
    modeling, _inventory, _lineage, _diagnostics = phase3c_outputs
    expected = (modeling["actual_revenue"] - modeling["guidance_midpoint"]) / modeling[
        "guidance_midpoint"
    ]

    assert modeling["guidance_beat_pct"].round(9).equals(expected.round(9))


def test_published_after_forecast_as_of_is_excluded():
    inputs = _phase3c_inputs()
    structured_lineage = inputs["structured_lineage_df"].copy()
    index = _selected_lineage_index(structured_lineage, feature_name="msft_capex")
    structured_lineage.loc[index, "published_at"] = "2099-01-01T00:00:00+00:00"
    inputs["structured_lineage_df"] = structured_lineage

    modeling, _inventory, _lineage, _diagnostics = build_unified_phase3c_dataset(**inputs)
    target = _target_row(modeling)

    assert pd.isna(target["msft_capex"])
    assert target["hyperscalers_available_count"] == 3
    assert pd.isna(target["aggregate_hyperscaler_capex"])


def test_same_day_source_is_available():
    inputs = _phase3c_inputs()
    structured_lineage = inputs["structured_lineage_df"].copy()
    index = _selected_lineage_index(structured_lineage, feature_name="msft_capex")
    structured_lineage.loc[index, "published_at"] = "2023-05-24T00:00:00+00:00"
    inputs["structured_lineage_df"] = structured_lineage

    modeling, _inventory, _lineage, _diagnostics = build_unified_phase3c_dataset(**inputs)

    assert _target_row(modeling)["msft_capex"] == pytest.approx(6.607)


def test_missing_values_are_not_filled_with_zero(phase3c_outputs):
    modeling, _inventory, _lineage, _diagnostics = phase3c_outputs

    assert modeling["aggregate_capex_yoy"].isna().all()
    assert not (modeling["aggregate_capex_yoy"] == 0).any()


def test_missing_text_signal_is_not_treated_as_neutral(phase3c_outputs):
    modeling, _inventory, _lineage, _diagnostics = phase3c_outputs

    assert modeling["ai_demand_signal_aggregate"].isna().all()
    assert not (modeling["ai_demand_signal_aggregate"] == 0).any()


def test_coverage_statistics_are_correct(phase3c_outputs):
    modeling, inventory, _lineage, _diagnostics = phase3c_outputs
    azure = inventory[inventory["feature_name"] == "msft_azure_growth_reported"].iloc[0]
    non_null = int(modeling["msft_azure_growth_reported"].notna().sum())

    assert azure["non_null_count"] == non_null
    assert azure["coverage_pct"] == pytest.approx(non_null / len(modeling))


def test_coverage_below_six_of_twelve_is_insufficient(phase3c_outputs):
    _modeling, inventory, _lineage, _diagnostics = phase3c_outputs
    tsmc = inventory[inventory["feature_name"] == "tsmc_latest_month_revenue_yoy"].iloc[0]

    assert tsmc["non_null_count"] == 5
    assert tsmc["eligibility_status"] == "insufficient_coverage"


def test_coverage_nine_or_more_without_other_issues_can_be_primary(phase3c_outputs):
    _modeling, inventory, _lineage, _diagnostics = phase3c_outputs
    azure = inventory[inventory["feature_name"] == "msft_azure_growth_reported"].iloc[0]

    assert azure["eligibility_status"] == "eligible_primary"


def test_constant_feature_cannot_be_primary(phase3c_outputs):
    _modeling, inventory, _lineage, _diagnostics = phase3c_outputs
    buildout = inventory[
        inventory["feature_name"] == "datacenter_buildout_signal_aggregate"
    ].iloc[0]

    assert buildout["constant_or_near_constant"]
    assert buildout["eligibility_status"] != "eligible_primary"


def test_incomplete_lineage_cannot_be_primary():
    status, reason, _role = classify_feature_eligibility(
        non_null_count=12,
        unique_value_count=12,
        as_of_valid=True,
        lineage_complete=False,
        constant_or_near_constant=False,
        trend_risk=False,
        potential_leakage=False,
        metadata_feature=False,
    )

    assert status == "excluded"
    assert reason == "lineage_incomplete"


def test_potential_leakage_is_excluded():
    status, reason, _role = classify_feature_eligibility(
        non_null_count=12,
        unique_value_count=12,
        as_of_valid=True,
        lineage_complete=True,
        constant_or_near_constant=False,
        trend_risk=False,
        potential_leakage=True,
        metadata_feature=False,
    )

    assert status == "excluded"
    assert reason == "potential_leakage"


def test_complete_case_rows_are_calculated_without_imputation(phase3c_outputs):
    modeling, _inventory, _lineage, _diagnostics = phase3c_outputs
    bundles = build_feature_bundles(modeling)
    bundle_c = next(bundle for bundle in bundles if bundle["bundle_name"].startswith("Bundle C"))
    expected_complete = int(modeling[bundle_c["feature_names"]].notna().all(axis=1).sum())
    expected_missing = [
        f"FY{int(row['target_fiscal_year'])} {row['target_fiscal_quarter']}"
        for _, row in modeling[~modeling[bundle_c["feature_names"]].notna().all(axis=1)].iterrows()
    ]

    assert bundle_c["complete_case_rows"] == expected_complete
    assert bundle_c["missing_quarters"] == expected_missing
    assert "FY2022 Q4" in bundle_c["missing_quarters"]


def test_feature_bundles_have_at_most_four_external_features(phase3c_outputs):
    modeling, _inventory, _lineage, _diagnostics = phase3c_outputs

    for bundle in build_feature_bundles(modeling):
        assert len(bundle["feature_names"]) <= 4


def test_target_variables_are_not_candidate_features():
    forbidden = {
        "actual_revenue",
        "guidance_midpoint",
        "guidance_high",
        "guidance_beat_amount",
        "guidance_beat_pct",
        "beat_guidance_midpoint",
        "beat_guidance_high",
    }

    assert forbidden.isdisjoint(CANDIDATE_FEATURES)


def test_future_source_lineage_does_not_change_past_unified_feature():
    inputs = _phase3c_inputs()
    baseline_modeling, _inventory, _lineage, _diagnostics = build_unified_phase3c_dataset(
        **inputs
    )
    future = inputs["official_text_lineage_df"].iloc[0].copy()
    future["target_fiscal_year"] = 2024
    future["target_fiscal_quarter"] = "Q2"
    future["feature_name"] = "msft_azure_growth_reported"
    future["metric_value"] = 9.99
    future["published_at"] = "2099-01-01T00:00:00+00:00"
    future["included"] = True
    inputs["official_text_lineage_df"] = pd.concat(
        [inputs["official_text_lineage_df"], future.to_frame().T],
        ignore_index=True,
    )

    mutated_modeling, _inventory, _lineage, _diagnostics = build_unified_phase3c_dataset(
        **inputs
    )

    assert _target_row(mutated_modeling)["msft_azure_growth_reported"] == _target_row(
        baseline_modeling
    )["msft_azure_growth_reported"]


def test_default_pytest_does_not_use_network(monkeypatch):
    def fail_network(*_args, **_kwargs):
        raise AssertionError("network should not be used in default pytest")

    monkeypatch.setattr("requests.sessions.Session.request", fail_network)

    modeling, inventory, lineage, _diagnostics = build_unified_phase3c_dataset(
        **_phase3c_inputs()
    )

    assert validate_phase3c_outputs(
        modeling_df=modeling,
        inventory_df=inventory,
        lineage_df=lineage,
        candidate_features=CANDIDATE_FEATURES,
    ).is_valid


def test_phase3c_does_not_train_models_or_use_random_split():
    sources = "\n".join(
        [
            inspect.getsource(phase3c_unified_feature_builder),
            inspect.getsource(build_phase3c_unified_features),
        ]
    )

    assert ".fit(" not in sources
    assert "train_test_split" not in sources
    assert "random_state" not in sources
    assert ".sample(" not in sources
