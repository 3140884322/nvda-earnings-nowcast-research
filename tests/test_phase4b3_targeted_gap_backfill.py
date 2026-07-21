from __future__ import annotations

import inspect
import json
from pathlib import Path

import pandas as pd
import pytest

from scripts import build_phase4b3_targeted_gap_diagnostics
from src.datasets.phase4b1_extension import (
    ALLOWED_CLOUD_FEATURES,
    assess_extension_readiness,
    build_cloud_growth_features,
    is_consecutive_quarter_series,
)
from src.datasets.nvda_sec_backfill import (
    find_nvda_sec_document_snapshots,
    release_document_from_snapshot,
)
from src.extraction.nvda_actual_revenue_extractor import (
    extract_actual_revenue,
    extract_actual_revenue_from_sec_earnings_release,
)
from src.extraction.nvda_guidance_extractor import parse_revenue_guidance_text
from src.data_models import DataUnavailableError


ROOT = Path(__file__).resolve().parents[1]
TARGETS = [(2022, "Q4"), (2023, "Q1"), (2023, "Q2"), (2023, "Q4")]


def _guidance_actuals() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/processed/nvda_guidance_actuals.csv")


def _phase4b1_dataset() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/processed/nvda_modeling_dataset_phase4b1.csv")


def _diagnostics() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/review/phase4b3_targeted_gap_diagnostics.csv")


def _release_by_accession(accession: str, document_name: str):
    for path in find_nvda_sec_document_snapshots(ROOT / "data/snapshots"):
        try:
            release = release_document_from_snapshot(path)
        except DataUnavailableError:
            continue
        if release.accession_number == accession and release.source_document == document_name:
            return release
    raise AssertionError(f"Missing release fixture for {accession} {document_name}")


def test_four_target_quarters_map_to_expected_guidance_issuing_quarters():
    df = _guidance_actuals()
    expected = {
        (2022, "Q4"): (2022, "Q3", "0001045810-21-000160"),
        (2023, "Q1"): (2022, "Q4", "0001045810-22-000008"),
        (2023, "Q2"): (2023, "Q1", "0001045810-22-000073"),
        (2023, "Q4"): (2023, "Q3", "0001045810-22-000163"),
    }

    for target, issuing in expected.items():
        row = df[
            (df["target_fiscal_year"] == target[0])
            & (df["target_fiscal_quarter"] == target[1])
        ].iloc[0]
        assert (row["guidance_issued_fiscal_year"], row["guidance_issued_fiscal_quarter"]) == issuing[:2]
        assert row["guidance_accession_number"] == issuing[2]


def test_sec_earnings_exhibit_can_be_exact_actual_source():
    release = _release_by_accession("0001045810-22-000008", "q4fy22pr.htm")

    record = extract_actual_revenue_from_sec_earnings_release(
        html_text=release.text,
        fiscal_year=2022,
        fiscal_quarter="Q4",
        published_at=release.published_at,
        source_url=release.source_url,
        source_document=release.source_document,
        source_snapshot=release.source_snapshot,
        sec_form=release.source_form,
        accession_number=release.accession_number,
    )

    assert float(record.actual_revenue) == pytest.approx(7.643)
    assert record.source_type == "sec_8k_exhibit_exact"
    assert record.extraction_method == "sec_8k_exhibit_exact"


def test_sec_exhibit_actual_keeps_companyfacts_crosscheck_failure_note():
    df = _guidance_actuals()
    subset = df[df["actual_source_type"] == "sec_8k_exhibit_exact"]

    assert len(subset) == 4
    assert subset["actual_crosscheck_source"].str.contains("companyfacts_unavailable").all()


def test_ytd_revenue_is_not_used_as_single_quarter_actual_for_new_rows():
    df = _guidance_actuals()
    row = df[(df["target_fiscal_year"] == 2023) & (df["target_fiscal_quarter"] == "Q2")].iloc[0]

    assert row["actual_revenue"] == pytest.approx(6.704)
    assert row["actual_revenue"] != pytest.approx(14.992)


def test_existing_q4_companyfacts_difference_path_still_works():
    companyfacts = json.loads(
        (ROOT / "tests/fixtures/nvda_guidance/companyfacts_revenue_fixture.json").read_text(
            encoding="utf-8"
        )
    )

    record = extract_actual_revenue(
        companyfacts=companyfacts,
        fiscal_year=2025,
        fiscal_quarter="Q4",
        source_url="https://data.sec.gov/api/xbrl/companyfacts/CIK0001045810.json",
        source_snapshot="tests/fixtures/nvda_guidance/companyfacts_revenue_fixture.json",
    )

    assert float(record.actual_revenue) == pytest.approx(39.331)
    assert record.extraction_method == "calculated_from_10k_annual_less_q1_q2_q3"


def test_manual_review_guidance_preserves_official_raw_sentence():
    parsed = parse_revenue_guidance_text("Revenue is expected to be substantially higher.")

    assert parsed.extraction_method == "manual_review"
    assert parsed.review_status == "needs_review"
    assert parsed.raw_text == "Revenue is expected to be substantially higher."


def test_validated_rows_require_real_source_text_and_snapshots():
    df = _guidance_actuals()
    subset = df[
        df[["target_fiscal_year", "target_fiscal_quarter"]]
        .apply(tuple, axis=1)
        .isin(TARGETS)
    ]

    assert subset["guidance_raw_text"].str.startswith("Revenue is expected to be").all()
    assert subset["guidance_source_url"].str.startswith("https://www.sec.gov/").all()
    assert subset["guidance_source_snapshot"].map(lambda value: (ROOT / value).exists()).all()


def test_eighteen_quarter_series_is_continuous_and_unique():
    df = _guidance_actuals()
    labels = [f"FY{int(row['target_fiscal_year'])} {row['target_fiscal_quarter']}" for _, row in df.iterrows()]

    assert len(df) == 18
    assert not df.duplicated(["target_fiscal_year", "target_fiscal_quarter"]).any()
    assert labels[0] == "FY2022 Q4"
    assert labels[-1] == "FY2027 Q1"
    assert is_consecutive_quarter_series(labels)


def test_total_eighteen_with_gap_fails_continuity_validation():
    df = _guidance_actuals().copy()
    df.loc[df.index[5], "target_fiscal_quarter"] = "Q2"
    dataset = _phase4b1_dataset().copy()
    dataset.loc[dataset.index[5], "target_fiscal_quarter"] = "Q2"
    readiness = assess_extension_readiness(dataset)

    assert len(df) == 18
    assert not readiness.consecutive


def test_new_quarters_have_baseline_rows():
    baseline = pd.read_csv(ROOT / "data/processed/nvda_baseline_predictions.csv")

    assert len(baseline) == 18
    assert {
        (int(row["target_fiscal_year"]), row["target_fiscal_quarter"])
        for _, row in baseline.iterrows()
        if (int(row["target_fiscal_year"]), row["target_fiscal_quarter"]) in TARGETS
    } == set(TARGETS)


def test_phase3c_and_phase4b1_rows_are_synchronized():
    phase3c = pd.read_csv(ROOT / "data/processed/nvda_modeling_dataset_phase3c.csv")
    phase4b1 = _phase4b1_dataset()

    assert len(phase3c) == len(phase4b1) == len(_guidance_actuals()) == 18


def test_phase4a_frozen_dataset_is_unchanged():
    frozen = pd.read_csv(ROOT / "data/processed/nvda_modeling_dataset_phase4a_frozen.csv")
    reproduction = pd.read_csv(ROOT / "data/processed/phase4a_reproduction_check.csv")

    assert len(frozen) == 12
    assert len(reproduction) == 66
    assert set(reproduction["reproduction_status"]) == {"matched"}


def test_azure_growth_remains_reported_basis():
    spec = ALLOWED_CLOUD_FEATURES["msft_azure_growth_reported"]

    assert spec["growth_basis"] == "reported"
    assert "constant" not in spec["growth_basis"]


def test_aws_growth_remains_yoy_basis():
    spec = ALLOWED_CLOUD_FEATURES["amzn_aws_growth"]

    assert spec["comparison_basis"] == "yoy"


def test_cloud_signal_published_after_forecast_is_excluded():
    forecast = _guidance_actuals().head(1).copy()
    forecast["forecast_as_of_date"] = forecast["guidance_published_at"]
    lineage = pd.DataFrame(
        [
            {
                "feature_name": "amzn_aws_growth",
                "source_company": "AMZN",
                "metric_name": "aws_growth",
                "metric_value": 0.99,
                "metric_unit": "growth_rate_decimal",
                "growth_basis": "reported",
                "comparison_basis": "yoy",
                "source_period": "fixture",
                "published_at": "2099-01-01T00:00:00+00:00",
                "data_status": "validated",
                "comparability_status": "comparable",
                "source_document": "fixture",
                "source_url": "https://www.sec.gov/example",
                "source_snapshot": "fixture.json",
                "exact_source_text": "AWS grew 99% year-over-year.",
            }
        ]
    )

    features, cloud_lineage = build_cloud_growth_features(
        forecast_df=forecast,
        text_lineage_df=lineage,
    )

    assert pd.isna(features.loc[0, "amzn_aws_growth"])
    assert "published_after_forecast_as_of" in set(cloud_lineage["exclusion_reason"])


def test_missing_cloud_growth_is_not_filled():
    forecast = pd.DataFrame(
        [
            {
                "target_fiscal_year": 2022,
                "target_fiscal_quarter": "Q4",
                "target_period_end": "2022-01-30",
                "forecast_as_of_date": "2021-11-17T00:00:00+00:00",
            }
        ]
    )
    features, _lineage = build_cloud_growth_features(
        forecast_df=forecast,
        text_lineage_df=pd.DataFrame(
            columns=[
                "feature_name",
                "source_company",
                "metric_name",
                "metric_value",
                "metric_unit",
                "growth_basis",
                "comparison_basis",
                "source_period",
                "published_at",
                "data_status",
                "comparability_status",
                "source_document",
                "source_url",
                "source_snapshot",
                "exact_source_text",
            ]
        ),
    )

    assert features.loc[0, "target_fiscal_year"] == 2022
    assert pd.isna(features.loc[0, "msft_azure_growth_reported"])
    assert pd.isna(features.loc[0, "amzn_aws_growth"])


def test_phase4b3_default_pytest_does_not_use_network(monkeypatch):
    def fail_network(*_args, **_kwargs):
        raise AssertionError("default pytest must not use network")

    monkeypatch.setattr("requests.sessions.Session.request", fail_network)

    assert len(_diagnostics()) == 4


def test_phase4b3_script_does_not_run_ridge():
    source = inspect.getsource(build_phase4b3_targeted_gap_diagnostics)

    assert "run_phase4a_experiment" not in source
    assert "run_extended_experiment_if_ready" not in source
    assert "Ridge(" not in source


def test_phase4b3_does_not_save_production_model_files():
    assert not list((ROOT / "data/processed").glob("*phase4b3*.joblib"))
    assert not list((ROOT / "data/processed").glob("*phase4b3*.pkl"))


def test_phase4b3_report_has_no_trading_advice():
    text = (ROOT / "docs/phase4b3_targeted_gap_report.md").read_text(encoding="utf-8")

    assert "买入" not in text
    assert "卖出" not in text
    assert "call option" not in text.lower()
    assert "put option" not in text.lower()
