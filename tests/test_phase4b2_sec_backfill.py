from __future__ import annotations

import inspect
import json
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest

from scripts import build_phase4b2_sec_backfill, download_nvda_historical_sec_documents
from src.datasets.nvda_guidance_actuals import determine_actual_availability
from src.datasets.nvda_sec_backfill import (
    HISTORICAL_TARGET_QUARTERS,
    archive_index_url,
    backfill_guidance_actuals_from_sec_snapshots,
    discover_filings_from_submissions,
    discover_sec_documents_from_archive_index,
    document_url,
    parse_guidance_documents_from_snapshots,
)
from src.datasets.phase4b1_extension import (
    ALLOWED_CLOUD_FEATURES,
    build_cloud_growth_features,
)
from src.extraction.nvda_actual_revenue_extractor import extract_actual_revenue
from src.extraction.nvda_guidance_extractor import extract_guidance_from_release


ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = ROOT / "tests/fixtures/phase4b2"


def _json_fixture(name: str) -> dict:
    return json.loads((FIXTURE_DIR / name).read_text(encoding="utf-8"))


def _html_fixture(name: str) -> str:
    return (FIXTURE_DIR / name).read_text(encoding="utf-8")


def _snapshot_body(*, html: str, accession: str, document: str, exhibit: str) -> dict:
    return {
        "schema_version": 1,
        "record": {
            "source_url": document_url("0001045810", accession, document),
            "source_name": f"NVIDIA official SEC 8-K {document}",
            "source_type": "sec_edgar",
            "status": "fetched",
            "retrieved_at": "2026-07-21T00:00:00+00:00",
            "as_of_date": "2026-07-21",
            "ticker": "NVDA",
            "metric_name": "nvda_historical_sec_document",
            "document_type": "earnings_exhibit",
            "source_document": document,
            "published_at": "2022-02-16T00:00:00+00:00",
            "extra": {
                "sec_form": "8-K",
                "accession_number": accession,
                "exhibit_type": exhibit,
                "document_role": "earnings_exhibit",
                "http_status": 200,
            },
        },
        "payload": {"text": html, "content_type": "text/html"},
    }


def _write_snapshot(tmp_path: Path, *, html: str, accession: str, document: str, exhibit: str) -> Path:
    path = tmp_path / f"{accession}_{document}.json"
    path.write_text(
        json.dumps(
            _snapshot_body(
                html=html,
                accession=accession,
                document=document,
                exhibit=exhibit,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    return path


def test_sec_8k_attachment_can_be_located_from_official_structures():
    submissions = _json_fixture("nvda_submissions_historical_fixture.json")
    filings = discover_filings_from_submissions(
        submissions,
        start_date=date(2022, 1, 1),
        end_date=date(2022, 12, 31),
        forms=["8-K"],
    )
    index = _json_fixture("nvda_archive_index_fixture.json")
    documents = discover_sec_documents_from_archive_index(
        index,
        filing=filings[0],
        include_primary=False,
    )

    assert filings[0].form == "8-K"
    assert archive_index_url("0001045810", filings[0].accession_number).endswith(
        "/000104581022000036/index.json"
    )
    assert [document.exhibit_type for document in documents] == ["EX-99.1", "EX-99.2"]


def test_nvda_named_press_release_and_cfo_commentary_are_attachment_candidates():
    submissions = _json_fixture("nvda_submissions_historical_fixture.json")
    filing = discover_filings_from_submissions(
        submissions,
        start_date=date(2022, 1, 1),
        end_date=date(2022, 12, 31),
        forms=["8-K"],
    )[0]
    index = {
        "directory": {
            "item": [
                {"name": "0001045810-21-000160-index.html", "type": "text.gif"},
                {"name": "q3fy22cfocommentary.htm", "type": "text.gif"},
                {"name": "q3fy22pr.htm", "type": "text.gif"},
                {"name": "R1.htm", "type": "text.gif"},
            ]
        }
    }

    documents = discover_sec_documents_from_archive_index(
        index,
        filing=filing,
        include_primary=False,
    )

    assert [(doc.document_name, doc.document_role) for doc in documents] == [
        ("q3fy22cfocommentary.htm", "cfo_commentary"),
        ("q3fy22pr.htm", "earnings_release"),
    ]


def test_archive_index_files_are_not_treated_as_earnings_exhibit_bodies():
    submissions = _json_fixture("nvda_submissions_historical_fixture.json")
    filing = discover_filings_from_submissions(
        submissions,
        start_date=date(2022, 1, 1),
        end_date=date(2022, 12, 31),
        forms=["8-K"],
    )[0]
    index = {
        "directory": {
            "item": [
                {"name": "0001045810-21-000160-index.html", "type": "text.gif"},
                {"name": "0001045810-21-000160-index-headers.html", "type": "text.gif"},
                {"name": "R1.htm", "type": "text.gif"},
            ]
        }
    }

    documents = discover_sec_documents_from_archive_index(
        index,
        filing=filing,
        include_primary=False,
    )

    assert documents == []


def test_download_script_supports_second_stage_from_existing_archive_indexes():
    source = inspect.getsource(download_nvda_historical_sec_documents)

    assert "--from-existing-archive-indexes" in source
    assert "attachment_summary" in source


def test_same_accession_attachment_is_not_duplicate_parsed(tmp_path):
    html = _html_fixture("nvda_fy2022_q3_ex99_guidance.html")
    first = _write_snapshot(
        tmp_path,
        html=html,
        accession="0001045810-22-000036",
        document="nvda-ex991_20220216.htm",
        exhibit="EX-99.1",
    )
    second = _write_snapshot(
        tmp_path,
        html=html,
        accession="0001045810-22-000036",
        document="nvda-ex991_20220216.htm",
        exhibit="EX-99.1",
    )

    parsed, review = parse_guidance_documents_from_snapshots([first, second])

    assert len(parsed) == 1
    assert review.empty


def test_sec_snapshot_metadata_date_overrides_body_period_date(tmp_path):
    html = _html_fixture("nvda_fy2022_q3_ex99_guidance.html")
    path = _write_snapshot(
        tmp_path,
        html=html,
        accession="0001045810-22-000136",
        document="q2fy23pr.htm",
        exhibit="EARNINGS_RELEASE",
    )

    parsed, review = parse_guidance_documents_from_snapshots([path])

    assert review.empty
    assert len(parsed) == 1
    assert parsed[0].guidance_record.guidance_published_at == datetime(
        2022, 2, 16, tzinfo=timezone.utc
    )


def test_earlier_guidance_maps_to_next_nvidia_fiscal_quarter():
    record = extract_guidance_from_release(
        html_text=_html_fixture("nvda_fy2022_q3_ex99_guidance.html"),
        source_url="https://www.sec.gov/Archives/edgar/data/1045810/example/ex991.htm",
        source_document="EX-99.1",
        source_snapshot="tests/fixtures/phase4b2/nvda_fy2022_q3_ex99_guidance.html",
    )

    assert record.guidance_issued_fiscal_year == 2022
    assert record.guidance_issued_fiscal_quarter == "Q3"
    assert record.target_fiscal_year == 2022
    assert record.target_fiscal_quarter == "Q4"


def test_earlier_cross_fiscal_year_guidance_mapping_is_correct():
    record = extract_guidance_from_release(
        html_text=_html_fixture("nvda_fy2023_q4_ex99_guidance_cross_year.html"),
        source_url="https://www.sec.gov/Archives/edgar/data/1045810/example/ex991.htm",
        source_document="EX-99.1",
        source_snapshot="tests/fixtures/phase4b2/nvda_fy2023_q4_ex99_guidance_cross_year.html",
    )

    assert record.guidance_issued_fiscal_year == 2023
    assert record.guidance_issued_fiscal_quarter == "Q4"
    assert record.target_fiscal_year == 2024
    assert record.target_fiscal_quarter == "Q1"


def test_old_guidance_format_parses_point_plus_minus_percent():
    record = extract_guidance_from_release(
        html_text=_html_fixture("nvda_fy2022_q3_ex99_guidance.html"),
        source_url="https://www.sec.gov/Archives/edgar/data/1045810/example/ex991.htm",
        source_document="EX-99.1",
        source_snapshot="tests/fixtures/phase4b2/nvda_fy2022_q3_ex99_guidance.html",
    )

    assert record.guidance.midpoint == Decimal("7.400")
    assert record.guidance.low == Decimal("7.252")
    assert record.guidance.high == Decimal("7.548")
    assert record.guidance.extraction_method == "automatic_point_plus_minus_pct"


def test_unparseable_sec_guidance_enters_review(tmp_path):
    path = _write_snapshot(
        tmp_path,
        html=_html_fixture("nvda_unparseable_sec_exhibit.html"),
        accession="0001045810-22-000036",
        document="nvda-ex991_unparseable.htm",
        exhibit="EX-99.1",
    )

    parsed, review = parse_guidance_documents_from_snapshots([path])

    assert parsed == []
    assert len(review) == 1
    assert review.loc[0, "data_status"] == "unavailable"


def test_actual_available_at_uses_first_official_date_for_historical_release():
    ir_date = datetime(2022, 2, 16, tzinfo=timezone.utc)
    sec_filing_date = datetime(2022, 2, 18, tzinfo=timezone.utc)

    available_at, source = determine_actual_availability(
        actual_ir_published_at=ir_date,
        actual_sec_filed_at=sec_filing_date,
    )

    assert available_at == ir_date
    assert source == "nvidia_ir"


def test_historical_q4_actual_revenue_uses_annual_less_prior_quarters():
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

    assert record.actual_revenue == Decimal("39.331")
    assert record.extraction_method == "calculated_from_10k_annual_less_q1_q2_q3"


def test_historical_ytd_revenue_is_not_used_as_single_quarter():
    companyfacts = json.loads(
        (ROOT / "tests/fixtures/nvda_guidance/companyfacts_revenue_fixture.json").read_text(
            encoding="utf-8"
        )
    )

    record = extract_actual_revenue(
        companyfacts=companyfacts,
        fiscal_year=2025,
        fiscal_quarter="Q3",
        source_url="https://data.sec.gov/api/xbrl/companyfacts/CIK0001045810.json",
        source_snapshot="tests/fixtures/nvda_guidance/companyfacts_revenue_fixture.json",
    )

    assert record.actual_revenue == Decimal("35.082")
    assert record.actual_revenue != Decimal("91.166")


def test_backfill_output_quarters_remain_unique_and_currently_extended_to_eighteen():
    df = pd.read_csv(ROOT / "data/processed/nvda_guidance_actuals.csv")

    assert not df.duplicated(["target_fiscal_year", "target_fiscal_quarter"]).any()
    assert len(df) == 18
    added = df[df["guidance_accession_number"].notna()]
    assert {
        (int(row["target_fiscal_year"]), row["target_fiscal_quarter"])
        for _, row in added.iterrows()
    } == {
        (2022, "Q4"),
        (2023, "Q1"),
        (2023, "Q2"),
        (2023, "Q3"),
        (2023, "Q4"),
        (2024, "Q1"),
    }
    assert set(added["data_status"]) == {"validated"}


def test_phase4b2_current_extension_gap_has_been_filled():
    df = pd.read_csv(ROOT / "data/processed/nvda_guidance_actuals.csv")
    labels = {
        f"FY{int(row['target_fiscal_year'])} {row['target_fiscal_quarter']}"
        for _, row in df.iterrows()
    }

    assert "FY2023 Q4" in labels
    assert {(year, quarter) for year, quarter in HISTORICAL_TARGET_QUARTERS}.issubset(
        {
            (int(row["target_fiscal_year"]), row["target_fiscal_quarter"])
            for _, row in df.iterrows()
        }
    )


def test_azure_reported_basis_is_not_replaced_in_phase4b2():
    assert ALLOWED_CLOUD_FEATURES["msft_azure_growth_reported"]["growth_basis"] == "reported"
    assert "constant" not in ALLOWED_CLOUD_FEATURES["msft_azure_growth_reported"]["growth_basis"]


def test_aws_growth_remains_yoy_in_phase4b2():
    assert ALLOWED_CLOUD_FEATURES["amzn_aws_growth"]["comparison_basis"] == "yoy"


def test_cloud_growth_published_after_forecast_is_excluded_in_phase4b2():
    forecast = pd.DataFrame(
        [
                {
                    "target_fiscal_year": 2024,
                    "target_fiscal_quarter": "Q1",
                    "target_period_end": "2023-04-30",
                    "forecast_as_of_date": "2023-02-22T00:00:00+00:00",
                }
        ]
    )
    lineage = pd.DataFrame(
        [
            {
                    "feature_name": "amzn_aws_growth",
                    "ticker": "AMZN",
                    "source_company": "AMZN",
                    "metric_name": "aws_growth",
                    "metric_value": 0.2,
                    "metric_unit": "growth_rate_decimal",
                    "growth_basis": "reported",
                    "comparison_basis": "yoy",
                    "source_period": "FY2023 Q4",
                    "published_at": "2023-02-23T00:00:00+00:00",
                    "data_status": "validated",
                    "comparability_status": "comparable",
                    "source_document": "EX-99.1",
                    "source_url": "https://www.sec.gov/example",
                    "source_snapshot": "snapshot.json",
                    "exact_source_text": "AWS sales increased 20% year-over-year.",
            }
        ]
    )

    features, cloud_lineage = build_cloud_growth_features(
        forecast_df=forecast,
        text_lineage_df=lineage,
    )

    assert pd.isna(features.loc[0, "amzn_aws_growth"])
    assert "published_after_forecast_as_of" in set(cloud_lineage["exclusion_reason"])


def test_phase4b2_missing_cloud_growth_is_not_filled():
    forecast = pd.DataFrame(
        [
                {
                    "target_fiscal_year": 2024,
                    "target_fiscal_quarter": "Q1",
                    "target_period_end": "2023-04-30",
                    "forecast_as_of_date": "2023-02-22T00:00:00+00:00",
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

    assert pd.isna(features.loc[0, "msft_azure_growth_reported"])
    assert pd.isna(features.loc[0, "amzn_aws_growth"])


def test_phase4b2_default_pytest_does_not_use_network(monkeypatch):
    def fail_network(*_args, **_kwargs):
        raise AssertionError("default pytest must not use network")

    monkeypatch.setattr("requests.sessions.Session.request", fail_network)
    existing_df = pd.read_csv(ROOT / "data/processed/nvda_guidance_actuals.csv")

    extended_df, review_df, added_df = backfill_guidance_actuals_from_sec_snapshots(
        existing_df=existing_df,
        snapshot_dir=ROOT / "data/snapshots",
    )

    assert len(extended_df) == len(existing_df)
    assert len(review_df) >= 0
    assert len(added_df) == 6


def test_phase4b2_does_not_execute_ridge():
    source = inspect.getsource(build_phase4b2_sec_backfill)

    assert "run_phase4a_experiment" not in source
    assert "run_extended_experiment_if_ready" not in source
    assert "Ridge(" not in source


def test_phase4b2_does_not_save_production_model():
    source = inspect.getsource(build_phase4b2_sec_backfill)

    assert "joblib" not in source
    assert "pickle" not in source
    assert not list((ROOT / "data/processed").glob("*phase4b2*.joblib"))
    assert not list((ROOT / "data/processed").glob("*phase4b2*.pkl"))


def test_phase4b2_reports_do_not_contain_trading_advice():
    text = (
        (ROOT / "docs/phase4b2_sec_backfill_report.md").read_text(encoding="utf-8")
        + inspect.getsource(download_nvda_historical_sec_documents)
    )

    assert "买入" not in text
    assert "卖出" not in text
    assert "call option" not in text.lower()
    assert "put option" not in text.lower()
