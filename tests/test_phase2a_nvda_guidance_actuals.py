from __future__ import annotations

import json
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest

from src.data_availability import filter_snapshots_as_of
from src.data_models import SourceSnapshotRecord
from src.datasets.nvda_guidance_actuals import determine_actual_availability
from src.extraction.nvda_actual_revenue_extractor import extract_actual_revenue
from src.extraction.nvda_guidance_extractor import (
    extract_guidance_from_release,
    next_nvidia_fiscal_period,
    parse_revenue_guidance_text,
    target_period_end,
)
from src.validation.guidance_actual_validation import validate_guidance_actuals


FIXTURE_DIR = Path(__file__).parent / "fixtures" / "nvda_guidance"
DATASET_PATH = Path("data/processed/nvda_guidance_actuals.csv")


def _companyfacts_fixture():
    return json.loads(
        (FIXTURE_DIR / "companyfacts_revenue_fixture.json").read_text(encoding="utf-8")
    )


def test_guidance_point_plus_minus_two_percent_converts_to_range():
    text = (FIXTURE_DIR / "point_plus_minus_guidance.txt").read_text(encoding="utf-8")

    guidance = parse_revenue_guidance_text(text)

    assert guidance.midpoint == Decimal("28.000")
    assert guidance.low == Decimal("27.440")
    assert guidance.high == Decimal("28.560")
    assert guidance.tolerance_pct == Decimal("0.02")
    assert guidance.extraction_method == "automatic_point_plus_minus_pct"


def test_guidance_explicit_interval_computes_midpoint():
    text = (FIXTURE_DIR / "interval_guidance_sec_cfo_commentary.txt").read_text(
        encoding="utf-8"
    )

    guidance = parse_revenue_guidance_text(text)

    assert guidance.low == Decimal("0.900")
    assert guidance.midpoint == Decimal("0.915")
    assert guidance.high == Decimal("0.930")
    assert guidance.extraction_method == "automatic_range"


def test_guidance_point_plus_minus_absolute_amount_converts_to_range():
    guidance = parse_revenue_guidance_text(
        "Revenue is expected to be $10.0 billion, plus or minus $100 million."
    )

    assert guidance.low == Decimal("9.900")
    assert guidance.midpoint == Decimal("10.000")
    assert guidance.high == Decimal("10.100")
    assert guidance.extraction_method == "automatic_point_plus_minus_amount"


def test_guidance_maps_to_next_nvidia_fiscal_quarter():
    assert next_nvidia_fiscal_period(2025, "Q1") == (2025, "Q2")
    assert target_period_end(2025, "Q2") == date(2024, 7, 28)


def test_guidance_cross_calendar_year_mapping_from_q4_to_next_fy_q1():
    assert next_nvidia_fiscal_period(2025, "Q4") == (2026, "Q1")
    assert target_period_end(2026, "Q1") == date(2025, 4, 27)


def test_guidance_release_extractor_maps_target_period_from_real_text():
    html = """
    <html><head><title>NVIDIA Announces Financial Results for First Quarter Fiscal 2025</title></head>
    <body>
    May 22, 2024
    Outlook
    NVIDIA's outlook for the second quarter of fiscal 2025 is as follows:
    Revenue is expected to be $28.0 billion, plus or minus 2%.
    </body></html>
    """

    record = extract_guidance_from_release(
        html_text=html,
        source_url="https://investor.nvidia.com/example",
        source_document="FY2025 Q1 earnings release",
        source_snapshot="tests/fixtures/nvda_guidance/example.json",
    )

    assert record.guidance_issued_fiscal_year == 2025
    assert record.guidance_issued_fiscal_quarter == "Q1"
    assert record.target_fiscal_year == 2025
    assert record.target_fiscal_quarter == "Q2"
    assert record.target_period_end == date(2024, 7, 28)


def test_revenue_unit_standardization_to_billions():
    record = extract_actual_revenue(
        companyfacts=_companyfacts_fixture(),
        fiscal_year=2025,
        fiscal_quarter="Q2",
        source_url="https://data.sec.gov/api/xbrl/companyfacts/CIK0001045810.json",
        source_snapshot="tests/fixtures/nvda_guidance/companyfacts_revenue_fixture.json",
    )

    assert record.actual_revenue == Decimal("30.040")
    assert record.currency == "USD"
    assert record.unit == "billions"


def test_actual_extractor_does_not_use_ytd_as_quarter_revenue():
    record = extract_actual_revenue(
        companyfacts=_companyfacts_fixture(),
        fiscal_year=2025,
        fiscal_quarter="Q2",
        source_url="https://data.sec.gov/api/xbrl/companyfacts/CIK0001045810.json",
        source_snapshot="tests/fixtures/nvda_guidance/companyfacts_revenue_fixture.json",
    )

    assert record.actual_revenue == Decimal("30.040")
    assert record.actual_revenue != Decimal("56.084")
    assert record.accession_number == "0001045810-24-000264"


def test_actual_extractor_q4_uses_10k_annual_less_prior_quarters():
    record = extract_actual_revenue(
        companyfacts=_companyfacts_fixture(),
        fiscal_year=2025,
        fiscal_quarter="Q4",
        source_url="https://data.sec.gov/api/xbrl/companyfacts/CIK0001045810.json",
        source_snapshot="tests/fixtures/nvda_guidance/companyfacts_revenue_fixture.json",
    )

    assert record.actual_revenue == Decimal("39.331")
    assert record.sec_form == "10-K"
    assert record.extraction_method == "calculated_from_10k_annual_less_q1_q2_q3"
    assert "FY revenue 130.497 less Q1-Q3 26.044, 30.040, 35.082" in record.calculation_basis


def test_actual_extractor_duplicate_sec_facts_selects_earliest_filing():
    record = extract_actual_revenue(
        companyfacts=_companyfacts_fixture(),
        fiscal_year=2025,
        fiscal_quarter="Q1",
        source_url="https://data.sec.gov/api/xbrl/companyfacts/CIK0001045810.json",
        source_snapshot="tests/fixtures/nvda_guidance/companyfacts_revenue_fixture.json",
    )

    assert record.actual_revenue == Decimal("26.044")
    assert record.published_at == datetime(2024, 5, 29, tzinfo=timezone.utc)
    assert record.accession_number == "0001045810-24-000124"


def test_guidance_published_after_prediction_cutoff_is_filtered():
    record = SourceSnapshotRecord(
        source_url="https://investor.nvidia.com/example",
        source_name="NVIDIA guidance",
        source_type="company_ir",
        status="fetched",
        ticker="NVDA",
        retrieved_at=datetime(2024, 5, 22, tzinfo=timezone.utc),
        published_at=datetime(2024, 5, 22, tzinfo=timezone.utc),
        as_of_date=date(2024, 5, 21),
    )

    assert filter_snapshots_as_of([record], as_of_date=date(2024, 5, 21)) == []


def test_validation_fails_when_actual_available_is_not_after_own_guidance():
    df = pd.DataFrame(
        [
            {
                "target_fiscal_year": 2025,
                "target_fiscal_quarter": "Q2",
                "target_period_end": "2024-07-28",
                "guidance_published_at": "2024-08-28T00:00:00+00:00",
                "guidance_raw_text": "Revenue is expected to be $28.0 billion, plus or minus 2%.",
                "guidance_source_url": "https://investor.nvidia.com/example",
                "guidance_source_snapshot": "snapshot.json",
                "actual_revenue": 30.04,
                "actual_ir_published_at": "2024-08-28T00:00:00+00:00",
                "actual_ir_source_url": "https://investor.nvidia.com/example",
                "actual_ir_source_document": "FY2025 Q2 earnings release",
                "actual_ir_source_snapshot": "actual_ir_snapshot.json",
                "actual_sec_filed_at": "2024-08-30T00:00:00+00:00",
                "actual_available_at": "2024-08-28T00:00:00+00:00",
                "actual_available_source": "nvidia_ir",
                "actual_source_url": "https://data.sec.gov/example",
                "actual_source_snapshot": "companyfacts.json",
                "data_status": "validated",
            }
        ]
    )

    result = validate_guidance_actuals(df)

    assert not result.is_valid
    assert any("actual_available_at must be after guidance_published_at" in error for error in result.errors)


def test_actual_available_at_uses_ir_date_when_ir_precedes_sec_filing():
    ir_date = datetime(2023, 8, 23, tzinfo=timezone.utc)
    sec_date = datetime(2023, 8, 28, tzinfo=timezone.utc)

    available_at, source = determine_actual_availability(
        actual_ir_published_at=ir_date,
        actual_sec_filed_at=sec_date,
    )

    assert available_at == ir_date
    assert source == "nvidia_ir"


def test_later_sec_filing_date_does_not_change_actual_available_at():
    ir_date = datetime(2023, 8, 23, tzinfo=timezone.utc)
    original_sec_date = datetime(2023, 8, 28, tzinfo=timezone.utc)
    later_sec_date = datetime(2023, 9, 15, tzinfo=timezone.utc)

    original_available_at, original_source = determine_actual_availability(
        actual_ir_published_at=ir_date,
        actual_sec_filed_at=original_sec_date,
    )
    mutated_available_at, mutated_source = determine_actual_availability(
        actual_ir_published_at=ir_date,
        actual_sec_filed_at=later_sec_date,
    )

    assert mutated_available_at == original_available_at
    assert mutated_source == original_source == "nvidia_ir"


def test_dataset_has_unique_target_fiscal_quarters():
    df = pd.read_csv(DATASET_PATH)

    assert not df.duplicated(["target_fiscal_year", "target_fiscal_quarter"]).any()
    assert len(df) >= 12


def test_dataset_actual_availability_fields_are_traceable_to_official_sources():
    df = pd.read_csv(DATASET_PATH)
    required_columns = [
        "actual_ir_published_at",
        "actual_ir_source_url",
        "actual_ir_source_document",
        "actual_ir_source_snapshot",
        "actual_sec_filed_at",
        "actual_available_at",
        "actual_available_source",
    ]

    assert "actual_published_at" not in df.columns
    assert all(column in df.columns for column in required_columns)
    assert not df[required_columns].isna().any().any()
    assert len(df) >= 12
    assert df["actual_ir_source_url"].str.startswith(
        ("https://investor.nvidia.com/", "https://www.sec.gov/")
    ).all()
    assert df["actual_ir_source_snapshot"].map(lambda value: Path(value).exists()).all()


def test_dataset_actual_available_at_is_earliest_official_date():
    df = pd.read_csv(DATASET_PATH)
    ir_dates = pd.to_datetime(df["actual_ir_published_at"], utc=True)
    sec_dates = pd.to_datetime(df["actual_sec_filed_at"], utc=True)
    available_dates = pd.to_datetime(df["actual_available_at"], utc=True)

    assert (available_dates == pd.concat([ir_dates, sec_dates], axis=1).min(axis=1)).all()
    assert set(df["actual_available_source"]) == {"nvidia_ir"}


def test_actual_revenue_remains_sec_precise_value_after_date_migration():
    df = pd.read_csv(DATASET_PATH)
    row = df.loc[
        (df["target_fiscal_year"] == 2024)
        & (df["target_fiscal_quarter"] == "Q2")
    ].iloc[0]

    assert row["actual_revenue"] == pytest.approx(13.507)
    assert row["actual_source_document"] == "SEC companyfacts"
    assert row["actual_source_url"] == "https://data.sec.gov/api/xbrl/companyfacts/CIK0001045810.json"
    assert row["actual_sec_filed_at"] == "2023-08-28T00:00:00+00:00"
    assert row["actual_ir_published_at"] == "2023-08-23T00:00:00+00:00"
    assert row["actual_available_at"] == "2023-08-23T00:00:00+00:00"


def test_validation_fails_when_source_or_raw_text_is_missing():
    df = pd.read_csv(DATASET_PATH).head(1).copy()
    df.loc[df.index[0], "guidance_raw_text"] = ""

    result = validate_guidance_actuals(df)

    assert not result.is_valid
    assert any("guidance_raw_text" in error for error in result.errors)


def test_unparseable_guidance_goes_to_manual_review_without_zero_fill():
    text = (FIXTURE_DIR / "unparseable_guidance.txt").read_text(encoding="utf-8")

    guidance = parse_revenue_guidance_text(text)

    assert guidance.extraction_method == "manual_review"
    assert guidance.review_status == "needs_review"
    assert guidance.low is None
    assert guidance.midpoint is None
    assert guidance.high is None


def test_default_pytest_path_uses_existing_files_without_network(monkeypatch):
    def fail_network(*_args, **_kwargs):
        raise AssertionError("network should not be used in default pytest")

    monkeypatch.setattr("requests.sessions.Session.request", fail_network)

    df = pd.read_csv(DATASET_PATH)
    result = validate_guidance_actuals(df)

    assert result.is_valid


def test_dataset_contains_no_fictional_test_rows():
    df = pd.read_csv(DATASET_PATH)

    assert set(df["data_status"]) == {"validated"}
    assert not df.astype(str).apply(lambda column: column.str.contains("fictional|test row", case=False)).any().any()
