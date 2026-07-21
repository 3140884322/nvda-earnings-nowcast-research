from datetime import date
import json
from pathlib import Path

import pytest

from src.data_sources.sec_edgar import (
    DataUnavailableError,
    SecEdgarClient,
    normalize_cik,
    parse_recent_filings,
    standardize_company_facts,
)


FIXTURE_DIR = Path(__file__).parent / "fixtures" / "sec"


def _minimal_companyfacts():
    return {
        "cik": 123456,
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {
                                "start": "2026-01-01",
                                "end": "2026-03-31",
                                "val": 1,
                                "accn": "0000123456-26-000001",
                                "fy": 2026,
                                "fp": "Q1",
                                "form": "10-Q",
                                "filed": "2026-04-15",
                                "frame": "CY2026Q1",
                            },
                            {
                                "start": "2026-04-01",
                                "end": "2026-06-30",
                                "val": 2,
                                "accn": "0000123456-26-000002",
                                "fy": 2026,
                                "fp": "Q2",
                                "form": "10-Q",
                                "filed": "2026-08-01",
                                "frame": "CY2026Q2",
                            },
                        ]
                    }
                }
            }
        },
    }


def test_normalize_cik():
    assert normalize_cik("1045810") == "0001045810"


def test_sec_user_agent_requires_contact_email():
    with pytest.raises(ValueError):
        SecEdgarClient(user_agent="nvda-nowcast", request_interval_seconds=0)

    user_agent = "nvda-nowcast research" + chr(64) + "example.invalid"
    client = SecEdgarClient(
        user_agent=user_agent,
        request_interval_seconds=0,
    )
    assert client.session.headers["User-Agent"] == user_agent


def test_sec_field_standardization_without_defaults():
    result = standardize_company_facts(
        _minimal_companyfacts(),
        ticker="TEST",
        field_map={
            "total_revenue": ["Revenues"],
            "capital_expenditures": ["PaymentsToAcquirePropertyPlantAndEquipment"],
        },
    )

    assert len(result.rows) == 2
    assert result.rows[0].field_name == "total_revenue"
    assert result.rows[0].currency == "USD"
    assert result.rows[0].unit == "USD"
    assert result.rows[0].period_start == date(2026, 1, 1)
    assert result.rows[0].period_end == date(2026, 3, 31)
    assert result.missing_fields == ["capital_expenditures"]


def test_sec_standardization_filters_by_filing_date():
    result = standardize_company_facts(
        _minimal_companyfacts(),
        ticker="TEST",
        field_map={"total_revenue": ["Revenues"]},
        as_of_date=date(2026, 4, 30),
    )

    assert len(result.rows) == 1
    assert result.rows[0].published_at == date(2026, 4, 15)


def test_offline_sec_submissions_fixture_parses_company_and_recent_filings():
    submissions = json.loads(
        (FIXTURE_DIR / "nvda_submissions_minimal.json").read_text(encoding="utf-8")
    )

    filings = parse_recent_filings(
        submissions,
        ticker="NVDA",
        forms=("8-K", "10-Q", "10-K"),
    )

    assert submissions["cik"] == "0001045810"
    assert submissions["name"] == "NVIDIA CORP"
    assert submissions["filings"]["recent"]["form"] == ["8-K", "10-Q", "10-K"]
    assert [filing.form for filing in filings] == ["8-K", "10-Q", "10-K"]
    assert filings[0].accession_number == "0001045810-26-000060"
    assert filings[0].filing_date == date(2026, 7, 2)
    assert filings[0].report_date == date(2026, 6, 28)
    assert filings[1].primary_document == "nvda-20260426.htm"


def test_offline_sec_companyfacts_fixture_parses_revenue_history():
    companyfacts = json.loads(
        (FIXTURE_DIR / "nvda_companyfacts_minimal.json").read_text(encoding="utf-8")
    )

    result = standardize_company_facts(
        companyfacts,
        ticker="NVDA",
        field_map={"total_revenue": ["Revenues"]},
    )

    assert companyfacts["cik"] == 1045810
    assert companyfacts["entityName"] == "NVIDIA CORP"
    assert len(result.rows) >= 4
    latest = result.rows[-1]
    assert latest.cik == "0001045810"
    assert latest.fiscal_year == 2027
    assert latest.fiscal_quarter == "Q1"
    assert latest.form == "10-Q"
    assert latest.published_at == date(2026, 5, 20)
    assert latest.period_start == date(2026, 1, 26)
    assert latest.period_end == date(2026, 4, 26)
    assert latest.raw_value == 81615000000
    assert latest.unit == "USD"
    assert latest.currency == "USD"


def test_offline_sec_companyfacts_missing_required_field_raises():
    companyfacts = json.loads(
        (FIXTURE_DIR / "nvda_companyfacts_minimal.json").read_text(encoding="utf-8")
    )

    with pytest.raises(DataUnavailableError, match="Missing SEC fact fields"):
        standardize_company_facts(
            companyfacts,
            ticker="NVDA",
            field_map={"missing_metric": ["DefinitelyMissingConcept"]},
            raise_on_missing=True,
        )
