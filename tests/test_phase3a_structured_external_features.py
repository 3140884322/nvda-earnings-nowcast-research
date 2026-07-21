from __future__ import annotations

import inspect
import json
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest

from scripts import build_nvda_external_features
from src.config import load_project_config
from src.datasets.hyperscaler_capex import build_hyperscaler_capex_dataframe
from src.datasets.negative_q4_capex_audit import build_negative_q4_capex_audit
from src.datasets.tsmc_official_monthly import (
    build_tsmc_official_monthly_dataframe,
    parse_tsmc_calendar_monthly_sales_dates,
)
from src.extraction import hyperscaler_capex_extractor
from src.extraction.capex_guidance_extractor import (
    parse_qualitative_capex_guidance_revision,
    parse_quantitative_capex_guidance_revision,
)
from src.extraction.cloud_growth_extractor import extract_cloud_growth_signal
from src.extraction.hyperscaler_capex_extractor import extract_quarterly_capex
from src.features import structured_external_feature_builder
from src.features.structured_external_feature_builder import (
    build_structured_external_features,
    load_tsmc_records_from_snapshots,
)
from src.validation.external_feature_validation import validate_external_features


FIXTURE_DIR = Path(__file__).parent / "fixtures" / "phase3a"


def _companyfacts_fixture():
    return json.loads((FIXTURE_DIR / "companyfacts_capex_fixture.json").read_text())


def _capex_records(company: str = "META"):
    return extract_quarterly_capex(
        companyfacts=_companyfacts_fixture(),
        company=company,
        source_url="https://data.sec.gov/api/xbrl/companyfacts/CIK0001326801.json",
        source_snapshot="tests/fixtures/phase3a/companyfacts_capex_fixture.json",
    )


def _capex_records_for_ticker(ticker: str):
    return [replace(record, company=ticker) for record in _capex_records()]


def _record(records, fiscal_year: int, fiscal_quarter: str):
    return next(
        record
        for record in records
        if record.fiscal_year == fiscal_year and record.fiscal_quarter == fiscal_quarter
    )


def _forecast_df(*dates: str) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "target_fiscal_year": 2027,
                "target_fiscal_quarter": f"Q{index + 1}",
                "target_period_end": f"2026-0{index + 1}-26",
                "forecast_as_of_date": f"{date_text}T00:00:00+00:00",
            }
            for index, date_text in enumerate(dates)
        ]
    )


def _copy_records_for_companies(records):
    return {
        ticker: [replace(record, company=ticker) for record in records]
        for ticker in ["MSFT", "GOOGL", "AMZN", "META"]
    }


def _sec_row(
    *,
    fy: int,
    fp: str,
    start: str,
    end: str,
    filed: str,
    form: str,
    val: int,
    accn: str,
    frame: str | None = None,
) -> dict[str, object]:
    row: dict[str, object] = {
        "fy": fy,
        "fp": fp,
        "start": start,
        "end": end,
        "filed": filed,
        "form": form,
        "val": val,
        "accn": accn,
    }
    if frame:
        row["frame"] = frame
    return row


def _companyfacts_from_concepts(concepts: dict[str, list[dict[str, object]]]):
    return {
        "facts": {
            "us-gaap": {
                concept: {
                    "label": concept,
                    "units": {"USD": rows},
                }
                for concept, rows in concepts.items()
            }
        }
    }


def _negative_q4_companyfacts():
    concept = "PaymentsToAcquireProductiveAssets"
    return _companyfacts_from_concepts(
        {
            concept: [
                _sec_row(
                    fy=2025,
                    fp="Q1",
                    start="2025-01-01",
                    end="2025-03-31",
                    filed="2025-04-25",
                    form="10-Q",
                    val=40_000_000_000,
                    accn="q1",
                    frame="CY2025Q1",
                ),
                _sec_row(
                    fy=2025,
                    fp="Q2",
                    start="2025-04-01",
                    end="2025-06-30",
                    filed="2025-07-25",
                    form="10-Q",
                    val=40_000_000_000,
                    accn="q2",
                    frame="CY2025Q2",
                ),
                _sec_row(
                    fy=2025,
                    fp="Q3",
                    start="2025-07-01",
                    end="2025-09-30",
                    filed="2025-10-25",
                    form="10-Q",
                    val=40_000_000_000,
                    accn="q3",
                    frame="CY2025Q3",
                ),
                _sec_row(
                    fy=2025,
                    fp="FY",
                    start="2025-01-01",
                    end="2025-12-31",
                    filed="2026-02-25",
                    form="10-K",
                    val=100_000_000_000,
                    accn="fy",
                    frame="CY2025",
                ),
            ]
        }
    )


def test_q2_ytd_less_q1_gets_single_quarter_capex():
    records = _capex_records()

    q2 = _record(records, 2025, "Q2")

    assert q2.normalized_value == Decimal("0.977")
    assert q2.calculation_method == "q2_ytd_less_q1"


def test_q3_ytd_less_first_half_gets_single_quarter_capex():
    records = _capex_records()

    q3 = _record(records, 2025, "Q3")

    assert q3.normalized_value == Decimal("0.813")
    assert q3.calculation_method == "q3_ytd_less_q2_ytd"


def test_q4_annual_less_q1_q2_q3_is_correct():
    records = _capex_records()

    q4 = _record(records, 2025, "Q4")

    assert q4.normalized_value == Decimal("1.077")
    assert q4.calculation_method == "fy_less_q1_q2_q3"


def test_ytd_value_is_not_used_as_single_quarter_capex():
    records = _capex_records()

    q2 = _record(records, 2025, "Q2")

    assert q2.normalized_value != Decimal("1.346")
    assert "Q2 YTD 1.346 less Q1 0.369" in q2.calculation_basis


def test_capex_concept_alias_mapping_selects_supported_alias():
    records = _capex_records()

    q1 = _record(records, 2025, "Q1")

    assert q1.sec_concept == "PaymentsToAcquireProductiveAssets"


def test_capex_unit_and_currency_standardization():
    records = _capex_records()
    q1 = _record(records, 2025, "Q1")

    assert q1.currency == "USD"
    assert q1.unit == "billions"
    assert q1.normalized_value == Decimal("0.369")


def test_companyfacts_fixture_can_build_capex_production_rows():
    records = _capex_records()
    df = build_hyperscaler_capex_dataframe({"META": records})

    assert not df.empty
    assert {
        "company",
        "ticker",
        "published_at",
        "sec_filed_at",
        "available_at",
        "raw_value",
        "normalized_value",
        "sec_concept",
        "source_snapshot",
        "data_status",
    }.issubset(df.columns)
    assert set(df["ticker"]) == {"META"}
    assert set(df["data_status"]) == {"validated"}


def test_each_hyperscaler_uses_supported_capex_concept_fixture():
    records = _capex_records()
    by_company = _copy_records_for_companies(records)

    for ticker, company_records in by_company.items():
        assert ticker in {"MSFT", "GOOGL", "AMZN", "META"}
        assert _record(company_records, 2025, "Q1").sec_concept in {
            "PaymentsToAcquirePropertyPlantAndEquipment",
            "PaymentsToAcquireProductiveAssets",
            "PaymentsToAcquirePropertyAndEquipment",
        }


def test_missing_company_capex_is_not_filled_with_zero():
    feature_df, lineage_df = build_structured_external_features(
        forecast_df=_forecast_df("2026-03-01"),
        capex_records_by_company={"MSFT": [], "GOOGL": [], "AMZN": [], "META": []},
        tsmc_records=[],
    )

    assert pd.isna(feature_df.loc[0, "msft_capex"])
    assert feature_df.loc[0, "hyperscalers_available_count"] == 0
    assert pd.isna(feature_df.loc[0, "aggregate_hyperscaler_capex"])
    assert pd.isna(feature_df.loc[0, "partial_hyperscaler_capex"])
    assert feature_df.loc[0, "schema_status"] == "validated"
    assert feature_df.loc[0, "coverage_status"] == "unavailable"
    assert "no_validated_source_available" in set(lineage_df["exclusion_reason"])


def test_aggregate_capex_requires_available_count_four():
    records = _capex_records()
    feature_df, _lineage_df = build_structured_external_features(
        forecast_df=_forecast_df("2026-03-01"),
        capex_records_by_company=_copy_records_for_companies(records),
        tsmc_records=[],
    )

    assert feature_df.loc[0, "hyperscalers_available_count"] == 4
    assert feature_df.loc[0, "aggregate_hyperscaler_capex"] == pytest.approx(4.308)
    assert feature_df.loc[0, "partial_hyperscaler_capex"] == pytest.approx(4.308)
    assert feature_df.loc[0, "coverage_status"] == "complete"


def test_capex_lineage_preserves_source_and_value_metadata():
    records = _capex_records_for_ticker("MSFT")
    _feature_df, lineage_df = build_structured_external_features(
        forecast_df=_forecast_df("2025-11-01"),
        capex_records_by_company={"MSFT": records, "GOOGL": [], "AMZN": [], "META": []},
        tsmc_records=[],
    )

    included = lineage_df.loc[
        (lineage_df["feature_name"] == "msft_capex") & lineage_df["included"]
    ].iloc[0]
    assert included["metric_name"] == "capex_cashflow_ppe_purchase"
    assert included["source_document"] == "SEC companyfacts"
    assert included["source_url"].startswith("https://data.sec.gov/")
    assert included["currency"] == "USD"
    assert included["unit"] == "billions"
    assert included["raw_value"]
    assert included["normalized_value"]
    assert included["extraction_method"] == "sec_companyfacts"


def test_published_after_forecast_as_of_is_excluded():
    records = _capex_records_for_ticker("MSFT")
    feature_df, lineage_df = build_structured_external_features(
        forecast_df=_forecast_df("2025-11-01"),
        capex_records_by_company={"MSFT": records, "GOOGL": [], "AMZN": [], "META": []},
        tsmc_records=[],
    )

    assert feature_df.loc[0, "msft_capex"] == pytest.approx(0.813)
    assert "published_after_forecast_as_of" in set(lineage_df["exclusion_reason"])


def test_modifying_future_capex_data_does_not_change_historical_feature():
    records = _capex_records_for_ticker("MSFT")
    base_features, _ = build_structured_external_features(
        forecast_df=_forecast_df("2025-11-01"),
        capex_records_by_company={"MSFT": records, "GOOGL": [], "AMZN": [], "META": []},
        tsmc_records=[],
    )
    mutated = list(records)
    future = _record(records, 2026, "Q4")
    mutated.append(replace(future, normalized_value=Decimal("999.000")))

    mutated_features, _ = build_structured_external_features(
        forecast_df=_forecast_df("2025-11-01"),
        capex_records_by_company={"MSFT": mutated, "GOOGL": [], "AMZN": [], "META": []},
        tsmc_records=[],
    )

    assert mutated_features.loc[0, "msft_capex"] == base_features.loc[0, "msft_capex"]


def test_tsmc_uses_only_months_published_by_forecast_as_of(tmp_path):
    snapshot = tmp_path / "20260720T000000_TSM_tsmc_monthly_revenue_raw_fixture.json"
    snapshot.write_text((FIXTURE_DIR / "tsmc_monthly_fixture.json").read_text())
    tsmc_records = load_tsmc_records_from_snapshots(tmp_path)

    feature_df, lineage_df = build_structured_external_features(
        forecast_df=_forecast_df("2026-04-15"),
        capex_records_by_company={"MSFT": [], "GOOGL": [], "AMZN": [], "META": []},
        tsmc_records=tsmc_records,
    )

    assert feature_df.loc[0, "tsmc_months_available"] == 3
    assert feature_df.loc[0, "tsmc_latest_month_revenue_yoy"] == pytest.approx(0.452)
    assert "published_after_forecast_as_of" in set(lineage_df["exclusion_reason"])


def test_tsmc_rows_without_row_published_at_are_unavailable(tmp_path):
    raw_snapshot = json.loads((FIXTURE_DIR / "tsmc_monthly_fixture.json").read_text())
    raw_snapshot["record"]["published_at"] = "2026-07-20T00:00:00Z"
    for row in raw_snapshot["payload"]["parsed_rows"]:
        row.pop("published_at", None)
    snapshot = tmp_path / "20260720T000000_TSM_tsmc_monthly_revenue_raw_fixture.json"
    snapshot.write_text(json.dumps(raw_snapshot))

    tsmc_records = load_tsmc_records_from_snapshots(tmp_path)

    assert tsmc_records == []


def test_tsmc_official_calendar_parser_extracts_monthly_sales_date():
    dates = parse_tsmc_calendar_monthly_sales_dates(
        "February 10, 2026 (Tue) TSMC Monthly Sales - January 2026"
    )

    assert dates[datetime(2026, 1, 1).date()] == datetime(2026, 2, 10).date()


def test_tsmc_official_published_at_does_not_use_retrieved_at(tmp_path):
    monthly_snapshot = json.loads((FIXTURE_DIR / "tsmc_monthly_fixture.json").read_text())
    monthly_snapshot["record"]["retrieved_at"] = "2099-01-01T00:00:00Z"
    for row in monthly_snapshot["payload"]["parsed_rows"]:
        row.pop("published_at", None)
    monthly_path = tmp_path / "20260720T000000_TSM_tsmc_monthly_revenue_raw_fixture.json"
    monthly_path.write_text(json.dumps(monthly_snapshot))

    calendar_path = (
        tmp_path
        / "20260720T000001_TSM_tsmc_monthly_revenue_financial_calendar_fixture.json"
    )
    calendar_path.write_text(
        json.dumps(
            {
                "record": {
                    "source_url": "https://investor.tsmc.com/english/financial-calendar",
                    "retrieved_at": "2099-01-01T00:00:00Z",
                },
                "payload": {
                    "text": "February 10, 2026 (Tue) TSMC Monthly Sales - January 2026"
                },
            }
        )
    )

    df = build_tsmc_official_monthly_dataframe(tmp_path)
    jan = df.loc[df["month"] == "2026-01-01"].iloc[0]

    assert jan["official_published_at"].startswith("2026-02-10")
    assert not jan["official_published_at"].startswith("2099-01-01")
    assert jan["data_status"] == "validated"


def test_tsmc_lineage_preserves_monthly_source_metadata(tmp_path):
    snapshot = tmp_path / "20260720T000000_TSM_tsmc_monthly_revenue_raw_fixture.json"
    snapshot.write_text((FIXTURE_DIR / "tsmc_monthly_fixture.json").read_text())
    tsmc_records = load_tsmc_records_from_snapshots(tmp_path)

    _feature_df, lineage_df = build_structured_external_features(
        forecast_df=_forecast_df("2026-04-15"),
        capex_records_by_company={"MSFT": [], "GOOGL": [], "AMZN": [], "META": []},
        tsmc_records=tsmc_records,
    )

    included = lineage_df.loc[
        (lineage_df["feature_name"] == "tsmc_latest_month_revenue_yoy")
        & lineage_df["included"]
    ].iloc[0]
    assert included["metric_name"] == "tsmc_monthly_revenue_yoy"
    assert included["period_start"] == "2026-03-01"
    assert included["period_end"] == "2026-03-31"
    assert included["source_document"] == "TSMC official monthly revenue page"
    assert included["currency"] == "TWD"
    assert included["unit"] == "revenue_millions_yoy_decimal"
    assert float(included["normalized_value"]) == pytest.approx(0.452)


def test_tsmc_three_month_momentum_formula(tmp_path):
    snapshot = tmp_path / "20260720T000000_TSM_tsmc_monthly_revenue_raw_fixture.json"
    snapshot.write_text((FIXTURE_DIR / "tsmc_monthly_fixture.json").read_text())
    tsmc_records = load_tsmc_records_from_snapshots(tmp_path)

    feature_df, _ = build_structured_external_features(
        forecast_df=_forecast_df("2026-07-20"),
        capex_records_by_company={"MSFT": [], "GOOGL": [], "AMZN": [], "META": []},
        tsmc_records=tsmc_records,
    )

    latest_three = (0.175 + 0.301 + 0.679) / 3
    previous_three = (0.368 + 0.222 + 0.452) / 3
    assert feature_df.loc[0, "tsmc_three_month_average_yoy"] == pytest.approx(latest_three)
    assert feature_df.loc[0, "tsmc_three_month_momentum"] == pytest.approx(
        latest_three - previous_three
    )


def test_cloud_growth_keeps_reported_or_constant_currency_basis():
    signal = extract_cloud_growth_signal(
        company="MSFT",
        text="Microsoft Cloud revenue was $42.4 billion, up 20% and 21% in constant currency.",
        source_document="official earnings release",
        source_snapshot="tests/fixtures/phase3a/cloud.txt",
        published_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )

    assert signal is not None
    assert signal.growth_rate == Decimal("0.20")
    assert signal.growth_basis == "constant_currency"
    assert signal.comparison_period == "year_over_year"


def test_quantitative_capex_guidance_revision_parses_percent_change():
    revision = parse_quantitative_capex_guidance_revision(
        company="META",
        guidance_period="FY2026",
        previous_text="Capital expenditures are expected to be between $30 billion and $32 billion.",
        new_text="Capital expenditures are expected to be between $38 billion and $40 billion.",
        published_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        source_document="official earnings release",
        source_snapshot="tests/fixtures/phase3a/capex_guidance.txt",
    )

    assert revision.guidance_direction == "raised"
    assert revision.guidance_revision_pct == pytest.approx(Decimal("0.2580645161"))


def test_qualitative_capex_guidance_is_not_converted_to_precise_percentage():
    revision = parse_qualitative_capex_guidance_revision(
        company="META",
        guidance_period="FY2026",
        text="We expect infrastructure investment to accelerate.",
        published_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        source_document="official earnings release",
        source_snapshot="tests/fixtures/phase3a/capex_guidance.txt",
    )

    assert revision is not None
    assert revision.review_status == "qualitative_revision"
    assert revision.guidance_revision_pct is None


def test_external_feature_table_requires_unique_target_quarters():
    feature_df, lineage_df = build_structured_external_features(
        forecast_df=_forecast_df("2026-03-01", "2026-04-01"),
        capex_records_by_company={"MSFT": [], "GOOGL": [], "AMZN": [], "META": []},
        tsmc_records=[],
    )
    feature_df.loc[1, "target_fiscal_quarter"] = feature_df.loc[0, "target_fiscal_quarter"]

    result = validate_external_features(feature_df, lineage_df)

    assert not result.is_valid
    assert any("unique" in error for error in result.errors)


def test_conflict_or_unavailable_records_do_not_enter_aggregation():
    records = _capex_records()
    by_company = _copy_records_for_companies(records)
    by_company["META"] = [
        replace(record, data_status="conflict") for record in by_company["META"]
    ]

    feature_df, _ = build_structured_external_features(
        forecast_df=_forecast_df("2026-03-01"),
        capex_records_by_company=by_company,
        tsmc_records=[],
    )

    assert feature_df.loc[0, "hyperscalers_available_count"] == 3
    assert pd.isna(feature_df.loc[0, "aggregate_hyperscaler_capex"])
    assert feature_df.loc[0, "partial_hyperscaler_capex"] > 0
    assert feature_df.loc[0, "coverage_status"] == "partial"


def test_negative_q4_difference_is_review_not_validated():
    records = extract_quarterly_capex(
        companyfacts=_negative_q4_companyfacts(),
        company="META",
        source_url="https://data.sec.gov/api/xbrl/companyfacts/CIK0001326801.json",
        source_snapshot="tests/fixtures/phase3a/negative_q4.json",
    )

    q4 = _record(records, 2025, "Q4")

    assert q4.normalized_value == Decimal("-20.000")
    assert q4.data_status == "review"
    assert "Negative derived Q4 CapEx" in q4.validation_notes


def test_review_negative_q4_does_not_enter_aggregate():
    records = extract_quarterly_capex(
        companyfacts=_negative_q4_companyfacts(),
        company="META",
        source_url="https://data.sec.gov/api/xbrl/companyfacts/CIK0001326801.json",
        source_snapshot="tests/fixtures/phase3a/negative_q4.json",
    )
    q4_review = replace(_record(records, 2025, "Q4"), company="MSFT")

    feature_df, lineage_df = build_structured_external_features(
        forecast_df=_forecast_df("2026-03-01"),
        capex_records_by_company={"MSFT": [q4_review], "GOOGL": [], "AMZN": [], "META": []},
        tsmc_records=[],
    )

    assert pd.isna(feature_df.loc[0, "msft_capex"])
    assert feature_df.loc[0, "hyperscalers_available_count"] == 0
    assert pd.isna(feature_df.loc[0, "aggregate_hyperscaler_capex"])
    assert pd.isna(feature_df.loc[0, "partial_hyperscaler_capex"])
    assert "review_source_excluded" in set(lineage_df["exclusion_reason"])


def test_capex_extractor_does_not_use_abs_or_clip_for_negative_q4():
    source = inspect.getsource(hyperscaler_capex_extractor)

    assert "abs(" not in source
    assert "clip(" not in source
    assert ".clip(" not in source


def test_concept_mismatch_negative_audit_is_classified(tmp_path):
    annual_concept = "PaymentsToAcquirePropertyPlantAndEquipment"
    quarter_concept = "PaymentsToAcquireProductiveAssets"
    snapshot = {
        "record": {
            "source_url": "https://data.sec.gov/api/xbrl/companyfacts/CIK0001326801.json",
            "retrieved_at": "2026-07-20T00:00:00+00:00",
        },
        "payload": _companyfacts_from_concepts(
            {
                annual_concept: [
                    _sec_row(
                        fy=2025,
                        fp="FY",
                        start="2025-01-01",
                        end="2025-12-31",
                        filed="2026-02-25",
                        form="10-K",
                        val=100_000_000_000,
                        accn="fy",
                        frame="CY2025",
                    )
                ],
                quarter_concept: [
                    _sec_row(
                        fy=2025,
                        fp="Q1",
                        start="2025-01-01",
                        end="2025-03-31",
                        filed="2025-04-25",
                        form="10-Q",
                        val=40_000_000_000,
                        accn="q1",
                    ),
                    _sec_row(
                        fy=2025,
                        fp="Q2",
                        start="2025-04-01",
                        end="2025-06-30",
                        filed="2025-07-25",
                        form="10-Q",
                        val=40_000_000_000,
                        accn="q2",
                    ),
                    _sec_row(
                        fy=2025,
                        fp="Q3",
                        start="2025-07-01",
                        end="2025-09-30",
                        filed="2025-10-25",
                        form="10-Q",
                        val=40_000_000_000,
                        accn="q3",
                    ),
                ],
            }
        ),
    }
    path = tmp_path / "20260720T000000_META_sec_edgar_companyfacts.json"
    path.write_text(json.dumps(snapshot))

    audit_df = build_negative_q4_capex_audit(tmp_path)

    assert len(audit_df) == 1
    assert audit_df.loc[0, "root_cause"] == "concept_mismatch"
    assert audit_df.loc[0, "audit_status"] == "root_cause_identified"


def test_restated_fact_selection_uses_latest_before_annual_filing():
    concept = "PaymentsToAcquireProductiveAssets"
    records = extract_quarterly_capex(
        companyfacts=_companyfacts_from_concepts(
            {
                concept: [
                    _sec_row(
                        fy=2025,
                        fp="Q1",
                        start="2025-01-01",
                        end="2025-03-31",
                        filed="2025-04-25",
                        form="10-Q",
                        val=40_000_000_000,
                        accn="q1-original",
                    ),
                    _sec_row(
                        fy=2025,
                        fp="Q1",
                        start="2025-01-01",
                        end="2025-03-31",
                        filed="2026-01-15",
                        form="10-K",
                        val=30_000_000_000,
                        accn="q1-restated",
                    ),
                    _sec_row(
                        fy=2025,
                        fp="Q2",
                        start="2025-04-01",
                        end="2025-06-30",
                        filed="2025-07-25",
                        form="10-Q",
                        val=30_000_000_000,
                        accn="q2",
                    ),
                    _sec_row(
                        fy=2025,
                        fp="Q3",
                        start="2025-07-01",
                        end="2025-09-30",
                        filed="2025-10-25",
                        form="10-Q",
                        val=30_000_000_000,
                        accn="q3",
                    ),
                    _sec_row(
                        fy=2025,
                        fp="FY",
                        start="2025-01-01",
                        end="2025-12-31",
                        filed="2026-02-25",
                        form="10-K",
                        val=100_000_000_000,
                        accn="fy",
                    ),
                ]
            }
        ),
        company="META",
        source_url="https://data.sec.gov/api/xbrl/companyfacts/CIK0001326801.json",
        source_snapshot="tests/fixtures/phase3a/restated_q1.json",
    )

    q4 = _record(records, 2025, "Q4")

    assert q4.normalized_value == Decimal("10.000")
    assert "latest available facts on or before annual filing 2026-02-25" in q4.calculation_basis


def test_ytd_misclassification_is_identified_and_not_used_as_quarter():
    concept = "PaymentsToAcquireProductiveAssets"
    records = extract_quarterly_capex(
        companyfacts=_companyfacts_from_concepts(
            {
                concept: [
                    _sec_row(
                        fy=2025,
                        fp="Q1",
                        start="2025-01-01",
                        end="2025-03-31",
                        filed="2025-04-25",
                        form="10-Q",
                        val=10_000_000_000,
                        accn="q1",
                    ),
                    _sec_row(
                        fy=2025,
                        fp="Q2",
                        start="2024-07-01",
                        end="2025-06-30",
                        filed="2025-07-25",
                        form="10-Q",
                        val=30_000_000_000,
                        accn="rolling-year-not-q2",
                    ),
                ]
            }
        ),
        company="META",
        source_url="https://data.sec.gov/api/xbrl/companyfacts/CIK0001326801.json",
        source_snapshot="tests/fixtures/phase3a/ytd_misclassified.json",
    )

    assert all(
        not (record.fiscal_year == 2025 and record.fiscal_quarter == "Q2")
        for record in records
    )


def test_unresolved_or_review_records_keep_feature_na():
    q4_review = replace(
        _record(
            extract_quarterly_capex(
                companyfacts=_negative_q4_companyfacts(),
                company="META",
                source_url="https://data.sec.gov/api/xbrl/companyfacts/CIK0001326801.json",
                source_snapshot="tests/fixtures/phase3a/negative_q4.json",
            ),
            2025,
            "Q4",
        ),
        company="MSFT",
        data_status="review",
        validation_notes="unresolved negative Q4 CapEx",
    )

    feature_df, _lineage_df = build_structured_external_features(
        forecast_df=_forecast_df("2026-03-01"),
        capex_records_by_company={"MSFT": [q4_review], "GOOGL": [], "AMZN": [], "META": []},
        tsmc_records=[],
    )

    assert pd.isna(feature_df.loc[0, "msft_capex"])
    assert feature_df.loc[0, "coverage_status"] == "unavailable"


def test_hyperscaler_cik_config_is_correct():
    config = load_project_config("config/companies.yaml")

    assert config.companies["MSFT"].cik == "0000789019"
    assert config.companies["GOOGL"].cik == "0001652044"
    assert config.companies["AMZN"].cik == "0001018724"
    assert config.companies["META"].cik == "0001326801"


def test_partial_aggregate_is_separate_from_full_aggregate():
    records = _capex_records()
    feature_df, _ = build_structured_external_features(
        forecast_df=_forecast_df("2026-03-01"),
        capex_records_by_company={
            "MSFT": records,
            "GOOGL": [replace(record, company="GOOGL") for record in records],
            "AMZN": [],
            "META": [],
        },
        tsmc_records=[],
    )

    assert feature_df.loc[0, "hyperscalers_available_count"] == 2
    assert pd.isna(feature_df.loc[0, "aggregate_hyperscaler_capex"])
    assert feature_df.loc[0, "partial_hyperscaler_capex"] > 0
    assert feature_df.loc[0, "coverage_status"] == "partial"


def test_coverage_status_rules_for_zero_partial_and_complete():
    records = _capex_records()
    zero, _ = build_structured_external_features(
        forecast_df=_forecast_df("2026-03-01"),
        capex_records_by_company={"MSFT": [], "GOOGL": [], "AMZN": [], "META": []},
        tsmc_records=[],
    )
    partial, _ = build_structured_external_features(
        forecast_df=_forecast_df("2026-03-01"),
        capex_records_by_company={"MSFT": records, "GOOGL": [], "AMZN": [], "META": []},
        tsmc_records=[],
    )
    complete, _ = build_structured_external_features(
        forecast_df=_forecast_df("2026-03-01"),
        capex_records_by_company=_copy_records_for_companies(records),
        tsmc_records=[],
    )

    assert zero.loc[0, "coverage_status"] == "unavailable"
    assert partial.loc[0, "coverage_status"] == "partial"
    assert complete.loc[0, "coverage_status"] == "complete"


def test_live_download_scripts_are_not_pytest_modules():
    script_names = {path.name for path in Path("scripts").glob("download_*.py")}

    assert "download_hyperscaler_sec_snapshots.py" in script_names
    assert "download_hyperscaler_ir_documents.py" in script_names
    assert "download_tsmc_official_monthly_snapshots.py" in script_names
    assert not any(Path("tests").glob("download_*.py"))


def test_default_pytest_does_not_use_network(monkeypatch):
    def fail_network(*_args, **_kwargs):
        raise AssertionError("network should not be used in default pytest")

    monkeypatch.setattr("requests.sessions.Session.request", fail_network)

    feature_df, lineage_df = build_structured_external_features(
        forecast_df=_forecast_df("2026-03-01"),
        capex_records_by_company={"MSFT": [], "GOOGL": [], "AMZN": [], "META": []},
        tsmc_records=[],
    )

    assert validate_external_features(feature_df, lineage_df).is_valid


def test_phase3a_does_not_use_random_split_or_train_models():
    sources = "\n".join(
        [
            inspect.getsource(structured_external_feature_builder),
            inspect.getsource(build_nvda_external_features),
        ]
    )

    assert "train_test_split" not in sources
    assert "random_state" not in sources
    assert ".sample(" not in sources
    assert "Ridge" not in sources
    assert ".fit(" not in sources
