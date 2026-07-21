"""Build phase 3A structured external features with as-of lineage."""

from __future__ import annotations

import json
import math
from calendar import monthrange
from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd

from src.extraction.hyperscaler_capex_extractor import (
    CAPEX_CONCEPT_ALIASES,
    ExternalMetricRecord,
    extract_quarterly_capex,
)


HYPERSCALERS = {
    "MSFT": {
        "company": "Microsoft",
        "cik": "0000789019",
        "prefix": "msft",
        "concept_aliases": CAPEX_CONCEPT_ALIASES,
    },
    "GOOGL": {
        "company": "Alphabet",
        "cik": "0001652044",
        "prefix": "googl",
        "concept_aliases": CAPEX_CONCEPT_ALIASES,
    },
    "AMZN": {
        "company": "Amazon",
        "cik": "0001018724",
        "prefix": "amzn",
        "concept_aliases": CAPEX_CONCEPT_ALIASES,
    },
    "META": {
        "company": "Meta",
        "cik": "0001326801",
        "prefix": "meta",
        "concept_aliases": CAPEX_CONCEPT_ALIASES,
    },
}

FEATURE_COLUMNS = [
    "target_fiscal_year",
    "target_fiscal_quarter",
    "target_period_end",
    "forecast_as_of_date",
    "msft_capex",
    "msft_capex_yoy",
    "msft_capex_qoq",
    "msft_capex_published_at",
    "msft_capex_source_snapshot",
    "googl_capex",
    "googl_capex_yoy",
    "googl_capex_qoq",
    "googl_capex_published_at",
    "googl_capex_source_snapshot",
    "amzn_capex",
    "amzn_capex_yoy",
    "amzn_capex_qoq",
    "amzn_capex_published_at",
    "amzn_capex_source_snapshot",
    "meta_capex",
    "meta_capex_yoy",
    "meta_capex_qoq",
    "meta_capex_published_at",
    "meta_capex_source_snapshot",
    "aggregate_hyperscaler_capex",
    "partial_hyperscaler_capex",
    "aggregate_capex_yoy",
    "aggregate_capex_qoq",
    "hyperscalers_available_count",
    "msft_cloud_growth",
    "googl_cloud_growth",
    "amzn_aws_growth",
    "meta_growth_proxy",
    "capex_guidance_revision_score",
    "capex_guidance_revision_available_count",
    "tsmc_latest_month_revenue_yoy",
    "tsmc_three_month_average_yoy",
    "tsmc_three_month_momentum",
    "tsmc_months_available",
    "schema_status",
    "coverage_status",
    "validation_notes",
]

LINEAGE_COLUMNS = [
    "target_fiscal_year",
    "target_fiscal_quarter",
    "feature_name",
    "source_company",
    "metric_name",
    "source_period",
    "period_start",
    "period_end",
    "source_fiscal_year",
    "source_fiscal_quarter",
    "published_at",
    "retrieved_at",
    "as_of_date",
    "forecast_as_of_date",
    "raw_value",
    "normalized_value",
    "currency",
    "unit",
    "source_url",
    "source_document",
    "extraction_method",
    "data_status",
    "validation_notes",
    "sec_concept",
    "source_form",
    "accession_number",
    "calculation_method",
    "calculation_basis",
    "included",
    "exclusion_reason",
    "source_snapshot",
]


@dataclass(frozen=True)
class TsmcMonthlyRecord:
    month: date
    revenue_twd: float
    revenue_yoy: float
    published_at: datetime
    source_url: str
    source_snapshot: str


def _parse_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    return date.fromisoformat(value)


def _float_or_none(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def _target_fields(row: pd.Series) -> dict[str, Any]:
    return {
        "target_fiscal_year": int(row["target_fiscal_year"]),
        "target_fiscal_quarter": row["target_fiscal_quarter"],
        "target_period_end": row["target_period_end"],
        "forecast_as_of_date": row["forecast_as_of_date"],
    }


def _period_label(record: ExternalMetricRecord) -> str:
    return f"FY{record.fiscal_year} {record.fiscal_quarter}"


def _empty_feature_row(row: pd.Series) -> dict[str, Any]:
    result = {column: math.nan for column in FEATURE_COLUMNS}
    result.update(_target_fields(row))
    for column in ["schema_status", "coverage_status", "validation_notes"]:
        result[column] = ""
    return result


def coverage_status_for_available_count(available_count: int) -> str:
    if available_count == 0:
        return "unavailable"
    if available_count < len(HYPERSCALERS):
        return "partial"
    return "complete"


def _lineage_row(
    *,
    target: pd.Series,
    feature_name: str,
    source_company: str,
    metric_name: str = "",
    source_period: str,
    period_start: date | None = None,
    period_end: date | None = None,
    source_fiscal_year: int | str = "",
    source_fiscal_quarter: str = "",
    published_at: datetime | None,
    retrieved_at: datetime | None = None,
    as_of_date: date | None = None,
    included: bool,
    exclusion_reason: str,
    source_snapshot: str,
    raw_value: object = "",
    normalized_value: object = "",
    currency: str = "",
    unit: str = "",
    source_url: str = "",
    source_document: str = "",
    extraction_method: str = "",
    data_status: str = "unavailable",
    validation_notes: str = "",
    sec_concept: str = "",
    source_form: str = "",
    accession_number: str = "",
    calculation_method: str = "",
    calculation_basis: str = "",
) -> dict[str, Any]:
    return {
        "target_fiscal_year": int(target["target_fiscal_year"]),
        "target_fiscal_quarter": target["target_fiscal_quarter"],
        "feature_name": feature_name,
        "source_company": source_company,
        "metric_name": metric_name,
        "source_period": source_period,
        "period_start": period_start.isoformat() if period_start else "",
        "period_end": period_end.isoformat() if period_end else "",
        "source_fiscal_year": source_fiscal_year,
        "source_fiscal_quarter": source_fiscal_quarter,
        "published_at": published_at.isoformat() if published_at else "",
        "retrieved_at": retrieved_at.isoformat() if retrieved_at else "",
        "as_of_date": as_of_date.isoformat() if as_of_date else "",
        "forecast_as_of_date": target["forecast_as_of_date"],
        "raw_value": str(raw_value) if raw_value != "" else "",
        "normalized_value": str(normalized_value) if normalized_value != "" else "",
        "currency": currency,
        "unit": unit,
        "source_url": source_url,
        "source_document": source_document,
        "extraction_method": extraction_method,
        "data_status": data_status,
        "validation_notes": validation_notes,
        "sec_concept": sec_concept,
        "source_form": source_form,
        "accession_number": accession_number,
        "calculation_method": calculation_method,
        "calculation_basis": calculation_basis,
        "included": included,
        "exclusion_reason": exclusion_reason,
        "source_snapshot": source_snapshot,
    }


def _lineage_row_from_capex_record(
    *,
    target: pd.Series,
    feature_name: str,
    record: ExternalMetricRecord,
    included: bool,
    exclusion_reason: str,
) -> dict[str, Any]:
    return _lineage_row(
        target=target,
        feature_name=feature_name,
        source_company=record.company,
        metric_name=record.metric_name,
        source_period=_period_label(record),
        period_start=record.period_start,
        period_end=record.period_end,
        source_fiscal_year=record.fiscal_year,
        source_fiscal_quarter=record.fiscal_quarter,
        published_at=record.published_at,
        retrieved_at=record.retrieved_at,
        as_of_date=record.as_of_date,
        raw_value=record.raw_value,
        normalized_value=record.normalized_value,
        currency=record.currency,
        unit=record.unit,
        source_url=record.source_url,
        source_document=record.source_document,
        extraction_method=record.extraction_method,
        data_status=record.data_status,
        validation_notes=record.validation_notes,
        sec_concept=record.sec_concept,
        source_form=record.source_form,
        accession_number=record.accession_number,
        calculation_method=record.calculation_method,
        calculation_basis=record.calculation_basis,
        included=included,
        exclusion_reason=exclusion_reason,
        source_snapshot=record.source_snapshot,
    )


def _select_latest_capex(
    records: list[ExternalMetricRecord],
    *,
    forecast_as_of: datetime,
) -> ExternalMetricRecord | None:
    available = [
        record
        for record in records
        if record.data_status == "validated" and record.published_at <= forecast_as_of
    ]
    if not available:
        return None
    return sorted(
        available,
        key=lambda record: (record.published_at, record.period_end, record.fiscal_year, record.fiscal_quarter),
    )[-1]


def _add_capex_lineage(
    *,
    lineage_rows: list[dict[str, Any]],
    target: pd.Series,
    feature_name: str,
    company: str,
    records: list[ExternalMetricRecord],
    selected: ExternalMetricRecord | None,
    forecast_as_of: datetime,
) -> None:
    if not records:
        lineage_rows.append(
            _lineage_row(
                target=target,
                feature_name=feature_name,
                source_company=company,
                metric_name="capex_cashflow_ppe_purchase",
                source_period="none",
                published_at=None,
                included=False,
                exclusion_reason="no_validated_source_available",
                source_snapshot="",
                data_status="unavailable",
                validation_notes="No validated CapEx source available as of forecast date",
            )
        )
        return

    for record in records:
        included = selected is record
        if included:
            reason = "included_latest_available"
        elif record.data_status != "validated":
            reason = f"{record.data_status}_source_excluded"
        elif record.published_at > forecast_as_of:
            reason = "published_after_forecast_as_of"
        else:
            reason = "superseded_by_later_available_record"
        lineage_rows.append(
            _lineage_row_from_capex_record(
                target=target,
                feature_name=feature_name,
                record=record,
                included=included,
                exclusion_reason=reason,
            )
        )


def _aggregate_growth(
    selected_records: dict[str, ExternalMetricRecord],
    attribute: str,
) -> float | None:
    if len(selected_records) != len(HYPERSCALERS):
        return None
    denominator = 0.0
    numerator = 0.0
    for record in selected_records.values():
        growth = getattr(record, attribute)
        if growth is None:
            return None
        previous = float(record.normalized_value) / (1 + float(growth))
        denominator += previous
        numerator += float(record.normalized_value) - previous
    if denominator == 0:
        return None
    return numerator / denominator


def _parse_tsmc_month(month_text: str, *, year: int) -> date | None:
    normalized = month_text.strip().replace(".", "").lower()
    mapping = {
        "jan": 1,
        "january": 1,
        "feb": 2,
        "february": 2,
        "mar": 3,
        "march": 3,
        "apr": 4,
        "april": 4,
        "may": 5,
        "jun": 6,
        "june": 6,
        "jul": 7,
        "july": 7,
        "aug": 8,
        "august": 8,
        "sep": 9,
        "sept": 9,
        "september": 9,
        "oct": 10,
        "october": 10,
        "nov": 11,
        "november": 11,
        "dec": 12,
        "december": 12,
    }
    month_number = mapping.get(normalized)
    if not month_number:
        return None
    return date(year, month_number, 1)


def _parse_yoy(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip().replace("%", "")
    if not text:
        return None
    return float(text) / 100


def _month_end(month_start: date) -> date:
    return date(
        month_start.year,
        month_start.month,
        monthrange(month_start.year, month_start.month)[1],
    )


def load_tsmc_records_from_snapshots(snapshot_dir: Path) -> list[TsmcMonthlyRecord]:
    records: list[TsmcMonthlyRecord] = []
    for path in sorted(snapshot_dir.glob("*_TSM_tsmc_monthly_revenue_*.json")):
        with path.open("r", encoding="utf-8") as handle:
            snapshot = json.load(handle)
        payload = snapshot.get("payload") or {}
        record_meta = snapshot.get("record", {})
        source_url = record_meta.get("source_url", "")
        for row in payload.get("parsed_rows") or []:
            month = _parse_tsmc_month(str(row.get("month", "")), year=int(row["year"]))
            revenue = _float_or_none(row.get("raw_revenue"))
            yoy = _parse_yoy(row.get("raw_yoy_change"))
            published_at = _parse_datetime(row.get("published_at"))
            if month is None or revenue is None or yoy is None or published_at is None:
                continue
            records.append(
                TsmcMonthlyRecord(
                    month=month,
                    revenue_twd=revenue,
                    revenue_yoy=yoy,
                    published_at=published_at,
                    source_url=source_url,
                    source_snapshot=str(path),
                )
            )
    return sorted(records, key=lambda record: (record.published_at, record.month))


def load_capex_records_from_snapshots(snapshot_dir: Path) -> dict[str, list[ExternalMetricRecord]]:
    result: dict[str, list[ExternalMetricRecord]] = {ticker: [] for ticker in HYPERSCALERS}
    for ticker, config in HYPERSCALERS.items():
        candidates: list[tuple[str, Path]] = []
        for path in snapshot_dir.glob(f"*_{{ticker}}_sec_edgar_*.json".replace("{ticker}", ticker)):
            with path.open("r", encoding="utf-8") as handle:
                snapshot = json.load(handle)
            if "facts" not in (snapshot.get("payload") or {}):
                continue
            retrieved_at = snapshot.get("record", {}).get("retrieved_at", "")
            candidates.append((retrieved_at, path))
        if not candidates:
            continue
        latest_path = sorted(candidates)[-1][1]
        with latest_path.open("r", encoding="utf-8") as handle:
            snapshot = json.load(handle)
        record_meta = snapshot.get("record", {})
        result[ticker] = extract_quarterly_capex(
            companyfacts=snapshot["payload"],
            company=ticker,
            source_url=record_meta.get("source_url", ""),
            source_snapshot=str(latest_path),
            retrieved_at=_parse_datetime(record_meta.get("retrieved_at")),
            as_of_date=_parse_date(record_meta.get("as_of_date")),
            concept_aliases=config["concept_aliases"],
        )
    return result


def load_capex_records_from_processed_csv(csv_path: Path) -> dict[str, list[ExternalMetricRecord]]:
    result: dict[str, list[ExternalMetricRecord]] = {ticker: [] for ticker in HYPERSCALERS}
    if not csv_path.exists():
        return result
    df = pd.read_csv(csv_path)
    if df.empty:
        return result
    for _, row in df.iterrows():
        ticker = str(row["ticker"]).upper()
        if ticker not in result or row.get("data_status") != "validated":
            continue
        available_at = _parse_datetime(str(row["available_at"]))
        if available_at is None:
            continue
        result[ticker].append(
            ExternalMetricRecord(
                company=ticker,
                metric_name="capex_cashflow_ppe_purchase",
                metric_definition="Purchases of property and equipment cash-flow CapEx",
                period_start=_parse_date(str(row["period_start"])),
                period_end=_parse_date(str(row["period_end"])),
                fiscal_year=int(row["fiscal_year"]),
                fiscal_quarter=str(row["fiscal_quarter"]),
                published_at=available_at,
                retrieved_at=_parse_datetime(str(row["retrieved_at"]))
                if not pd.isna(row.get("retrieved_at"))
                else None,
                as_of_date=_parse_date(str(row["as_of_date"]))
                if not pd.isna(row.get("as_of_date"))
                else None,
                raw_value=Decimal(str(row["raw_value"])),
                normalized_value=Decimal(str(row["normalized_value"])),
                currency=str(row["currency"]),
                unit=str(row["unit"]),
                source_url=str(row.get("source_url", "")),
                source_document=str(row.get("source_document", "SEC companyfacts")),
                source_snapshot=str(row["source_snapshot"]),
                extraction_method="sec_companyfacts",
                data_status=str(row["data_status"]),
                validation_notes=str(row.get("validation_notes", "")),
                sec_concept=str(row["sec_concept"]),
                source_form=str(row["sec_form"]),
                accession_number=str(row["accession_number"]),
                calculation_method=str(row["calculation_method"]),
                calculation_basis=str(row.get("calculation_basis", "")),
            )
        )
    return result


def load_tsmc_records_from_processed_csv(csv_path: Path) -> list[TsmcMonthlyRecord]:
    if not csv_path.exists():
        return []
    df = pd.read_csv(csv_path)
    if df.empty:
        return []
    records: list[TsmcMonthlyRecord] = []
    for _, row in df.iterrows():
        if row.get("data_status") != "validated":
            continue
        published_at = _parse_datetime(str(row["official_published_at"]))
        month = _parse_date(str(row["month"]))
        if published_at is None or month is None:
            continue
        records.append(
            TsmcMonthlyRecord(
                month=month,
                revenue_twd=float(row["revenue_twd"]),
                revenue_yoy=float(row["revenue_yoy"]),
                published_at=published_at,
                source_url=str(row["source_url"]),
                source_snapshot=str(row["source_snapshot"]),
            )
        )
    return sorted(records, key=lambda record: (record.published_at, record.month))


def _tsmc_features(
    *,
    target: pd.Series,
    tsmc_records: list[TsmcMonthlyRecord],
    lineage_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    forecast_as_of = _parse_datetime(target["forecast_as_of_date"])
    if forecast_as_of is None:
        raise ValueError("forecast_as_of_date is required")
    available = [record for record in tsmc_records if record.published_at <= forecast_as_of]
    if not tsmc_records:
        lineage_rows.append(
            _lineage_row(
                target=target,
                feature_name="tsmc_latest_month_revenue_yoy",
                source_company="TSMC",
                metric_name="tsmc_monthly_revenue_yoy",
                source_period="none",
                published_at=None,
                included=False,
                exclusion_reason="no_validated_source_available",
                source_snapshot="",
                data_status="unavailable",
                validation_notes="No TSMC monthly rows with reliable row-level published_at",
            )
        )
    for record in tsmc_records:
        lineage_rows.append(
            _lineage_row(
                target=target,
                feature_name="tsmc_latest_month_revenue_yoy",
                source_company="TSMC",
                metric_name="tsmc_monthly_revenue_yoy",
                source_period=record.month.isoformat(),
                period_start=record.month,
                period_end=_month_end(record.month),
                published_at=record.published_at,
                raw_value=record.revenue_twd,
                normalized_value=record.revenue_yoy,
                currency="TWD",
                unit="revenue_millions_yoy_decimal",
                source_url=record.source_url,
                source_document="TSMC official monthly revenue page",
                extraction_method="tsmc_monthly_revenue_snapshot",
                data_status="validated",
                validation_notes="Line-level published_at required for as-of use",
                included=bool(available and record is available[-1]),
                exclusion_reason=(
                    "included_latest_available"
                    if available and record is available[-1]
                    else "published_after_forecast_as_of"
                    if record.published_at > forecast_as_of
                    else "superseded_by_later_available_month"
                ),
                source_snapshot=record.source_snapshot,
            )
        )
    if not available:
        return {
            "tsmc_latest_month_revenue_yoy": math.nan,
            "tsmc_three_month_average_yoy": math.nan,
            "tsmc_three_month_momentum": math.nan,
            "tsmc_months_available": 0,
        }
    by_month = sorted(available, key=lambda record: record.month)
    latest = by_month[-1]
    latest_three = by_month[-3:]
    previous_three = by_month[-6:-3]
    three_month_average = (
        sum(record.revenue_yoy for record in latest_three) / 3
        if len(latest_three) == 3
        else math.nan
    )
    previous_average = (
        sum(record.revenue_yoy for record in previous_three) / 3
        if len(previous_three) == 3
        else math.nan
    )
    momentum = (
        three_month_average - previous_average
        if not math.isnan(three_month_average) and not math.isnan(previous_average)
        else math.nan
    )
    return {
        "tsmc_latest_month_revenue_yoy": latest.revenue_yoy,
        "tsmc_three_month_average_yoy": three_month_average,
        "tsmc_three_month_momentum": momentum,
        "tsmc_months_available": len(by_month),
    }


def build_structured_external_features(
    *,
    forecast_df: pd.DataFrame,
    capex_records_by_company: dict[str, list[ExternalMetricRecord]],
    tsmc_records: list[TsmcMonthlyRecord],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    lineage_rows: list[dict[str, Any]] = []
    forecast_rows = forecast_df.sort_values(["target_period_end"]).reset_index(drop=True)

    for _, target in forecast_rows.iterrows():
        forecast_as_of = _parse_datetime(target["forecast_as_of_date"])
        if forecast_as_of is None:
            raise ValueError("forecast_as_of_date is required")
        feature_row = _empty_feature_row(target)
        selected_records: dict[str, ExternalMetricRecord] = {}
        notes: list[str] = []

        for ticker, config in HYPERSCALERS.items():
            prefix = config["prefix"]
            records = capex_records_by_company.get(ticker, [])
            selected = _select_latest_capex(records, forecast_as_of=forecast_as_of)
            _add_capex_lineage(
                lineage_rows=lineage_rows,
                target=target,
                feature_name=f"{prefix}_capex",
                company=ticker,
                records=records,
                selected=selected,
                forecast_as_of=forecast_as_of,
            )
            if selected is None:
                notes.append(f"{ticker} CapEx unavailable as of forecast date")
                continue
            selected_records[ticker] = selected
            feature_row[f"{prefix}_capex"] = float(selected.normalized_value)
            feature_row[f"{prefix}_capex_yoy"] = _float_or_none(selected.capex_yoy)
            feature_row[f"{prefix}_capex_qoq"] = _float_or_none(selected.capex_qoq)
            feature_row[f"{prefix}_capex_published_at"] = selected.published_at.isoformat()
            feature_row[f"{prefix}_capex_source_snapshot"] = selected.source_snapshot

        available_count = len(selected_records)
        feature_row["hyperscalers_available_count"] = available_count
        if available_count > 0:
            feature_row["partial_hyperscaler_capex"] = sum(
                float(record.normalized_value) for record in selected_records.values()
            )
        if available_count == len(HYPERSCALERS):
            feature_row["aggregate_hyperscaler_capex"] = sum(
                float(record.normalized_value) for record in selected_records.values()
            )
            feature_row["aggregate_capex_yoy"] = _aggregate_growth(selected_records, "capex_yoy")
            feature_row["aggregate_capex_qoq"] = _aggregate_growth(selected_records, "capex_qoq")
        else:
            notes.append(
                f"aggregate_hyperscaler_capex withheld because {available_count}/4 companies available"
            )

        feature_row.update(
            {
                "msft_cloud_growth": math.nan,
                "googl_cloud_growth": math.nan,
                "amzn_aws_growth": math.nan,
                "meta_growth_proxy": math.nan,
                "capex_guidance_revision_score": math.nan,
                "capex_guidance_revision_available_count": 0,
            }
        )
        notes.append("cloud growth and CapEx guidance revisions require reviewed IR text records")

        feature_row.update(
            _tsmc_features(
                target=target,
                tsmc_records=tsmc_records,
                lineage_rows=lineage_rows,
            )
        )
        if feature_row["tsmc_months_available"] == 0:
            notes.append("TSMC monthly rows unavailable with reliable published_at by forecast date")

        feature_row["schema_status"] = "validated"
        feature_row["coverage_status"] = coverage_status_for_available_count(available_count)
        feature_row["validation_notes"] = "; ".join(notes)
        rows.append(feature_row)

    feature_df = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
    lineage_df = pd.DataFrame(lineage_rows, columns=LINEAGE_COLUMNS)
    return feature_df, lineage_df
