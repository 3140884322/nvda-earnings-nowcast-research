"""NVIDIA actual quarterly revenue extraction from SEC companyfacts."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

from lxml import html

from src.data_models import DataUnavailableError
from src.fiscal_calendar import nvidia_fiscal_period, nvidia_fiscal_quarter_ends
from src.extraction.nvda_guidance_extractor import (
    html_to_text,
    parse_result_period_from_title,
)


REVENUE_CONCEPT_ALIASES = (
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "SalesRevenueNet",
)


@dataclass(frozen=True)
class ActualRevenueRecord:
    fiscal_year: int
    fiscal_quarter: str
    actual_revenue: Decimal
    currency: str
    unit: str
    published_at: datetime
    period_start: date
    period_end: date
    source_url: str
    source_document: str
    source_snapshot: str
    sec_concept: str
    sec_form: str
    accession_number: str
    extraction_method: str
    calculation_basis: str
    source_type: str = "sec_companyfacts"
    source_priority: int = 1
    crosscheck_source: str = ""
    crosscheck_difference: Decimal | None = None


def dollars_to_billions(value: int | float | str | Decimal) -> Decimal:
    return (Decimal(str(value)) / Decimal("1000000000")).quantize(
        Decimal("0.001"), rounding=ROUND_HALF_UP
    )


def _parse_date(value: str) -> date:
    return date.fromisoformat(value)


def _published_at(value: str) -> datetime:
    return datetime.combine(_parse_date(value), datetime.min.time(), tzinfo=timezone.utc)


def _concept_rows(companyfacts: dict[str, Any], concept: str) -> list[dict[str, Any]]:
    try:
        units = companyfacts["facts"]["us-gaap"][concept]["units"]
    except KeyError:
        return []
    rows: list[dict[str, Any]] = []
    for unit, unit_rows in units.items():
        for row in unit_rows:
            enriched = dict(row)
            enriched["_unit"] = unit
            enriched["_concept"] = concept
            rows.append(enriched)
    return rows


def _all_revenue_rows(companyfacts: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for concept in REVENUE_CONCEPT_ALIASES:
        rows.extend(_concept_rows(companyfacts, concept))
    if not rows:
        raise DataUnavailableError("No supported SEC revenue concepts found")
    return rows


def _period_for(fiscal_year: int, fiscal_quarter: str):
    period_end = nvidia_fiscal_quarter_ends(fiscal_year)[int(fiscal_quarter[1]) - 1]
    return nvidia_fiscal_period(period_end)


def _select_exact_quarter_row(
    rows: list[dict[str, Any]],
    *,
    period_start: date,
    period_end: date,
    fiscal_year: int,
    fiscal_quarter: str,
) -> dict[str, Any]:
    candidates = []
    for row in rows:
        if row.get("_unit") != "USD":
            continue
        if row.get("form") not in {"10-Q", "10-K"}:
            continue
        if row.get("val") is None or not row.get("filed"):
            continue
        if _parse_date(row["start"]) != period_start or _parse_date(row["end"]) != period_end:
            continue
        duration = (_parse_date(row["end"]) - _parse_date(row["start"])).days
        if duration > 110:
            continue
        if row.get("fy") not in {None, fiscal_year} and row.get("frame") is None:
            continue
        candidates.append(row)
    if not candidates:
        raise DataUnavailableError(
            f"No exact quarterly SEC revenue fact for FY{fiscal_year} {fiscal_quarter}"
        )
    return sorted(
        candidates,
        key=lambda row: (
            row.get("filed", ""),
            0 if row.get("form") == "10-Q" else 1,
            row.get("accn", ""),
        ),
    )[0]


def _select_annual_row(
    rows: list[dict[str, Any]],
    *,
    fiscal_year: int,
    period_start: date,
    period_end: date,
) -> dict[str, Any]:
    candidates = []
    for row in rows:
        if row.get("_unit") != "USD":
            continue
        if row.get("form") != "10-K" or row.get("fp") != "FY":
            continue
        if row.get("val") is None or not row.get("filed"):
            continue
        if _parse_date(row["start"]) != period_start or _parse_date(row["end"]) != period_end:
            continue
        if row.get("fy") not in {None, fiscal_year} and row.get("frame") is None:
            continue
        candidates.append(row)
    if not candidates:
        raise DataUnavailableError(f"No annual SEC revenue fact for FY{fiscal_year}")
    return sorted(candidates, key=lambda row: (row.get("filed", ""), row.get("accn", "")))[0]


def _record_from_row(
    *,
    row: dict[str, Any],
    fiscal_year: int,
    fiscal_quarter: str,
    period_start: date,
    period_end: date,
    source_url: str,
    source_snapshot: str,
    extraction_method: str,
    calculation_basis: str,
) -> ActualRevenueRecord:
    return ActualRevenueRecord(
        fiscal_year=fiscal_year,
        fiscal_quarter=fiscal_quarter,
        actual_revenue=dollars_to_billions(row["val"]),
        currency="USD",
        unit="billions",
        published_at=_published_at(row["filed"]),
        period_start=period_start,
        period_end=period_end,
        source_url=source_url,
        source_document="SEC companyfacts",
        source_snapshot=source_snapshot,
        sec_concept=row["_concept"],
        sec_form=row["form"],
        accession_number=row.get("accn", ""),
        extraction_method=extraction_method,
        calculation_basis=calculation_basis,
    )


def extract_actual_revenue(
    *,
    companyfacts: dict[str, Any],
    fiscal_year: int,
    fiscal_quarter: str,
    source_url: str,
    source_snapshot: str,
) -> ActualRevenueRecord:
    rows = _all_revenue_rows(companyfacts)
    period = _period_for(fiscal_year, fiscal_quarter)

    if fiscal_quarter != "Q4":
        row = _select_exact_quarter_row(
            rows,
            period_start=period.period_start,
            period_end=period.period_end,
            fiscal_year=fiscal_year,
            fiscal_quarter=fiscal_quarter,
        )
        return _record_from_row(
            row=row,
            fiscal_year=fiscal_year,
            fiscal_quarter=fiscal_quarter,
            period_start=period.period_start,
            period_end=period.period_end,
            source_url=source_url,
            source_snapshot=source_snapshot,
            extraction_method="sec_companyfacts_exact_quarter",
            calculation_basis="Exact three-month SEC companyfacts row",
        )

    quarter_ends = nvidia_fiscal_quarter_ends(fiscal_year)
    fiscal_year_start = nvidia_fiscal_period(quarter_ends[0]).period_start
    annual_row = _select_annual_row(
        rows,
        fiscal_year=fiscal_year,
        period_start=fiscal_year_start,
        period_end=period.period_end,
    )
    prior_quarters = [
        extract_actual_revenue(
            companyfacts=companyfacts,
            fiscal_year=fiscal_year,
            fiscal_quarter=f"Q{quarter}",
            source_url=source_url,
            source_snapshot=source_snapshot,
        )
        for quarter in (1, 2, 3)
    ]
    annual_revenue = dollars_to_billions(annual_row["val"])
    prior_sum = sum((record.actual_revenue for record in prior_quarters), Decimal("0"))
    q4_revenue = (annual_revenue - prior_sum).quantize(
        Decimal("0.001"), rounding=ROUND_HALF_UP
    )
    return ActualRevenueRecord(
        fiscal_year=fiscal_year,
        fiscal_quarter=fiscal_quarter,
        actual_revenue=q4_revenue,
        currency="USD",
        unit="billions",
        published_at=_published_at(annual_row["filed"]),
        period_start=period.period_start,
        period_end=period.period_end,
        source_url=source_url,
        source_document="SEC companyfacts",
        source_snapshot=source_snapshot,
        sec_concept=annual_row["_concept"],
        sec_form=annual_row["form"],
        accession_number=annual_row.get("accn", ""),
        extraction_method="calculated_from_10k_annual_less_q1_q2_q3",
        calculation_basis=(
            f"FY revenue {annual_revenue} less Q1-Q3 "
            f"{', '.join(str(record.actual_revenue) for record in prior_quarters)}"
        ),
    )


def _first_gaap_revenue_millions_from_release(html_text: str) -> Decimal:
    document = html.fromstring(html_text)
    for table in document.xpath("//table"):
        text = " ".join(table.text_content().split())
        if "GAAP" not in text or "Revenue$" not in text:
            continue
        match = re.search(r"Revenue\$([\d,]+)", text)
        if match:
            return Decimal(match.group(1).replace(",", ""))
    normalized = html_to_text(html_text)
    match = re.search(
        r"reported(?: record)? revenue .*? of \$([\d,.]+)\s*(billion|billions|million|millions)",
        normalized,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not match:
        raise DataUnavailableError("No exact revenue table found in SEC earnings exhibit")
    value = Decimal(match.group(1).replace(",", ""))
    if match.group(2).lower().startswith("billion"):
        value *= Decimal("1000")
    return value


def extract_actual_revenue_from_sec_earnings_release(
    *,
    html_text: str,
    fiscal_year: int,
    fiscal_quarter: str,
    published_at: datetime,
    source_url: str,
    source_document: str,
    source_snapshot: str,
    sec_form: str,
    accession_number: str,
    crosscheck_source: str = "companyfacts_unavailable",
    crosscheck_difference: Decimal | None = None,
) -> ActualRevenueRecord:
    """Extract exact quarterly revenue from an official SEC earnings exhibit.

    NVIDIA earnings exhibits include GAAP summary tables expressed in millions
    of dollars. This path is only for exact table values, not rounded prose.
    """

    issued_fy, issued_fq = parse_result_period_from_title(html_to_text(html_text))
    if (issued_fy, issued_fq) != (fiscal_year, fiscal_quarter):
        raise DataUnavailableError(
            "SEC earnings exhibit period does not match requested actual quarter: "
            f"document FY{issued_fy} {issued_fq}, requested FY{fiscal_year} {fiscal_quarter}"
        )
    period = _period_for(fiscal_year, fiscal_quarter)
    revenue_millions = _first_gaap_revenue_millions_from_release(html_text)
    return ActualRevenueRecord(
        fiscal_year=fiscal_year,
        fiscal_quarter=fiscal_quarter,
        actual_revenue=(revenue_millions / Decimal("1000")).quantize(
            Decimal("0.001"), rounding=ROUND_HALF_UP
        ),
        currency="USD",
        unit="billions",
        published_at=published_at,
        period_start=period.period_start,
        period_end=period.period_end,
        source_url=source_url,
        source_document=source_document,
        source_snapshot=source_snapshot,
        sec_concept="sec_earnings_release_gaap_revenue_table",
        sec_form=sec_form,
        accession_number=accession_number,
        extraction_method="sec_8k_exhibit_exact",
        calculation_basis="Exact GAAP revenue table in official SEC 8-K earnings exhibit, stated in millions of USD",
        source_type="sec_8k_exhibit_exact",
        source_priority=3,
        crosscheck_source=crosscheck_source,
        crosscheck_difference=crosscheck_difference,
    )
