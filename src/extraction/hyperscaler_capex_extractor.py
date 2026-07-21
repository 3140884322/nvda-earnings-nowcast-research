"""SEC companyfacts CapEx extraction for phase 3A external features."""

from __future__ import annotations

from dataclasses import dataclass
from calendar import monthrange
from datetime import date, datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

from src.data_models import DataUnavailableError


CAPEX_CONCEPT_ALIASES = (
    "PaymentsToAcquirePropertyPlantAndEquipment",
    "PaymentsToAcquireProductiveAssets",
    "PaymentsToAcquirePropertyAndEquipment",
)

CAPEX_METRIC_DEFINITION = "Purchases of property and equipment cash-flow CapEx"
ALLOWED_FORMS = {"10-Q", "10-K"}
QUARTERS = ("Q1", "Q2", "Q3", "Q4")
FISCAL_YEAR_ENDS = {
    "MSFT": (6, 30),
    "GOOGL": (12, 31),
    "AMZN": (12, 31),
    "META": (12, 31),
}


@dataclass(frozen=True)
class ExternalMetricRecord:
    company: str
    metric_name: str
    metric_definition: str
    period_start: date
    period_end: date
    fiscal_year: int
    fiscal_quarter: str
    published_at: datetime
    retrieved_at: datetime | None
    as_of_date: date | None
    raw_value: Decimal
    normalized_value: Decimal
    currency: str
    unit: str
    source_url: str
    source_document: str
    source_snapshot: str
    extraction_method: str
    data_status: str
    validation_notes: str
    sec_concept: str
    source_form: str
    accession_number: str
    calculation_method: str
    calculation_basis: str
    capex_yoy: Decimal | None = None
    capex_qoq: Decimal | None = None


def dollars_to_billions(value: int | float | str | Decimal) -> Decimal:
    return (Decimal(str(value)) / Decimal("1000000000")).quantize(
        Decimal("0.001"), rounding=ROUND_HALF_UP
    )


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    return date.fromisoformat(value)


def _published_at(value: str) -> datetime:
    return datetime.combine(date.fromisoformat(value), datetime.min.time(), tzinfo=timezone.utc)


def _duration_days(row: dict[str, Any]) -> int | None:
    start = _parse_date(row.get("start"))
    end = _parse_date(row.get("end"))
    if not start or not end:
        return None
    return (end - start).days


def _is_quarter_duration(row: dict[str, Any]) -> bool:
    duration = _duration_days(row)
    return duration is not None and duration <= 110


def _company_fiscal_year_end(company: str) -> tuple[int, int]:
    return FISCAL_YEAR_ENDS.get(company.upper(), (12, 31))


def _month_end(year: int, month: int) -> date:
    return date(year, month, monthrange(year, month)[1])


def _fiscal_year_bounds(company: str, fiscal_year: int) -> tuple[date, date]:
    end_month, end_day = _company_fiscal_year_end(company)
    end = date(fiscal_year, end_month, end_day)
    if end_month == 12 and end_day == 31:
        start = date(fiscal_year, 1, 1)
    else:
        start = date(fiscal_year - 1, end_month % 12 + 1, 1)
    return start, end


def _quarter_bounds(company: str, fiscal_year: int, fiscal_quarter: str) -> tuple[date, date]:
    if _company_fiscal_year_end(company) == (6, 30):
        bounds = {
            "Q1": (date(fiscal_year - 1, 7, 1), date(fiscal_year - 1, 9, 30)),
            "Q2": (date(fiscal_year - 1, 10, 1), date(fiscal_year - 1, 12, 31)),
            "Q3": (date(fiscal_year, 1, 1), date(fiscal_year, 3, 31)),
            "Q4": (date(fiscal_year, 4, 1), date(fiscal_year, 6, 30)),
        }
    else:
        bounds = {
            "Q1": (date(fiscal_year, 1, 1), date(fiscal_year, 3, 31)),
            "Q2": (date(fiscal_year, 4, 1), date(fiscal_year, 6, 30)),
            "Q3": (date(fiscal_year, 7, 1), date(fiscal_year, 9, 30)),
            "Q4": (date(fiscal_year, 10, 1), date(fiscal_year, 12, 31)),
        }
    return bounds[fiscal_quarter]


def _derive_period_from_dates(
    row: dict[str, Any],
    *,
    company: str,
) -> tuple[int, str, str] | None:
    start = _parse_date(row.get("start"))
    end = _parse_date(row.get("end"))
    if not start or not end:
        return None
    for fiscal_year in range(end.year - 1, end.year + 2):
        fiscal_start, fiscal_end = _fiscal_year_bounds(company, fiscal_year)
        if start == fiscal_start and end == fiscal_end:
            return fiscal_year, "FY", "fy"
        for fiscal_quarter in QUARTERS:
            quarter_start, quarter_end = _quarter_bounds(company, fiscal_year, fiscal_quarter)
            if start == quarter_start and end == quarter_end:
                return fiscal_year, fiscal_quarter, "exact_quarter"
            if (
                fiscal_quarter in {"Q2", "Q3"}
                and start == fiscal_start
                and end == quarter_end
            ):
                return fiscal_year, fiscal_quarter, "ytd"
    return None


def _concept_rows(
    companyfacts: dict[str, Any],
    *,
    concept_aliases: tuple[str, ...] = CAPEX_CONCEPT_ALIASES,
) -> list[dict[str, Any]]:
    facts = companyfacts.get("facts", {}).get("us-gaap", {})
    rows: list[dict[str, Any]] = []
    for concept in concept_aliases:
        concept_body = facts.get(concept)
        if not concept_body:
            continue
        for unit, unit_rows in concept_body.get("units", {}).items():
            for row in unit_rows:
                enriched = dict(row)
                enriched["_unit"] = unit
                enriched["_concept"] = concept
                rows.append(enriched)
    if not rows:
        raise DataUnavailableError("No supported CapEx SEC concepts found")
    return rows


def _base_candidates(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if row.get("_unit") == "USD"
        and row.get("form") in ALLOWED_FORMS
        and row.get("filed")
        and row.get("val") is not None
        and row.get("start")
        and row.get("end")
    ]


def _sort_key(row: dict[str, Any]) -> tuple[str, int, str]:
    return (
        row.get("filed", ""),
        0 if row.get("form") == "10-Q" else 1,
        row.get("accn", ""),
    )


def _latest_sort_key(row: dict[str, Any]) -> tuple[str, int, str]:
    return (
        row.get("filed", ""),
        1 if row.get("form") == "10-K" else 0,
        row.get("accn", ""),
    )


def _select_row(
    rows: list[dict[str, Any]],
    *,
    company: str,
    fiscal_year: int,
    fiscal_quarter: str,
    period_kind: str | None = None,
    concept: str | None = None,
    filed_on_or_before: str | None = None,
    latest: bool = False,
) -> dict[str, Any] | None:
    candidates: list[dict[str, Any]] = []
    for row in _base_candidates(rows):
        derived = _derive_period_from_dates(row, company=company)
        if not derived:
            continue
        derived_fy, derived_fq, derived_kind = derived
        if derived_fy != fiscal_year or derived_fq != fiscal_quarter:
            continue
        if period_kind and derived_kind != period_kind:
            continue
        if concept and row.get("_concept") != concept:
            continue
        if filed_on_or_before and row.get("filed", "") > filed_on_or_before:
            continue
        candidates.append(row)
    if not candidates:
        return None
    return sorted(candidates, key=_latest_sort_key if latest else _sort_key)[-1 if latest else 0]


def _period_start(row: dict[str, Any]) -> date:
    parsed = _parse_date(row.get("start"))
    if parsed is None:
        raise DataUnavailableError("SEC CapEx row missing start date")
    return parsed


def _period_end(row: dict[str, Any]) -> date:
    parsed = _parse_date(row.get("end"))
    if parsed is None:
        raise DataUnavailableError("SEC CapEx row missing end date")
    return parsed


def _record_from_row(
    *,
    row: dict[str, Any],
    company: str,
    fiscal_year: int,
    fiscal_quarter: str,
    source_url: str,
    source_snapshot: str,
    retrieved_at: datetime | None,
    as_of_date: date | None,
    calculation_method: str,
    calculation_basis: str,
    normalized_value: Decimal | None = None,
    raw_value: Decimal | None = None,
    period_start: date | None = None,
    period_end: date | None = None,
    data_status: str = "validated",
    validation_notes: str | None = None,
) -> ExternalMetricRecord:
    raw_decimal = raw_value if raw_value is not None else Decimal(str(row["val"]))
    normalized = (
        normalized_value if normalized_value is not None else dollars_to_billions(row["val"])
    )
    return ExternalMetricRecord(
        company=company,
        metric_name="capex_cashflow_ppe_purchase",
        metric_definition=CAPEX_METRIC_DEFINITION,
        period_start=period_start or _period_start(row),
        period_end=period_end or _period_end(row),
        fiscal_year=fiscal_year,
        fiscal_quarter=fiscal_quarter,
        published_at=_published_at(row["filed"]),
        retrieved_at=retrieved_at,
        as_of_date=as_of_date,
        raw_value=raw_decimal,
        normalized_value=normalized,
        currency="USD",
        unit="billions",
        source_url=source_url,
        source_document="SEC companyfacts",
        source_snapshot=source_snapshot,
        extraction_method="sec_companyfacts",
        data_status=data_status,
        validation_notes=validation_notes or calculation_basis,
        sec_concept=row["_concept"],
        source_form=row["form"],
        accession_number=row.get("accn", ""),
        calculation_method=calculation_method,
        calculation_basis=calculation_basis,
    )


def _quarter_record_for_annual(
    *,
    rows: list[dict[str, Any]],
    company: str,
    fiscal_year: int,
    fiscal_quarter: str,
    concept: str,
    filed_on_or_before: str,
    source_url: str,
    source_snapshot: str,
    retrieved_at: datetime | None,
    as_of_date: date | None,
) -> ExternalMetricRecord | None:
    exact_row = _select_row(
        rows,
        company=company,
        fiscal_year=fiscal_year,
        fiscal_quarter=fiscal_quarter,
        period_kind="exact_quarter",
        concept=concept,
        filed_on_or_before=filed_on_or_before,
        latest=True,
    )
    if exact_row:
        return _record_from_row(
            row=exact_row,
            company=company,
            fiscal_year=fiscal_year,
            fiscal_quarter=fiscal_quarter,
            source_url=source_url,
            source_snapshot=source_snapshot,
            retrieved_at=retrieved_at,
            as_of_date=as_of_date,
            calculation_method="exact_quarter",
            calculation_basis=(
                f"Exact {fiscal_quarter} cash-flow CapEx row selected for annual Q4 calculation"
            ),
        )

    if fiscal_quarter == "Q2":
        q1 = _quarter_record_for_annual(
            rows=rows,
            company=company,
            fiscal_year=fiscal_year,
            fiscal_quarter="Q1",
            concept=concept,
            filed_on_or_before=filed_on_or_before,
            source_url=source_url,
            source_snapshot=source_snapshot,
            retrieved_at=retrieved_at,
            as_of_date=as_of_date,
        )
        q2_ytd = _select_row(
            rows,
            company=company,
            fiscal_year=fiscal_year,
            fiscal_quarter="Q2",
            period_kind="ytd",
            concept=concept,
            filed_on_or_before=filed_on_or_before,
            latest=True,
        )
        if q1 and q2_ytd:
            q2_start, q2_end = _quarter_bounds(company, fiscal_year, "Q2")
            return _record_from_row(
                row=q2_ytd,
                company=company,
                fiscal_year=fiscal_year,
                fiscal_quarter="Q2",
                source_url=source_url,
                source_snapshot=source_snapshot,
                retrieved_at=retrieved_at,
                as_of_date=as_of_date,
                calculation_method="q2_ytd_less_q1",
                calculation_basis=(
                    f"Q2 YTD {dollars_to_billions(q2_ytd['val'])} less Q1 "
                    f"{q1.normalized_value}; latest available fact on or before "
                    f"annual filing {filed_on_or_before}"
                ),
                normalized_value=dollars_to_billions(q2_ytd["val"]) - q1.normalized_value,
                raw_value=Decimal(str(q2_ytd["val"])) - q1.raw_value,
                period_start=q2_start,
                period_end=q2_end,
            )

    if fiscal_quarter == "Q3":
        q2_ytd = _select_row(
            rows,
            company=company,
            fiscal_year=fiscal_year,
            fiscal_quarter="Q2",
            period_kind="ytd",
            concept=concept,
            filed_on_or_before=filed_on_or_before,
            latest=True,
        )
        q3_ytd = _select_row(
            rows,
            company=company,
            fiscal_year=fiscal_year,
            fiscal_quarter="Q3",
            period_kind="ytd",
            concept=concept,
            filed_on_or_before=filed_on_or_before,
            latest=True,
        )
        if q2_ytd and q3_ytd:
            q3_start, q3_end = _quarter_bounds(company, fiscal_year, "Q3")
            return _record_from_row(
                row=q3_ytd,
                company=company,
                fiscal_year=fiscal_year,
                fiscal_quarter="Q3",
                source_url=source_url,
                source_snapshot=source_snapshot,
                retrieved_at=retrieved_at,
                as_of_date=as_of_date,
                calculation_method="q3_ytd_less_q2_ytd",
                calculation_basis=(
                    f"Q3 YTD {dollars_to_billions(q3_ytd['val'])} less Q2 YTD "
                    f"{dollars_to_billions(q2_ytd['val'])}; latest available fact "
                    f"on or before annual filing {filed_on_or_before}"
                ),
                normalized_value=dollars_to_billions(q3_ytd["val"])
                - dollars_to_billions(q2_ytd["val"]),
                raw_value=Decimal(str(q3_ytd["val"])) - Decimal(str(q2_ytd["val"])),
                period_start=q3_start,
                period_end=q3_end,
            )
    return None


def extract_quarterly_capex(
    *,
    companyfacts: dict[str, Any],
    company: str,
    source_url: str,
    source_snapshot: str,
    retrieved_at: datetime | None = None,
    as_of_date: date | None = None,
    concept_aliases: tuple[str, ...] = CAPEX_CONCEPT_ALIASES,
) -> list[ExternalMetricRecord]:
    """Extract quarterly CapEx records without treating YTD rows as quarters."""

    rows = _concept_rows(companyfacts, concept_aliases=concept_aliases)
    fiscal_years = sorted(
        {
            derived[0]
            for row in rows
            if (derived := _derive_period_from_dates(row, company=company)) is not None
        }
    )
    records: list[ExternalMetricRecord] = []

    for fiscal_year in fiscal_years:
        q1_row = _select_row(
            rows,
            company=company,
            fiscal_year=fiscal_year,
            fiscal_quarter="Q1",
            period_kind="exact_quarter",
        )
        q2_exact_row = _select_row(
            rows,
            company=company,
            fiscal_year=fiscal_year,
            fiscal_quarter="Q2",
            period_kind="exact_quarter",
        )
        q2_ytd_row = _select_row(
            rows,
            company=company,
            fiscal_year=fiscal_year,
            fiscal_quarter="Q2",
            period_kind="ytd",
        )
        q3_exact_row = _select_row(
            rows,
            company=company,
            fiscal_year=fiscal_year,
            fiscal_quarter="Q3",
            period_kind="exact_quarter",
        )
        q3_ytd_row = _select_row(
            rows,
            company=company,
            fiscal_year=fiscal_year,
            fiscal_quarter="Q3",
            period_kind="ytd",
        )
        fy_row = _select_row(
            rows,
            company=company,
            fiscal_year=fiscal_year,
            fiscal_quarter="FY",
            period_kind="fy",
        )

        q1_record = None
        q2_record = None
        q3_record = None
        if q1_row:
            q1_record = _record_from_row(
                row=q1_row,
                company=company,
                fiscal_year=fiscal_year,
                fiscal_quarter="Q1",
                source_url=source_url,
                source_snapshot=source_snapshot,
                retrieved_at=retrieved_at,
                as_of_date=as_of_date,
                calculation_method="exact_quarter",
                calculation_basis="Exact Q1 cash-flow CapEx row",
            )
            records.append(q1_record)

        if q2_exact_row:
            q2_record = _record_from_row(
                row=q2_exact_row,
                company=company,
                fiscal_year=fiscal_year,
                fiscal_quarter="Q2",
                source_url=source_url,
                source_snapshot=source_snapshot,
                retrieved_at=retrieved_at,
                as_of_date=as_of_date,
                calculation_method="exact_quarter",
                calculation_basis="Exact Q2 cash-flow CapEx row",
            )
            records.append(q2_record)
        elif q2_ytd_row and q1_record:
            q2_start, q2_end = _quarter_bounds(company, fiscal_year, "Q2")
            q2_value = dollars_to_billions(q2_ytd_row["val"]) - q1_record.normalized_value
            q2_record = _record_from_row(
                row=q2_ytd_row,
                company=company,
                fiscal_year=fiscal_year,
                fiscal_quarter="Q2",
                source_url=source_url,
                source_snapshot=source_snapshot,
                retrieved_at=retrieved_at,
                as_of_date=as_of_date,
                calculation_method="q2_ytd_less_q1",
                calculation_basis=(
                    f"Q2 YTD {dollars_to_billions(q2_ytd_row['val'])} less "
                    f"Q1 {q1_record.normalized_value}"
                ),
                normalized_value=q2_value,
                raw_value=Decimal(str(q2_ytd_row["val"])) - q1_record.raw_value,
                period_start=q2_start,
                period_end=q2_end,
            )
            records.append(q2_record)

        if q3_exact_row:
            q3_record = _record_from_row(
                row=q3_exact_row,
                company=company,
                fiscal_year=fiscal_year,
                fiscal_quarter="Q3",
                source_url=source_url,
                source_snapshot=source_snapshot,
                retrieved_at=retrieved_at,
                as_of_date=as_of_date,
                calculation_method="exact_quarter",
                calculation_basis="Exact Q3 cash-flow CapEx row",
            )
            records.append(q3_record)
        elif q3_ytd_row and q2_ytd_row:
            q3_start, q3_end = _quarter_bounds(company, fiscal_year, "Q3")
            q3_value = dollars_to_billions(q3_ytd_row["val"]) - dollars_to_billions(
                q2_ytd_row["val"]
            )
            q3_record = _record_from_row(
                row=q3_ytd_row,
                company=company,
                fiscal_year=fiscal_year,
                fiscal_quarter="Q3",
                source_url=source_url,
                source_snapshot=source_snapshot,
                retrieved_at=retrieved_at,
                as_of_date=as_of_date,
                calculation_method="q3_ytd_less_q2_ytd",
                calculation_basis=(
                    f"Q3 YTD {dollars_to_billions(q3_ytd_row['val'])} less "
                    f"Q2 YTD {dollars_to_billions(q2_ytd_row['val'])}"
                ),
                normalized_value=q3_value,
                raw_value=Decimal(str(q3_ytd_row["val"])) - Decimal(str(q2_ytd_row["val"])),
                period_start=q3_start,
                period_end=q3_end,
            )
            records.append(q3_record)

        if fy_row:
            annual_filed = fy_row["filed"]
            annual_concept = fy_row["_concept"]
            q1_component = _quarter_record_for_annual(
                rows=rows,
                company=company,
                fiscal_year=fiscal_year,
                fiscal_quarter="Q1",
                concept=annual_concept,
                filed_on_or_before=annual_filed,
                source_url=source_url,
                source_snapshot=source_snapshot,
                retrieved_at=retrieved_at,
                as_of_date=as_of_date,
            )
            q2_component = _quarter_record_for_annual(
                rows=rows,
                company=company,
                fiscal_year=fiscal_year,
                fiscal_quarter="Q2",
                concept=annual_concept,
                filed_on_or_before=annual_filed,
                source_url=source_url,
                source_snapshot=source_snapshot,
                retrieved_at=retrieved_at,
                as_of_date=as_of_date,
            )
            q3_component = _quarter_record_for_annual(
                rows=rows,
                company=company,
                fiscal_year=fiscal_year,
                fiscal_quarter="Q3",
                concept=annual_concept,
                filed_on_or_before=annual_filed,
                source_url=source_url,
                source_snapshot=source_snapshot,
                retrieved_at=retrieved_at,
                as_of_date=as_of_date,
            )
        else:
            q1_component = q2_component = q3_component = None

        if fy_row and q1_component and q2_component and q3_component:
            fy_value = dollars_to_billions(fy_row["val"])
            q4_start, q4_end = _quarter_bounds(company, fiscal_year, "Q4")
            q4_value = (
                fy_value
                - q1_component.normalized_value
                - q2_component.normalized_value
                - q3_component.normalized_value
            )
            data_status = "review" if q4_value < 0 else "validated"
            review_note = (
                "Negative derived Q4 CapEx requires manual review and is excluded from aggregates"
                if q4_value < 0
                else None
            )
            q4_record = _record_from_row(
                row=fy_row,
                company=company,
                fiscal_year=fiscal_year,
                fiscal_quarter="Q4",
                source_url=source_url,
                source_snapshot=source_snapshot,
                retrieved_at=retrieved_at,
                as_of_date=as_of_date,
                calculation_method="fy_less_q1_q2_q3",
                calculation_basis=(
                    f"FY {fy_value} less Q1-Q3 "
                    f"{q1_component.normalized_value}, {q2_component.normalized_value}, "
                    f"{q3_component.normalized_value}; components selected as latest "
                    f"available facts on or before annual filing {annual_filed}"
                ),
                normalized_value=q4_value,
                raw_value=(
                    Decimal(str(fy_row["val"]))
                    - q1_component.raw_value
                    - q2_component.raw_value
                    - q3_component.raw_value
                ),
                period_start=q4_start,
                period_end=q4_end,
                data_status=data_status,
                validation_notes=review_note,
            )
            records.append(q4_record)

    return add_capex_growth_rates(records)


def add_capex_growth_rates(records: list[ExternalMetricRecord]) -> list[ExternalMetricRecord]:
    by_period = {
        (record.company, record.fiscal_year, record.fiscal_quarter): record
        for record in records
        if record.data_status == "validated"
    }
    ordered = sorted(records, key=lambda record: (record.company, record.fiscal_year, record.fiscal_quarter))
    enriched: list[ExternalMetricRecord] = []
    for record in ordered:
        quarter_index = QUARTERS.index(record.fiscal_quarter)
        previous_quarter_key = (
            record.company,
            record.fiscal_year if quarter_index > 0 else record.fiscal_year - 1,
            QUARTERS[quarter_index - 1],
        )
        yoy_key = (record.company, record.fiscal_year - 1, record.fiscal_quarter)
        qoq_record = by_period.get(previous_quarter_key)
        yoy_record = by_period.get(yoy_key)
        qoq = None
        yoy = None
        if record.data_status == "validated" and qoq_record and qoq_record.normalized_value != 0:
            qoq = (record.normalized_value - qoq_record.normalized_value) / qoq_record.normalized_value
        if record.data_status == "validated" and yoy_record and yoy_record.normalized_value != 0:
            yoy = (record.normalized_value - yoy_record.normalized_value) / yoy_record.normalized_value
        enriched.append(
            ExternalMetricRecord(
                **{
                    **record.__dict__,
                    "capex_qoq": qoq,
                    "capex_yoy": yoy,
                }
            )
        )
    return enriched
