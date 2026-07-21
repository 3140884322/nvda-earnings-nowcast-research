"""Build TSMC monthly revenue records with official publication dates."""

from __future__ import annotations

import json
import re
from calendar import month_name
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.data_sources.tsmc_monthly_revenue import parse_monthly_revenue_table


TSMC_OFFICIAL_COLUMNS = [
    "month",
    "revenue_twd",
    "revenue_yoy",
    "official_published_at",
    "source_url",
    "source_document",
    "source_snapshot",
    "published_at_source_snapshot",
    "extraction_method",
    "data_status",
    "validation_notes",
]

MONTH_NAME_TO_NUMBER = {name.lower(): index for index, name in enumerate(month_name) if name}
MONTH_NAME_TO_NUMBER.update(
    {
        "jan": 1,
        "feb": 2,
        "mar": 3,
        "apr": 4,
        "jun": 6,
        "jul": 7,
        "aug": 8,
        "sep": 9,
        "sept": 9,
        "oct": 10,
        "nov": 11,
        "dec": 12,
    }
)


def _parse_month_text(month_text: str, *, year: int) -> date | None:
    normalized = month_text.strip().replace(".", "").lower()
    month_number = MONTH_NAME_TO_NUMBER.get(normalized)
    if not month_number:
        return None
    return date(year, month_number, 1)


def _parse_revenue(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).replace(",", "").strip()
    if not text:
        return None
    return float(text)


def _parse_yoy(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).replace("%", "").strip()
    if not text:
        return None
    return float(text) / 100


def _published_datetime(value: date) -> str:
    return datetime.combine(value, datetime.min.time(), tzinfo=timezone.utc).isoformat()


def _read_snapshot(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _calendar_text_from_snapshot(snapshot: dict[str, Any]) -> str:
    payload = snapshot.get("payload") or {}
    if isinstance(payload, dict):
        return str(payload.get("text") or payload.get("html") or "")
    return ""


def parse_tsmc_calendar_monthly_sales_dates(
    html_or_text: str,
) -> dict[date, date]:
    """Parse official TSMC financial-calendar monthly sales publication dates."""

    text = re.sub(r"\s+", " ", html_or_text)
    pattern = re.compile(
        r"([A-Z][a-z]+ \d{1,2}, \d{4})\s*(?:\([^)]+\))?.{0,500}?"
        r"TSMC Monthly Sales - ([A-Z][a-z]+) (\d{4})",
        flags=re.IGNORECASE,
    )
    result: dict[date, date] = {}
    for match in pattern.finditer(text):
        published = datetime.strptime(match.group(1), "%B %d, %Y").date()
        month_number = MONTH_NAME_TO_NUMBER.get(match.group(2).lower())
        if not month_number:
            continue
        revenue_month = date(int(match.group(3)), month_number, 1)
        result[revenue_month] = published
    return result


def _load_calendar_dates(snapshot_dir: Path) -> tuple[dict[date, date], dict[date, str]]:
    dates: dict[date, date] = {}
    sources: dict[date, str] = {}
    for path in sorted(snapshot_dir.glob("*_TSM_tsmc_monthly_revenue_financial_calendar_*.json")):
        snapshot = _read_snapshot(path)
        parsed = parse_tsmc_calendar_monthly_sales_dates(_calendar_text_from_snapshot(snapshot))
        for month, published in parsed.items():
            dates[month] = published
            sources[month] = str(path)
    return dates, sources


def _monthly_rows_from_snapshot(path: Path) -> list[dict[str, Any]]:
    snapshot = _read_snapshot(path)
    payload = snapshot.get("payload") or {}
    rows = payload.get("parsed_rows") or []
    if not rows and payload.get("text"):
        record = snapshot.get("record", {})
        source_url = str(record.get("source_url", ""))
        year_match = re.search(r"/monthly-revenue/(\d{4})", source_url)
        if year_match:
            rows = parse_monthly_revenue_table(payload["text"], year=int(year_match.group(1)))
    return rows


def build_tsmc_official_monthly_dataframe(snapshot_dir: str | Path) -> pd.DataFrame:
    snapshot_root = Path(snapshot_dir)
    calendar_dates, calendar_sources = _load_calendar_dates(snapshot_root)
    output_rows: list[dict[str, Any]] = []

    for path in sorted(snapshot_root.glob("*_TSM_tsmc_monthly_revenue_*.json")):
        if "financial_calendar" in path.name:
            continue
        snapshot = _read_snapshot(path)
        record = snapshot.get("record", {})
        source_url = str(record.get("source_url", ""))
        for raw in _monthly_rows_from_snapshot(path):
            month = _parse_month_text(str(raw.get("month", "")), year=int(raw["year"]))
            revenue = _parse_revenue(raw.get("raw_revenue"))
            yoy = _parse_yoy(raw.get("raw_yoy_change"))
            if month is None or revenue is None or yoy is None:
                continue
            official_date = calendar_dates.get(month)
            if official_date is None:
                status = "unavailable"
                published_at = ""
                notes = "Official monthly sales publication date not found in snapshots"
                published_source = ""
            else:
                status = "validated"
                published_at = _published_datetime(official_date)
                notes = "Revenue value from official monthly revenue page; publication date from official financial calendar"
                published_source = calendar_sources.get(month, "")
            output_rows.append(
                {
                    "month": month.isoformat(),
                    "revenue_twd": revenue,
                    "revenue_yoy": yoy,
                    "official_published_at": published_at,
                    "source_url": source_url,
                    "source_document": "TSMC official monthly revenue page",
                    "source_snapshot": str(path),
                    "published_at_source_snapshot": published_source,
                    "extraction_method": "official_monthly_page_plus_financial_calendar",
                    "data_status": status,
                    "validation_notes": notes,
                }
            )

    if not output_rows:
        return pd.DataFrame(columns=TSMC_OFFICIAL_COLUMNS)
    return (
        pd.DataFrame(output_rows, columns=TSMC_OFFICIAL_COLUMNS)
        .drop_duplicates(["month"], keep="last")
        .sort_values(["month", "data_status"])
        .reset_index(drop=True)
    )
