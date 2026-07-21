"""Build official text document manifest and signal tables for phase 3B."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd

from src.extraction.official_text_signal_extractor import (
    ExtractedOfficialSignal,
    extract_official_text_signals,
)


COMPANY_NAMES = {
    "MSFT": "Microsoft Corporation",
    "GOOGL": "Alphabet Inc.",
    "AMZN": "Amazon.com, Inc.",
    "META": "Meta Platforms, Inc.",
    "NVDA": "NVIDIA Corporation",
}

DOCUMENT_MANIFEST_COLUMNS = [
    "company",
    "ticker",
    "fiscal_year",
    "fiscal_quarter",
    "period_start",
    "period_end",
    "document_type",
    "published_at",
    "source_url",
    "source_document",
    "source_snapshot",
    "sec_form",
    "accession_number",
    "fetch_status",
    "parse_status",
    "content_hash",
    "validation_notes",
]

OFFICIAL_SIGNAL_COLUMNS = [
    "company",
    "ticker",
    "signal_category",
    "metric_name",
    "metric_value",
    "metric_unit",
    "growth_basis",
    "comparison_basis",
    "source_period",
    "published_at",
    "exact_source_text",
    "source_document",
    "source_url",
    "source_snapshot",
    "extraction_method",
    "review_status",
    "confidence",
    "data_status",
    "validation_notes",
    "guidance_period",
    "previous_guidance_low",
    "previous_guidance_high",
    "previous_guidance_midpoint",
    "new_guidance_low",
    "new_guidance_high",
    "new_guidance_midpoint",
    "guidance_revision_pct",
    "guidance_direction",
    "guidance_type",
    "signal_name",
    "signal_direction",
    "signal_strength",
    "normalized_signal",
    "matched_phrase",
    "accession_number",
    "metric_definition_version",
    "comparability_status",
    "current_revenue",
    "prior_year_revenue",
    "calculation_formula",
]

REVIEW_COLUMNS = [
    "company",
    "ticker",
    "source_period",
    "published_at",
    "source_document",
    "source_url",
    "source_snapshot",
    "accession_number",
    "review_reason",
    "exact_source_text",
    "recommended_action",
    "data_status",
]


@dataclass(frozen=True)
class OfficialTextDocument:
    company: str
    ticker: str
    fiscal_year: int | None
    fiscal_quarter: str
    period_start: date | None
    period_end: date | None
    document_type: str
    published_at: datetime | None
    source_url: str
    source_document: str
    source_snapshot: str
    sec_form: str
    accession_number: str
    fetch_status: str
    parse_status: str
    content_hash: str
    validation_notes: str
    text: str

    @property
    def source_period(self) -> str:
        if self.fiscal_year and self.fiscal_quarter:
            return f"FY{self.fiscal_year} {self.fiscal_quarter}"
        return ""


def parse_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def parse_date(value: str | None) -> date | None:
    if not value:
        return None
    return date.fromisoformat(value)


def _calendar_quarter(month: int) -> str:
    quarter_map = {3: "Q1", 6: "Q2", 9: "Q3", 12: "Q4"}
    return quarter_map.get(month, "")


def _infer_fiscal_period_from_report_date(
    *,
    ticker: str,
    report_date_text: str | None,
) -> tuple[int | None, str]:
    report_date = parse_date(report_date_text)
    if report_date is None:
        return None, ""
    calendar_quarter = _calendar_quarter(report_date.month)
    if not calendar_quarter:
        return None, ""
    if ticker == "MSFT":
        msft_quarter_map = {9: "Q1", 12: "Q2", 3: "Q3", 6: "Q4"}
        fiscal_year = report_date.year + 1 if report_date.month in {9, 12} else report_date.year
        return fiscal_year, msft_quarter_map[report_date.month]
    if ticker in {"AMZN", "GOOGL", "META"}:
        return report_date.year, calendar_quarter
    return None, ""


def content_hash(text: str) -> str:
    if not text:
        return ""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _payload_text(payload: Any) -> str:
    if not isinstance(payload, dict):
        return ""
    for key in ["text", "html", "content"]:
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def _is_directory_snapshot(record: dict[str, Any], text: str) -> bool:
    url = str(record.get("source_url", "")).lower()
    document_type = str(record.get("document_type") or record.get("extra", {}).get("document_type") or "")
    if "directory" in document_type.lower():
        return True
    directory_markers = [
        "/investor/earnings",
        "/quarterly-results",
        "section=quarterlyearnings",
        "abc.xyz/investor/",
        "ir.aboutamazon.com/",
        "investor.atmeta.com/",
    ]
    if record.get("published_at"):
        return False
    return any(marker in url for marker in directory_markers) and bool(text)


def document_from_snapshot(path: str | Path) -> OfficialTextDocument:
    snapshot_path = Path(path)
    with snapshot_path.open("r", encoding="utf-8") as handle:
        snapshot = json.load(handle)
    record = snapshot.get("record") or {}
    extra = record.get("extra") or {}
    text = _payload_text(snapshot.get("payload"))
    ticker = str(record.get("ticker") or extra.get("ticker") or "").upper()
    company = COMPANY_NAMES.get(ticker, str(record.get("source_name") or ticker))
    published_at = parse_datetime(record.get("published_at"))
    fiscal_year = record.get("fiscal_year")
    inferred_fiscal_year, inferred_fiscal_quarter = _infer_fiscal_period_from_report_date(
        ticker=ticker,
        report_date_text=extra.get("report_date"),
    )
    fiscal_year = fiscal_year if fiscal_year not in (None, "") else inferred_fiscal_year
    fiscal_quarter = str(record.get("fiscal_quarter") or inferred_fiscal_quarter or "")
    document_type = str(
        record.get("document_type")
        or extra.get("document_type")
        or record.get("metric_name")
        or "official_text_document"
    )
    fetch_status = str(record.get("status") or "unavailable")

    if fetch_status != "fetched":
        parse_status = "unavailable"
        notes = record.get("error_message") or "Document snapshot fetch status is not fetched"
    elif _is_directory_snapshot(record, text):
        parse_status = "directory_snapshot_only"
        notes = "Directory page snapshot only; not an individual quarterly official document"
    elif not text.strip():
        parse_status = "unavailable"
        notes = "Snapshot has no text payload"
    elif published_at is None:
        parse_status = "unavailable"
        notes = "Document published_at is unavailable; retrieved_at is not used as a substitute"
    else:
        parse_status = "parsed"
        notes = "Individual official document text available for deterministic parsing"

    return OfficialTextDocument(
        company=company,
        ticker=ticker,
        fiscal_year=int(fiscal_year) if fiscal_year not in (None, "") else None,
        fiscal_quarter=fiscal_quarter,
        period_start=parse_date(record.get("period_start")),
        period_end=parse_date(record.get("period_end")),
        document_type=document_type,
        published_at=published_at,
        source_url=str(record.get("source_url") or ""),
        source_document=str(record.get("source_document") or record.get("source_name") or ""),
        source_snapshot=str(snapshot_path),
        sec_form=str(extra.get("sec_form") or ""),
        accession_number=str(extra.get("accession_number") or ""),
        fetch_status=fetch_status,
        parse_status=parse_status,
        content_hash=content_hash(text),
        validation_notes=notes,
        text=text,
    )


def _manifest_row(document: OfficialTextDocument) -> dict[str, Any]:
    return {
        "company": document.company,
        "ticker": document.ticker,
        "fiscal_year": document.fiscal_year or "",
        "fiscal_quarter": document.fiscal_quarter,
        "period_start": document.period_start.isoformat() if document.period_start else "",
        "period_end": document.period_end.isoformat() if document.period_end else "",
        "document_type": document.document_type,
        "published_at": document.published_at.isoformat() if document.published_at else "",
        "source_url": document.source_url,
        "source_document": document.source_document,
        "source_snapshot": document.source_snapshot,
        "sec_form": document.sec_form,
        "accession_number": document.accession_number,
        "fetch_status": document.fetch_status,
        "parse_status": document.parse_status,
        "content_hash": document.content_hash,
        "validation_notes": document.validation_notes,
    }


def _signal_row(signal: ExtractedOfficialSignal) -> dict[str, Any]:
    row = asdict(signal)
    row["published_at"] = signal.published_at.isoformat()
    for key, value in list(row.items()):
        if isinstance(value, Decimal):
            row[key] = str(value)
        elif value is None:
            row[key] = ""
    return {column: row.get(column, "") for column in OFFICIAL_SIGNAL_COLUMNS}


def _review_row(document: OfficialTextDocument, reason: str, exact_text: str = "") -> dict[str, Any]:
    return {
        "company": document.company,
        "ticker": document.ticker,
        "source_period": document.source_period,
        "published_at": document.published_at.isoformat() if document.published_at else "",
        "source_document": document.source_document,
        "source_url": document.source_url,
        "source_snapshot": document.source_snapshot,
        "accession_number": document.accession_number,
        "review_reason": reason,
        "exact_source_text": exact_text,
        "recommended_action": "Obtain or review the individual official quarterly document snapshot",
        "data_status": "review",
    }


def build_official_text_signal_tables(
    *,
    snapshot_dir: str | Path,
    tickers: tuple[str, ...] = ("MSFT", "GOOGL", "AMZN", "META", "NVDA"),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    documents: list[OfficialTextDocument] = []
    for path in sorted(Path(snapshot_dir).glob("*.json")):
        try:
            document = document_from_snapshot(path)
        except (json.JSONDecodeError, OSError, ValueError):
            continue
        if document.ticker not in tickers:
            continue
        if document.document_type in {"submissions", "companyfacts", "raw"}:
            continue
        if document.document_type == "raw" and "company_ir" not in document.source_snapshot:
            continue
        if document.fetch_status == "fetched" and document.source_url:
            documents.append(document)

    manifest_rows = [_manifest_row(document) for document in documents]
    signal_rows: list[dict[str, Any]] = []
    review_rows: list[dict[str, Any]] = []
    seen_signals: set[tuple[str, str, str, str, str]] = set()

    for document in documents:
        if document.parse_status != "parsed":
            if document.parse_status in {"directory_snapshot_only", "unavailable"}:
                review_rows.append(_review_row(document, document.validation_notes))
            continue
        signals = extract_official_text_signals(
            company=document.company,
            ticker=document.ticker,
            text=document.text,
            source_period=document.source_period,
            published_at=document.published_at,
            source_document=document.source_document,
            source_url=document.source_url,
            source_snapshot=document.source_snapshot,
            accession_number=document.accession_number,
        )
        if not signals:
            review_rows.append(_review_row(document, "No supported Phase 3B signals parsed"))
        for signal in signals:
            key = (
                signal.ticker,
                signal.signal_category,
                signal.metric_name,
                signal.growth_basis,
                signal.published_at.isoformat(),
                signal.source_document,
                signal.accession_number,
                signal.exact_source_text.lower(),
            )
            if key in seen_signals:
                continue
            seen_signals.add(key)
            signal_rows.append(_signal_row(signal))
            if signal.data_status != "validated":
                review_rows.append(
                    _review_row(
                        document,
                        signal.validation_notes,
                        exact_text=signal.exact_source_text,
                    )
                )

    manifest_df = pd.DataFrame(manifest_rows, columns=DOCUMENT_MANIFEST_COLUMNS)
    signals_df = pd.DataFrame(signal_rows, columns=OFFICIAL_SIGNAL_COLUMNS)
    review_df = pd.DataFrame(review_rows, columns=REVIEW_COLUMNS)
    return manifest_df, signals_df, review_df
