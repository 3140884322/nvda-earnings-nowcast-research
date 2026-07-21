"""SEC-based NVIDIA historical guidance backfill helpers for Phase 4B.2.

This module locates official SEC filings and parses saved SEC exhibit
snapshots. It does not train models, fill missing values, or create trading
signals.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from src.data_models import DataUnavailableError
from src.data_sources.sec_edgar import normalize_cik
from src.datasets.nvda_guidance_actuals import (
    NVDA_COMPANYFACTS_URL,
    _guidance_row,
    find_latest_companyfacts_snapshot,
)
from src.extraction.nvda_actual_revenue_extractor import extract_actual_revenue
from src.extraction.nvda_actual_revenue_extractor import (
    extract_actual_revenue_from_sec_earnings_release,
)
from src.extraction.nvda_guidance_extractor import (
    NvdaGuidanceRecord,
    extract_guidance_from_release,
    html_to_text,
    parse_press_release_date,
    parse_result_period_from_title,
)
from src.fiscal_calendar import nvidia_fiscal_quarter_ends
from src.validation.guidance_actual_validation import assert_valid_guidance_actuals


NVDA_TICKER = "NVDA"
NVDA_CIK = "0001045810"
HISTORICAL_TARGET_QUARTERS = [
    (2022, "Q4"),
    (2023, "Q1"),
    (2023, "Q2"),
    (2023, "Q3"),
    (2023, "Q4"),
    (2024, "Q1"),
]
GUIDANCE_SOURCE_COLUMNS = [
    "guidance_source_form",
    "guidance_accession_number",
    "guidance_exhibit_type",
]
ACTUAL_SOURCE_DETAIL_COLUMNS = {
    "actual_source_type": "sec_companyfacts",
    "actual_source_priority": 1,
    "actual_calculation_method": "",
    "actual_crosscheck_source": "",
    "actual_crosscheck_difference": "",
}
BACKFILL_REVIEW_COLUMNS = [
    "target_fiscal_year",
    "target_fiscal_quarter",
    "source_url",
    "source_snapshot",
    "accession_number",
    "source_form",
    "exhibit_type",
    "review_status",
    "data_status",
    "root_cause",
    "recommended_action",
    "validation_notes",
]


@dataclass(frozen=True)
class FilingCandidate:
    ticker: str
    cik: str
    accession_number: str
    form: str
    filing_date: date
    report_date: date | None
    accepted_at: datetime | None
    primary_document: str
    source_url: str

    @property
    def accession_nodash(self) -> str:
        return self.accession_number.replace("-", "")


@dataclass(frozen=True)
class SecDocumentCandidate:
    filing: FilingCandidate
    document_name: str
    exhibit_type: str
    document_role: str
    source_url: str

    @property
    def dedupe_key(self) -> tuple[str, str]:
        return (self.filing.accession_number, self.document_name.lower())


@dataclass(frozen=True)
class ReleaseDocument:
    fiscal_year: int
    fiscal_quarter: str
    published_at: datetime
    source_url: str
    source_document: str
    source_snapshot: str
    source_form: str
    accession_number: str
    exhibit_type: str
    document_role: str
    text: str


@dataclass(frozen=True)
class ParsedGuidanceDocument:
    release: ReleaseDocument
    guidance_record: NvdaGuidanceRecord


def _parse_date(value: Any) -> date | None:
    if value in (None, ""):
        return None
    return date.fromisoformat(str(value))


def _parse_datetime(value: Any) -> datetime | None:
    if value in (None, ""):
        return None
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _archive_base_url(cik: str | int, accession_number: str) -> str:
    return (
        "https://www.sec.gov/Archives/edgar/data/"
        f"{int(normalize_cik(cik))}/{accession_number.replace('-', '')}"
    )


def archive_index_url(cik: str | int, accession_number: str) -> str:
    return f"{_archive_base_url(cik, accession_number)}/index.json"


def document_url(cik: str | int, accession_number: str, document_name: str) -> str:
    return f"{_archive_base_url(cik, accession_number)}/{document_name}"


def discover_filings_from_submissions(
    submissions: dict[str, Any],
    *,
    ticker: str = NVDA_TICKER,
    cik: str | int | None = None,
    start_date: date,
    end_date: date,
    forms: Iterable[str] = ("8-K", "10-Q", "10-K"),
) -> list[FilingCandidate]:
    """Return official filing candidates from an SEC submissions payload."""

    normalized_cik = normalize_cik(cik or submissions.get("cik") or NVDA_CIK)
    wanted_forms = set(forms)
    recent = submissions.get("filings", {}).get("recent", {})
    candidates: list[FilingCandidate] = []
    for index, form in enumerate(recent.get("form", [])):
        filing_date = _parse_date(_list_get(recent.get("filingDate", []), index))
        accession = _list_get(recent.get("accessionNumber", []), index)
        primary_document = _list_get(recent.get("primaryDocument", []), index)
        if not filing_date or not accession or not primary_document:
            continue
        if form not in wanted_forms:
            continue
        if filing_date < start_date or filing_date > end_date:
            continue
        candidates.append(
            FilingCandidate(
                ticker=ticker.upper(),
                cik=normalized_cik,
                accession_number=str(accession),
                form=str(form),
                filing_date=filing_date,
                report_date=_parse_date(_list_get(recent.get("reportDate", []), index)),
                accepted_at=_parse_datetime(
                    _list_get(recent.get("acceptanceDateTime", []), index)
                ),
                primary_document=str(primary_document),
                source_url=document_url(normalized_cik, str(accession), str(primary_document)),
            )
        )
    return sorted(candidates, key=lambda row: (row.filing_date, row.accession_number))


def _list_get(values: list[Any], index: int) -> Any:
    return values[index] if index < len(values) else None


def _is_text_document(name: str) -> bool:
    lowered = name.lower()
    return lowered.endswith((".htm", ".html", ".txt", ".xml"))


def _exhibit_type_from_item(item: dict[str, Any], document_name: str) -> str:
    raw = str(item.get("type") or item.get("description") or "").upper()
    match = re.search(r"EX[-\s]?(99(?:\.\d+)?)", raw)
    if match:
        return f"EX-{match.group(1)}"
    lowered = document_name.lower()
    match = re.search(r"ex(?:hibit)?[-_]?99[-_.]?(\d+)?", lowered)
    if match:
        suffix = match.group(1)
        return f"EX-99.{suffix}" if suffix else "EX-99"
    if _looks_like_nvda_cfo_commentary(document_name):
        return "CFO_COMMENTARY"
    if _looks_like_nvda_earnings_release(document_name):
        return "EARNINGS_RELEASE"
    return ""


def _looks_like_nvda_cfo_commentary(document_name: str) -> bool:
    lowered = document_name.lower()
    return bool(re.search(r"q[1-4]fy\d{2}cfocommentary", lowered))


def _looks_like_nvda_earnings_release(document_name: str) -> bool:
    lowered = document_name.lower()
    if "pressrelease" in lowered or lowered == "pressrelease.htm":
        return True
    return bool(re.search(r"q[1-4]fy\d{2}pr", lowered))


def _document_role(
    *,
    filing: FilingCandidate,
    document_name: str,
    exhibit_type: str,
) -> str:
    if document_name.lower() == filing.primary_document.lower():
        return "primary"
    if exhibit_type.startswith("EX-99"):
        return "earnings_exhibit"
    if exhibit_type == "EARNINGS_RELEASE":
        return "earnings_release"
    if exhibit_type == "CFO_COMMENTARY":
        return "cfo_commentary"
    return "supporting_document"


def discover_sec_documents_from_archive_index(
    index_json: dict[str, Any],
    *,
    filing: FilingCandidate,
    include_primary: bool = True,
    include_exhibits: Iterable[str] = (
        "EX-99.1",
        "EX-99.2",
        "EX-99",
        "EARNINGS_RELEASE",
        "CFO_COMMENTARY",
    ),
) -> list[SecDocumentCandidate]:
    """Select filing primary document and likely earnings exhibits from index.json."""

    allowed_exhibits = set(include_exhibits)
    items = index_json.get("directory", {}).get("item", [])
    candidates: list[SecDocumentCandidate] = []
    seen: set[tuple[str, str]] = set()
    for item in items:
        name = str(item.get("name") or "")
        if not name or not _is_text_document(name):
            continue
        exhibit_type = _exhibit_type_from_item(item, name)
        is_primary = name.lower() == filing.primary_document.lower()
        if not is_primary and exhibit_type not in allowed_exhibits:
            continue
        if is_primary and not include_primary:
            continue
        role = _document_role(
            filing=filing,
            document_name=name,
            exhibit_type=exhibit_type,
        )
        candidate = SecDocumentCandidate(
            filing=filing,
            document_name=name,
            exhibit_type=exhibit_type or "primary",
            document_role=role,
            source_url=document_url(filing.cik, filing.accession_number, name),
        )
        if candidate.dedupe_key in seen:
            continue
        seen.add(candidate.dedupe_key)
        candidates.append(candidate)
    return candidates


def _payload_text(payload: Any) -> str:
    if not isinstance(payload, dict):
        return ""
    for key in ("html", "text", "content"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def release_document_from_snapshot(path: str | Path) -> ReleaseDocument:
    snapshot_path = Path(path)
    with snapshot_path.open("r", encoding="utf-8") as handle:
        snapshot = json.load(handle)
    record = snapshot.get("record") or {}
    extra = record.get("extra") or {}
    ticker = str(record.get("ticker") or "").upper()
    if ticker != NVDA_TICKER:
        raise DataUnavailableError(f"Snapshot is not an NVDA document: {snapshot_path}")
    payload = snapshot.get("payload")
    text = _payload_text(payload)
    if not text:
        raise DataUnavailableError(f"Snapshot has no text/html payload: {snapshot_path}")
    normalized_text = html_to_text(text)
    fiscal_year, fiscal_quarter = parse_result_period_from_title(normalized_text)
    published_at = _parse_datetime(record.get("published_at")) or parse_press_release_date(
        normalized_text
    )
    return ReleaseDocument(
        fiscal_year=fiscal_year,
        fiscal_quarter=fiscal_quarter,
        published_at=published_at,
        source_url=str(record.get("source_url") or ""),
        source_document=str(record.get("source_document") or record.get("source_name") or ""),
        source_snapshot=str(snapshot_path),
        source_form=str(extra.get("sec_form") or ""),
        accession_number=str(extra.get("accession_number") or ""),
        exhibit_type=str(extra.get("exhibit_type") or record.get("document_type") or ""),
        document_role=str(extra.get("document_role") or record.get("document_type") or ""),
        text=text,
    )


def _release_priority(release: ReleaseDocument) -> tuple[int, str]:
    role = release.document_role.lower()
    document = release.source_document.lower()
    if role in {"earnings_release", "earnings_exhibit"} or "pr.htm" in document:
        return (0, document)
    if "pressrelease" in document:
        return (0, document)
    if role == "cfo_commentary" or "cfocommentary" in document:
        return (1, document)
    return (2, document)


def _is_candidate_nvda_sec_snapshot(path: Path) -> bool:
    try:
        with path.open("r", encoding="utf-8") as handle:
            snapshot = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return False
    record = snapshot.get("record") or {}
    if str(record.get("ticker") or "").upper() != NVDA_TICKER:
        return False
    if record.get("source_type") != "sec_edgar":
        return False
    payload = snapshot.get("payload")
    if not isinstance(payload, dict):
        return False
    if "facts" in payload or "filings" in payload:
        return False
    return bool(_payload_text(payload))


def find_nvda_sec_document_snapshots(snapshot_dir: str | Path) -> list[Path]:
    root = Path(snapshot_dir)
    return sorted(
        path
        for path in root.glob("*_NVDA_sec_edgar_*.json")
        if _is_candidate_nvda_sec_snapshot(path)
    )


def parse_guidance_documents_from_snapshots(
    snapshot_paths: Iterable[str | Path],
) -> tuple[list[ParsedGuidanceDocument], pd.DataFrame]:
    parsed: list[ParsedGuidanceDocument] = []
    review_rows: list[dict[str, Any]] = []
    seen_accession_docs: set[tuple[str, str]] = set()
    for path in snapshot_paths:
        try:
            release = release_document_from_snapshot(path)
        except DataUnavailableError as exc:
            review_rows.append(_review_row_from_path(path, "unparseable_release_identity", str(exc)))
            continue
        dedupe_key = (release.accession_number, release.source_document.lower())
        if release.accession_number and dedupe_key in seen_accession_docs:
            continue
        seen_accession_docs.add(dedupe_key)
        try:
            guidance_record = extract_guidance_from_release(
                html_text=release.text,
                source_url=release.source_url,
                source_document=release.source_document,
                source_snapshot=release.source_snapshot,
            )
            guidance_record = replace(
                guidance_record,
                guidance_published_at=release.published_at,
            )
        except DataUnavailableError as exc:
            review_rows.append(_review_row(release, "needs_review", "unavailable", str(exc)))
            continue
        if guidance_record.guidance.review_status != "auto_passed":
            review_rows.append(
                _review_row(
                    release,
                    guidance_record.guidance.review_status,
                    "unavailable",
                    guidance_record.guidance.validation_notes
                    or "Guidance sentence requires manual review",
                )
            )
            continue
        parsed.append(ParsedGuidanceDocument(release=release, guidance_record=guidance_record))
    review_df = pd.DataFrame(review_rows, columns=BACKFILL_REVIEW_COLUMNS)
    return parsed, review_df


def _review_row_from_path(
    path: str | Path,
    root_cause: str,
    notes: str,
) -> dict[str, Any]:
    return {
        "target_fiscal_year": "",
        "target_fiscal_quarter": "",
        "source_url": "",
        "source_snapshot": str(path),
        "accession_number": "",
        "source_form": "",
        "exhibit_type": "",
        "review_status": "needs_review",
        "data_status": "unavailable",
        "root_cause": root_cause,
        "recommended_action": "Inspect SEC document manually before use",
        "validation_notes": notes,
    }


def _review_row(
    release: ReleaseDocument,
    review_status: str,
    data_status: str,
    notes: str,
    *,
    target: tuple[int, str] | None = None,
    root_cause: str = "guidance_parse_unavailable",
) -> dict[str, Any]:
    return {
        "target_fiscal_year": target[0] if target else "",
        "target_fiscal_quarter": target[1] if target else "",
        "source_url": release.source_url,
        "source_snapshot": release.source_snapshot,
        "accession_number": release.accession_number,
        "source_form": release.source_form,
        "exhibit_type": release.exhibit_type,
        "review_status": review_status,
        "data_status": data_status,
        "root_cause": root_cause,
        "recommended_action": "Confirm official SEC exhibit text and mapping before use",
        "validation_notes": notes,
    }


def _missing_review_row(
    target: tuple[int, str],
    root_cause: str,
    notes: str,
) -> dict[str, Any]:
    return {
        "target_fiscal_year": target[0],
        "target_fiscal_quarter": target[1],
        "source_url": "",
        "source_snapshot": "",
        "accession_number": "",
        "source_form": "",
        "exhibit_type": "",
        "review_status": "missing_official_source",
        "data_status": "unavailable",
        "root_cause": root_cause,
        "recommended_action": "Run SEC historical document download and re-run backfill",
        "validation_notes": notes,
    }


def _ensure_guidance_source_columns(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()
    for column in GUIDANCE_SOURCE_COLUMNS:
        if column not in output.columns:
            output[column] = ""
    for column, default in ACTUAL_SOURCE_DETAIL_COLUMNS.items():
        if column not in output.columns:
            output[column] = default
        else:
            output[column] = output[column].fillna(default)
    return output


def backfill_guidance_actuals_from_sec_snapshots(
    *,
    existing_df: pd.DataFrame,
    snapshot_dir: str | Path,
    companyfacts_snapshot_path: str | Path | None = None,
    desired_targets: Iterable[tuple[int, str]] = HISTORICAL_TARGET_QUARTERS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Extend the NVIDIA guidance/actual dataset using saved official SEC docs.

    If no suitable SEC release snapshots are present, the returned dataset keeps
    the existing rows unchanged and emits unavailable review rows for the desired
    historical targets.
    """

    existing = _ensure_guidance_source_columns(existing_df)
    desired = list(desired_targets)
    desired_set = set(desired)
    existing = existing[
        ~existing.apply(
            lambda row: (
                int(row["target_fiscal_year"]),
                str(row["target_fiscal_quarter"]),
            )
            in desired_set,
            axis=1,
        )
    ].copy()
    snapshot_paths = find_nvda_sec_document_snapshots(snapshot_dir)
    parsed_docs, parse_review_df = parse_guidance_documents_from_snapshots(snapshot_paths)

    existing_keys = set(
        zip(existing["target_fiscal_year"].astype(int), existing["target_fiscal_quarter"])
    )
    parsed_by_target: dict[tuple[int, str], ParsedGuidanceDocument] = {}
    release_by_period: dict[tuple[int, str], ReleaseDocument] = {}
    for doc in sorted(parsed_docs, key=lambda item: _release_priority(item.release)):
        target_key = (
            doc.guidance_record.target_fiscal_year,
            doc.guidance_record.target_fiscal_quarter,
        )
        issued_key = (doc.release.fiscal_year, doc.release.fiscal_quarter)
        parsed_by_target.setdefault(target_key, doc)
        release_by_period.setdefault(issued_key, doc.release)

    review_rows = (
        parse_review_df.to_dict("records") if not parse_review_df.empty else []
    )
    added_rows: list[dict[str, Any]] = []
    companyfacts: dict[str, Any] | None = None
    companyfacts_path: Path | None = None
    if companyfacts_snapshot_path is None:
        try:
            companyfacts_path = find_latest_companyfacts_snapshot(Path(snapshot_dir))
        except FileNotFoundError:
            companyfacts_path = None
    else:
        companyfacts_path = Path(companyfacts_snapshot_path)
    if companyfacts_path is not None:
        with companyfacts_path.open("r", encoding="utf-8") as handle:
            companyfacts = json.load(handle).get("payload")

    for target in desired:
        if target in existing_keys:
            continue
        parsed_guidance = parsed_by_target.get(target)
        if parsed_guidance is None:
            review_rows.append(
                _missing_review_row(
                    target,
                    "missing_guidance_sec_exhibit_snapshot",
                    "No parsed official SEC exhibit guidance snapshot for target quarter",
                )
            )
            continue
        if companyfacts is None or companyfacts_path is None:
            review_rows.append(
                _review_row(
                    parsed_guidance.release,
                    "needs_review",
                    "unavailable",
                    "No NVDA SEC companyfacts snapshot available for actual revenue",
                    target=target,
                    root_cause="missing_companyfacts_snapshot",
                )
            )
            continue
        actual_release = release_by_period.get(target)
        if actual_release is None:
            review_rows.append(
                _review_row(
                    parsed_guidance.release,
                    "needs_review",
                    "unavailable",
                    "No official release snapshot for actual revenue publication date",
                    target=target,
                    root_cause="missing_actual_release_snapshot",
                )
            )
            continue
        try:
            companyfacts_error = ""
            try:
                actual_record = extract_actual_revenue(
                    companyfacts=companyfacts,
                    fiscal_year=target[0],
                    fiscal_quarter=target[1],
                    source_url=NVDA_COMPANYFACTS_URL,
                    source_snapshot=str(companyfacts_path),
                )
            except DataUnavailableError as exc:
                companyfacts_error = str(exc)
                actual_record = extract_actual_revenue_from_sec_earnings_release(
                    html_text=actual_release.text,
                    fiscal_year=target[0],
                    fiscal_quarter=target[1],
                    published_at=actual_release.published_at,
                    source_url=actual_release.source_url,
                    source_document=actual_release.source_document,
                    source_snapshot=actual_release.source_snapshot,
                    sec_form=actual_release.source_form,
                    accession_number=actual_release.accession_number,
                    crosscheck_source=f"companyfacts_unavailable: {companyfacts_error}",
                )
            row = _guidance_row(
                parsed_guidance.guidance_record,
                actual_record,
                actual_release.text,
                actual_ir_source_url=actual_release.source_url,
                actual_ir_source_document=actual_release.source_document,
                actual_ir_source_snapshot=actual_release.source_snapshot,
                actual_ir_published_at_override=actual_release.published_at,
            )
            row["guidance_source_form"] = parsed_guidance.release.source_form
            row["guidance_accession_number"] = parsed_guidance.release.accession_number
            row["guidance_exhibit_type"] = parsed_guidance.release.exhibit_type
            added_rows.append(row)
        except (DataUnavailableError, RuntimeError, ValueError) as exc:
            review_rows.append(
                _review_row(
                    parsed_guidance.release,
                    "needs_review",
                    "unavailable",
                    str(exc),
                    target=target,
                    root_cause="actual_revenue_or_crosscheck_unavailable",
                )
            )

    if added_rows:
        combined = pd.concat([existing, pd.DataFrame(added_rows)], ignore_index=True)
    else:
        combined = existing
    combined = combined.sort_values(
        ["target_period_end", "target_fiscal_year", "target_fiscal_quarter"]
    ).reset_index(drop=True)
    assert_valid_guidance_actuals(combined)
    review_df = pd.DataFrame(review_rows, columns=BACKFILL_REVIEW_COLUMNS)
    added_df = pd.DataFrame(added_rows)
    return combined, review_df, added_df


def max_contiguous_quarter_range(df: pd.DataFrame) -> tuple[str, str, int]:
    if df.empty:
        return "", "", 0
    ordered = df.sort_values("target_period_end")
    labels = [
        f"FY{int(row['target_fiscal_year'])} {row['target_fiscal_quarter']}"
        for _, row in ordered.iterrows()
    ]
    return labels[0], labels[-1], len(labels)


def target_period_end_for_label(fiscal_year: int, fiscal_quarter: str) -> date:
    return nvidia_fiscal_quarter_ends(fiscal_year)[int(fiscal_quarter[1]) - 1]
