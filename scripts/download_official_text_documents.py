"""Download official SEC filing documents for phase 3B text extraction.

This is a live script and is intentionally not part of default pytest. It reads
SEC_USER_AGENT from the environment and saves immutable snapshots.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_models import DataUnavailableError, SourceSnapshotRecord, utc_now  # noqa: E402
from src.data_sources.sec_edgar import normalize_cik, parse_recent_filings, validate_sec_user_agent  # noqa: E402
from src.datasets.nvda_sec_backfill import (  # noqa: E402
    FilingCandidate,
    discover_sec_documents_from_archive_index,
)
from src.snapshot_store import SnapshotStore  # noqa: E402


DEFAULT_TICKERS = ["MSFT", "GOOGL", "AMZN", "META", "NVDA"]
RETRY_STATUS_CODES = {429, 500, 502, 503, 504}


def _latest_submissions_snapshot(snapshot_dir: Path, ticker: str) -> Path | None:
    candidates: list[tuple[str, Path]] = []
    for path in snapshot_dir.glob(f"*_{ticker}_sec_edgar_*.json"):
        with path.open("r", encoding="utf-8") as handle:
            snapshot = json.load(handle)
        if "filings" not in (snapshot.get("payload") or {}):
            continue
        candidates.append((snapshot.get("record", {}).get("retrieved_at", ""), path))
    if not candidates:
        return None
    return sorted(candidates)[-1][1]


def _existing_document_keys(snapshot_dir: Path) -> set[tuple[str, str, str]]:
    keys: set[tuple[str, str, str]] = set()
    for path in snapshot_dir.glob("*_sec_edgar_official_text_document_*.json"):
        try:
            with path.open("r", encoding="utf-8") as handle:
                snapshot = json.load(handle)
        except (OSError, json.JSONDecodeError):
            continue
        record = snapshot.get("record") or {}
        extra = record.get("extra") or {}
        ticker = str(record.get("ticker") or extra.get("ticker") or "").upper()
        accession = str(extra.get("accession_number") or "")
        document = str(record.get("source_document") or "").lower()
        if ticker and accession and document:
            keys.add((ticker, accession, document))
    return keys


def _archive_index_snapshots(
    snapshot_dir: Path,
    *,
    ticker: str,
    accessions: set[str],
) -> list[Path]:
    paths: list[Path] = []
    for path in snapshot_dir.glob("*.json"):
        try:
            with path.open("r", encoding="utf-8") as handle:
                snapshot = json.load(handle)
        except (OSError, json.JSONDecodeError):
            continue
        record = snapshot.get("record") or {}
        extra = record.get("extra") or {}
        if str(record.get("ticker") or extra.get("ticker") or "").upper() != ticker:
            continue
        if str(record.get("document_type") or "").lower() != "sec_archive_index":
            continue
        accession = str(extra.get("accession_number") or "")
        if accessions and accession not in accessions:
            continue
        paths.append(path)
    return sorted(paths)


def _filing_candidate_from_recent(row: Any) -> FilingCandidate:
    return FilingCandidate(
        ticker=row.ticker,
        cik=normalize_cik(row.cik),
        accession_number=row.accession_number,
        form=row.form,
        filing_date=row.filing_date,
        report_date=row.report_date,
        accepted_at=row.accepted_at,
        primary_document=row.primary_document or "",
        source_url=row.source_url,
    )


def _archive_payload(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        snapshot = json.load(handle)
    payload = snapshot.get("payload") or {}
    if not isinstance(payload, dict):
        raise DataUnavailableError(f"Archive index snapshot payload is not JSON object: {path}")
    return payload


def _get_text(
    session: requests.Session,
    url: str,
    *,
    timeout: float,
    max_retries: int,
    request_interval: float,
    last_request_at: list[float],
) -> tuple[str, int, str]:
    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        elapsed = time.monotonic() - last_request_at[0]
        remaining = request_interval - elapsed
        if remaining > 0:
            time.sleep(remaining)
        last_request_at[0] = time.monotonic()
        try:
            response = session.get(url, timeout=timeout)
            if response.status_code in RETRY_STATUS_CODES and attempt < max_retries:
                time.sleep(min(2**attempt, 8))
                continue
            if response.status_code >= 400:
                raise DataUnavailableError(f"HTTP {response.status_code}: {url}")
            return response.text, response.status_code, response.headers.get("content-type", "")
        except (requests.RequestException, DataUnavailableError) as exc:
            last_error = exc
            if attempt < max_retries:
                continue
    raise DataUnavailableError(f"Official SEC document unavailable: {url}") from last_error


def main() -> int:
    parser = argparse.ArgumentParser(description="Download official SEC text document snapshots.")
    parser.add_argument("--snapshot-dir", default="data/snapshots")
    parser.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    parser.add_argument("--forms", nargs="+", default=["8-K", "10-Q", "10-K"])
    parser.add_argument("--start-date", default="2023-01-01")
    parser.add_argument("--end-date", default=date.today().isoformat())
    parser.add_argument("--limit-per-company", type=int, default=40)
    parser.add_argument(
        "--candidate-limit",
        type=int,
        default=1000,
        help="Number of recent SEC filings to inspect before date/accession filtering.",
    )
    parser.add_argument("--accessions", nargs="*", default=[])
    parser.add_argument(
        "--from-existing-archive-indexes",
        action="store_true",
        help="Use saved SEC archive index snapshots to locate and download exhibit documents.",
    )
    parser.add_argument(
        "--include-primary",
        action="store_true",
        help="When using archive indexes, also include the filing primary document.",
    )
    parser.add_argument(
        "--list-only",
        action="store_true",
        help="List candidate documents from saved archive indexes without live SEC downloads.",
    )
    parser.add_argument(
        "--attachment-manifest-csv",
        default="data/review/official_text_attachment_manifest.csv",
    )
    parser.add_argument(
        "--allow-existing-duplicates",
        action="store_true",
        help="Allow saving a document even when ticker+accession+filename already exists locally.",
    )
    parser.add_argument("--timeout", type=float, default=20)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--request-interval", type=float, default=0.2)
    args = parser.parse_args()

    if args.list_only and not args.from_existing_archive_indexes:
        raise ValueError("--list-only requires --from-existing-archive-indexes")
    user_agent = "" if args.list_only else validate_sec_user_agent(os.environ.get("SEC_USER_AGENT", ""))
    session = requests.Session()
    if not args.list_only:
        session.headers.update(
            {
                "User-Agent": user_agent,
                "Accept-Encoding": "gzip, deflate",
                "Accept": "text/html,application/xhtml+xml,application/json,application/xml;q=0.9,*/*;q=0.8",
            }
        )
    snapshot_dir = Path(args.snapshot_dir)
    store = SnapshotStore(snapshot_dir)
    start_date = date.fromisoformat(args.start_date)
    end_date = date.fromisoformat(args.end_date)
    last_request_at = [0.0]
    requested_accessions = {value.strip() for value in args.accessions if value.strip()}
    existing_keys = _existing_document_keys(snapshot_dir)
    manifest_rows: list[dict[str, Any]] = []

    for ticker in [ticker.upper() for ticker in args.tickers]:
        submissions_path = _latest_submissions_snapshot(snapshot_dir, ticker)
        if submissions_path is None:
            print(f"{ticker} submissions_snapshot unavailable")
            continue
        with submissions_path.open("r", encoding="utf-8") as handle:
            submissions_snapshot = json.load(handle)
        filings = parse_recent_filings(
            submissions_snapshot["payload"],
            ticker=ticker,
            forms=args.forms,
            limit=args.candidate_limit,
        )
        filings = [
            filing
            for filing in filings
            if filing.filing_date
            and start_date <= filing.filing_date <= end_date
            and (not requested_accessions or filing.accession_number in requested_accessions)
        ]
        filings = sorted(filings, key=lambda row: (row.filing_date, row.accession_number))
        downloaded = 0
        if args.from_existing_archive_indexes:
            filing_map = {filing.accession_number: _filing_candidate_from_recent(filing) for filing in filings}
            archive_paths = _archive_index_snapshots(
                snapshot_dir,
                ticker=ticker,
                accessions=set(filing_map),
            )
            for archive_path in archive_paths:
                with archive_path.open("r", encoding="utf-8") as handle:
                    archive_snapshot = json.load(handle)
                accession = str((archive_snapshot.get("record") or {}).get("extra", {}).get("accession_number") or "")
                filing = filing_map.get(accession)
                if filing is None:
                    continue
                documents = discover_sec_documents_from_archive_index(
                    _archive_payload(archive_path),
                    filing=filing,
                    include_primary=args.include_primary,
                )
                for document in documents:
                    key = (ticker, filing.accession_number, document.document_name.lower())
                    manifest_row = {
                        "ticker": ticker,
                        "accession_number": filing.accession_number,
                        "filing_form": filing.form,
                        "filing_date": filing.filing_date.isoformat(),
                        "document_filename": document.document_name,
                        "exhibit_type": document.exhibit_type,
                        "document_role": document.document_role,
                        "source_url": document.source_url,
                        "archive_index_snapshot": str(archive_path),
                        "download_status": "pending",
                        "http_status": "",
                        "snapshot_path": "",
                        "validation_notes": "",
                    }
                    if key in existing_keys and not args.allow_existing_duplicates:
                        manifest_row["download_status"] = "skipped_existing"
                        manifest_row["validation_notes"] = "ticker+accession+document_filename already saved"
                        manifest_rows.append(manifest_row)
                        print(
                            f"{ticker} endpoint=document accession={filing.accession_number} "
                            f"filename={document.document_name} status=skipped_existing"
                        )
                        continue
                    if args.list_only:
                        manifest_row["download_status"] = "candidate_only"
                        manifest_row["validation_notes"] = "Candidate located from saved archive_index; body not downloaded"
                        manifest_rows.append(manifest_row)
                        print(
                            f"{ticker} endpoint=document_candidate accession={filing.accession_number} "
                            f"form={filing.form} exhibit={document.exhibit_type} "
                            f"filename={document.document_name} source_url={document.source_url}"
                        )
                        continue
                    try:
                        text, http_status, content_type = _get_text(
                            session,
                            document.source_url,
                            timeout=args.timeout,
                            max_retries=args.max_retries,
                            request_interval=args.request_interval,
                            last_request_at=last_request_at,
                        )
                    except DataUnavailableError as exc:
                        manifest_row["download_status"] = "unavailable"
                        manifest_row["validation_notes"] = str(exc)
                        manifest_rows.append(manifest_row)
                        print(
                            f"{ticker} endpoint=document accession={filing.accession_number} "
                            f"filename={document.document_name} status=unavailable error={exc}"
                        )
                        continue
                    retrieved_at = utc_now()
                    record = SourceSnapshotRecord(
                        source_url=document.source_url,
                        source_name=f"{ticker} official SEC {filing.form} filing document",
                        source_type="sec_edgar",
                        status="fetched",
                        retrieved_at=retrieved_at,
                        as_of_date=retrieved_at.date(),
                        ticker=ticker,
                        metric_name="official_text_document",
                        document_type=document.document_role,
                        source_document=document.document_name,
                        published_at=datetime.combine(
                            filing.filing_date,
                            datetime.min.time(),
                            tzinfo=timezone.utc,
                        ),
                        extra={
                            "sec_form": filing.form,
                            "accession_number": filing.accession_number,
                            "report_date": filing.report_date.isoformat() if filing.report_date else "",
                            "exhibit_type": document.exhibit_type,
                            "document_role": document.document_role,
                            "http_status": http_status,
                            "content_type": content_type,
                        },
                    )
                    snapshot_path = store.save(record, payload={"text": text, "content_type": content_type})
                    existing_keys.add(key)
                    downloaded += 1
                    manifest_row["download_status"] = "fetched"
                    manifest_row["http_status"] = http_status
                    manifest_row["snapshot_path"] = str(snapshot_path)
                    manifest_rows.append(manifest_row)
                    print(
                        f"{ticker} endpoint=document accession={filing.accession_number} "
                        f"form={filing.form} exhibit={document.exhibit_type} "
                        f"http_status={http_status} snapshot_path={snapshot_path} "
                        f"retrieved_at={retrieved_at.isoformat()}"
                    )
            continue

        for filing in filings:
            if downloaded >= args.limit_per_company:
                break
            key = (ticker, filing.accession_number, str(filing.primary_document or "").lower())
            if key in existing_keys and not args.allow_existing_duplicates:
                print(
                    f"{ticker} form={filing.form} filed={filing.filing_date} "
                    f"status=skipped_existing accession={filing.accession_number} document={filing.primary_document}"
                )
                continue
            try:
                text, http_status, content_type = _get_text(
                    session,
                    filing.source_url,
                    timeout=args.timeout,
                    max_retries=args.max_retries,
                    request_interval=args.request_interval,
                    last_request_at=last_request_at,
                )
            except DataUnavailableError as exc:
                print(f"{ticker} {filing.form} {filing.filing_date} unavailable {exc}")
                continue

            retrieved_at = utc_now()
            record = SourceSnapshotRecord(
                source_url=filing.source_url,
                source_name=f"{ticker} official SEC {filing.form} filing document",
                source_type="sec_edgar",
                status="fetched",
                retrieved_at=retrieved_at,
                as_of_date=retrieved_at.date(),
                ticker=ticker,
                metric_name="official_text_document",
                document_type="sec_filing_document",
                source_document=filing.primary_document or "",
                published_at=datetime.combine(
                    filing.filing_date,
                    datetime.min.time(),
                    tzinfo=timezone.utc,
                ),
                extra={
                    "sec_form": filing.form,
                    "accession_number": filing.accession_number,
                    "report_date": filing.report_date.isoformat() if filing.report_date else "",
                    "http_status": http_status,
                    "content_type": content_type,
                },
            )
            snapshot_path = store.save(record, payload={"text": text, "content_type": content_type})
            existing_keys.add(key)
            downloaded += 1
            print(
                f"{ticker} form={filing.form} filed={filing.filing_date} "
                f"status={http_status} snapshot={snapshot_path} retrieved_at={retrieved_at.isoformat()}"
            )
    if args.from_existing_archive_indexes:
        manifest_path = Path(args.attachment_manifest_csv)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        import pandas as pd

        pd.DataFrame(manifest_rows).to_csv(manifest_path, index=False)
        print(f"attachment_manifest={manifest_path} rows={len(manifest_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
