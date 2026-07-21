"""Download NVIDIA historical SEC filings and earnings exhibits for Phase 4B.2.

This is a live SEC script and is intentionally excluded from default pytest.
It reads SEC_USER_AGENT from the environment and never embeds personal contact
information in source code.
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

from src.config import load_project_config  # noqa: E402
from src.data_models import DataUnavailableError, SourceSnapshotRecord, utc_now  # noqa: E402
from src.data_sources.sec_edgar import (  # noqa: E402
    SecEdgarClient,
    validate_sec_user_agent,
)
from src.datasets.nvda_sec_backfill import (  # noqa: E402
    NVDA_TICKER,
    archive_index_url,
    discover_filings_from_submissions,
    discover_sec_documents_from_archive_index,
)
from src.snapshot_store import SnapshotStore  # noqa: E402


RETRY_STATUS_CODES = {429, 500, 502, 503, 504}


def _latest_nvda_submissions_snapshot(snapshot_dir: Path) -> Path | None:
    candidates: list[tuple[str, Path]] = []
    for path in snapshot_dir.glob("*_NVDA_sec_edgar_*.json"):
        with path.open("r", encoding="utf-8") as handle:
            snapshot = json.load(handle)
        payload = snapshot.get("payload") or {}
        if "filings" not in payload:
            continue
        candidates.append((snapshot.get("record", {}).get("retrieved_at", ""), path))
    if not candidates:
        return None
    return sorted(candidates)[-1][1]


def _filing_map_from_latest_submissions(
    *,
    snapshot_dir: Path,
    cik: str,
    start_date: date,
    end_date: date,
    forms: list[str],
) -> dict[str, Any]:
    submissions_path = _latest_nvda_submissions_snapshot(snapshot_dir)
    if submissions_path is None:
        return {}
    with submissions_path.open("r", encoding="utf-8") as handle:
        submissions_snapshot = json.load(handle)
    filings = discover_filings_from_submissions(
        submissions_snapshot.get("payload") or {},
        ticker=NVDA_TICKER,
        cik=cik,
        start_date=start_date,
        end_date=end_date,
        forms=forms,
    )
    return {filing.accession_number: filing for filing in filings}


def _existing_archive_index_snapshots(snapshot_dir: Path) -> list[Path]:
    candidates: list[tuple[str, Path]] = []
    for path in snapshot_dir.glob("*_NVDA_sec_edgar_nvda_sec_archive_index_*.json"):
        with path.open("r", encoding="utf-8") as handle:
            snapshot = json.load(handle)
        candidates.append((snapshot.get("record", {}).get("retrieved_at", ""), path))
    return [path for _retrieved_at, path in sorted(candidates)]


def _archive_index_payload_and_accession(path: Path) -> tuple[dict[str, Any], str, str]:
    with path.open("r", encoding="utf-8") as handle:
        snapshot = json.load(handle)
    record = snapshot.get("record") or {}
    extra = record.get("extra") or {}
    accession = str(extra.get("accession_number") or "")
    form = str(extra.get("sec_form") or "")
    return snapshot.get("payload") or {}, accession, form


def _paced_get(
    session: requests.Session,
    url: str,
    *,
    timeout: float,
    request_interval: float,
    max_retries: int,
    last_request_at: list[float],
) -> tuple[requests.Response, datetime]:
    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        elapsed = time.monotonic() - last_request_at[0]
        remaining = request_interval - elapsed
        if remaining > 0:
            time.sleep(remaining)
        last_request_at[0] = time.monotonic()
        try:
            response = session.get(url, timeout=timeout)
            retrieved_at = utc_now()
            if response.status_code in RETRY_STATUS_CODES and attempt < max_retries:
                time.sleep(min(2**attempt, 8))
                continue
            if response.status_code >= 400:
                raise DataUnavailableError(f"SEC request failed HTTP {response.status_code}: {url}")
            return response, retrieved_at
        except (requests.RequestException, DataUnavailableError) as exc:
            last_error = exc
            if attempt < max_retries:
                time.sleep(min(2**attempt, 8))
                continue
    raise DataUnavailableError(f"SEC request unavailable: {url}") from last_error


def _save_submissions_snapshot(
    *,
    store: SnapshotStore,
    response_data: dict[str, Any],
    source_url: str,
    http_status: int,
    retrieved_at: datetime,
) -> Path:
    record = SourceSnapshotRecord(
        source_url=source_url,
        source_name="SEC NVDA submissions",
        source_type="sec_edgar",
        status="fetched",
        retrieved_at=retrieved_at,
        as_of_date=retrieved_at.date(),
        ticker=NVDA_TICKER,
        metric_name="submissions",
        document_type="submissions",
        extra={"http_status": http_status},
    )
    return store.save(record, payload=response_data)


def _save_archive_index_snapshot(
    *,
    store: SnapshotStore,
    filing_accession: str,
    filing_form: str,
    source_url: str,
    http_status: int,
    retrieved_at: datetime,
    payload: dict[str, Any],
) -> Path:
    record = SourceSnapshotRecord(
        source_url=source_url,
        source_name=f"NVIDIA SEC archive index {filing_accession}",
        source_type="sec_edgar",
        status="fetched",
        retrieved_at=retrieved_at,
        as_of_date=retrieved_at.date(),
        ticker=NVDA_TICKER,
        metric_name="nvda_sec_archive_index",
        document_type="sec_archive_index",
        published_at=retrieved_at,
        extra={
            "http_status": http_status,
            "sec_form": filing_form,
            "accession_number": filing_accession,
        },
    )
    return store.save(record, payload=payload)


def _save_document_snapshot(
    *,
    store: SnapshotStore,
    source_url: str,
    text: str,
    http_status: int,
    content_type: str,
    retrieved_at: datetime,
    filing_form: str,
    filing_date: date,
    report_date: date | None,
    accession_number: str,
    source_document: str,
    exhibit_type: str,
    document_role: str,
) -> Path:
    record = SourceSnapshotRecord(
        source_url=source_url,
        source_name=f"NVIDIA official SEC {filing_form} {source_document}",
        source_type="sec_edgar",
        status="fetched",
        retrieved_at=retrieved_at,
        as_of_date=retrieved_at.date(),
        ticker=NVDA_TICKER,
        metric_name="nvda_historical_sec_document",
        document_type=document_role,
        source_document=source_document,
        published_at=datetime.combine(filing_date, datetime.min.time(), tzinfo=timezone.utc),
        extra={
            "http_status": http_status,
            "content_type": content_type,
            "sec_form": filing_form,
            "accession_number": accession_number,
            "report_date": report_date.isoformat() if report_date else "",
            "exhibit_type": exhibit_type,
            "document_role": document_role,
        },
    )
    return store.save(record, payload={"text": text, "content_type": content_type})


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download NVDA historical SEC filings and earnings exhibits."
    )
    parser.add_argument("--config", default="config/companies.yaml")
    parser.add_argument("--snapshot-dir", default="data/snapshots")
    parser.add_argument("--start-date", default="2021-01-01")
    parser.add_argument("--end-date", default="2023-12-31")
    parser.add_argument("--forms", nargs="+", default=["8-K", "10-Q", "10-K"])
    parser.add_argument("--timeout", type=float, default=20)
    parser.add_argument("--request-interval", type=float, default=0.2)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--include-primary", action="store_true")
    parser.add_argument(
        "--from-existing-archive-indexes",
        action="store_true",
        help="Use already saved archive_index snapshots and download only selected attachments.",
    )
    parser.add_argument(
        "--attachment-manifest-csv",
        default="data/review/nvda_sec_attachment_manifest.csv",
    )
    parser.add_argument(
        "--list-only",
        action="store_true",
        help="Only list attachment candidates from saved archive indexes; do not download.",
    )
    parser.add_argument("--limit-filings", type=int, default=200)
    args = parser.parse_args()

    if args.list_only and not args.from_existing_archive_indexes:
        raise ValueError("--list-only requires --from-existing-archive-indexes")
    user_agent = "" if args.list_only else validate_sec_user_agent(os.environ.get("SEC_USER_AGENT", ""))
    config = load_project_config(args.config)
    company = config.companies[NVDA_TICKER]
    start_date = date.fromisoformat(args.start_date)
    end_date = date.fromisoformat(args.end_date)
    store = SnapshotStore(args.snapshot_dir)
    attachment_rows: list[dict[str, Any]] = []

    session = requests.Session()
    if not args.list_only:
        session.headers.update(
            {
                "User-Agent": user_agent,
                "Accept-Encoding": "gzip, deflate",
                "Accept": "text/html,application/xhtml+xml,application/json,application/xml;q=0.9,*/*;q=0.8",
            }
        )
    last_request_at = [0.0]
    seen_documents: set[tuple[str, str]] = set()

    if args.from_existing_archive_indexes:
        filing_map = _filing_map_from_latest_submissions(
            snapshot_dir=Path(args.snapshot_dir),
            cik=company.cik,
            start_date=start_date,
            end_date=end_date,
            forms=args.forms,
        )
        archive_jobs = []
        for index_path in _existing_archive_index_snapshots(Path(args.snapshot_dir)):
            index_payload, accession, _form = _archive_index_payload_and_accession(index_path)
            filing = filing_map.get(accession)
            if filing is None:
                print(
                    f"company=NVDA endpoint=archive_index accession={accession} "
                    f"status=skipped reason=missing_submissions_metadata snapshot_path={index_path}"
                )
                continue
            archive_jobs.append((filing, index_payload, str(index_path)))
    else:
        sec_client = SecEdgarClient(
            user_agent=user_agent,
            request_interval_seconds=args.request_interval,
            timeout_seconds=args.timeout,
            max_retries=args.max_retries,
        )
        submissions_response = sec_client.get_company_submissions_response(company.cik)
        submissions_snapshot = _save_submissions_snapshot(
            store=store,
            response_data=submissions_response.data,
            source_url=submissions_response.source_url,
            http_status=submissions_response.http_status,
            retrieved_at=submissions_response.retrieved_at,
        )
        print(
            f"company=NVDA endpoint=submissions http_status={submissions_response.http_status} "
            f"snapshot_path={submissions_snapshot} retrieved_at={submissions_response.retrieved_at.isoformat()}"
        )
        filings = discover_filings_from_submissions(
            submissions_response.data,
            ticker=NVDA_TICKER,
            cik=company.cik,
            start_date=start_date,
            end_date=end_date,
            forms=args.forms,
        )[: args.limit_filings]
        archive_jobs = []
        for filing in filings:
            index_url = archive_index_url(company.cik, filing.accession_number)
            try:
                index_response, index_retrieved_at = _paced_get(
                    session,
                    index_url,
                    timeout=args.timeout,
                    request_interval=args.request_interval,
                    max_retries=args.max_retries,
                    last_request_at=last_request_at,
                )
                index_payload = index_response.json()
            except (DataUnavailableError, ValueError) as exc:
                print(
                    f"company=NVDA endpoint=archive_index accession={filing.accession_number} "
                    f"form={filing.form} http_status=unavailable error={exc}"
                )
                continue
            index_snapshot = _save_archive_index_snapshot(
                store=store,
                filing_accession=filing.accession_number,
                filing_form=filing.form,
                source_url=index_url,
                http_status=index_response.status_code,
                retrieved_at=index_retrieved_at,
                payload=index_payload,
            )
            print(
                f"company=NVDA endpoint=archive_index accession={filing.accession_number} "
                f"form={filing.form} http_status={index_response.status_code} "
                f"snapshot_path={index_snapshot} retrieved_at={index_retrieved_at.isoformat()}"
            )
            archive_jobs.append((filing, index_payload, str(index_snapshot)))

    downloaded = 0
    for filing, index_payload, index_snapshot in archive_jobs:
        documents = discover_sec_documents_from_archive_index(
            index_payload,
            filing=filing,
            include_primary=args.include_primary,
        )
        for document in documents:
            if document.dedupe_key in seen_documents:
                continue
            seen_documents.add(document.dedupe_key)
            manifest_row = {
                "accession_number": filing.accession_number,
                "filing_form": filing.form,
                "filing_date": filing.filing_date.isoformat(),
                "document_filename": document.document_name,
                "exhibit_type": document.exhibit_type,
                "document_role": document.document_role,
                "source_url": document.source_url,
                "archive_index_snapshot": index_snapshot,
                "download_status": "pending",
                "http_status": "",
                "snapshot_path": "",
                "validation_notes": "",
            }
            if args.list_only:
                manifest_row["download_status"] = "candidate_only"
                manifest_row["validation_notes"] = (
                    "Attachment filename located in saved archive_index; body not downloaded"
                )
                attachment_rows.append(manifest_row)
                print(
                    f"company=NVDA endpoint=document_candidate accession={filing.accession_number} "
                    f"form={filing.form} exhibit={document.exhibit_type} "
                    f"filename={document.document_name} source_url={document.source_url}"
                )
                continue
            try:
                doc_response, doc_retrieved_at = _paced_get(
                    session,
                    document.source_url,
                    timeout=args.timeout,
                    request_interval=args.request_interval,
                    max_retries=args.max_retries,
                    last_request_at=last_request_at,
                )
            except DataUnavailableError as exc:
                manifest_row["download_status"] = "unavailable"
                manifest_row["validation_notes"] = str(exc)
                attachment_rows.append(manifest_row)
                print(
                    f"company=NVDA endpoint=document accession={filing.accession_number} "
                    f"form={filing.form} exhibit={document.exhibit_type} "
                    f"http_status=unavailable error={exc}"
                )
                continue
            snapshot_path = _save_document_snapshot(
                store=store,
                source_url=document.source_url,
                text=doc_response.text,
                http_status=doc_response.status_code,
                content_type=doc_response.headers.get("content-type", ""),
                retrieved_at=doc_retrieved_at,
                filing_form=filing.form,
                filing_date=filing.filing_date,
                report_date=filing.report_date,
                accession_number=filing.accession_number,
                source_document=document.document_name,
                exhibit_type=document.exhibit_type,
                document_role=document.document_role,
            )
            downloaded += 1
            manifest_row["download_status"] = "fetched"
            manifest_row["http_status"] = doc_response.status_code
            manifest_row["snapshot_path"] = str(snapshot_path)
            attachment_rows.append(manifest_row)
            print(
                f"company=NVDA endpoint=document accession={filing.accession_number} "
                f"form={filing.form} exhibit={document.exhibit_type} "
                f"http_status={doc_response.status_code} snapshot_path={snapshot_path} "
                f"retrieved_at={doc_retrieved_at.isoformat()}"
            )
    manifest_path = Path(args.attachment_manifest_csv)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    import pandas as pd

    pd.DataFrame(attachment_rows).to_csv(manifest_path, index=False)
    print(
        f"company=NVDA endpoint=attachment_summary downloaded={downloaded} "
        f"candidate_rows={len(attachment_rows)} manifest={manifest_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
