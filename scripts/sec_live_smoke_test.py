"""Manual SEC EDGAR smoke test.

This script is intentionally not part of the default pytest suite because it
requires network access and a valid SEC_USER_AGENT environment variable.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_models import DataUnavailableError, SourceSnapshotRecord, utc_now
from src.data_sources.sec_edgar import SecEdgarClient, normalize_cik
from src.snapshot_store import SnapshotStore


NVDA_CIK = "0001045810"


def _source_url(client: SecEdgarClient, endpoint: str, cik: str) -> str:
    normalized = normalize_cik(cik)
    if endpoint == "submissions":
        return client.url_for_path(f"/submissions/CIK{normalized}.json")
    if endpoint == "companyfacts":
        return client.url_for_path(f"/api/xbrl/companyfacts/CIK{normalized}.json")
    raise ValueError(f"Unknown endpoint: {endpoint}")


def _save_unavailable(
    *,
    store: SnapshotStore,
    client: SecEdgarClient,
    endpoint: str,
    ticker: str,
    cik: str,
    as_of_date: date,
    error: Exception,
) -> Path:
    record = SourceSnapshotRecord(
        source_url=_source_url(client, endpoint, cik),
        source_name=f"SEC NVDA {endpoint}",
        source_type="sec_edgar",
        ticker=ticker,
        document_type=endpoint,
        status="unavailable",
        retrieved_at=utc_now(),
        as_of_date=as_of_date,
        published_at=None,
        error_message=str(error),
    )
    return store.save(record, payload=None)


def _fetch_and_save(
    *,
    client: SecEdgarClient,
    store: SnapshotStore,
    endpoint: str,
    ticker: str,
    cik: str,
    as_of_date: date,
) -> dict[str, str | int]:
    if endpoint == "submissions":
        response = client.get_company_submissions_response(cik)
    elif endpoint == "companyfacts":
        response = client.get_company_facts_response(cik)
    else:
        raise ValueError(f"Unknown endpoint: {endpoint}")

    record = SourceSnapshotRecord(
        source_url=response.source_url,
        source_name=f"SEC NVDA {endpoint}",
        source_type="sec_edgar",
        ticker=ticker,
        document_type=endpoint,
        status="fetched",
        retrieved_at=response.retrieved_at,
        as_of_date=as_of_date,
        published_at=None,
        extra={
            "http_status": response.http_status,
            "data_status": "fetched",
            "published_at_status": "not_applicable_to_sec_json_endpoint",
        },
    )
    path = store.save(record, payload=response.data)
    return {
        "endpoint": endpoint,
        "snapshot_path": str(path),
        "source_url": response.source_url,
        "http_status": response.http_status,
        "retrieved_at": response.retrieved_at.isoformat(),
        "data_status": "fetched",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Manual live SEC smoke test for NVDA.")
    parser.add_argument("--ticker", default="NVDA")
    parser.add_argument("--cik", default=NVDA_CIK)
    parser.add_argument("--as-of-date", default=date.today().isoformat())
    parser.add_argument("--snapshot-dir", default="data/snapshots")
    args = parser.parse_args()

    as_of_date = date.fromisoformat(args.as_of_date)
    store = SnapshotStore(args.snapshot_dir)
    try:
        client = SecEdgarClient.from_env()
    except ValueError as exc:
        print(
            "SEC live smoke test unavailable: set SEC_USER_AGENT with a contact email.",
            file=sys.stderr,
        )
        print(str(exc), file=sys.stderr)
        return 2

    try:
        results = [
            _fetch_and_save(
                client=client,
                store=store,
                endpoint="submissions",
                ticker=args.ticker,
                cik=args.cik,
                as_of_date=as_of_date,
            ),
            _fetch_and_save(
                client=client,
                store=store,
                endpoint="companyfacts",
                ticker=args.ticker,
                cik=args.cik,
                as_of_date=as_of_date,
            ),
        ]
    except DataUnavailableError as exc:
        endpoint = "companyfacts" if "companyfacts" in str(exc) else "submissions"
        path = _save_unavailable(
            store=store,
            client=client,
            endpoint=endpoint,
            ticker=args.ticker,
            cik=args.cik,
            as_of_date=as_of_date,
            error=exc,
        )
        print(
            json.dumps(
                {
                    "endpoint": endpoint,
                    "snapshot_path": str(path),
                    "source_url": _source_url(client, endpoint, args.cik),
                    "http_status": "unavailable",
                    "retrieved_at": utc_now().isoformat(),
                    "data_status": "unavailable",
                    "error": str(exc),
                },
                ensure_ascii=False,
            )
        )
        return 1

    for result in results:
        print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
