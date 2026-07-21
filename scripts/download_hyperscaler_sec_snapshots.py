"""Download official SEC submissions and companyfacts snapshots for hyperscalers.

This is a live script and is intentionally not used by default pytest. It
requires SEC_USER_AGENT to be set in the environment.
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

from src.config import load_project_config  # noqa: E402
from src.data_models import DataUnavailableError, SourceSnapshotRecord  # noqa: E402
from src.data_sources.sec_edgar import SecEdgarClient  # noqa: E402
from src.snapshot_store import SnapshotStore  # noqa: E402


DEFAULT_TICKERS = ["MSFT", "GOOGL", "AMZN", "META"]


def _fetch_endpoint(client: SecEdgarClient, endpoint: str, cik: str):
    if endpoint == "submissions":
        return client.get_company_submissions_response(cik)
    if endpoint == "companyfacts":
        return client.get_company_facts_response(cik)
    raise ValueError(f"Unsupported SEC endpoint: {endpoint}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download hyperscaler SEC submissions and companyfacts snapshots."
    )
    parser.add_argument("--config", default="config/companies.yaml")
    parser.add_argument("--snapshot-dir", default="data/snapshots")
    parser.add_argument("--as-of-date", default=date.today().isoformat())
    parser.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    parser.add_argument(
        "--endpoints",
        nargs="+",
        choices=["submissions", "companyfacts"],
        default=["submissions", "companyfacts"],
    )
    args = parser.parse_args()

    config = load_project_config(args.config)
    store = SnapshotStore(args.snapshot_dir)
    as_of_date = date.fromisoformat(args.as_of_date)
    try:
        client = SecEdgarClient.from_env(
            request_interval_seconds=float(config.sec.get("request_interval_seconds", 0.2)),
            timeout_seconds=float(config.sec.get("timeout_seconds", 20)),
            max_retries=int(config.sec.get("max_retries", 3)),
        )
    except ValueError as exc:
        print(
            "SEC download unavailable: set SEC_USER_AGENT with a contact email.",
            file=sys.stderr,
        )
        print(str(exc), file=sys.stderr)
        return 2

    for ticker in args.tickers:
        company = config.companies[ticker.upper()]
        for endpoint in args.endpoints:
            try:
                response = _fetch_endpoint(client, endpoint, company.cik)
            except DataUnavailableError as exc:
                print(
                    json.dumps(
                        {
                            "company": ticker.upper(),
                            "endpoint": endpoint,
                            "http_status": "unavailable",
                            "snapshot_path": None,
                            "retrieved_at": None,
                            "status": "unavailable",
                            "error": str(exc),
                        },
                        ensure_ascii=False,
                    ),
                    file=sys.stderr,
                )
                return 1
            record = SourceSnapshotRecord(
                source_url=response.source_url,
                source_name=f"SEC {ticker.upper()} {endpoint}",
                source_type="sec_edgar",
                ticker=ticker.upper(),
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
            print(
                json.dumps(
                    {
                        "company": ticker.upper(),
                        "endpoint": endpoint,
                        "http_status": response.http_status,
                        "snapshot_path": str(path),
                        "source_url": response.source_url,
                        "retrieved_at": response.retrieved_at.isoformat(),
                        "status": "fetched",
                    },
                    ensure_ascii=False,
                )
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

