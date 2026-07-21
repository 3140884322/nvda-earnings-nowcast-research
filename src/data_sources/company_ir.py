"""Company Investor Relations fetch framework for phase 1."""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import requests

from src.data_models import DataUnavailableError, SourceSnapshotRecord, utc_now
from src.snapshot_store import SnapshotStore


RETRY_STATUS_CODES = {429, 500, 502, 503, 504}


@dataclass(frozen=True)
class IRFetchResult:
    record: SourceSnapshotRecord
    text: str | None
    content_type: str | None
    snapshot_path: Path | None = None


class InvestorRelationsClient:
    """Fetches official IR pages and records explicit fetched/unavailable status."""

    def __init__(
        self,
        *,
        user_agent: str = "nvda-earnings-nowcast/0.1",
        timeout_seconds: float = 20,
        max_retries: int = 2,
        request_interval_seconds: float = 0.5,
        session: requests.Session | None = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.request_interval_seconds = request_interval_seconds
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": user_agent})
        self._last_request_at = 0.0

    def _pace(self) -> None:
        elapsed = time.monotonic() - self._last_request_at
        remaining = self.request_interval_seconds - elapsed
        if remaining > 0:
            time.sleep(remaining)

    def _get_text(self, url: str) -> tuple[str, str | None]:
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self._pace()
            self._last_request_at = time.monotonic()
            try:
                response = self.session.get(url, timeout=self.timeout_seconds)
                if response.status_code in RETRY_STATUS_CODES and attempt < self.max_retries:
                    time.sleep(min(2**attempt, 8))
                    continue
                if response.status_code >= 400:
                    raise DataUnavailableError(
                        f"IR request failed with HTTP {response.status_code}: {url}"
                    )
                return response.text, response.headers.get("content-type")
            except (requests.RequestException, DataUnavailableError) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(min(2**attempt, 8))
                    continue
                break
        raise DataUnavailableError(f"IR source unavailable: {url}") from last_error

    def fetch_page(
        self,
        *,
        url: str,
        ticker: str,
        source_name: str,
        as_of_date: date,
        snapshot_store: SnapshotStore | None = None,
        raise_on_error: bool = True,
    ) -> IRFetchResult:
        retrieved_at = utc_now()
        try:
            text, content_type = self._get_text(url)
            record = SourceSnapshotRecord(
                source_url=url,
                source_name=source_name,
                source_type="company_ir",
                ticker=ticker,
                status="fetched",
                retrieved_at=retrieved_at,
                as_of_date=as_of_date,
                published_at=None,
                extra={
                    "content_type": content_type,
                    "data_status": "fetched",
                    "published_at_status": "not_available_on_index_page",
                },
            )
            snapshot_path = None
            if snapshot_store:
                snapshot_path = snapshot_store.save(
                    record,
                    payload={"text": text, "content_type": content_type},
                )
            return IRFetchResult(record, text, content_type, snapshot_path)
        except DataUnavailableError as exc:
            if raise_on_error:
                raise
            record = SourceSnapshotRecord(
                source_url=url,
                source_name=source_name,
                source_type="company_ir",
                ticker=ticker,
                status="unavailable",
                retrieved_at=retrieved_at,
                as_of_date=as_of_date,
                error_message=str(exc),
            )
            snapshot_path = None
            if snapshot_store:
                snapshot_path = snapshot_store.save(record, payload=None)
            return IRFetchResult(record, None, None, snapshot_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch and snapshot one official IR page.")
    parser.add_argument("--url", required=True)
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--source-name", default="company_ir")
    parser.add_argument("--as-of-date", required=True)
    parser.add_argument("--snapshot-dir", default="data/snapshots")
    args = parser.parse_args()

    store = SnapshotStore(args.snapshot_dir)
    client = InvestorRelationsClient()
    result = client.fetch_page(
        url=args.url,
        ticker=args.ticker,
        source_name=args.source_name,
        as_of_date=date.fromisoformat(args.as_of_date),
        snapshot_store=store,
        raise_on_error=False,
    )
    print(result.record.status)
    if result.snapshot_path:
        print(result.snapshot_path)


if __name__ == "__main__":
    main()
