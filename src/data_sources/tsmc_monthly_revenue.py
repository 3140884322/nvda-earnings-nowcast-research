"""TSMC official monthly revenue fetch framework for phase 1."""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from datetime import date
from io import StringIO
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from src.data_models import DataUnavailableError, SourceSnapshotRecord, utc_now
from src.snapshot_store import SnapshotStore


TSMC_MONTHLY_REVENUE_URL_TEMPLATE = "https://investor.tsmc.com/english/monthly-revenue/{year}"
RETRY_STATUS_CODES = {429, 500, 502, 503, 504}


@dataclass(frozen=True)
class TsmcFetchResult:
    record: SourceSnapshotRecord
    text: str | None
    parsed_rows: list[dict[str, Any]]
    snapshot_path: Path | None = None


def url_for_year(year: int) -> str:
    return TSMC_MONTHLY_REVENUE_URL_TEMPLATE.format(year=year)


def parse_monthly_revenue_table(html: str, *, year: int) -> list[dict[str, Any]]:
    """Best-effort table parser; callers must verify output before production use."""

    tables = pd.read_html(StringIO(html))
    parsed: list[dict[str, Any]] = []
    for table in tables:
        flat_columns = [
            " ".join(str(part) for part in col if str(part) != "nan")
            if isinstance(col, tuple)
            else str(col)
            for col in table.columns
        ]
        table.columns = flat_columns
        month_column = next((col for col in table.columns if "Month" in col), None)
        revenue_column = next(
            (col for col in table.columns if "Revenue" in col or "Consolidated" in col),
            None,
        )
        yoy_column = next((col for col in table.columns if "YoY" in col), None)
        if not month_column or not revenue_column:
            continue
        for _, row in table.iterrows():
            month = str(row.get(month_column, "")).strip()
            if not month or month.lower() == "total":
                continue
            parsed.append(
                {
                    "year": year,
                    "month": month,
                    "raw_revenue": row.get(revenue_column),
                    "raw_yoy_change": row.get(yoy_column) if yoy_column else None,
                    "source": "TSMC official monthly revenue page",
                }
            )
        if parsed:
            break
    return parsed


class TsmcMonthlyRevenueClient:
    """Fetches TSMC official monthly revenue pages with explicit status."""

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

    def _get_text(self, url: str) -> str:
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
                        f"TSMC request failed with HTTP {response.status_code}: {url}"
                    )
                return response.text
            except (requests.RequestException, DataUnavailableError) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(min(2**attempt, 8))
                    continue
                break
        raise DataUnavailableError(f"TSMC monthly revenue unavailable: {url}") from last_error

    def fetch_year(
        self,
        *,
        year: int,
        as_of_date: date,
        snapshot_store: SnapshotStore | None = None,
        parse: bool = False,
        raise_on_error: bool = True,
    ) -> TsmcFetchResult:
        url = url_for_year(year)
        retrieved_at = utc_now()
        try:
            text = self._get_text(url)
            parsed_rows = parse_monthly_revenue_table(text, year=year) if parse else []
            record = SourceSnapshotRecord(
                source_url=url,
                source_name="TSMC monthly revenue",
                source_type="tsmc_monthly_revenue",
                ticker="TSM",
                status="fetched",
                retrieved_at=retrieved_at,
                as_of_date=as_of_date,
                published_at=None,
                extra={
                    "data_status": "fetched",
                    "published_at_status": "not_available_on_year_index_page",
                },
            )
            snapshot_path = None
            if snapshot_store:
                snapshot_path = snapshot_store.save(
                    record,
                    payload={"text": text, "parsed_rows": parsed_rows},
                )
            return TsmcFetchResult(record, text, parsed_rows, snapshot_path)
        except DataUnavailableError as exc:
            if raise_on_error:
                raise
            record = SourceSnapshotRecord(
                source_url=url,
                source_name="TSMC monthly revenue",
                source_type="tsmc_monthly_revenue",
                ticker="TSM",
                status="unavailable",
                retrieved_at=retrieved_at,
                as_of_date=as_of_date,
                error_message=str(exc),
            )
            snapshot_path = None
            if snapshot_store:
                snapshot_path = snapshot_store.save(record, payload=None)
            return TsmcFetchResult(record, None, [], snapshot_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch and snapshot TSMC monthly revenue page.")
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--as-of-date", required=True)
    parser.add_argument("--snapshot-dir", default="data/snapshots")
    parser.add_argument("--parse", action="store_true")
    args = parser.parse_args()

    store = SnapshotStore(args.snapshot_dir)
    client = TsmcMonthlyRevenueClient()
    result = client.fetch_year(
        year=args.year,
        as_of_date=date.fromisoformat(args.as_of_date),
        snapshot_store=store,
        parse=args.parse,
        raise_on_error=False,
    )
    print(result.record.status)
    if result.snapshot_path:
        print(result.snapshot_path)


if __name__ == "__main__":
    main()
