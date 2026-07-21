"""Download TSMC official monthly revenue pages and financial calendar."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_models import SourceSnapshotRecord, utc_now  # noqa: E402
from src.data_sources.company_ir import InvestorRelationsClient  # noqa: E402
from src.data_sources.tsmc_monthly_revenue import TsmcMonthlyRevenueClient  # noqa: E402
from src.snapshot_store import SnapshotStore  # noqa: E402


TSMC_FINANCIAL_CALENDAR_URL = "https://investor.tsmc.com/english/financial-calendar"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download TSMC official monthly revenue and calendar snapshots."
    )
    parser.add_argument("--years", nargs="+", type=int, default=[2025, 2026])
    parser.add_argument("--as-of-date", default=date.today().isoformat())
    parser.add_argument("--snapshot-dir", default="data/snapshots")
    args = parser.parse_args()

    store = SnapshotStore(args.snapshot_dir)
    as_of_date = date.fromisoformat(args.as_of_date)
    monthly_client = TsmcMonthlyRevenueClient()
    ir_client = InvestorRelationsClient()

    for year in args.years:
        result = monthly_client.fetch_year(
            year=year,
            as_of_date=as_of_date,
            snapshot_store=store,
            parse=True,
            raise_on_error=True,
        )
        print(
            json.dumps(
                {
                    "source": "tsmc_monthly_revenue",
                    "year": year,
                    "status": result.record.status,
                    "snapshot_path": str(result.snapshot_path),
                    "source_url": result.record.source_url,
                    "retrieved_at": result.record.retrieved_at.isoformat(),
                    "parsed_rows": len(result.parsed_rows),
                },
                ensure_ascii=False,
            )
        )

    text, content_type = ir_client._get_text(TSMC_FINANCIAL_CALENDAR_URL)
    retrieved_at = utc_now()
    record = SourceSnapshotRecord(
        source_url=TSMC_FINANCIAL_CALENDAR_URL,
        source_name="TSMC financial calendar",
        source_type="tsmc_monthly_revenue",
        ticker="TSM",
        metric_name="financial_calendar",
        document_type="financial_calendar",
        status="fetched",
        retrieved_at=retrieved_at,
        as_of_date=as_of_date,
        published_at=None,
        extra={
            "content_type": content_type,
            "data_status": "fetched",
            "published_at_status": "calendar_contains_monthly_sales_event_dates",
        },
    )
    path = store.save(record, payload={"text": text, "content_type": content_type})
    print(
        json.dumps(
            {
                "source": "tsmc_financial_calendar",
                "status": record.status,
                "snapshot_path": str(path),
                "source_url": record.source_url,
                "retrieved_at": retrieved_at.isoformat(),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

