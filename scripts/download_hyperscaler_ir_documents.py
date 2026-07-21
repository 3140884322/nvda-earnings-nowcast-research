"""Download official hyperscaler IR directory pages and build a manifest.

This Phase 3A.1 script snapshots official document directory pages only. It
does not extract Phase 3B text signals.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_project_config  # noqa: E402
from src.data_sources.company_ir import InvestorRelationsClient  # noqa: E402
from src.snapshot_store import SnapshotStore  # noqa: E402


DEFAULT_TICKERS = ["MSFT", "GOOGL", "AMZN", "META"]
MANIFEST_COLUMNS = [
    "company",
    "ticker",
    "fiscal_year",
    "fiscal_quarter",
    "document_type",
    "published_at",
    "source_url",
    "source_snapshot",
    "fetch_status",
    "parse_status",
    "validation_notes",
]


def _ir_urls(company_ir: dict[str, object]) -> list[tuple[str, str]]:
    urls: list[tuple[str, str]] = []
    for key in ["earnings_url", "investor_url"]:
        value = company_ir.get(key)
        if isinstance(value, str) and value.startswith("http"):
            urls.append((key, value))
    return urls


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download official IR directory snapshots for hyperscalers."
    )
    parser.add_argument("--config", default="config/companies.yaml")
    parser.add_argument("--snapshot-dir", default="data/snapshots")
    parser.add_argument(
        "--output-csv",
        default="data/processed/hyperscaler_ir_document_manifest.csv",
    )
    parser.add_argument("--as-of-date", default=date.today().isoformat())
    parser.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    args = parser.parse_args()

    config = load_project_config(args.config)
    store = SnapshotStore(args.snapshot_dir)
    client = InvestorRelationsClient()
    as_of_date = date.fromisoformat(args.as_of_date)
    rows: list[dict[str, object]] = []

    for ticker in args.tickers:
        company = config.companies[ticker.upper()]
        for document_type, url in _ir_urls(company.investor_relations):
            result = client.fetch_page(
                url=url,
                ticker=ticker.upper(),
                source_name=f"{company.name} official IR {document_type}",
                as_of_date=as_of_date,
                snapshot_store=store,
                raise_on_error=False,
            )
            rows.append(
                {
                    "company": company.name,
                    "ticker": ticker.upper(),
                    "fiscal_year": "",
                    "fiscal_quarter": "",
                    "document_type": document_type,
                    "published_at": "",
                    "source_url": url,
                    "source_snapshot": str(result.snapshot_path) if result.snapshot_path else "",
                    "fetch_status": result.record.status,
                    "parse_status": "directory_snapshot_only"
                    if result.record.status == "fetched"
                    else "unavailable",
                    "validation_notes": (
                        "Official IR directory page snapshotted; individual earnings "
                        "release, presentation, and transcript records require Phase 3B review"
                        if result.record.status == "fetched"
                        else result.record.error_message
                    ),
                }
            )
            print(
                f"{ticker.upper()} {document_type} {result.record.status} "
                f"{result.snapshot_path or ''}"
            )

    output = Path(args.output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=MANIFEST_COLUMNS).to_csv(output, index=False)
    print(f"rows={len(rows)}")
    print(f"output_csv={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

