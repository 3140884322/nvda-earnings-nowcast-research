"""Build phase 2A NVIDIA guidance-vs-actual dataset from official sources."""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.nvda_guidance_actuals import (
    build_dataset_reusing_snapshots,
    build_live_dataset,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build NVIDIA guidance actuals dataset.")
    parser.add_argument("--snapshot-dir", default="data/snapshots")
    parser.add_argument("--output-csv", default="data/processed/nvda_guidance_actuals.csv")
    parser.add_argument("--review-csv", default="data/review/nvda_guidance_review.csv")
    parser.add_argument("--as-of-date", default=date.today().isoformat())
    parser.add_argument("--reuse-existing-release-snapshots", action="store_true")
    args = parser.parse_args()

    if args.reuse_existing_release_snapshots:
        df, review_df = build_dataset_reusing_snapshots(
            snapshot_dir=Path(args.snapshot_dir),
            output_csv=Path(args.output_csv),
            review_csv=Path(args.review_csv),
        )
    else:
        df, review_df = build_live_dataset(
            snapshot_dir=Path(args.snapshot_dir),
            output_csv=Path(args.output_csv),
            review_csv=Path(args.review_csv),
            as_of_date=date.fromisoformat(args.as_of_date),
        )
    print(f"rows={len(df)}")
    print(f"review_rows={len(review_df)}")
    print(f"output_csv={args.output_csv}")
    print(f"review_csv={args.review_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
