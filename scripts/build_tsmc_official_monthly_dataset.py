"""Build TSMC monthly revenue CSV with official publication dates."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.tsmc_official_monthly import (  # noqa: E402
    build_tsmc_official_monthly_dataframe,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build tsmc_monthly_revenue_official.csv from official snapshots."
    )
    parser.add_argument("--snapshot-dir", default="data/snapshots")
    parser.add_argument(
        "--output-csv",
        default="data/processed/tsmc_monthly_revenue_official.csv",
    )
    args = parser.parse_args()

    df = build_tsmc_official_monthly_dataframe(args.snapshot_dir)
    output = Path(args.output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    print(f"rows={len(df)}")
    print(f"validated_rows={int((df['data_status'] == 'validated').sum()) if not df.empty else 0}")
    print(f"unavailable_rows={int((df['data_status'] == 'unavailable').sum()) if not df.empty else 0}")
    print(f"output_csv={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

