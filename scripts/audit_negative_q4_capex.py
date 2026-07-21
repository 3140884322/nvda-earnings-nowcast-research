"""Generate the Phase 3A.2 negative Q4 CapEx audit table."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.negative_q4_capex_audit import (  # noqa: E402
    build_negative_q4_capex_audit,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit legacy negative Q4 CapEx rows.")
    parser.add_argument("--snapshot-dir", default="data/snapshots")
    parser.add_argument(
        "--output-csv",
        default="data/review/negative_q4_capex_audit.csv",
    )
    args = parser.parse_args()

    df = build_negative_q4_capex_audit(args.snapshot_dir)
    output = Path(args.output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    print(f"rows={len(df)}")
    if not df.empty:
        print(f"root_causes={df['root_cause'].value_counts(dropna=False).to_dict()}")
        print(f"by_ticker={df['ticker'].value_counts(dropna=False).to_dict()}")
    print(f"output_csv={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

