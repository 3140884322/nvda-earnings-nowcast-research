"""Build hyperscaler quarterly CapEx production CSV from SEC snapshots."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.hyperscaler_capex import (  # noqa: E402
    build_hyperscaler_capex_from_snapshots,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build hyperscaler_capex_quarterly.csv from companyfacts snapshots."
    )
    parser.add_argument("--snapshot-dir", default="data/snapshots")
    parser.add_argument(
        "--output-csv",
        default="data/processed/hyperscaler_capex_quarterly.csv",
    )
    args = parser.parse_args()

    df = build_hyperscaler_capex_from_snapshots(args.snapshot_dir)
    output = Path(args.output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)

    print(f"rows={len(df)}")
    print(f"output_csv={output}")
    if not df.empty:
        coverage = df.groupby("ticker").size().to_dict()
        concepts = (
            df.groupby("ticker")["sec_concept"]
            .apply(lambda values: sorted(set(values)))
            .to_dict()
        )
        print(f"coverage_by_ticker={coverage}")
        print(f"concepts_by_ticker={concepts}")
    else:
        print("coverage_by_ticker={}")
        print("concepts_by_ticker={}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

