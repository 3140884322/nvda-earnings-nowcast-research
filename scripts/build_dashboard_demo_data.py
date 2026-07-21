#!/usr/bin/env python3
"""Build a small, authentic, read-only data bundle for the portfolio Dashboard."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


DEMO_FILENAMES = (
    "nvda_guidance_actuals.csv",
    "nvda_baseline_predictions.csv",
    "nvda_phase4b5_walkforward_predictions.csv",
    "nvda_phase4b5_fold_diagnostics.csv",
    "nvda_phase4b5_quarter_influence.csv",
    "phase4b6_historical_beat_fold_audit.csv",
    "nvda_phase4c1_prediction_intervals.csv",
    "nvda_phase4c1_interval_metrics.csv",
    "nvda_modeling_dataset_phase4b1.csv",
    "phase4a_reproduction_check.csv",
)
LINEAGE_FILENAME = "nvda_phase4b1_lineage.csv"


def _validate_snapshot_references(frame: pd.DataFrame, filename: str) -> None:
    snapshot_columns = [column for column in frame.columns if column.endswith("source_snapshot")]
    for column in snapshot_columns:
        for raw in frame[column].dropna().astype(str):
            path = Path(raw)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Unsafe snapshot reference in {filename}:{column}")


def build_demo_bundle(source_dir: Path, output_dir: Path) -> dict[str, int]:
    missing = [name for name in (*DEMO_FILENAMES, LINEAGE_FILENAME) if not (source_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing accepted processed artifacts: {missing}")

    output_dir.mkdir(parents=True, exist_ok=True)
    row_counts: dict[str, int] = {}
    for filename in DEMO_FILENAMES:
        source = source_dir / filename
        frame = pd.read_csv(source)
        _validate_snapshot_references(frame, filename)
        frame.to_csv(output_dir / filename, index=False)
        row_counts[filename] = len(frame)

    lineage = pd.read_csv(source_dir / LINEAGE_FILENAME)
    included = lineage["included"].astype(str).str.lower().eq("true")
    lineage = lineage[included].copy()
    _validate_snapshot_references(lineage, LINEAGE_FILENAME)
    lineage.to_csv(output_dir / LINEAGE_FILENAME, index=False)
    row_counts[LINEAGE_FILENAME] = len(lineage)

    hashes = {
        filename: hashlib.sha256((output_dir / filename).read_bytes()).hexdigest()
        for filename in row_counts
    }
    manifest = {
        "bundle_version": "phase5b-1",
        "source_profile": "accepted_processed_artifacts",
        "lineage_policy": "included_rows_only",
        "files": {
            filename: {"rows": row_counts[filename], "sha256": hashes[filename]}
            for filename in sorted(row_counts)
        },
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return row_counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/demo"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        for filename in (*DEMO_FILENAMES, LINEAGE_FILENAME):
            target = args.output_dir / filename
            if target.is_file():
                target.unlink()
    counts = build_demo_bundle(args.source_dir, args.output_dir)
    total_bytes = sum((args.output_dir / filename).stat().st_size for filename in counts)
    print(f"demo_files={len(counts)}")
    print(f"demo_rows={sum(counts.values())}")
    print(f"demo_bytes={total_bytes}")
    for filename, rows in counts.items():
        print(f"{filename}: rows={rows}")


if __name__ == "__main__":
    main()
