"""Build minimal offline SEC fixtures from existing raw snapshots.

The source snapshots are left untouched. The generated fixtures keep real SEC
JSON structure while trimming large arrays and unused concepts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


RECENT_FILING_FORMS = ("8-K", "10-Q", "10-K")
COMPANYFACT_CONCEPTS = (
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "PaymentsToAcquirePropertyPlantAndEquipment",
)


def _load_snapshot(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _snapshot_kind(snapshot: dict[str, Any]) -> str | None:
    record = snapshot.get("record", {})
    document_type = record.get("document_type")
    if document_type in {"submissions", "companyfacts"}:
        return document_type
    payload = snapshot.get("payload") or {}
    if "filings" in payload:
        return "submissions"
    if "facts" in payload:
        return "companyfacts"
    return None


def find_latest_sec_snapshots(snapshot_dir: Path, ticker: str) -> dict[str, Path]:
    matches: dict[str, tuple[str, Path]] = {}
    for path in sorted(snapshot_dir.glob(f"*_{ticker.upper()}_sec_edgar_*.json")):
        snapshot = _load_snapshot(path)
        kind = _snapshot_kind(snapshot)
        if kind not in {"submissions", "companyfacts"}:
            continue
        retrieved_at = snapshot.get("record", {}).get("retrieved_at", "")
        if kind not in matches or retrieved_at > matches[kind][0]:
            matches[kind] = (retrieved_at, path)

    missing = {"submissions", "companyfacts"} - set(matches)
    if missing:
        raise FileNotFoundError(
            f"Missing SEC snapshot kinds in {snapshot_dir}: {sorted(missing)}"
        )
    return {kind: path for kind, (_retrieved_at, path) in matches.items()}


def trim_submissions(payload: dict[str, Any]) -> dict[str, Any]:
    recent = payload["filings"]["recent"]
    selected_indices: list[int] = []
    for wanted_form in RECENT_FILING_FORMS:
        for index, form in enumerate(recent["form"]):
            if form == wanted_form:
                selected_indices.append(index)
                break
    selected_indices = sorted(set(selected_indices))

    trimmed_recent: dict[str, Any] = {}
    for key, value in recent.items():
        if isinstance(value, list):
            trimmed_recent[key] = [value[index] for index in selected_indices]
        else:
            trimmed_recent[key] = value

    return {
        "cik": payload["cik"],
        "entityType": payload.get("entityType"),
        "sic": payload.get("sic"),
        "sicDescription": payload.get("sicDescription"),
        "name": payload["name"],
        "tickers": payload.get("tickers", []),
        "exchanges": payload.get("exchanges", []),
        "fiscalYearEnd": payload.get("fiscalYearEnd"),
        "filings": {"recent": trimmed_recent},
    }


def _trim_unit_rows(rows: list[dict[str, Any]], max_rows: int) -> list[dict[str, Any]]:
    filtered = [
        row
        for row in rows
        if row.get("form") in {"10-Q", "10-K"}
        and row.get("filed")
        and row.get("start")
        and row.get("end")
        and row.get("val") is not None
    ]
    return filtered[-max_rows:]


def trim_companyfacts(payload: dict[str, Any]) -> dict[str, Any]:
    trimmed_concepts: dict[str, Any] = {}
    us_gaap = payload["facts"]["us-gaap"]
    for concept in COMPANYFACT_CONCEPTS:
        body = us_gaap.get(concept)
        if not body:
            continue
        units: dict[str, Any] = {}
        for unit, rows in body.get("units", {}).items():
            units[unit] = _trim_unit_rows(rows, max_rows=8 if concept == "Revenues" else 4)
        trimmed_concepts[concept] = {
            "label": body.get("label"),
            "description": body.get("description"),
            "units": units,
        }

    return {
        "cik": payload["cik"],
        "entityName": payload["entityName"],
        "facts": {"us-gaap": trimmed_concepts},
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build SEC offline fixtures.")
    parser.add_argument("--snapshot-dir", default="data/snapshots")
    parser.add_argument("--output-dir", default="tests/fixtures/sec")
    parser.add_argument("--ticker", default="NVDA")
    args = parser.parse_args()

    snapshot_dir = Path(args.snapshot_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    latest = find_latest_sec_snapshots(snapshot_dir, args.ticker)
    submissions_snapshot = _load_snapshot(latest["submissions"])
    companyfacts_snapshot = _load_snapshot(latest["companyfacts"])

    write_json(
        output_dir / "nvda_submissions_minimal.json",
        trim_submissions(submissions_snapshot["payload"]),
    )
    write_json(
        output_dir / "nvda_companyfacts_minimal.json",
        trim_companyfacts(companyfacts_snapshot["payload"]),
    )
    write_json(
        output_dir / "fixture_manifest.json",
        {
            "ticker": args.ticker.upper(),
            "source_snapshots": {
                "submissions": str(latest["submissions"]),
                "companyfacts": str(latest["companyfacts"]),
            },
            "outputs": {
                "submissions": str(output_dir / "nvda_submissions_minimal.json"),
                "companyfacts": str(output_dir / "nvda_companyfacts_minimal.json"),
            },
            "trimming": {
                "submissions": "kept top-level identity fields and one recent filing for each of 8-K, 10-Q, and 10-K",
                "companyfacts": "kept cik, entityName, selected us-gaap concepts, and recent USD rows with SEC row fields",
            },
        },
    )

    print(f"submissions_snapshot={latest['submissions']}")
    print(f"companyfacts_snapshot={latest['companyfacts']}")
    print(f"output_dir={output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

