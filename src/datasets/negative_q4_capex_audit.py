"""Audit legacy negative Q4 CapEx calculations from SEC companyfacts snapshots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.extraction.hyperscaler_capex_extractor import (
    CAPEX_CONCEPT_ALIASES,
    _concept_rows,
    _derive_period_from_dates,
    _is_quarter_duration,
    _sort_key,
    dollars_to_billions,
)
from src.features.structured_external_feature_builder import HYPERSCALERS


AUDIT_COLUMNS = [
    "company",
    "ticker",
    "fiscal_year",
    "fiscal_quarter",
    "period_start",
    "period_end",
    "annual_value",
    "q1_value",
    "q2_value",
    "q3_value",
    "q1_q2_q3_sum",
    "derived_q4_value",
    "annual_sec_concept",
    "q1_sec_concept",
    "q2_sec_concept",
    "q3_sec_concept",
    "annual_form",
    "q1_form",
    "q2_form",
    "q3_form",
    "annual_filed_at",
    "q1_filed_at",
    "q2_filed_at",
    "q3_filed_at",
    "annual_accession_number",
    "q1_accession_number",
    "q2_accession_number",
    "q3_accession_number",
    "annual_frame",
    "q1_frame",
    "q2_frame",
    "q3_frame",
    "annual_source_snapshot",
    "q1_source_snapshot",
    "q2_source_snapshot",
    "q3_source_snapshot",
    "audit_status",
    "root_cause",
    "recommended_resolution",
    "validation_notes",
]


def _latest_companyfacts_snapshot(snapshot_dir: Path, ticker: str) -> Path | None:
    candidates: list[tuple[str, Path]] = []
    for path in snapshot_dir.glob(f"*_{ticker}_sec_edgar_*.json"):
        with path.open("r", encoding="utf-8") as handle:
            snapshot = json.load(handle)
        if "facts" not in (snapshot.get("payload") or {}):
            continue
        candidates.append((snapshot.get("record", {}).get("retrieved_at", ""), path))
    if not candidates:
        return None
    return sorted(candidates)[-1][1]


def _legacy_candidates(
    rows: list[dict[str, Any]],
    *,
    fiscal_year: int,
    fiscal_quarter: str,
    exact_quarter: bool | None = None,
) -> list[dict[str, Any]]:
    candidates = [
        row
        for row in rows
        if row.get("_unit") == "USD"
        and row.get("form") in {"10-Q", "10-K"}
        and row.get("fy") == fiscal_year
        and row.get("fp") == fiscal_quarter
        and row.get("filed")
        and row.get("val") is not None
        and row.get("start")
        and row.get("end")
    ]
    if exact_quarter is True:
        candidates = [row for row in candidates if _is_quarter_duration(row)]
    elif exact_quarter is False:
        candidates = [row for row in candidates if not _is_quarter_duration(row)]
    return candidates


def _legacy_select(
    rows: list[dict[str, Any]],
    *,
    fiscal_year: int,
    fiscal_quarter: str,
    exact_quarter: bool | None = None,
) -> dict[str, Any] | None:
    candidates = _legacy_candidates(
        rows,
        fiscal_year=fiscal_year,
        fiscal_quarter=fiscal_quarter,
        exact_quarter=exact_quarter,
    )
    if not candidates:
        return None
    return sorted(candidates, key=_sort_key)[0]


def _row_value(row: dict[str, Any] | None) -> str:
    return str(dollars_to_billions(row["val"])) if row else ""


def _row_field(row: dict[str, Any] | None, field: str) -> str:
    if not row:
        return ""
    return str(row.get(field) or "")


def _classify_root_cause(
    *,
    company: str,
    fiscal_year: int,
    annual: dict[str, Any],
    q1: dict[str, Any],
    q2: dict[str, Any],
    q3: dict[str, Any],
) -> tuple[str, str]:
    concepts = {row.get("_concept") for row in [annual, q1, q2, q3] if row}
    if len(concepts) > 1:
        return (
            "concept_mismatch",
            "Annual and quarterly component facts use different SEC CapEx concepts.",
        )
    mismatches: list[str] = []
    for label, row in [("annual", annual), ("q1", q1), ("q2", q2), ("q3", q3)]:
        derived = _derive_period_from_dates(row, company=company)
        expected_quarter = "FY" if label == "annual" else label.upper()
        if derived is None or derived[:2] != (fiscal_year, expected_quarter):
            mismatches.append(
                f"{label} date-derived period {derived} does not match legacy "
                f"FY{fiscal_year} {expected_quarter}"
            )
    if mismatches:
        return ("period_mismatch", "; ".join(mismatches))
    return (
        "unresolved",
        "Legacy SEC fy/fp-based calculation produced a negative Q4 value without an automatic resolution.",
    )


def build_negative_q4_capex_audit(snapshot_dir: str | Path) -> pd.DataFrame:
    snapshot_root = Path(snapshot_dir)
    rows_out: list[dict[str, Any]] = []

    for ticker, config in HYPERSCALERS.items():
        snapshot_path = _latest_companyfacts_snapshot(snapshot_root, ticker)
        if snapshot_path is None:
            continue
        with snapshot_path.open("r", encoding="utf-8") as handle:
            snapshot = json.load(handle)
        rows = _concept_rows(
            snapshot["payload"],
            concept_aliases=tuple(config.get("concept_aliases", CAPEX_CONCEPT_ALIASES)),
        )
        fiscal_years = sorted(
            {
                int(row["fy"])
                for row in rows
                if row.get("fy") is not None and row.get("fp") in {"Q1", "Q2", "Q3", "FY"}
            }
        )
        for fiscal_year in fiscal_years:
            annual = _legacy_select(
                rows,
                fiscal_year=fiscal_year,
                fiscal_quarter="FY",
                exact_quarter=False,
            )
            q1 = _legacy_select(
                rows,
                fiscal_year=fiscal_year,
                fiscal_quarter="Q1",
                exact_quarter=True,
            )
            q2_exact = _legacy_select(
                rows,
                fiscal_year=fiscal_year,
                fiscal_quarter="Q2",
                exact_quarter=True,
            )
            q2_ytd = _legacy_select(
                rows,
                fiscal_year=fiscal_year,
                fiscal_quarter="Q2",
                exact_quarter=False,
            )
            q3_exact = _legacy_select(
                rows,
                fiscal_year=fiscal_year,
                fiscal_quarter="Q3",
                exact_quarter=True,
            )
            q3_ytd = _legacy_select(
                rows,
                fiscal_year=fiscal_year,
                fiscal_quarter="Q3",
                exact_quarter=False,
            )
            if annual is None or q1 is None:
                continue
            q1_value = dollars_to_billions(q1["val"])
            if q2_exact:
                q2 = q2_exact
                q2_value = dollars_to_billions(q2["val"])
            elif q2_ytd:
                q2 = q2_ytd
                q2_value = dollars_to_billions(q2_ytd["val"]) - q1_value
            else:
                continue
            if q3_exact:
                q3 = q3_exact
                q3_value = dollars_to_billions(q3["val"])
            elif q3_ytd and q2_ytd:
                q3 = q3_ytd
                q3_value = dollars_to_billions(q3_ytd["val"]) - dollars_to_billions(
                    q2_ytd["val"]
                )
            else:
                continue

            annual_value = dollars_to_billions(annual["val"])
            component_sum = q1_value + q2_value + q3_value
            q4_value = annual_value - component_sum
            if q4_value >= 0:
                continue
            root_cause, notes = _classify_root_cause(
                company=ticker,
                fiscal_year=fiscal_year,
                annual=annual,
                q1=q1,
                q2=q2,
                q3=q3,
            )
            rows_out.append(
                {
                    "company": config["company"],
                    "ticker": ticker,
                    "fiscal_year": fiscal_year,
                    "fiscal_quarter": "Q4",
                    "period_start": _row_field(annual, "start"),
                    "period_end": _row_field(annual, "end"),
                    "annual_value": str(annual_value),
                    "q1_value": str(q1_value),
                    "q2_value": str(q2_value),
                    "q3_value": str(q3_value),
                    "q1_q2_q3_sum": str(component_sum),
                    "derived_q4_value": str(q4_value),
                    "annual_sec_concept": _row_field(annual, "_concept"),
                    "q1_sec_concept": _row_field(q1, "_concept"),
                    "q2_sec_concept": _row_field(q2, "_concept"),
                    "q3_sec_concept": _row_field(q3, "_concept"),
                    "annual_form": _row_field(annual, "form"),
                    "q1_form": _row_field(q1, "form"),
                    "q2_form": _row_field(q2, "form"),
                    "q3_form": _row_field(q3, "form"),
                    "annual_filed_at": _row_field(annual, "filed"),
                    "q1_filed_at": _row_field(q1, "filed"),
                    "q2_filed_at": _row_field(q2, "filed"),
                    "q3_filed_at": _row_field(q3, "filed"),
                    "annual_accession_number": _row_field(annual, "accn"),
                    "q1_accession_number": _row_field(q1, "accn"),
                    "q2_accession_number": _row_field(q2, "accn"),
                    "q3_accession_number": _row_field(q3, "accn"),
                    "annual_frame": _row_field(annual, "frame"),
                    "q1_frame": _row_field(q1, "frame"),
                    "q2_frame": _row_field(q2, "frame"),
                    "q3_frame": _row_field(q3, "frame"),
                    "annual_source_snapshot": str(snapshot_path),
                    "q1_source_snapshot": str(snapshot_path),
                    "q2_source_snapshot": str(snapshot_path),
                    "q3_source_snapshot": str(snapshot_path),
                    "audit_status": "root_cause_identified",
                    "root_cause": root_cause,
                    "recommended_resolution": (
                        "Recompute Q4 using period_start/period_end-derived fiscal periods "
                        "and annual-filing-date-compatible Q1-Q3 facts; do not use abs, clip, or zero fill."
                    ),
                    "validation_notes": notes,
                }
            )

    return pd.DataFrame(rows_out, columns=AUDIT_COLUMNS)

