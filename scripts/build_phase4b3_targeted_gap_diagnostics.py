"""Build Phase 4B.3 targeted gap diagnostics and threshold report.

This script is intentionally offline-only. It reads already-saved official SEC
snapshots and processed tables, writes the four-quarter diagnostic table, and
does not run Ridge, prediction intervals, Streamlit, or trading workflows.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_phase4b1_sample_extension import _markdown_table  # noqa: E402
from src.datasets.nvda_guidance_actuals import find_latest_companyfacts_snapshot  # noqa: E402
from src.datasets.nvda_sec_backfill import (  # noqa: E402
    BACKFILL_REVIEW_COLUMNS,
    find_nvda_sec_document_snapshots,
    release_document_from_snapshot,
)
from src.datasets.phase4b1_extension import (  # noqa: E402
    assess_extension_readiness,
    consecutive_quarter_labels,
    is_consecutive_quarter_series,
)
from src.extraction.nvda_actual_revenue_extractor import (  # noqa: E402
    REVENUE_CONCEPT_ALIASES,
    _parse_date,
    _period_for,
)
from src.data_models import DataUnavailableError  # noqa: E402


TARGETS = [
    (2022, "Q4"),
    (2023, "Q1"),
    (2023, "Q2"),
    (2023, "Q4"),
]

EXPECTED_GUIDANCE_ACCESSIONS = {
    (2022, "Q4"): "0001045810-21-000160",
    (2023, "Q1"): "0001045810-22-000008",
    (2023, "Q2"): "0001045810-22-000073",
    (2023, "Q4"): "0001045810-22-000163",
}


def _previous_quarter(fiscal_year: int, fiscal_quarter: str) -> tuple[int, str]:
    quarter = int(fiscal_quarter[1])
    if quarter == 1:
        return fiscal_year - 1, "Q4"
    return fiscal_year, f"Q{quarter - 1}"


def _target_label(fiscal_year: int, fiscal_quarter: str) -> str:
    return f"FY{fiscal_year} {fiscal_quarter}"


def _load_companyfacts(snapshot_dir: Path) -> dict[str, Any]:
    path = find_latest_companyfacts_snapshot(snapshot_dir)
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle).get("payload") or {}


def _companyfacts_candidate_count(
    companyfacts: dict[str, Any],
    *,
    fiscal_year: int,
    fiscal_quarter: str,
) -> int:
    period = _period_for(fiscal_year, fiscal_quarter)
    count = 0
    for concept in REVENUE_CONCEPT_ALIASES:
        units = (
            companyfacts.get("facts", {})
            .get("us-gaap", {})
            .get(concept, {})
            .get("units", {})
        )
        for unit, rows in units.items():
            if unit != "USD":
                continue
            for row in rows:
                if row.get("form") not in {"10-Q", "10-K"}:
                    continue
                if row.get("val") is None or not row.get("filed"):
                    continue
                try:
                    start = _parse_date(row["start"])
                    end = _parse_date(row["end"])
                except Exception:
                    continue
                if start == period.period_start and end == period.period_end:
                    count += 1
    return count


def _sec_release_candidates() -> dict[tuple[int, str], object]:
    releases = {}
    for path in find_nvda_sec_document_snapshots("data/snapshots"):
        try:
            release = release_document_from_snapshot(path)
        except DataUnavailableError:
            continue
        key = (release.fiscal_year, release.fiscal_quarter)
        if release.source_document.lower().endswith("pr.htm"):
            releases[key] = release
    return releases


def _manifest_count(
    manifest: pd.DataFrame,
    *,
    accession_numbers: set[str],
    roles: set[str] | None = None,
    forms: set[str] | None = None,
) -> int:
    if manifest.empty:
        return 0
    subset = manifest[manifest["accession_number"].astype(str).isin(accession_numbers)]
    if roles is not None:
        subset = subset[subset["document_role"].astype(str).isin(roles)]
    if forms is not None:
        subset = subset[subset["filing_form"].astype(str).isin(forms)]
    return len(subset)


def build_gap_diagnostics(
    *,
    guidance_actuals_df: pd.DataFrame,
    review_df: pd.DataFrame,
    manifest_df: pd.DataFrame,
    companyfacts: dict[str, Any],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    releases = _sec_release_candidates()
    for fiscal_year, fiscal_quarter in TARGETS:
        selected = guidance_actuals_df[
            (guidance_actuals_df["target_fiscal_year"] == fiscal_year)
            & (guidance_actuals_df["target_fiscal_quarter"] == fiscal_quarter)
        ]
        row = selected.iloc[0] if len(selected) == 1 else pd.Series(dtype=object)
        issuing = _previous_quarter(fiscal_year, fiscal_quarter)
        guidance_accession = str(
            row.get("guidance_accession_number")
            or EXPECTED_GUIDANCE_ACCESSIONS[(fiscal_year, fiscal_quarter)]
        )
        actual_accession = str(row.get("actual_accession_number") or "")
        guidance_manifest = manifest_df[
            (manifest_df["accession_number"].astype(str) == guidance_accession)
            & (
                manifest_df["document_role"]
                .astype(str)
                .isin(["earnings_release", "earnings_exhibit", "cfo_commentary"])
            )
        ]
        actual_manifest = manifest_df[
            (manifest_df["accession_number"].astype(str) == actual_accession)
            & (
                manifest_df["document_role"]
                .astype(str)
                .isin(["earnings_release", "earnings_exhibit"])
            )
        ]
        guidance_release = releases.get(issuing)
        actual_release = releases.get((fiscal_year, fiscal_quarter))
        candidate_accessions = {guidance_accession}
        if actual_accession:
            candidate_accessions.add(actual_accession)
        review_matches = review_df[
            (review_df["target_fiscal_year"].astype(str).isin([str(float(fiscal_year)), str(fiscal_year)]))
            & (review_df["target_fiscal_quarter"].astype(str) == fiscal_quarter)
        ]
        validation_notes = str(row.get("validation_notes") or "")
        if not review_matches.empty:
            validation_notes = "; ".join(
                [validation_notes]
                + review_matches["validation_notes"].dropna().astype(str).tolist()
            ).strip("; ")
        rows.append(
            {
                "target_fiscal_year": fiscal_year,
                "target_fiscal_quarter": fiscal_quarter,
                "expected_guidance_issuing_quarter": _target_label(*issuing),
                "guidance_accession_number": guidance_accession,
                "guidance_filing_date": row.get("guidance_published_at", ""),
                "guidance_document_filename": row.get("guidance_source_document", "")
                or (guidance_release.source_document if guidance_release else ""),
                "guidance_document_type": row.get("guidance_exhibit_type", "")
                or (guidance_release.exhibit_type if guidance_release else ""),
                "guidance_snapshot": row.get("guidance_source_snapshot", ""),
                "guidance_parse_status": row.get("guidance_review_status", "unavailable"),
                "guidance_missing_reason": ""
                if len(selected) == 1
                else "No validated guidance row for target quarter",
                "actual_accession_number": actual_accession,
                "actual_filing_date": row.get("actual_available_at", ""),
                "actual_document_filename": row.get("actual_source_document", "")
                or (actual_release.source_document if actual_release else ""),
                "actual_snapshot": row.get("actual_source_snapshot", ""),
                "actual_extraction_status": row.get("data_status", "unavailable"),
                "actual_missing_reason": ""
                if len(selected) == 1 and row.get("data_status") == "validated"
                else "No validated actual revenue row for target quarter",
                "companyfacts_candidate_count": _companyfacts_candidate_count(
                    companyfacts,
                    fiscal_year=fiscal_year,
                    fiscal_quarter=fiscal_quarter,
                ),
                "sec_exhibit_candidate_count": _manifest_count(
                    manifest_df,
                    accession_numbers=candidate_accessions,
                    roles={"earnings_release", "earnings_exhibit", "cfo_commentary"},
                ),
                "ten_q_or_ten_k_candidate_count": _manifest_count(
                    manifest_df,
                    accession_numbers=candidate_accessions,
                    forms={"10-Q", "10-K"},
                ),
                "recommended_source": row.get("actual_source_type", "")
                or "sec_8k_exhibit_exact",
                "review_status": row.get("guidance_review_status", "unavailable"),
                "validation_notes": validation_notes,
            }
        )
    return pd.DataFrame(rows)


def _largest_continuous_block(labels: list[str]) -> tuple[str, str, int]:
    if not labels:
        return "", "", 0
    best_start = best_end = labels[0]
    best_count = 1
    current_start = labels[0]
    current_end = labels[0]
    current_count = 1
    for previous, label in zip(labels, labels[1:]):
        expected = previous.replace("Q1", "Q2")
        year = int(previous.replace("FY", "").split()[0])
        quarter = int(previous.split()[1][1])
        expected = f"FY{year + 1} Q1" if quarter == 4 else f"FY{year} Q{quarter + 1}"
        if label == expected:
            current_end = label
            current_count += 1
        else:
            if current_count > best_count:
                best_start, best_end, best_count = current_start, current_end, current_count
            current_start = current_end = label
            current_count = 1
    if current_count > best_count:
        best_start, best_end, best_count = current_start, current_end, current_count
    return best_start, best_end, best_count


def render_report(
    *,
    diagnostics: pd.DataFrame,
    guidance_actuals_df: pd.DataFrame,
    phase4b1_dataset: pd.DataFrame,
    reproduction_df: pd.DataFrame,
) -> str:
    labels = consecutive_quarter_labels(guidance_actuals_df)
    block_start, block_end, block_count = _largest_continuous_block(labels)
    readiness = assess_extension_readiness(phase4b1_dataset)
    joint_quarters = [
        _target_label(int(row["target_fiscal_year"]), row["target_fiscal_quarter"])
        for _, row in phase4b1_dataset[
            phase4b1_dataset[["msft_azure_growth_reported", "amzn_aws_growth"]]
            .notna()
            .all(axis=1)
        ].iterrows()
    ]
    return "\n".join(
        [
            "# Phase 4B.3 定向缺口回填验收报告",
            "",
            "本报告只覆盖四个缺失 NVIDIA 目标季度的官方数据回填、连续性和 Cloud Growth 覆盖。"
            "本阶段未运行 Ridge、未构建 Prediction Interval、未保存 production model、"
            "未创建 Streamlit 页面，也不生成交易建议。",
            "",
            "## 四季度诊断",
            "",
            _markdown_table(
                [
                    "target",
                    "guidance accession",
                    "guidance document",
                    "actual source",
                    "actual accession",
                    "actual status",
                    "review",
                ],
                [
                    [
                        _target_label(int(row["target_fiscal_year"]), row["target_fiscal_quarter"]),
                        row["guidance_accession_number"],
                        row["guidance_document_filename"],
                        row["recommended_source"],
                        row["actual_accession_number"],
                        row["actual_extraction_status"],
                        row["review_status"],
                    ]
                    for _, row in diagnostics.iterrows()
                ],
            ),
            "",
            "## 连续性",
            "",
            f"- validated_total_quarters: {len(guidance_actuals_df)}",
            f"- earliest_target_quarter: {labels[0] if labels else ''}",
            f"- latest_target_quarter: {labels[-1] if labels else ''}",
            f"- largest_continuous_block: {block_start} 至 {block_end}",
            f"- continuous_quarter_count: {block_count}",
            f"- no_gap_full_range: {is_consecutive_quarter_series(labels)}",
            "",
            "## Cloud Growth 覆盖",
            "",
            f"- azure_reported_non_null: {readiness.azure_coverage}",
            f"- aws_yoy_non_null: {readiness.aws_coverage}",
            f"- joint_cloud_growth_non_null: {readiness.joint_feature_coverage}",
            f"- joint_cloud_growth_quarters: {', '.join(joint_quarters)}",
            f"- joint_oos_quarters_with_min_train_8: {readiness.eligible_oos_quarters}",
            "",
            "## Phase 4A 复现",
            "",
            f"- reproduction rows: {len(reproduction_df)}",
            f"- failed rows: {int((reproduction_df['reproduction_status'] != 'matched').sum())}",
            f"- max_abs_diff: {reproduction_df['max_abs_diff'].max()}",
            "",
            "## 结论",
            "",
            "- NVIDIA 已达到 18 个连续 validated 目标季度。"
            if len(guidance_actuals_df) == 18 and is_consecutive_quarter_series(labels)
            else "- NVIDIA 尚未达到 18 个连续 validated 目标季度。",
            "- Cloud Growth 尚未达到重新运行固定 Phase 4B.1 实验的门槛；不得运行 Ridge。"
            if not readiness.meets_data_threshold
            else "- 已达到重新运行固定 Phase 4B.1 实验的数据门槛；本阶段按要求停止，未训练模型。",
            "",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Phase 4B.3 targeted diagnostics.")
    parser.add_argument("--snapshot-dir", default="data/snapshots")
    parser.add_argument("--guidance-actuals-csv", default="data/processed/nvda_guidance_actuals.csv")
    parser.add_argument("--review-csv", default="data/review/nvda_historical_backfill_review.csv")
    parser.add_argument("--attachment-manifest-csv", default="data/review/nvda_sec_attachment_manifest.csv")
    parser.add_argument("--phase4b1-dataset-csv", default="data/processed/nvda_modeling_dataset_phase4b1.csv")
    parser.add_argument("--reproduction-csv", default="data/processed/phase4a_reproduction_check.csv")
    parser.add_argument("--diagnostics-csv", default="data/review/phase4b3_targeted_gap_diagnostics.csv")
    parser.add_argument("--report-md", default="docs/phase4b3_targeted_gap_report.md")
    args = parser.parse_args()

    guidance_actuals = pd.read_csv(args.guidance_actuals_csv)
    review = (
        pd.read_csv(args.review_csv)
        if Path(args.review_csv).exists()
        else pd.DataFrame(columns=BACKFILL_REVIEW_COLUMNS)
    )
    manifest = (
        pd.read_csv(args.attachment_manifest_csv)
        if Path(args.attachment_manifest_csv).exists()
        else pd.DataFrame()
    )
    diagnostics = build_gap_diagnostics(
        guidance_actuals_df=guidance_actuals,
        review_df=review,
        manifest_df=manifest,
        companyfacts=_load_companyfacts(Path(args.snapshot_dir)),
    )
    output = Path(args.diagnostics_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    diagnostics.to_csv(output, index=False)

    report_path = Path(args.report_md)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        render_report(
            diagnostics=diagnostics,
            guidance_actuals_df=guidance_actuals,
            phase4b1_dataset=pd.read_csv(args.phase4b1_dataset_csv),
            reproduction_df=pd.read_csv(args.reproduction_csv),
        ),
        encoding="utf-8",
    )
    readiness = assess_extension_readiness(pd.read_csv(args.phase4b1_dataset_csv))
    summary = {
        "diagnostic_rows": len(diagnostics),
        "validated_total_quarters": len(guidance_actuals),
        "earliest_target_quarter": consecutive_quarter_labels(guidance_actuals)[0],
        "latest_target_quarter": consecutive_quarter_labels(guidance_actuals)[-1],
        "continuous": is_consecutive_quarter_series(consecutive_quarter_labels(guidance_actuals)),
        "azure_coverage": readiness.azure_coverage,
        "aws_coverage": readiness.aws_coverage,
        "joint_cloud_growth": readiness.joint_feature_coverage,
        "eligible_oos": readiness.eligible_oos_quarters,
        "meets_data_threshold": readiness.meets_data_threshold,
    }
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
