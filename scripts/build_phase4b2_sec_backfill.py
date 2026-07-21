"""Build Phase 4B.2 SEC historical backfill outputs.

This script rebuilds data and coverage after parsing already-saved official
SEC snapshots. It intentionally does not run Ridge, prediction intervals,
Streamlit, or any trading workflow.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_phase4b1_sample_extension import (  # noqa: E402
    _markdown_table,
    render_quality_report,
)
from src.datasets.nvda_sec_backfill import (  # noqa: E402
    BACKFILL_REVIEW_COLUMNS,
    HISTORICAL_TARGET_QUARTERS,
    backfill_guidance_actuals_from_sec_snapshots,
)
from src.datasets.phase4b1_extension import (  # noqa: E402
    build_phase4b1_modeling_dataset,
)


def _quarter_label(row: pd.Series) -> str:
    return f"FY{int(row['target_fiscal_year'])} {row['target_fiscal_quarter']}"


def _fmt_float(value: object, digits: int = 3) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{float(value):.{digits}f}"


def _fmt_pct(value: object, digits: int = 1) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{float(value) * 100:.{digits}f}%"


def _added_rows_for_report(added_df: pd.DataFrame, dataset: pd.DataFrame) -> list[list[object]]:
    if added_df.empty:
        return []
    merged = added_df.merge(
        dataset[
            [
                "target_fiscal_year",
                "target_fiscal_quarter",
                "msft_azure_growth_reported",
                "amzn_aws_growth",
            ]
        ],
        on=["target_fiscal_year", "target_fiscal_quarter"],
        how="left",
    )
    rows: list[list[object]] = []
    for _, row in merged.iterrows():
        rows.append(
            [
                _quarter_label(row),
                row["guidance_published_at"],
                _fmt_float(row["guidance_midpoint"]),
                _fmt_float(row["actual_revenue"]),
                row["actual_available_at"],
                _fmt_pct(row.get("msft_azure_growth_reported")),
                _fmt_pct(row.get("amzn_aws_growth")),
                row["guidance_source_url"],
                row["actual_source_url"],
                "official_text_lineage",
                row["guidance_review_status"],
            ]
        )
    return rows


def _desired_missing_rows(review_df: pd.DataFrame) -> list[list[object]]:
    if review_df.empty:
        return []
    wanted = review_df[
        review_df["target_fiscal_year"].astype(str).str.len().gt(0)
    ].copy()
    rows: list[list[object]] = []
    for _, row in wanted.iterrows():
        rows.append(
            [
                f"FY{int(row['target_fiscal_year'])} {row['target_fiscal_quarter']}",
                row["root_cause"],
                row["review_status"],
                row["validation_notes"],
            ]
        )
    return rows


def render_phase4b2_report(
    *,
    original_df: pd.DataFrame,
    extended_df: pd.DataFrame,
    added_df: pd.DataFrame,
    review_df: pd.DataFrame,
    feature_dataset: pd.DataFrame,
    readiness: object,
    attachment_manifest_df: pd.DataFrame | None = None,
) -> str:
    added_count = len(extended_df) - len(original_df)
    azure_count = int(feature_dataset["msft_azure_growth_reported"].notna().sum())
    aws_count = int(feature_dataset["amzn_aws_growth"].notna().sum())
    joint_count = int(
        feature_dataset[["msft_azure_growth_reported", "amzn_aws_growth"]]
        .notna()
        .all(axis=1)
        .sum()
    )
    first = (
        _quarter_label(extended_df.sort_values("target_period_end").iloc[0])
        if not extended_df.empty
        else "n/a"
    )
    last = (
        _quarter_label(extended_df.sort_values("target_period_end").iloc[-1])
        if not extended_df.empty
        else "n/a"
    )
    conflict_count = int((extended_df["data_status"] == "conflict").sum())
    manual_review_count = int(
        (extended_df.get("guidance_extraction_method", pd.Series(dtype=str)) == "manual_review").sum()
    )
    source_blockers = []
    if added_count == 0:
        source_blockers.append("no_new_parseable_NVDA_SEC_earnings_exhibit_snapshots_found")
    if len(extended_df) < 18:
        source_blockers.append("validated_NVDA_target_quarters_less_than_18")
    if not getattr(readiness, "consecutive", False):
        source_blockers.append("validated_target_quarters_are_not_continuous")
    if getattr(readiness, "eligible_oos_quarters") < 10:
        source_blockers.append("eligible_common_OOS_quarters_less_than_10")
    if joint_count < len(feature_dataset):
        source_blockers.append("not_all_quarters_have_both_fixed_cloud_growth_features")
    attachment_manifest_df = (
        attachment_manifest_df if attachment_manifest_df is not None else pd.DataFrame()
    )
    attachment_rows = []
    if not attachment_manifest_df.empty:
        for _, row in attachment_manifest_df[
            [
                "accession_number",
                "filing_form",
                "filing_date",
                "document_filename",
                "exhibit_type",
                "document_role",
                "download_status",
            ]
        ].iterrows():
            attachment_rows.append(row.tolist())

    return "\n".join(
        [
            "# Phase 4B.2 SEC 历史回填验收报告",
            "",
            "本报告只覆盖官方 SEC 文件回填状态。"
            "本阶段未训练 Ridge、未重新计算模型结论、未构建 Prediction Interval、"
            "未创建 Streamlit 页面，未使用期权数据，也不生成交易建议。",
            "",
            "## 回填结果",
            "",
            f"- 新增 NVIDIA 目标季度：{added_count}。",
            f"- 最终连续范围：{first} 至 {last}。",
            f"- 最终连续季度数：{len(extended_df)}。",
            f"- 是否达到至少18个连续季度：{len(extended_df) >= 18}。",
            f"- Azure reported 覆盖：{azure_count}/{len(feature_dataset)}。",
            f"- AWS YoY 覆盖：{aws_count}/{len(feature_dataset)}。",
            f"- 两个特征共同完整数量：{joint_count}/{len(feature_dataset)}。",
            f"- 预计 min_train=8 后共同 OOS：{getattr(readiness, 'eligible_oos_quarters')}。",
            f"- 是否达到至少10个共同OOS条件：{getattr(readiness, 'eligible_oos_quarters') >= 10}。",
            f"- manual review 进入主表数量：{manual_review_count}。",
            f"- conflict 主表数量：{conflict_count}。",
            "",
            "## 新增季度明细",
            "",
            _markdown_table(
                [
                    "target_quarter",
                    "guidance_published_at",
                    "guidance_midpoint",
                    "actual_revenue",
                    "actual_available_at",
                    "azure_reported",
                    "aws_yoy",
                    "guidance_source",
                    "actual_source",
                    "cloud_source",
                    "review_status",
                ],
                _added_rows_for_report(added_df, feature_dataset),
            )
            if not added_df.empty
            else "本次没有新增可验证 NVIDIA 目标季度。",
            "",
            "## 缺失与复核",
            "",
            _markdown_table(
                ["target_quarter", "root_cause", "review_status", "validation_notes"],
                _desired_missing_rows(review_df),
            )
            if not review_df.empty
            else "当前没有 review 队列记录。",
            "",
            "## 已定位 SEC 附件候选",
            "",
            f"- archive_index 中定位的候选附件：{len(attachment_manifest_df)}。"
            if not attachment_manifest_df.empty
            else "- 当前没有附件候选 manifest。",
            _markdown_table(
                [
                    "accession",
                    "form",
                    "filing_date",
                    "document_filename",
                    "exhibit_type",
                    "document_role",
                    "download_status",
                ],
                attachment_rows,
            )
            if attachment_rows
            else "",
            "",
            "## 阻塞项",
            "",
            "\n".join(f"- `{item}`" for item in source_blockers)
            if source_blockers
            else "- 无阻塞项；已具备重新运行固定 Phase 4B.1 实验的数据条件。",
            "",
            "## 结论",
            "",
            "- 已达到重新运行固定 Phase 4B.1 实验的条件；本脚本按 Phase 4B.2 范围停止，未执行模型。"
            if len(extended_df) >= 18 and getattr(readiness, "eligible_oos_quarters") >= 10
            else "- 未达到重新运行固定 Phase 4B.1 实验的条件；不得使用第三方来源或填充值补齐。",
            "",
        ]
    )


def _write_csv(path: str | Path, df: pd.DataFrame) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)


def _exclude_backfill_targets(df: pd.DataFrame) -> pd.DataFrame:
    desired = set(HISTORICAL_TARGET_QUARTERS)
    mask = df.apply(
        lambda row: (
            int(row["target_fiscal_year"]),
            str(row["target_fiscal_quarter"]),
        )
        in desired,
        axis=1,
    )
    return df.loc[~mask].copy()


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Phase 4B.2 SEC backfill outputs.")
    parser.add_argument("--snapshot-dir", default="data/snapshots")
    parser.add_argument("--input-guidance-csv", default="data/processed/nvda_guidance_actuals.csv")
    parser.add_argument("--output-guidance-csv", default="data/processed/nvda_guidance_actuals.csv")
    parser.add_argument("--signals-csv", default="data/processed/hyperscaler_official_signals.csv")
    parser.add_argument(
        "--text-lineage-csv",
        default="data/processed/nvda_official_text_feature_lineage.csv",
    )
    parser.add_argument(
        "--modeling-dataset-csv",
        default="data/processed/nvda_modeling_dataset_phase4b1.csv",
    )
    parser.add_argument(
        "--lineage-csv",
        default="data/processed/nvda_phase4b1_lineage.csv",
    )
    parser.add_argument(
        "--coverage-csv",
        default="data/processed/nvda_phase4b1_feature_coverage.csv",
    )
    parser.add_argument(
        "--quality-md",
        default="docs/phase4b1_sample_extension_quality.md",
    )
    parser.add_argument(
        "--phase4b2-report-md",
        default="docs/phase4b2_sec_backfill_report.md",
    )
    parser.add_argument(
        "--review-csv",
        default="data/review/nvda_historical_backfill_review.csv",
    )
    parser.add_argument(
        "--attachment-manifest-csv",
        default="data/review/nvda_sec_attachment_manifest.csv",
    )
    args = parser.parse_args()

    source_df = pd.read_csv(args.input_guidance_csv)
    original_df = _exclude_backfill_targets(source_df)
    extended_df, review_df, added_df = backfill_guidance_actuals_from_sec_snapshots(
        existing_df=original_df,
        snapshot_dir=args.snapshot_dir,
        desired_targets=HISTORICAL_TARGET_QUARTERS,
    )
    if review_df.empty:
        review_df = pd.DataFrame(columns=BACKFILL_REVIEW_COLUMNS)
    _write_csv(args.output_guidance_csv, extended_df)
    _write_csv(args.review_csv, review_df)
    signals_rows = 0
    signals_path = Path(args.signals_csv)
    if signals_path.exists():
        signals_df = pd.read_csv(signals_path)
        _write_csv(signals_path, signals_df)
        signals_rows = len(signals_df)
    attachment_manifest_path = Path(args.attachment_manifest_csv)
    attachment_manifest_df = (
        pd.read_csv(attachment_manifest_path)
        if attachment_manifest_path.exists()
        else pd.DataFrame()
    )

    text_lineage_df = pd.read_csv(args.text_lineage_csv)
    feature_dataset, lineage_df, coverage_df, readiness = build_phase4b1_modeling_dataset(
        guidance_actuals_df=extended_df,
        text_lineage_df=text_lineage_df,
    )
    _write_csv(args.modeling_dataset_csv, feature_dataset)
    _write_csv(args.lineage_csv, lineage_df)
    _write_csv(args.coverage_csv, coverage_df)

    Path(args.quality_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.quality_md).write_text(
        render_quality_report(
            dataset=feature_dataset,
            coverage_df=coverage_df,
            readiness=readiness,
            reproduction_df=pd.read_csv("data/processed/phase4a_reproduction_check.csv"),
        ),
        encoding="utf-8",
    )
    Path(args.phase4b2_report_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.phase4b2_report_md).write_text(
        render_phase4b2_report(
            original_df=original_df,
            extended_df=extended_df,
            added_df=added_df,
            review_df=review_df,
            feature_dataset=feature_dataset,
            readiness=readiness,
            attachment_manifest_df=attachment_manifest_df,
        ),
        encoding="utf-8",
    )

    summary = {
        "source_rows_before_backfill": len(source_df),
        "original_rows": len(original_df),
        "extended_rows": len(extended_df),
        "added_rows": len(added_df),
        "review_rows": len(review_df),
        "signals_rows": signals_rows,
        "attachment_candidate_rows": len(attachment_manifest_df),
        "azure_coverage": int(feature_dataset["msft_azure_growth_reported"].notna().sum()),
        "aws_coverage": int(feature_dataset["amzn_aws_growth"].notna().sum()),
        "joint_feature_coverage": int(
            feature_dataset[["msft_azure_growth_reported", "amzn_aws_growth"]]
            .notna()
            .all(axis=1)
            .sum()
        ),
        "eligible_oos_quarters": readiness.eligible_oos_quarters,
        "meets_18_quarter_threshold": len(extended_df) >= 18,
        "meets_10_oos_threshold": readiness.eligible_oos_quarters >= 10,
    }
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
