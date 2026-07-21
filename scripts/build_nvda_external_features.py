"""Build phase 3A structured external feature tables."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features.structured_external_feature_builder import (  # noqa: E402
    HYPERSCALERS,
    build_structured_external_features,
    load_capex_records_from_processed_csv,
    load_capex_records_from_snapshots,
    load_tsmc_records_from_processed_csv,
    load_tsmc_records_from_snapshots,
)
from src.validation.external_feature_validation import (  # noqa: E402
    assert_valid_external_features,
)


def _markdown_table(headers: list[str], rows: list[list[object]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def _coverage_rows(feature_df: pd.DataFrame) -> list[list[object]]:
    rows: list[list[object]] = []
    for prefix in ["msft", "googl", "amzn", "meta"]:
        rows.append(
            [
                f"{prefix}_capex",
                int(feature_df[f"{prefix}_capex"].notna().sum()),
                int(feature_df[f"{prefix}_capex_yoy"].notna().sum()),
                int(feature_df[f"{prefix}_capex_qoq"].notna().sum()),
            ]
        )
    rows.append(
        [
            "tsmc_latest_month_revenue_yoy",
            int(feature_df["tsmc_latest_month_revenue_yoy"].notna().sum()),
            "n/a",
            "n/a",
        ]
    )
    return rows


def render_quality_report(
    *,
    feature_df: pd.DataFrame,
    lineage_df: pd.DataFrame,
    capex_record_counts: dict[str, int],
    tsmc_record_count: int,
    ir_manifest_df: pd.DataFrame | None = None,
    capex_df: pd.DataFrame | None = None,
    negative_q4_audit_df: pd.DataFrame | None = None,
) -> str:
    capex_definition_rows = [
        [
            ticker,
            "Purchases of property and equipment cash-flow CapEx",
            ", ".join(config["concept_aliases"]),
            capex_record_counts.get(ticker, 0),
        ]
        for ticker, config in HYPERSCALERS.items()
    ]
    aggregate_ready = int((feature_df["hyperscalers_available_count"] == 4).sum())
    partial_ready = int(
        (
            (feature_df["hyperscalers_available_count"] > 0)
            & (feature_df["hyperscalers_available_count"] < 4)
        ).sum()
    )
    unavailable = int((feature_df["hyperscalers_available_count"] == 0).sum())
    missing_notes = feature_df["validation_notes"].dropna().astype(str).tolist()
    conflict_count = int(lineage_df["exclusion_reason"].astype(str).str.contains("conflict").sum())
    ir_rows = 0 if ir_manifest_df is None else len(ir_manifest_df)
    ir_fetched = (
        0
        if ir_manifest_df is None or ir_manifest_df.empty
        else int((ir_manifest_df["fetch_status"] == "fetched").sum())
    )
    capex_review_conflict_count = (
        0
        if capex_df is None or capex_df.empty
        else int(capex_df["data_status"].isin(["review", "conflict"]).sum())
    )
    capex_negative_q4_count = (
        0
        if capex_df is None or capex_df.empty
        else int(
            (
                (capex_df["fiscal_quarter"] == "Q4")
                & (pd.to_numeric(capex_df["normalized_value"], errors="coerce") < 0)
            ).sum()
        )
    )
    audit_rows = (
        []
        if negative_q4_audit_df is None or negative_q4_audit_df.empty
        else negative_q4_audit_df[
            [
                "ticker",
                "fiscal_year",
                "derived_q4_value",
                "root_cause",
                "audit_status",
            ]
        ].values.tolist()
    )
    audit_root_causes = (
        {}
        if negative_q4_audit_df is None or negative_q4_audit_df.empty
        else negative_q4_audit_df["root_cause"].value_counts(dropna=False).to_dict()
    )
    phase3b_ready = (
        aggregate_ready == len(feature_df)
        and tsmc_record_count > 0
        and all(count > 0 for count in capex_record_counts.values())
    )
    per_quarter_rows = feature_df[
        [
            "target_fiscal_year",
            "target_fiscal_quarter",
            "forecast_as_of_date",
            "hyperscalers_available_count",
            "coverage_status",
            "tsmc_months_available",
        ]
    ].values.tolist()
    return "\n".join(
        [
            "# Phase 3A 结构化外部特征数据质量报告",
            "",
            "本报告仅覆盖结构化外部特征数据集。本阶段未训练任何预测模型，"
            "未构建预测区间，未运行正式 nowcast 回测，未创建 Streamlit 页面，"
            "未使用期权数据，也不生成交易建议。",
            "",
            "## 覆盖范围",
            "",
            f"- NVIDIA 目标财季：{len(feature_df)} 个。",
            f"- 四家 hyperscaler CapEx 全部可用的财季：{aggregate_ready} 个。",
            f"- 仅可计算 partial aggregate 的财季：{partial_ready} 个。",
            f"- hyperscaler CapEx 完全不可用的财季：{unavailable} 个。",
            f"- 具备行级官方 `published_at` 的 TSMC 月度记录：{tsmc_record_count} 条。",
            f"- IR document manifest 行数：{ir_rows}，其中 fetched：{ir_fetched}。",
            "",
            "`schema_status` 表示表结构和构建规则校验状态，取值为 `validated` 或 "
            "`invalid`。`coverage_status` 表示生产数据覆盖状态，取值为 "
            "`complete`、`partial`、`unavailable` 或 `conflict`。",
            "",
            _markdown_table(
                ["特征", "数值覆盖", "YoY 覆盖", "QoQ 覆盖"],
                _coverage_rows(feature_df),
            ),
            "",
            _markdown_table(
                [
                    "target_fiscal_year",
                    "target_fiscal_quarter",
                    "forecast_as_of_date",
                    "CapEx available_count",
                    "coverage_status",
                    "TSMC months_available",
                ],
                per_quarter_rows,
            ),
            "",
            "## CapEx 定义",
            "",
            _markdown_table(
                ["公司", "定义", "SEC concept alias", "已加载的验证季度记录"],
                capex_definition_rows,
            ),
            "",
            "CapEx 标准化为 USD billions。YTD 记录会转换为单季度值："
            "Q2 = Q2 YTD - Q1，Q3 = Q3 YTD - Q2 YTD，"
            "Q4 = FY - Q1 - Q2 - Q3。YTD 值不会被直接当作单季度 CapEx 使用。",
            "完整 `aggregate_hyperscaler_capex` 仅在四家公司均可用时生成；"
            "`partial_hyperscaler_capex` 单独记录 1-3 家可用时的部分合计，"
            "不得和完整 aggregate 混淆。",
            "",
            "## Phase 3A.2 负值 Q4 CapEx 审计",
            "",
            f"- 旧逻辑复现出的负值 Q4 差值记录：{len(audit_rows)} 条。",
            f"- 旧逻辑负值根因计数：{audit_root_causes}。",
            f"- 重建后生产 CapEx 表中负值 Q4 记录：{capex_negative_q4_count} 条。",
            f"- 重建后生产 CapEx 表中 review/conflict 记录：{capex_review_conflict_count} 条。",
            "",
            _markdown_table(
                ["ticker", "fiscal_year", "legacy_derived_q4", "root_cause", "audit_status"],
                audit_rows,
            )
            if audit_rows
            else "未发现需复现审计的负值 Q4 记录。",
            "",
            "负值 Q4 不会被 `abs()`、`clip()` 或填 0 修复。"
            "若按 period_start/period_end 和 annual filing 时点兼容事实仍得到负值，"
            "该记录进入 `review`，并从完整 aggregate、partial aggregate、YoY 和 QoQ 中排除。",
            "",
            "## Cloud Growth",
            "",
            "Cloud growth 字段已预留，但当前生成表中保持 NA，因为四家公司经复核的"
            "官方 IR 文本记录尚未形成结构化生产值。解析器会保留 reported 与 "
            "constant-currency 口径，不会把不同口径混成一个均值。",
            "",
            "## CapEx Guidance Revisions",
            "",
            "CapEx guidance revision 字段已预留，但当前生成表中保持 NA/count 0。"
            "定量与定性解析规则已通过离线测试；定性修订不会被转换成精确百分比。",
            "",
            "## TSMC 特征",
            "",
            "`tsmc_three_month_momentum` 定义为：最新可用三个月平均 YoY 减去"
            "此前三个月平均 YoY。TSMC 行只有在存在可靠的行级 `published_at`，且 "
            "`published_at <= forecast_as_of_date` 时才可进入特征。",
            "",
            "## 时间对齐",
            "",
            "每个候选特征都按 NVIDIA 目标财季的 `forecast_as_of_date` 做 as-of "
            "过滤。Lineage 记录会区分已纳入、已被更新记录替代、预测日之后发布、"
            "以及无来源的情况。",
            "",
            f"- Lineage 行数：{len(lineage_df)}。",
            f"- 冲突 lineage 行数：{conflict_count}。",
            "",
            "## 当前缺失或待复核项",
            "",
            "\n".join(f"- {note}" for note in sorted(set(missing_notes))[:20])
            or "- 无。",
            "",
            "## 生产覆盖验收结论",
            "",
            "- 四家公司 SEC companyfacts 生产快照尚未全部可用或尚未解析出 CapEx 记录。"
            if not all(count > 0 for count in capex_record_counts.values())
            else "- 四家公司均已解析出 CapEx 记录。",
            "- 补齐 SEC 生产快照前，需要在环境变量中设置 `SEC_USER_AGENT`，然后运行 "
            "`scripts/download_hyperscaler_sec_snapshots.py`；不得在源码或文档中写入个人姓名/邮箱。"
            if not all(count > 0 for count in capex_record_counts.values())
            else "- SEC 生产快照已可支持当前 CapEx 解析。",
            "- 生产表目前仍不能计算任何完整 `aggregate_hyperscaler_capex`。"
            if aggregate_ready == 0
            else "- 生产表已可计算至少一个完整 `aggregate_hyperscaler_capex`。",
            "- TSMC 已具备部分官方发布日期覆盖。"
            if tsmc_record_count > 0
            else "- TSMC 尚无可用官方发布日期覆盖。",
            "- 当前不具备进入 Phase 3B 的生产覆盖条件。"
            if not phase3b_ready
            else "- 当前具备进入 Phase 3B 的生产覆盖条件。",
            "",
            "## Phase 3B 准备状态",
            "",
            "特征表与 lineage schema 已准备好在 Phase 3B 接入经复核的文本信号记录。"
            "当前 CapEx 结构化覆盖已完成；cloud growth 与 CapEx guidance revision "
            "仍等待 Phase 3B 的正式文本信号生产化。",
            "",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Build NVIDIA phase 3A external features.")
    parser.add_argument(
        "--forecast-csv",
        default="data/processed/nvda_baseline_predictions.csv",
    )
    parser.add_argument("--snapshot-dir", default="data/snapshots")
    parser.add_argument(
        "--capex-csv",
        default="data/processed/hyperscaler_capex_quarterly.csv",
    )
    parser.add_argument(
        "--tsmc-csv",
        default="data/processed/tsmc_monthly_revenue_official.csv",
    )
    parser.add_argument(
        "--ir-manifest-csv",
        default="data/processed/hyperscaler_ir_document_manifest.csv",
    )
    parser.add_argument(
        "--output-csv",
        default="data/processed/nvda_external_features_structured.csv",
    )
    parser.add_argument(
        "--lineage-csv",
        default="data/processed/nvda_external_feature_lineage.csv",
    )
    parser.add_argument(
        "--report-md",
        default="docs/phase3a_structured_features_quality.md",
    )
    parser.add_argument(
        "--negative-q4-audit-csv",
        default="data/review/negative_q4_capex_audit.csv",
    )
    args = parser.parse_args()

    forecast_df = pd.read_csv(args.forecast_csv)
    snapshot_dir = Path(args.snapshot_dir)
    capex_csv = Path(args.capex_csv)
    tsmc_csv = Path(args.tsmc_csv)
    ir_manifest_csv = Path(args.ir_manifest_csv)
    ir_manifest_df = (
        pd.read_csv(ir_manifest_csv) if ir_manifest_csv.exists() else None
    )
    capex_df = pd.read_csv(capex_csv) if capex_csv.exists() else None
    negative_q4_audit_csv = Path(args.negative_q4_audit_csv)
    negative_q4_audit_df = (
        pd.read_csv(negative_q4_audit_csv) if negative_q4_audit_csv.exists() else None
    )
    capex_records_by_company = (
        load_capex_records_from_processed_csv(capex_csv)
        if capex_csv.exists()
        else load_capex_records_from_snapshots(snapshot_dir)
    )
    tsmc_records = (
        load_tsmc_records_from_processed_csv(tsmc_csv)
        if tsmc_csv.exists()
        else load_tsmc_records_from_snapshots(snapshot_dir)
    )
    feature_df, lineage_df = build_structured_external_features(
        forecast_df=forecast_df,
        capex_records_by_company=capex_records_by_company,
        tsmc_records=tsmc_records,
    )
    assert_valid_external_features(feature_df, lineage_df)

    output_csv = Path(args.output_csv)
    lineage_csv = Path(args.lineage_csv)
    report_md = Path(args.report_md)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    lineage_csv.parent.mkdir(parents=True, exist_ok=True)
    report_md.parent.mkdir(parents=True, exist_ok=True)
    feature_df.to_csv(output_csv, index=False)
    lineage_df.to_csv(lineage_csv, index=False)
    report_md.write_text(
        render_quality_report(
            feature_df=feature_df,
            lineage_df=lineage_df,
            capex_record_counts={
                ticker: len(records)
                for ticker, records in capex_records_by_company.items()
            },
            tsmc_record_count=len(tsmc_records),
            ir_manifest_df=ir_manifest_df,
            capex_df=capex_df,
            negative_q4_audit_df=negative_q4_audit_df,
        ),
        encoding="utf-8",
    )

    print(f"rows={len(feature_df)}")
    print(f"lineage_rows={len(lineage_df)}")
    print(f"output_csv={output_csv}")
    print(f"lineage_csv={lineage_csv}")
    print(f"report_md={report_md}")
    print(
        "hyperscaler_full_coverage_quarters="
        f"{int((feature_df['hyperscalers_available_count'] == 4).sum())}"
    )
    print(
        "coverage_status_counts="
        f"{feature_df['coverage_status'].value_counts(dropna=False).to_dict()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
