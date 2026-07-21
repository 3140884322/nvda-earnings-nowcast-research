"""Build phase 3B official text signals, features, lineage, and report."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.official_text_signals import (  # noqa: E402
    DOCUMENT_MANIFEST_COLUMNS,
    OFFICIAL_SIGNAL_COLUMNS,
    REVIEW_COLUMNS,
    build_official_text_signal_tables,
)
from src.features.official_text_feature_builder import (  # noqa: E402
    build_official_text_features,
)
from src.validation.official_text_signal_validation import (  # noqa: E402
    assert_valid_official_text_outputs,
)


def _markdown_table(headers: list[str], rows: list[list[object]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def render_quality_report(
    *,
    manifest_df: pd.DataFrame,
    signals_df: pd.DataFrame,
    review_df: pd.DataFrame,
    feature_df: pd.DataFrame,
    lineage_df: pd.DataFrame,
) -> str:
    if manifest_df.empty:
        doc_counts = pd.Series(dtype=int)
        doc_type_counts = pd.Series(dtype=int)
    else:
        parsed_docs = manifest_df[manifest_df["parse_status"] == "parsed"]
        doc_counts = parsed_docs.groupby("ticker").size()
        doc_type_counts = manifest_df.groupby(["ticker", "document_type"]).size()

    cloud = signals_df[signals_df["signal_category"] == "cloud_growth"] if not signals_df.empty else signals_df
    capex = (
        signals_df[signals_df["signal_category"] == "capex_guidance_revision"]
        if not signals_df.empty
        else signals_df
    )
    text_signals = (
        signals_df[signals_df["signal_category"] == "transparent_text_signal"]
        if not signals_df.empty
        else signals_df
    )
    per_quarter = (
        feature_df[
            [
                "target_fiscal_year",
                "target_fiscal_quarter",
                "forecast_as_of_date",
                "capex_guidance_available_count",
                "text_signal_available_count",
                "coverage_status",
            ]
        ].values.tolist()
        if not feature_df.empty
        else []
    )
    minimum_features = [
        "msft_azure_growth_reported",
        "msft_azure_growth_constant_currency",
        "googl_cloud_growth",
        "amzn_aws_growth",
        "meta_infrastructure_demand_proxy",
        "capex_guidance_positive_count",
        "capex_guidance_negative_count",
        "ai_demand_signal_aggregate",
        "supply_constraint_signal_aggregate",
    ]
    phase3c_ready = (
        not feature_df.empty
        and int((feature_df["coverage_status"] == "complete").sum()) == len(feature_df)
        and int((signals_df["signal_category"] == "capex_guidance_revision").sum()) > 0
        and int((signals_df["signal_category"] == "cloud_growth").sum()) > 0
        and int((signals_df["signal_category"] == "transparent_text_signal").sum()) > 0
    )
    return "\n".join(
        [
            "# Phase 3B 官方文本信号数据质量报告",
            "",
            "本报告仅覆盖官方文本下载、解析、结构化信号、as-of 对齐和 lineage。"
            "本阶段未训练任何模型、未运行正式 nowcast、未做 prediction interval、"
            "未创建 Streamlit 页面，未使用期权数据，也不生成交易建议。",
            "",
            "## 官方文档覆盖",
            "",
            f"- Manifest 行数：{len(manifest_df)}。",
            f"- 可解析的实际季度文档：{int((manifest_df['parse_status'] == 'parsed').sum()) if not manifest_df.empty else 0}。",
            f"- directory-only 或 unavailable 文档：{int((manifest_df['parse_status'] != 'parsed').sum()) if not manifest_df.empty else 0}。",
            "",
            _markdown_table(
                ["ticker", "parsed_document_count"],
                [[ticker, int(count)] for ticker, count in doc_counts.to_dict().items()],
            )
            if not doc_counts.empty
            else "当前没有可解析的实际季度官方文档快照。",
            "",
            _markdown_table(
                ["ticker", "document_type", "rows"],
                [[idx[0], idx[1], int(count)] for idx, count in doc_type_counts.to_dict().items()],
            )
            if not doc_type_counts.empty
            else "当前没有文档类型覆盖。",
            "",
            "## Cloud Growth",
            "",
            f"- Cloud growth 信号行数：{len(cloud)}。",
            "- Microsoft reported 与 constant-currency 使用两条独立记录，不会混成一个字段。",
            "- Meta 不会生成 cloud growth；只允许进入 infrastructure proxy 或文本信号。",
            "",
            "## CapEx Guidance Revision",
            "",
            f"- CapEx guidance revision 信号行数：{len(capex)}。",
            "- 定量区间使用 midpoint 计算 revision pct；定性表达只保留方向。",
            "- 找不到前一次可比指引时，revision_pct 保持 NA。",
            "",
            "## 透明文本信号",
            "",
            f"- 透明文本信号行数：{len(text_signals)}。",
            "- normalized_signal 映射：strong negative=-2，negative=-1，neutral=0，positive=1，strong positive=2。",
            "- review/conflict/unavailable 不进入聚合；缺失不会被填 0，也不会被视为 neutral。",
            "",
            "## 自动解析与复核",
            "",
            f"- 自动/validated 信号：{int((signals_df['data_status'] == 'validated').sum()) if not signals_df.empty else 0}。",
            f"- review 队列行数：{len(review_df)}。",
            f"- lineage 行数：{len(lineage_df)}。",
            "",
            "## 12个NVDA预测季度覆盖",
            "",
            "`coverage_status=complete` 要求该预测时点同时具备至少一条 validated "
            "cloud growth、至少一条 validated CapEx guidance revision、以及至少一条 "
            "validated 透明文本信号。只有数量达标但缺少任一核心类别时标记为 `partial`。",
            "",
            _markdown_table(
                [
                    "target_fiscal_year",
                    "target_fiscal_quarter",
                    "forecast_as_of_date",
                    "capex_guidance_available_count",
                    "text_signal_available_count",
                    "coverage_status",
                ],
                per_quarter,
            ),
            "",
            "## 防泄漏规则",
            "",
            "- 所有信号进入特征前均要求 `published_at <= forecast_as_of_date`。",
            "- 同日官方材料按日期级粒度使用 `<=` 可用。",
            "- 历史重建使用已保存 snapshot 的原文，不使用当前网页覆盖历史。",
            "- `retrieved_at` 不会替代缺失的 `published_at`。",
            "",
            "## 特征数量与样本限制",
            "",
            f"- 当前文本特征列数：{len(feature_df.columns) if not feature_df.empty else 0}；NVDA目标行数：{len(feature_df)}。",
            "- 12行样本不适合接入过多稀疏文本特征。Phase 3C 建议先保留最小核心集合。",
            "",
            _markdown_table(["recommended_feature"], [[feature] for feature in minimum_features]),
            "",
            "## Phase 3C 条件",
            "",
            "- 当前具备进入 Phase 3C 统一 Feature Builder 的条件。"
            if phase3c_ready
            else "- 当前不具备进入 Phase 3C 的生产数据条件：实际季度官方文本快照或 validated 信号覆盖不足。",
            "",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Phase 3B official text signal outputs.")
    parser.add_argument("--snapshot-dir", default="data/snapshots")
    parser.add_argument("--forecast-csv", default="data/processed/nvda_baseline_predictions.csv")
    parser.add_argument(
        "--manifest-csv",
        default="data/processed/hyperscaler_ir_document_manifest.csv",
    )
    parser.add_argument(
        "--signals-csv",
        default="data/processed/hyperscaler_official_signals.csv",
    )
    parser.add_argument(
        "--review-csv",
        default="data/review/official_text_signal_review.csv",
    )
    parser.add_argument(
        "--features-csv",
        default="data/processed/nvda_official_text_features.csv",
    )
    parser.add_argument(
        "--lineage-csv",
        default="data/processed/nvda_official_text_feature_lineage.csv",
    )
    parser.add_argument(
        "--report-md",
        default="docs/phase3b_official_text_signals_quality.md",
    )
    args = parser.parse_args()

    manifest_df, signals_df, review_df = build_official_text_signal_tables(
        snapshot_dir=args.snapshot_dir
    )
    if manifest_df.empty:
        manifest_df = pd.DataFrame(columns=DOCUMENT_MANIFEST_COLUMNS)
    if signals_df.empty:
        signals_df = pd.DataFrame(columns=OFFICIAL_SIGNAL_COLUMNS)
    if review_df.empty:
        review_df = pd.DataFrame(columns=REVIEW_COLUMNS)

    forecast_df = pd.read_csv(args.forecast_csv)
    feature_df, lineage_df = build_official_text_features(
        forecast_df=forecast_df,
        signals_df=signals_df,
    )
    assert_valid_official_text_outputs(signals_df, feature_df, lineage_df)

    outputs = [
        Path(args.manifest_csv),
        Path(args.signals_csv),
        Path(args.review_csv),
        Path(args.features_csv),
        Path(args.lineage_csv),
        Path(args.report_md),
    ]
    for output in outputs:
        output.parent.mkdir(parents=True, exist_ok=True)

    manifest_df.to_csv(args.manifest_csv, index=False)
    signals_df.to_csv(args.signals_csv, index=False)
    review_df.to_csv(args.review_csv, index=False)
    feature_df.to_csv(args.features_csv, index=False)
    lineage_df.to_csv(args.lineage_csv, index=False)
    Path(args.report_md).write_text(
        render_quality_report(
            manifest_df=manifest_df,
            signals_df=signals_df,
            review_df=review_df,
            feature_df=feature_df,
            lineage_df=lineage_df,
        ),
        encoding="utf-8",
    )

    print(f"manifest_rows={len(manifest_df)}")
    print(f"signal_rows={len(signals_df)}")
    print(f"review_rows={len(review_df)}")
    print(f"feature_rows={len(feature_df)}")
    print(f"lineage_rows={len(lineage_df)}")
    print(f"coverage_status_counts={feature_df['coverage_status'].value_counts(dropna=False).to_dict()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
