"""Build Phase 3C unified feature dataset, inventory, lineage, and report."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features.phase3c_unified_feature_builder import (  # noqa: E402
    CANDIDATE_FEATURES,
    build_unified_phase3c_dataset,
)
from src.validation.phase3c_validation import assert_valid_phase3c_outputs  # noqa: E402


def _fmt_float(value: object, digits: int = 3) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{float(value):.{digits}f}"


def _fmt_pct(value: object, digits: int = 1) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{float(value) * 100:.{digits}f}%"


def _markdown_table(headers: list[str], rows: Iterable[Iterable[object]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def _feature_rows(inventory_df: pd.DataFrame) -> list[list[object]]:
    rows: list[list[object]] = []
    for _, row in inventory_df.iterrows():
        rows.append(
            [
                row["feature_name"],
                row["feature_group"],
                int(row["non_null_count"]),
                _fmt_pct(row["coverage_pct"]),
                row["eligibility_status"],
                row["ineligibility_reason"] or "none",
            ]
        )
    return rows


def _inventory_list(inventory_df: pd.DataFrame, status: str) -> str:
    subset = inventory_df[inventory_df["eligibility_status"] == status]
    if subset.empty:
        return "- none"
    return "\n".join(f"- `{feature}`" for feature in subset["feature_name"])


def _excluded_rows(inventory_df: pd.DataFrame) -> list[list[object]]:
    subset = inventory_df[inventory_df["eligibility_status"].isin(["excluded", "insufficient_coverage"])]
    return [
        [row["feature_name"], row["eligibility_status"], row["ineligibility_reason"]]
        for _, row in subset.iterrows()
    ]


def _correlation_rows(diagnostics: dict[str, object], limit: int = 20) -> list[list[object]]:
    correlations = diagnostics["correlations"]
    pairs = correlations["high_correlation_pairs"][:limit]
    return [
        [row["feature_a"], row["feature_b"], _fmt_float(row["correlation"], 4)]
        for row in pairs
    ]


def _trend_rows(diagnostics: dict[str, object]) -> list[list[object]]:
    correlations = diagnostics["correlations"]
    return [
        [row["feature_name"], _fmt_float(row["time_correlation"], 4)]
        for row in correlations["capex_time_trend"]
    ]


def _redundancy_rows(diagnostics: dict[str, object]) -> list[list[object]]:
    correlations = diagnostics["correlations"]
    return [
        [row["component_feature"], _fmt_float(row["aggregate_correlation"], 4)]
        for row in correlations["capex_component_redundancy"]
    ]


def _bundle_rows(diagnostics: dict[str, object]) -> list[list[object]]:
    rows: list[list[object]] = []
    for bundle in diagnostics["bundles"]:
        rows.append(
            [
                bundle["bundle_name"],
                ", ".join(f"`{feature}`" for feature in bundle["feature_names"]),
                bundle["complete_case_rows"],
                _fmt_pct(bundle["coverage_pct"]),
                ", ".join(bundle["missing_quarters"]) or "none",
                bundle["known_risks"],
            ]
        )
    return rows


def _lineage_summary(lineage_df: pd.DataFrame, inventory_df: pd.DataFrame) -> list[str]:
    included = lineage_df["included"].astype(str).str.lower() == "true"
    asof_dated = lineage_df[
        included & (lineage_df["published_at"].astype(str).str.strip() != "")
    ].copy()
    asof_violations = 0
    if not asof_dated.empty:
        published = pd.to_datetime(asof_dated["published_at"], utc=True, errors="coerce")
        forecast = pd.to_datetime(asof_dated["forecast_as_of_date"], utc=True, errors="coerce")
        asof_violations = int((published > forecast).sum())
    incomplete = inventory_df[
        (inventory_df["non_null_count"] > 0)
        & (inventory_df["lineage_complete"].astype(str).str.lower() != "true")
    ]
    return [
        f"- 统一 lineage 行数：{len(lineage_df)}。",
        f"- included lineage 行数：{int(included.sum())}。",
        f"- included lineage 的 as-of 违规：{asof_violations}。",
        f"- 非空但 lineage 不完整的特征数：{len(incomplete)}。",
    ]


def render_quality_report(
    *,
    modeling_df: pd.DataFrame,
    inventory_df: pd.DataFrame,
    lineage_df: pd.DataFrame,
    diagnostics: dict[str, object],
) -> str:
    total_rows = len(modeling_df)
    primary = inventory_df[inventory_df["eligibility_status"] == "eligible_primary"]
    exploratory = inventory_df[inventory_df["eligibility_status"] == "eligible_exploratory"]
    tsmc = inventory_df[inventory_df["feature_group"].isin(["structured_tsmc", "coverage_metadata"])]
    capex_level = inventory_df[
        inventory_df["feature_name"].isin(
            [
                "aggregate_hyperscaler_capex",
                "partial_hyperscaler_capex",
                "msft_capex",
                "googl_capex",
                "amzn_capex",
                "meta_capex",
            ]
        )
    ]
    first_rows = modeling_df[
        [
            "target_fiscal_year",
            "target_fiscal_quarter",
            "forecast_as_of_date",
            "guidance_midpoint",
            "actual_revenue",
            "guidance_beat_pct",
            "aggregate_hyperscaler_capex",
            "msft_azure_growth_reported",
            "amzn_aws_growth",
        ]
    ].head(5)
    tsmc_latest = inventory_df[
        inventory_df["feature_name"] == "tsmc_latest_month_revenue_yoy"
    ].iloc[0]

    return "\n".join(
        [
            "# Phase 3C 统一 Feature Builder 与建模资格审查",
            "",
            "本报告只覆盖统一特征表、feature inventory、lineage 和建模前资格审查。"
            "本阶段未训练任何模型，未做参数调优、正式回测、预测区间、"
            "Streamlit 页面、期权模块、买卖建议或自动交易。",
            "",
            "## 统一表",
            "",
            f"- `nvda_modeling_dataset_phase3c.csv` 行列数：{modeling_df.shape[0]} x {modeling_df.shape[1]}。",
            f"- 输入行数：{diagnostics['input_row_counts']}。",
            "- 主键：`target_fiscal_year`, `target_fiscal_quarter`。",
            "- 每个目标财季唯一；一对多 lineage 不参与主表 join，因此不会造成 row inflation。",
            "",
            _markdown_table(
                list(first_rows.columns),
                first_rows.astype(object).where(first_rows.notna(), "NA").values.tolist(),
            ),
            "",
            "## 目标变量",
            "",
            "- `actual_revenue` 保留为已实现实际收入，用于后续监督学习目标构造。",
            "- `guidance_beat_amount = actual_revenue - guidance_midpoint`。",
            "- `guidance_beat_pct = (actual_revenue - guidance_midpoint) / guidance_midpoint`。",
            "- 后续第一版模型建议优先预测 `guidance_beat_pct`，再还原为 revenue；"
            "这样更贴合“相对公司指引超/低多少”的问题，也降低收入水平趋势对小样本模型的支配。",
            "",
            "## 特征覆盖率与资格",
            "",
            _markdown_table(
                [
                    "feature_name",
                    "group",
                    "non_null",
                    "coverage",
                    "eligibility",
                    "reason",
                ],
                _feature_rows(inventory_df),
            ),
            "",
            "### eligible_primary",
            "",
            _inventory_list(inventory_df, "eligible_primary"),
            "",
            "### eligible_exploratory",
            "",
            _inventory_list(inventory_df, "eligible_exploratory"),
            "",
            "### excluded 或 insufficient",
            "",
            _markdown_table(
                ["feature_name", "status", "reason"],
                _excluded_rows(inventory_df),
            ),
            "",
            "## TSMC 限制",
            "",
            _markdown_table(
                ["feature_name", "non_null", "coverage", "status", "reason"],
                [
                    [
                        row["feature_name"],
                        int(row["non_null_count"]),
                        _fmt_pct(row["coverage_pct"]),
                        row["eligibility_status"],
                        row["ineligibility_reason"],
                    ]
                    for _, row in tsmc.iterrows()
                    if str(row["feature_name"]).startswith("tsmc_")
                ],
            ),
            "",
            "TSMC 数值特征目前只有后半段季度具备官方 `published_at` 覆盖，"
            f"`tsmc_latest_month_revenue_yoy` 当前为 {int(tsmc_latest['non_null_count'])}/{total_rows}，"
            "三个月均值和 momentum 更少。"
            "因此当前低于 exploratory 的最小覆盖门槛，只能作为后续覆盖改善后的探索候选；"
            "`tsmc_months_available` 是覆盖元数据，不是需求信号。",
            "",
            "## CapEx Level 趋势风险",
            "",
            _markdown_table(
                ["feature_name", "coverage", "status", "reason"],
                [
                    [
                        row["feature_name"],
                        _fmt_pct(row["coverage_pct"]),
                        row["eligibility_status"],
                        row["ineligibility_reason"],
                    ]
                    for _, row in capex_level.iterrows()
                ],
            ),
            "",
            "CapEx level 类特征覆盖完整，但与时间趋势高度相关。"
            f"在当前只有 {total_rows} 行样本时，后续模型应优先等待 YoY/QoQ 覆盖，或对 level 特征做极小规模探索，"
            "不能把 level 的趋势相关误读为稳定因果关系。",
            "",
            "## 高相关与冗余",
            "",
            _markdown_table(
                ["feature_a", "feature_b", "corr"],
                _correlation_rows(diagnostics),
            )
            if _correlation_rows(diagnostics)
            else "未发现 `abs(corr) > 0.90` 且至少 3 个重叠样本的特征对。",
            "",
            "### CapEx 与时间趋势",
            "",
            _markdown_table(["feature_name", "corr_with_time_index"], _trend_rows(diagnostics)),
            "",
            "### Component 与 Aggregate",
            "",
            _markdown_table(["component_feature", "corr_with_aggregate"], _redundancy_rows(diagnostics)),
            "",
            "高相关诊断只用于小样本审查，不会自动删除特征。",
            "",
            "## 候选 Bundle",
            "",
            _markdown_table(
                [
                    "bundle",
                    "feature_names",
                    "complete_case_rows",
                    "coverage",
                    "missing_quarters",
                    "known_risks",
                ],
                _bundle_rows(diagnostics),
            ),
            "",
            f"{total_rows} 行样本无法支撑高维外部特征。第一版实验不得超过 4 个外部特征，"
            "并且必须报告 complete-case 行数；本阶段没有做任何填补。",
            "",
            "## Lineage",
            "",
            "\n".join(_lineage_summary(lineage_df, inventory_df)),
            "",
            "所有最终非空候选特征至少有一条 `included=True` 的 Phase 3C lineage。"
            "所有带 `published_at` 的 included lineage 均满足 `published_at <= forecast_as_of_date`；"
            "同日官方来源按日期级粒度允许使用 `<=`。缺失值保持 NA，没有填 0，也没有当作 neutral。",
            "",
            "## Phase 4A 资格结论",
            "",
            f"- eligible_primary 特征数：{len(primary)}。",
            f"- eligible_exploratory 特征数：{len(exploratory)}。",
            "- 当前具备进入 Phase 4A 最小模型实验的条件，但只能做非常小的、"
            "严格时间顺序的实验：建议目标为 `guidance_beat_pct`，首版外部特征不超过 2-3 个，"
            "并把 CapEx level 和文本信号作为高风险探索项。",
            "",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Phase 3C unified feature outputs.")
    parser.add_argument("--guidance-actuals-csv", default="data/processed/nvda_guidance_actuals.csv")
    parser.add_argument("--baseline-csv", default="data/processed/nvda_baseline_predictions.csv")
    parser.add_argument(
        "--structured-features-csv",
        default="data/processed/nvda_external_features_structured.csv",
    )
    parser.add_argument(
        "--structured-lineage-csv",
        default="data/processed/nvda_external_feature_lineage.csv",
    )
    parser.add_argument(
        "--text-features-csv",
        default="data/processed/nvda_official_text_features.csv",
    )
    parser.add_argument(
        "--text-lineage-csv",
        default="data/processed/nvda_official_text_feature_lineage.csv",
    )
    parser.add_argument(
        "--output-csv",
        default="data/processed/nvda_modeling_dataset_phase3c.csv",
    )
    parser.add_argument(
        "--inventory-csv",
        default="data/processed/nvda_feature_inventory.csv",
    )
    parser.add_argument(
        "--lineage-csv",
        default="data/processed/nvda_phase3c_lineage.csv",
    )
    parser.add_argument(
        "--report-md",
        default="docs/phase3c_unified_feature_quality.md",
    )
    args = parser.parse_args()

    guidance_actuals_df = pd.read_csv(args.guidance_actuals_csv)
    modeling_df, inventory_df, lineage_df, diagnostics = build_unified_phase3c_dataset(
        guidance_actuals_df=guidance_actuals_df,
        baseline_predictions_df=pd.read_csv(args.baseline_csv),
        structured_features_df=pd.read_csv(args.structured_features_csv),
        structured_lineage_df=pd.read_csv(args.structured_lineage_csv),
        official_text_features_df=pd.read_csv(args.text_features_csv),
        official_text_lineage_df=pd.read_csv(args.text_lineage_csv),
    )
    assert_valid_phase3c_outputs(
        modeling_df=modeling_df,
        inventory_df=inventory_df,
        lineage_df=lineage_df,
        candidate_features=CANDIDATE_FEATURES,
        expected_rows=len(guidance_actuals_df),
    )

    for path_text in [args.output_csv, args.inventory_csv, args.lineage_csv, args.report_md]:
        Path(path_text).parent.mkdir(parents=True, exist_ok=True)
    modeling_df.to_csv(args.output_csv, index=False)
    inventory_df.to_csv(args.inventory_csv, index=False)
    lineage_df.to_csv(args.lineage_csv, index=False)
    Path(args.report_md).write_text(
        render_quality_report(
            modeling_df=modeling_df,
            inventory_df=inventory_df,
            lineage_df=lineage_df,
            diagnostics=diagnostics,
        ),
        encoding="utf-8",
    )
    print(
        {
            "modeling_rows": len(modeling_df),
            "modeling_columns": len(modeling_df.columns),
            "inventory_rows": len(inventory_df),
            "lineage_rows": len(lineage_df),
            "eligible_primary": inventory_df[
                inventory_df["eligibility_status"] == "eligible_primary"
            ]["feature_name"].tolist(),
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
