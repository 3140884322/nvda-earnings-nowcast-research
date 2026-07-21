"""Build Phase 4B.1 sample extension and fixed Ridge reproduction outputs."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.phase4b1_extension import (  # noqa: E402
    ExtensionReadiness,
    assert_phase4a_reproduced,
    build_phase4b1_modeling_dataset,
    primary_model_test_quarters,
    reproduce_phase4a_predictions,
    run_extended_experiment_if_ready,
)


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


def _coverage_rows(coverage_df: pd.DataFrame) -> list[list[object]]:
    rows = []
    for _, row in coverage_df.iterrows():
        rows.append(
            [
                f"FY{int(row['target_fiscal_year'])} {row['target_fiscal_quarter']}",
                row["forecast_as_of_date"],
                row["msft_azure_growth_reported_available"],
                row["amzn_aws_growth_available"],
                row["joint_feature_available"],
                row["missing_reason"] or "none",
            ]
        )
    return rows


def _dataset_rows(dataset: pd.DataFrame) -> list[list[object]]:
    rows = []
    for _, row in dataset.head(10).iterrows():
        rows.append(
            [
                f"FY{int(row['target_fiscal_year'])} {row['target_fiscal_quarter']}",
                row["forecast_as_of_date"],
                _fmt_float(row["guidance_midpoint"]),
                _fmt_float(row["actual_revenue"]),
                _fmt_pct(row["guidance_beat_pct"], 2),
                _fmt_pct(row["msft_azure_growth_reported"], 1),
                _fmt_pct(row["amzn_aws_growth"], 1),
            ]
        )
    return rows


def _reproduction_summary_rows(reproduction_df: pd.DataFrame) -> list[list[object]]:
    grouped = (
        reproduction_df.groupby("reproduction_status")
        .size()
        .reset_index(name="rows")
        .sort_values("reproduction_status")
    )
    return grouped.values.tolist()


def _metric_rows(predictions: pd.DataFrame) -> list[list[object]]:
    if predictions.empty:
        return []
    from src.backtesting.phase4a_walkforward import evaluate_primary_models

    metrics = evaluate_primary_models(predictions)
    rows = []
    for _, row in metrics.iterrows():
        rows.append(
            [
                row["model_name"],
                _fmt_float(row["revenue_mae"]),
                _fmt_pct(row["revenue_mape"], 2),
                _fmt_float(row["revenue_rmse"]),
                _fmt_float(row["revenue_bias"]),
                _fmt_pct(row["beat_pct_mae"], 2),
                _fmt_pct(row["revenue_mae_improvement_vs_midpoint"], 2),
                _fmt_pct(row["revenue_mape_improvement_vs_midpoint"], 2),
            ]
        )
    return rows


def _blocking_notes(readiness: ExtensionReadiness) -> list[str]:
    notes = list(readiness.blocking_reasons)
    if not os.environ.get("SEC_USER_AGENT"):
        notes.append(
            "SEC_USER_AGENT_not_set_for_live_official_SEC_extension_downloads"
        )
    notes.append(
        "NVIDIA_IR_direct_download_currently_returns_Cloudflare_403_in_this_environment; use SEC 8-K attachments or browser-mediated official snapshots"
    )
    notes.append(
        "Current official text snapshots start too late for earlier MSFT Azure reported coverage"
    )
    return notes


def render_quality_report(
    *,
    dataset: pd.DataFrame,
    coverage_df: pd.DataFrame,
    readiness: ExtensionReadiness,
    reproduction_df: pd.DataFrame,
) -> str:
    return "\n".join(
        [
            "# Phase 4B.1 历史样本扩展质量报告",
            "",
            "本报告只覆盖历史样本扩展、固定 Cloud Growth 特征覆盖和 Phase 4A 复现检查。"
            "本阶段未新增特征、未做自动特征选择、未调参、未构建 Prediction Interval、"
            "未创建 Streamlit 页面，未使用期权数据，也不生成交易建议。",
            "",
            "## 连续季度范围",
            "",
            f"- 可验证连续季度数：{readiness.row_count}。",
            f"- 范围：{readiness.first_quarter} 至 {readiness.last_quarter}。",
            f"- 连续性：{readiness.consecutive}。",
            f"- 是否达到至少18行门槛：{readiness.row_count >= 18}。",
            f"- 预计 min_train=8 后可用 OOS：{readiness.eligible_oos_quarters}。",
            "",
            _markdown_table(
                [
                    "quarter",
                    "forecast_as_of_date",
                    "guidance_midpoint",
                    "actual_revenue",
                    "guidance_beat_pct",
                    "Azure reported",
                    "AWS YoY",
                ],
                _dataset_rows(dataset),
            ),
            "",
            "## Cloud Growth 覆盖",
            "",
            f"- Azure reported 覆盖：{readiness.azure_coverage}/{readiness.row_count}。",
            f"- AWS YoY 覆盖：{readiness.aws_coverage}/{readiness.row_count}。",
            f"- 两特征共同完整季度：{readiness.joint_feature_coverage}/{readiness.row_count}。",
            "",
            _markdown_table(
                [
                    "quarter",
                    "forecast_as_of",
                    "Azure available",
                    "AWS available",
                    "joint available",
                    "missing reason",
                ],
                _coverage_rows(coverage_df),
            ),
            "",
            "Azure 仅允许 reported 口径，AWS 仅允许 YoY 口径。"
            "`comparability_status != comparable` 的记录不会进入模型；缺失保持 NA，"
            "不会填 0、插值或前向填充。",
            "",
            "## Phase 4A 复现",
            "",
            _markdown_table(["status", "rows"], _reproduction_summary_rows(reproduction_df)),
            "",
            f"- 最大绝对误差：{_fmt_float(reproduction_df['max_abs_diff'].max(), 12)}。",
            "- 容差：1e-10。",
            "",
            "## 阻塞项",
            "",
            "\n".join(f"- `{note}`" for note in _blocking_notes(readiness)),
            "",
            "## 扩展门槛结论",
            "",
            "- 已达到 Phase 4B.1 扩展样本门槛。"
            if readiness.meets_data_threshold
            else "- 未达到 Phase 4B.1 扩展样本门槛；不得执行或宣称扩展 Ridge 主模型结论。",
            "",
        ]
    )


def render_extended_sample_report(
    *,
    readiness: ExtensionReadiness,
    predictions: pd.DataFrame,
    fold_diagnostics: pd.DataFrame,
    feasibility: dict[str, object] | None,
) -> str:
    common_quarters = primary_model_test_quarters(predictions)
    if predictions.empty:
        experiment_section = "\n".join(
            [
                "## 扩展 Ridge 复验",
                "",
                "主实验未执行，因为扩展样本没有达到至少18个连续季度且至少10个共同OOS季度的门槛。",
                "",
                _markdown_table(
                    ["condition", "value"],
                    [
                        ["validated continuous rows", readiness.row_count],
                        ["joint Cloud Growth rows", readiness.joint_feature_coverage],
                        ["eligible OOS after min_train=8", readiness.eligible_oos_quarters],
                        ["blocking_reasons", "; ".join(readiness.blocking_reasons)],
                    ],
                ),
                "",
                "The AWS-growth Ridge result did not replicate reliably on the extended historical sample.",
            ]
        )
    else:
        experiment_section = "\n".join(
            [
                "## 扩展 Ridge 复验",
                "",
                f"- 共同 OOS 季度：{len(common_quarters)}。",
                _markdown_table(["test_quarter"], [[q] for q in common_quarters]),
                "",
                _markdown_table(
                    [
                        "model",
                        "Revenue MAE",
                        "Revenue MAPE",
                        "Revenue RMSE",
                        "Bias",
                        "Beat MAE",
                        "MAE improvement vs Midpoint",
                        "MAPE improvement vs Midpoint",
                    ],
                    _metric_rows(predictions),
                ),
                "",
                f"- Fold diagnostics rows: {len(fold_diagnostics)}.",
                f"- Feasibility: `{json.dumps(feasibility or {}, ensure_ascii=False)}`.",
            ]
        )
    return "\n".join(
        [
            "# Phase 4B.1 扩展样本 Ridge 复验报告",
            "",
            "本报告使用完全预先固定的 Phase 4A 模型集合与实验设计。"
            "本阶段不新增特征、不做网格调参、不训练生产模型、不生成交易建议。",
            "",
            "## 固定设计",
            "",
            "- 目标：`guidance_beat_pct`。",
            "- 模型：Midpoint、Historical Beat、Ridge A(Azure reported)、Ridge B(AWS YoY)、Ridge C(二者)。",
            "- 扩展主实验参数：`min_train_quarters=8`, `alpha=1.0`, `fit_intercept=True`。",
            "- StandardScaler 只允许在每个训练 fold 上 fit。",
            "",
            experiment_section,
            "",
            "## Prediction Interval 最低条件",
            "",
            "当前不具备研究正式 Prediction Interval 的最低条件；需要先补齐官方历史样本，"
            "使连续季度达到至少18行并形成至少10个共同OOS季度。",
            "",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Phase 4B.1 sample extension outputs.")
    parser.add_argument("--guidance-actuals-csv", default="data/processed/nvda_guidance_actuals.csv")
    parser.add_argument(
        "--text-lineage-csv",
        default="data/processed/nvda_official_text_feature_lineage.csv",
    )
    parser.add_argument(
        "--phase3c-modeling-csv",
        default="data/processed/nvda_modeling_dataset_phase3c.csv",
    )
    parser.add_argument(
        "--phase4a-frozen-modeling-csv",
        default="data/processed/nvda_modeling_dataset_phase4a_frozen.csv",
    )
    parser.add_argument(
        "--phase4a-predictions-csv",
        default="data/processed/nvda_phase4a_walkforward_predictions.csv",
    )
    parser.add_argument(
        "--output-csv",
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
        "--reproduction-csv",
        default="data/processed/phase4a_reproduction_check.csv",
    )
    parser.add_argument(
        "--predictions-csv",
        default="data/processed/nvda_phase4b1_walkforward_predictions.csv",
    )
    parser.add_argument(
        "--fold-diagnostics-csv",
        default="data/processed/nvda_phase4b1_fold_diagnostics.csv",
    )
    parser.add_argument(
        "--quality-report-md",
        default="docs/phase4b1_sample_extension_quality.md",
    )
    parser.add_argument(
        "--extended-report-md",
        default="docs/phase4b1_extended_sample_report.md",
    )
    args = parser.parse_args()

    dataset, lineage, coverage, readiness = build_phase4b1_modeling_dataset(
        guidance_actuals_df=pd.read_csv(args.guidance_actuals_csv),
        text_lineage_df=pd.read_csv(args.text_lineage_csv),
    )
    reproduction = reproduce_phase4a_predictions(
        phase3c_modeling_df=pd.read_csv(args.phase4a_frozen_modeling_csv),
        old_phase4a_predictions_df=pd.read_csv(args.phase4a_predictions_csv),
    )
    assert_phase4a_reproduced(reproduction)
    predictions, diagnostics, feasibility = run_extended_experiment_if_ready(
        dataset=dataset,
        lineage=lineage,
        readiness=readiness,
        min_train_quarters=8,
    )

    output_paths = [
        args.output_csv,
        args.lineage_csv,
        args.coverage_csv,
        args.reproduction_csv,
        args.predictions_csv,
        args.fold_diagnostics_csv,
        args.quality_report_md,
        args.extended_report_md,
    ]
    for path_text in output_paths:
        Path(path_text).parent.mkdir(parents=True, exist_ok=True)

    dataset.to_csv(args.output_csv, index=False)
    lineage.to_csv(args.lineage_csv, index=False)
    coverage.to_csv(args.coverage_csv, index=False)
    reproduction.to_csv(args.reproduction_csv, index=False)
    predictions.to_csv(args.predictions_csv, index=False)
    diagnostics.to_csv(args.fold_diagnostics_csv, index=False)
    Path(args.quality_report_md).write_text(
        render_quality_report(
            dataset=dataset,
            coverage_df=coverage,
            readiness=readiness,
            reproduction_df=reproduction,
        ),
        encoding="utf-8",
    )
    Path(args.extended_report_md).write_text(
        render_extended_sample_report(
            readiness=readiness,
            predictions=predictions,
            fold_diagnostics=diagnostics,
            feasibility=feasibility,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "readiness": asdict(readiness),
                "phase4a_reproduction_rows": len(reproduction),
                "phase4a_reproduction_failed": int(
                    (reproduction["reproduction_status"] != "matched").sum()
                ),
                "extended_prediction_rows": len(predictions),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
