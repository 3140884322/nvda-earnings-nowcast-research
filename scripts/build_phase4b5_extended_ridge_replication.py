"""Build Phase 4B.5 fixed extended-sample Ridge replication outputs."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.backtesting.phase4b5_extended_ridge import (  # noqa: E402
    EARLY_OOS_QUARTERS,
    EXPECTED_OOS_QUARTERS,
    LATE_OOS_QUARTERS,
    MIN_TRAIN_QUARTERS,
    PHASE4A_FROZEN_OOS_QUARTERS,
    run_phase4b5_experiment,
)
from src.datasets.phase4b1_extension import (  # noqa: E402
    assert_phase4a_reproduced,
    reproduce_phase4a_predictions,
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


def _metrics_rows(metrics: pd.DataFrame) -> list[list[object]]:
    rows: list[list[object]] = []
    for _, row in metrics.iterrows():
        rows.append(
            [
                row["model_name"],
                _fmt_float(row["alpha"], 1),
                int(row["test_rows"]),
                _fmt_float(row["revenue_mae"]),
                _fmt_pct(row["revenue_mape"], 2),
                _fmt_float(row["revenue_rmse"]),
                _fmt_float(row["revenue_bias"]),
                _fmt_pct(row["revenue_mae_improvement_vs_midpoint"], 2),
                _fmt_pct(row["revenue_mape_improvement_vs_midpoint"], 2),
                _fmt_pct(row["revenue_rmse_improvement_vs_midpoint"], 2),
            ]
        )
    return rows


def _beat_rows(metrics: pd.DataFrame) -> list[list[object]]:
    rows: list[list[object]] = []
    for _, row in metrics.iterrows():
        rows.append(
            [
                row["model_name"],
                _fmt_pct(row["beat_pct_mae"], 2),
                _fmt_pct(row["beat_pct_rmse"], 2),
                _fmt_pct(row["beat_pct_bias"], 2),
                _fmt_pct(row["above_midpoint_accuracy"], 1),
                _fmt_pct(row["above_high_accuracy"], 1),
            ]
        )
    return rows


def _segment_rows(segment_metrics: pd.DataFrame, segment: str) -> list[list[object]]:
    rows: list[list[object]] = []
    subset = segment_metrics[segment_metrics["segment"] == segment]
    for _, row in subset.iterrows():
        rows.append(
            [
                row["model_name"],
                int(row["test_rows"]),
                _fmt_float(row["revenue_mae"]),
                _fmt_pct(row["revenue_mape"], 2),
                _fmt_float(row["revenue_bias"]),
                _fmt_pct(row["revenue_mae_improvement_vs_midpoint"], 2),
                _fmt_pct(row["revenue_mape_improvement_vs_midpoint"], 2),
            ]
        )
    return rows


def _prediction_rows(predictions: pd.DataFrame) -> list[list[object]]:
    alpha = pd.to_numeric(predictions["alpha"], errors="coerce")
    primary = predictions[
        predictions["model_name"].isin(
            ["Guidance Midpoint Baseline", "Historical Guidance Beat Baseline"]
        )
        | (predictions["model_name"].str.startswith("Ridge") & (alpha == 1.0))
    ].copy()
    primary = primary[primary["prediction_status"] == "available"]
    rows: list[list[object]] = []
    for _, row in primary.iterrows():
        rows.append(
            [
                row["test_quarter"],
                row["oos_segment"],
                row["model_name"],
                _fmt_pct(row["predicted_guidance_beat_pct"], 2),
                _fmt_float(row["predicted_actual_revenue"]),
                _fmt_float(row["actual_revenue"]),
                _fmt_float(row["revenue_error"]),
                _fmt_float(row["revenue_absolute_error"]),
            ]
        )
    return rows


def _stability_rows(stability: pd.DataFrame) -> list[list[object]]:
    rows: list[list[object]] = []
    for _, row in stability.iterrows():
        rows.append(
            [
                row["model_name"],
                row["feature_name"],
                row["sign_sequence"],
                int(row["sign_flips"]),
                _fmt_float(row["coefficient_min"], 5),
                _fmt_float(row["coefficient_max"], 5),
                _fmt_float(row["coefficient_range"], 5),
            ]
        )
    return rows


def _alpha_rows(sensitivity: pd.DataFrame) -> list[list[object]]:
    rows: list[list[object]] = []
    for _, row in sensitivity.iterrows():
        rows.append(
            [
                row["model_name"],
                _fmt_float(row["alpha"], 1),
                _fmt_float(row["revenue_mae"]),
                _fmt_pct(row["revenue_mape"], 2),
                _fmt_float(row["revenue_bias"]),
                _fmt_pct(row["revenue_mae_improvement_vs_midpoint"], 2),
                _fmt_pct(row["revenue_mape_improvement_vs_midpoint"], 2),
            ]
        )
    return rows


def _influence_rows(influence: pd.DataFrame, model_name: str) -> list[list[object]]:
    rows: list[list[object]] = []
    subset = influence[influence["model_name"] == model_name]
    for _, row in subset.iterrows():
        rows.append(
            [
                row["test_quarter"],
                row["oos_segment"],
                _fmt_float(row["midpoint_absolute_error"]),
                _fmt_float(row["model_absolute_error"]),
                _fmt_float(row["mae_improvement_contribution"]),
                _fmt_pct(row["positive_contribution_share"], 1),
                _fmt_pct(row["mae_improvement_pct_without_quarter"], 2),
            ]
        )
    return rows


def _detrended_rows(detrended: pd.DataFrame) -> list[list[object]]:
    rows: list[list[object]] = []
    for _, row in detrended.iterrows():
        rows.append(
            [
                row["feature_name"],
                _fmt_float(row["raw_correlation_with_guidance_beat_pct"], 4),
                _fmt_float(row["detrended_correlation_with_guidance_beat_pct"], 4),
            ]
        )
    return rows


def _gate_rows(gate: dict[str, object]) -> list[list[object]]:
    rows = [
        ["Ridge B MAE improvement vs Midpoint", _fmt_pct(gate["ridge_b_mae_improvement_vs_midpoint"], 2)],
        ["Ridge B MAPE improvement vs Midpoint", _fmt_pct(gate["ridge_b_mape_improvement_vs_midpoint"], 2)],
        ["Ridge B RMSE improvement vs Midpoint", _fmt_pct(gate["ridge_b_rmse_improvement_vs_midpoint"], 2)],
        ["Early 4 MAE improvement", _fmt_pct(gate["early_mae_improvement_vs_midpoint"], 2)],
        ["Late 6 MAE improvement", _fmt_pct(gate["late_mae_improvement_vs_midpoint"], 2)],
        ["AWS coefficient flips", gate["aws_coefficient_sign_flips"]],
        ["Top two positive contribution share", _fmt_pct(gate["top_two_positive_contribution_share"], 1)],
        ["Model C overfit flag", gate["model_c_overfit_flag"]],
        ["Alpha sensitivity reverses", gate["alpha_sensitivity_reverses"]],
        ["Overall replicated", gate["replicated"]],
    ]
    for key, value in gate["checks"].items():
        rows.append([key, value])
    return rows


def render_report(
    *,
    result,
    reproduction_df: pd.DataFrame,
) -> str:
    gate = result.replication_gate
    return "\n".join(
        [
            "# Phase 4B.5 扩展历史样本固定 Ridge 复验",
            "",
            "This report is an earnings-nowcast research artifact based only on public official information. "
            "It is not investment advice and does not guarantee stock-price direction.",
            "",
            "本阶段只复验预先固定的扩展样本实验：不新增特征、不重新选择特征、不调参、"
            "不构建 Prediction Interval、不保存生产模型、不创建 Streamlit 页面，也不提供交易建议。",
            "",
            "## 输入数据门禁",
            "",
            _markdown_table(
                ["condition", "value"],
                [
                    ["row_count", result.readiness.row_count],
                    ["first_quarter", result.readiness.first_quarter],
                    ["last_quarter", result.readiness.last_quarter],
                    ["consecutive", result.readiness.consecutive],
                    ["azure_coverage", result.readiness.azure_coverage],
                    ["aws_coverage", result.readiness.aws_coverage],
                    ["joint_feature_coverage", result.readiness.joint_feature_coverage],
                    ["eligible_oos_quarters", result.readiness.eligible_oos_quarters],
                    ["meets_data_threshold", result.readiness.meets_data_threshold],
                    ["blocking_reasons", "; ".join(result.readiness.blocking_reasons)],
                ],
            ),
            "",
            "## 固定实验设计",
            "",
            f"- `min_train_quarters={MIN_TRAIN_QUARTERS}`。",
            "- `alpha=1.0` 为主结果，`fit_intercept=True`。",
            "- `alpha=0.1` 与 `alpha=10.0` 只用于敏感性诊断，不能用于选择正式结论。",
            "- StandardScaler 只在每个训练 fold 上 fit，然后 transform 当前 train/test。",
            "- 不使用 random split、不打乱顺序、不使用未来季度训练过去季度。",
            "- Ridge 特征固定为 Azure reported、AWS YoY 及二者组合。",
            "",
            "## OOS 季度",
            "",
            _markdown_table(["test_quarter"], [[quarter] for quarter in EXPECTED_OOS_QUARTERS]),
            "",
            "新增早期4个 OOS："
            + ", ".join(EARLY_OOS_QUARTERS)
            + "。原 Phase 4A 后期6个 OOS："
            + ", ".join(PHASE4A_FROZEN_OOS_QUARTERS)
            + "。",
            "",
            "## 模型定义",
            "",
            _markdown_table(
                ["model", "definition"],
                [
                    ["Guidance Midpoint Baseline", "`predicted_guidance_beat_pct = 0`"],
                    [
                        "Historical Guidance Beat Baseline",
                        "只使用预测时点前已公开的历史 beat pct 均值",
                    ],
                    ["Ridge Model A", "`msft_azure_growth_reported`"],
                    ["Ridge Model B", "`amzn_aws_growth`"],
                    [
                        "Ridge Model C",
                        "`msft_azure_growth_reported`, `amzn_aws_growth`",
                    ],
                ],
            ),
            "",
            "## 全部10季 Revenue 指标",
            "",
            _markdown_table(
                [
                    "model",
                    "alpha",
                    "N",
                    "MAE",
                    "MAPE",
                    "RMSE",
                    "Bias",
                    "MAE improvement",
                    "MAPE improvement",
                    "RMSE improvement",
                ],
                _metrics_rows(result.metrics),
            ),
            "",
            "## Guidance Beat Pct 指标",
            "",
            _markdown_table(
                [
                    "model",
                    "beat MAE",
                    "beat RMSE",
                    "beat Bias",
                    "above midpoint acc",
                    "above high acc",
                ],
                _beat_rows(result.metrics),
            ),
            "",
            "方向准确率仅作为诊断。NVIDIA 历史上多数季度超过指引，方向命中率不能作为模型有效性证据。",
            "",
            "## 新增早期4季表现",
            "",
            _markdown_table(
                ["model", "N", "MAE", "MAPE", "Bias", "MAE improvement", "MAPE improvement"],
                _segment_rows(result.segment_metrics, "early_new_4"),
            ),
            "",
            "## 原后期6季表现",
            "",
            _markdown_table(
                ["model", "N", "MAE", "MAPE", "Bias", "MAE improvement", "MAPE improvement"],
                _segment_rows(result.segment_metrics, "phase4a_original_6"),
            ),
            "",
            "## 逐季度预测",
            "",
            _markdown_table(
                [
                    "quarter",
                    "segment",
                    "model",
                    "pred beat pct",
                    "pred revenue",
                    "actual revenue",
                    "error",
                    "abs error",
                ],
                _prediction_rows(result.predictions),
            ),
            "",
            "## 系数稳定性",
            "",
            _markdown_table(
                [
                    "model",
                    "feature",
                    "sign_sequence",
                    "sign_flips",
                    "coef_min",
                    "coef_max",
                    "coef_range",
                ],
                _stability_rows(result.coefficient_stability),
            ),
            "",
            "AWS 负系数若出现，只是小样本线性相关诊断，不作因果解释。",
            "",
            "## Alpha 敏感性",
            "",
            _markdown_table(
                [
                    "model",
                    "alpha",
                    "MAE",
                    "MAPE",
                    "Bias",
                    "MAE improvement",
                    "MAPE improvement",
                ],
                _alpha_rows(result.sensitivity_metrics),
            ),
            "",
            "敏感性结果不用于事后挑选 alpha；正式比较仍固定 `alpha=1.0`。",
            "",
            "## 单季度影响：Ridge Model B",
            "",
            _markdown_table(
                [
                    "quarter",
                    "segment",
                    "midpoint abs error",
                    "model abs error",
                    "improvement contribution",
                    "positive share",
                    "MAE improvement without quarter",
                ],
                _influence_rows(result.quarter_influence, "Ridge Model B"),
            ),
            "",
            "## 去趋势描述性关系",
            "",
            _markdown_table(
                ["feature", "raw corr", "detrended corr"],
                _detrended_rows(result.detrended_relationship),
            ),
            "",
            "去趋势相关只用于描述性诊断，时间变量未进入正式 Ridge 模型。",
            "",
            "## Phase 4A 冻结复现保护",
            "",
            _markdown_table(
                ["status", "rows"],
                reproduction_df.groupby("reproduction_status").size().reset_index(name="rows").values.tolist(),
            ),
            "",
            f"- 复现最大绝对差异：{_fmt_float(reproduction_df['max_abs_diff'].max(), 12)}。",
            "- 冻结 Phase 4A 输出未被本阶段覆盖。",
            "",
            "## 预设复验门槛",
            "",
            _markdown_table(["check", "result"], _gate_rows(gate)),
            "",
            str(gate["conclusion_statement"]),
            "",
            "## 下一步判断",
            "",
            "只有在门槛通过且稳定性诊断没有明显问题时，才值得进入不确定性研究。"
            "无论本阶段结果如何，18行历史样本仍无法支持统计显著性声明。",
            "",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Phase 4B.5 fixed Ridge replication outputs.")
    parser.add_argument(
        "--modeling-csv",
        default="data/processed/nvda_modeling_dataset_phase4b1.csv",
    )
    parser.add_argument(
        "--lineage-csv",
        default="data/processed/nvda_phase4b1_lineage.csv",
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
        "--predictions-csv",
        default="data/processed/nvda_phase4b5_walkforward_predictions.csv",
    )
    parser.add_argument(
        "--fold-diagnostics-csv",
        default="data/processed/nvda_phase4b5_fold_diagnostics.csv",
    )
    parser.add_argument(
        "--quarter-influence-csv",
        default="data/processed/nvda_phase4b5_quarter_influence.csv",
    )
    parser.add_argument(
        "--report-md",
        default="docs/phase4b5_extended_ridge_replication_report.md",
    )
    args = parser.parse_args()

    dataset = pd.read_csv(args.modeling_csv)
    lineage = pd.read_csv(args.lineage_csv)
    result = run_phase4b5_experiment(dataset=dataset, lineage=lineage)
    reproduction = reproduce_phase4a_predictions(
        phase3c_modeling_df=pd.read_csv(args.phase4a_frozen_modeling_csv),
        old_phase4a_predictions_df=pd.read_csv(args.phase4a_predictions_csv),
    )
    assert_phase4a_reproduced(reproduction)

    for path_text in [
        args.predictions_csv,
        args.fold_diagnostics_csv,
        args.quarter_influence_csv,
        args.report_md,
    ]:
        Path(path_text).parent.mkdir(parents=True, exist_ok=True)
    result.predictions.to_csv(args.predictions_csv, index=False)
    result.fold_diagnostics.to_csv(args.fold_diagnostics_csv, index=False)
    result.quarter_influence.to_csv(args.quarter_influence_csv, index=False)
    Path(args.report_md).write_text(
        render_report(result=result, reproduction_df=reproduction),
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "readiness": asdict(result.readiness),
                "prediction_rows": len(result.predictions),
                "fold_diagnostic_rows": len(result.fold_diagnostics),
                "quarter_influence_rows": len(result.quarter_influence),
                "oos_quarters": EXPECTED_OOS_QUARTERS,
                "phase4a_reproduction_rows": len(reproduction),
                "phase4a_reproduction_matched": int(
                    (reproduction["reproduction_status"] == "matched").sum()
                ),
                "ridge_b_replicated": result.replication_gate["replicated"],
                "conclusion": result.replication_gate["conclusion_statement"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
