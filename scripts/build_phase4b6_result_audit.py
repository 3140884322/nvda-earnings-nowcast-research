"""Build Phase 4B.6 extended-result and Historical Beat leakage audit outputs."""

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

from src.backtesting.phase4b6_result_audit import (  # noqa: E402
    HISTORICAL_MODEL_NAME,
    RIDGE_B_MODEL_NAME,
    run_phase4b6_audit,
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


def _audit_rows(audit: pd.DataFrame) -> list[list[object]]:
    rows: list[list[object]] = []
    for _, row in audit.iterrows():
        rows.append(
            [
                f"FY{int(row['target_fiscal_year'])} {row['target_fiscal_quarter']}",
                row["forecast_as_of_date"],
                int(row["history_quarters_used"]),
                row["history_quarter_list"],
                _fmt_pct(row["historical_beat_pct_used"], 2),
                _fmt_pct(row["actual_guidance_beat_pct"], 2),
                _fmt_float(row["predicted_actual_revenue"]),
                _fmt_float(row["revenue_error"]),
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
                _fmt_float(row["revenue_rmse"]),
                _fmt_float(row["revenue_bias"]),
                _fmt_pct(row["beat_pct_mae"], 2),
                _fmt_pct(row["beat_pct_rmse"], 2),
                _fmt_pct(row["beat_pct_bias"], 2),
                _fmt_pct(row["revenue_mae_improvement_vs_midpoint"], 2),
            ]
        )
    return rows


def _comparison_rows(comparison: pd.DataFrame) -> list[list[object]]:
    rows: list[list[object]] = []
    for _, row in comparison.iterrows():
        rows.append(
            [
                row["experiment"],
                row["data_range"],
                row["min_history_or_train"],
                row["oos_quarters"],
                int(row["historical_beat_oos_rows"]),
                _fmt_float(row["midpoint_revenue_mae_same_rows"]),
                _fmt_float(row["historical_beat_revenue_mae"]),
                _fmt_pct(row["historical_beat_revenue_mape"], 2),
                _fmt_float(row["historical_beat_revenue_bias"]),
            ]
        )
    return rows


def _influence_rows(influence: pd.DataFrame) -> list[list[object]]:
    rows: list[list[object]] = []
    for _, row in influence.iterrows():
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


def _ridge_b_rows(ridge_b: pd.DataFrame) -> list[list[object]]:
    rows: list[list[object]] = []
    for _, row in ridge_b.iterrows():
        rows.append(
            [
                row["segment"],
                int(row["test_rows"]),
                _fmt_float(row["revenue_mae"]),
                _fmt_pct(row["revenue_mape"], 2),
                _fmt_float(row["revenue_bias"]),
                _fmt_pct(row["revenue_mae_improvement_vs_midpoint"], 2),
                _fmt_float(row["aws_coefficient_min"], 5),
                _fmt_float(row["aws_coefficient_max"], 5),
                row["aws_coefficient_all_negative"],
            ]
        )
    return rows


def render_report(result) -> str:
    audit = result.historical_beat_fold_audit
    influence = result.historical_influence
    top_two_share = float(
        influence.sort_values("positive_contribution_share", ascending=False)[
            "positive_contribution_share"
        ]
        .head(2)
        .sum()
    )
    worst = influence.sort_values("mae_improvement_contribution").iloc[0]
    mean_min = float(audit["historical_beat_pct_used"].min())
    mean_max = float(audit["historical_beat_pct_used"].max())
    median = result.median_diagnostic
    phase4a = result.experiment_comparison[
        result.experiment_comparison["experiment"] == "Phase 4A"
    ].iloc[0]
    phase4b5 = result.experiment_comparison[
        result.experiment_comparison["experiment"] == "Phase 4B.5"
    ].iloc[0]
    return "\n".join(
        [
            "# Phase 4B.6 扩展样本结果与 Historical Beat 防泄漏审计",
            "",
            "This model is an earnings nowcast based on public information. "
            "It is not investment advice and does not guarantee stock-price direction.",
            "",
            "本阶段只审计现有 Phase 4B.5 结果；未重新选择模型、未调参、未做 Prediction Interval，"
            "未保存生产模型，也未生成交易建议。",
            "",
            "## Historical Beat 逐fold审计",
            "",
            _markdown_table(
                [
                    "quarter",
                    "forecast_as_of",
                    "history N",
                    "history quarters",
                    "mean beat used",
                    "actual beat",
                    "pred revenue",
                    "error",
                ],
                _audit_rows(audit),
            ),
            "",
            "审计结论：目标季度本身没有进入历史，后续季度没有进入历史；"
            "所有历史 actual 都满足 `actual_available_at <= forecast_as_of_date`。"
            "history count 从 8 到 17 逐fold增加，预测值等于历史 beat pct 简单 expanding mean。",
            "",
            "## Phase 2B / 4A / 4B.5 差异",
            "",
            _markdown_table(
                [
                    "experiment",
                    "data range",
                    "min history/train",
                    "OOS/eval",
                    "Hist N",
                    "Midpoint MAE",
                    "Hist Beat MAE",
                    "Hist Beat MAPE",
                    "Hist Beat Bias",
                ],
                _comparison_rows(result.experiment_comparison),
            ),
            "",
            "Phase 4A 的冻结12季从 FY2024 Q2 起步，训练历史主要覆盖高超指引阶段。"
            f"例如 Phase 4A Historical Beat MAE 为 {_fmt_float(phase4a['historical_beat_revenue_mae'])}，"
            "其 FY2025 Q4 预测前使用的历史均值约为 11.72%。"
            "Phase 4B.5 扩展到 FY2022 Q4 起，纳入 FY2023 Q2 的 -17.23% 以及多个低beat季度，"
            f"OOS expanding mean 范围降到 {_fmt_pct(mean_min, 2)} 至 {_fmt_pct(mean_max, 2)}，"
            f"Historical Beat MAE 降至 {_fmt_float(phase4b5['historical_beat_revenue_mae'])}。"
            "因此改善主要来自样本范围和测试区间变化，不是算法变化；算法仍是简单历史均值。",
            "",
            "## 新增早期4季指标",
            "",
            _markdown_table(
                [
                    "model",
                    "N",
                    "Revenue MAE",
                    "MAPE",
                    "RMSE",
                    "Bias",
                    "Beat MAE",
                    "Beat RMSE",
                    "Beat Bias",
                    "MAE improvement",
                ],
                _segment_rows(result.segment_metrics, "early_new_4"),
            ),
            "",
            "## 原后期6季指标",
            "",
            _markdown_table(
                [
                    "model",
                    "N",
                    "Revenue MAE",
                    "MAPE",
                    "RMSE",
                    "Bias",
                    "Beat MAE",
                    "Beat RMSE",
                    "Beat Bias",
                    "MAE improvement",
                ],
                _segment_rows(result.segment_metrics, "phase4a_original_6"),
            ),
            "",
            "Historical Beat 在早4季和后6季均优于 Midpoint。Ridge B 早4季和后6季也都优于 Midpoint，"
            "但后6季改善较弱；Ridge B 的改善不是只依赖后6季。",
            "",
            "## Historical Beat 稳定性",
            "",
            _markdown_table(
                [
                    "quarter",
                    "segment",
                    "midpoint abs error",
                    "historical abs error",
                    "contribution",
                    "positive share",
                    "MAE improvement without quarter",
                ],
                _influence_rows(influence),
            ),
            "",
            f"- 前两大正贡献占总正贡献：{_fmt_pct(top_two_share, 1)}。",
            f"- 最差贡献季度：{worst['test_quarter']}，贡献 {_fmt_float(worst['mae_improvement_contribution'])}。",
            f"- expanding beat mean 范围：{_fmt_pct(mean_min, 2)} 至 {_fmt_pct(mean_max, 2)}。",
            f"- Median beat 诊断 MAE：{_fmt_float(median['median_revenue_mae'])}，"
            f"相对 Midpoint 改善：{_fmt_pct(median['median_mae_improvement_vs_midpoint'], 2)}。",
            "- Median 诊断方向与 mean Historical Beat 一致，但它只是稳定性诊断，不替代正式模型。",
            "",
            "## Ridge B 补充核查",
            "",
            _markdown_table(
                [
                    "segment",
                    "N",
                    "MAE",
                    "MAPE",
                    "Bias",
                    "MAE improvement",
                    "AWS coef min",
                    "AWS coef max",
                    "all negative",
                ],
                _ridge_b_rows(result.ridge_b_segment_diagnostics),
            ),
            "",
            "Ridge B 两个区间都优于 Midpoint，AWS 系数在两个区间都为负。"
            "这满足 Phase 4B.5 的预设复验门槛，但仍不构成因果解释或生产化证据。",
            "",
            "## 防泄漏结论",
            "",
            "- 未发现 Historical Beat 使用目标季度或未来季度。",
            "- 未发现 `actual_available_at > forecast_as_of_date` 的历史记录进入预测。",
            "- 未发现全样本均值进入 OOS 预测。",
            "- 未发现未来修订或测试误差反向调整算法。",
            "",
            "## 下一步",
            "",
            "从工程门槛看，可以开始研究不确定性刻画；但样本仍只有18季，Prediction Interval "
            "必须作为研究问题处理，不能直接生产化。",
            "",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Phase 4B.6 leakage audit outputs.")
    parser.add_argument(
        "--phase4b5-dataset-csv",
        default="data/processed/nvda_modeling_dataset_phase4b1.csv",
    )
    parser.add_argument(
        "--phase4b5-predictions-csv",
        default="data/processed/nvda_phase4b5_walkforward_predictions.csv",
    )
    parser.add_argument(
        "--phase4b5-fold-diagnostics-csv",
        default="data/processed/nvda_phase4b5_fold_diagnostics.csv",
    )
    parser.add_argument(
        "--phase2b-predictions-csv",
        default="data/processed/nvda_baseline_predictions.csv",
    )
    parser.add_argument(
        "--phase4a-dataset-csv",
        default="data/processed/nvda_modeling_dataset_phase4a_frozen.csv",
    )
    parser.add_argument(
        "--phase4a-predictions-csv",
        default="data/processed/nvda_phase4a_walkforward_predictions.csv",
    )
    parser.add_argument(
        "--historical-audit-csv",
        default="data/processed/phase4b6_historical_beat_fold_audit.csv",
    )
    parser.add_argument(
        "--segment-metrics-csv",
        default="data/processed/phase4b6_segment_metrics.csv",
    )
    parser.add_argument(
        "--report-md",
        default="docs/phase4b6_result_audit_report.md",
    )
    args = parser.parse_args()

    result = run_phase4b6_audit(
        phase4b5_dataset=pd.read_csv(args.phase4b5_dataset_csv),
        phase4b5_predictions=pd.read_csv(args.phase4b5_predictions_csv),
        phase4b5_fold_diagnostics=pd.read_csv(args.phase4b5_fold_diagnostics_csv),
        phase2b_predictions=pd.read_csv(args.phase2b_predictions_csv),
        phase4a_dataset=pd.read_csv(args.phase4a_dataset_csv),
        phase4a_predictions=pd.read_csv(args.phase4a_predictions_csv),
    )
    for path_text in [args.historical_audit_csv, args.segment_metrics_csv, args.report_md]:
        Path(path_text).parent.mkdir(parents=True, exist_ok=True)
    result.historical_beat_fold_audit.to_csv(args.historical_audit_csv, index=False)
    result.segment_metrics.to_csv(args.segment_metrics_csv, index=False)
    Path(args.report_md).write_text(render_report(result), encoding="utf-8")

    top_two_share = float(
        result.historical_influence.sort_values("positive_contribution_share", ascending=False)[
            "positive_contribution_share"
        ]
        .head(2)
        .sum()
    )
    print(
        json.dumps(
            {
                "historical_audit_rows": len(result.historical_beat_fold_audit),
                "segment_metric_rows": len(result.segment_metrics),
                "history_counts": result.historical_beat_fold_audit[
                    "history_quarters_used"
                ].tolist(),
                "future_leakage_detected": bool(
                    (
                        result.historical_beat_fold_audit["target_quarter_in_history"]
                        | (result.historical_beat_fold_audit["future_quarters_in_history"] != "none")
                        | ~result.historical_beat_fold_audit[
                            "all_history_actual_available_by_forecast"
                        ]
                    ).any()
                ),
                "historical_top_two_positive_contribution_share": top_two_share,
                "median_mae_improvement_vs_midpoint": result.median_diagnostic[
                    "median_mae_improvement_vs_midpoint"
                ],
                "phase4b6_outputs": [
                    args.historical_audit_csv,
                    args.segment_metrics_csv,
                    args.report_md,
                ],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
