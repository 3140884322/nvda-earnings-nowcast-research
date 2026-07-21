"""Build Phase 4C.1 nested small-sample prediction interval research outputs."""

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

from src.backtesting.phase4c1_prediction_intervals import (  # noqa: E402
    CENTER_MODEL_NAMES,
    NOMINAL_COVERAGES,
    RIDGE_B_MODEL_NAME,
    run_phase4c1_interval_study,
)
from src.datasets.phase4b1_extension import reproduce_phase4a_predictions  # noqa: E402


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


def _metric_rows(metrics: pd.DataFrame, segment: str) -> list[list[object]]:
    subset = metrics[metrics["segment"] == segment]
    rows: list[list[object]] = []
    for _, row in subset.iterrows():
        rows.append(
            [
                row["model_name"],
                f"{int(float(row['nominal_coverage']) * 100)}%",
                f"{int(row['empirical_coverage_count'])}/{int(row['empirical_coverage_total'])}",
                _fmt_pct(row["empirical_coverage_pct"]),
                _fmt_float(row["mean_interval_width"]),
                _fmt_float(row["median_interval_width"]),
                _fmt_float(row["mean_interval_score"]),
                int(row["lower_miss_count"]),
                int(row["upper_miss_count"]),
                _fmt_float(row["mean_miss_distance"]),
                int(row["small_sample_limited_folds"]),
                int(row["maximum_score_selected_folds"]),
            ]
        )
    return rows


def _fold_rows(intervals: pd.DataFrame) -> list[list[object]]:
    first_model = intervals[
        (intervals["model_name"] == CENTER_MODEL_NAMES[0])
        & (intervals["nominal_coverage"] == NOMINAL_COVERAGES[0])
    ]
    rows: list[list[object]] = []
    for _, row in first_model.iterrows():
        limited_90 = intervals[
            (intervals["test_quarter"] == row["test_quarter"])
            & (intervals["model_name"] == CENTER_MODEL_NAMES[0])
            & (intervals["nominal_coverage"] == 0.90)
        ].iloc[0]
        rows.append(
            [
                row["test_quarter"],
                int(row["outer_train_rows"]),
                int(row["calibration_residual_count"]),
                int(row["quantile_rank"]),
                int(limited_90["quantile_rank"]),
                bool(row["quantile_limited_by_small_sample"]),
                bool(limited_90["quantile_limited_by_small_sample"]),
            ]
        )
    return rows


def _comparison_summary(metrics: pd.DataFrame) -> list[str]:
    full = metrics[metrics["segment"] == "all_10"]
    lines: list[str] = []
    for nominal in NOMINAL_COVERAGES:
        level = full[full["nominal_coverage"] == nominal]
        score_best = level.sort_values("mean_interval_score").iloc[0]
        width_best = level.sort_values("mean_interval_width").iloc[0]
        lines.append(
            f"- {int(nominal * 100)}%：平均 interval score 最低为 "
            f"{score_best['model_name']}（{_fmt_float(score_best['mean_interval_score'])}）；"
            f"平均宽度最窄为 {width_best['model_name']}"
            f"（{_fmt_float(width_best['mean_interval_width'])}）。"
        )
    return lines


def render_report(result, *, phase4a_matched: int) -> str:
    intervals = result.prediction_intervals
    diagnostics = result.calibration_diagnostics
    metrics = result.interval_metrics
    full = metrics[metrics["segment"] == "all_10"]
    ridge_b = full[full["model_name"] == RIDGE_B_MODEL_NAME]
    hist = full[full["model_name"] == "Historical Guidance Beat Baseline"]
    midpoint = full[full["model_name"] == "Guidance Midpoint Baseline"]
    limited_90 = int(
        intervals[
            (intervals["model_name"] == CENTER_MODEL_NAMES[0])
            & (intervals["nominal_coverage"] == 0.90)
        ]["quantile_limited_by_small_sample"].sum()
    )
    maximum_80 = int(
        intervals[
            (intervals["model_name"] == CENTER_MODEL_NAMES[0])
            & (intervals["nominal_coverage"] == 0.80)
        ]["quantile_is_max_score"].sum()
    )
    maximum_90 = int(
        intervals[
            (intervals["model_name"] == CENTER_MODEL_NAMES[0])
            & (intervals["nominal_coverage"] == 0.90)
        ]["quantile_is_max_score"].sum()
    )
    all_leakage_passed = diagnostics["leakage_check_status"].eq("passed").all()
    classifications = result.research_classification
    overall = (
        "research_failed"
        if "research_failed" in classifications.values()
        else "research_promising"
        if "research_promising" in classifications.values()
        else "research_inconclusive"
    )
    return "\n".join(
        [
            "# Phase 4C.1 小样本 Prediction Interval 与校准研究",
            "",
            "This model is an earnings nowcast based on public information. "
            "It is not investment advice and does not guarantee stock-price direction.",
            "",
            "本阶段只研究固定中心模型的小样本区间；没有新增模型、自动调参、生产化或交易建议。",
            "",
            "## 研究设计",
            "",
            "- 数据：FY2022 Q4 至 FY2027 Q1，18个连续 validated 季度。",
            "- Outer：expanding one-step-ahead，min train=8，10个 OOS季度。",
            "- Inner：每个 outer train 内重新执行 expanding one-step-ahead，min train=4。",
            "- 中心：Guidance Midpoint、Historical Beat expanding mean、Ridge B（AWS YoY，alpha=1.0）。",
            "- 主区间：guidance beat pct 空间中的 symmetric absolute-residual conformal-style interval。",
            "- 有限样本 rank：`ceil((m + 1) * nominal_coverage)`，超过 m 时使用最大历史 score 并明确标记。",
            "- 收入区间与 Winkler score 均以十亿美元为单位。",
            "",
            "## 每fold校准规模",
            "",
            _markdown_table(
                [
                    "outer quarter",
                    "outer train N",
                    "inner residual N",
                    "80% rank",
                    "90% rank",
                    "80% limited",
                    "90% limited",
                ],
                _fold_rows(intervals),
            ),
            "",
            "首个 outer fold 只有4个校准残差；residual count 随 outer train 从4递增到13。"
            f"90%区间有 {limited_90}/10 个fold因 rank 超过 m 而退化为最大历史残差。",
            "",
            "## 全部10季",
            "",
            _markdown_table(
                [
                    "model",
                    "nominal",
                    "covered",
                    "coverage",
                    "mean width",
                    "median width",
                    "mean score",
                    "below miss",
                    "above miss",
                    "mean miss distance",
                    "limited folds",
                    "max-score folds",
                ],
                _metric_rows(metrics, "all_10"),
            ),
            "",
            "## 早期4季",
            "",
            _markdown_table(
                [
                    "model",
                    "nominal",
                    "covered",
                    "coverage",
                    "mean width",
                    "median width",
                    "mean score",
                    "below miss",
                    "above miss",
                    "mean miss distance",
                    "limited folds",
                    "max-score folds",
                ],
                _metric_rows(metrics, "early_4"),
            ),
            "",
            "## 后期6季",
            "",
            _markdown_table(
                [
                    "model",
                    "nominal",
                    "covered",
                    "coverage",
                    "mean width",
                    "median width",
                    "mean score",
                    "below miss",
                    "above miss",
                    "mean miss distance",
                    "limited folds",
                    "max-score folds",
                ],
                _metric_rows(metrics, "late_6"),
            ),
            "",
            "## 模型比较",
            "",
            *_comparison_summary(metrics),
            "",
            f"Historical Beat 80%/90% 平均宽度分别为 "
            f"{_fmt_float(hist.set_index('nominal_coverage').loc[0.80, 'mean_interval_width'])}/"
            f"{_fmt_float(hist.set_index('nominal_coverage').loc[0.90, 'mean_interval_width'])}；"
            f"Midpoint 为 {_fmt_float(midpoint.set_index('nominal_coverage').loc[0.80, 'mean_interval_width'])}/"
            f"{_fmt_float(midpoint.set_index('nominal_coverage').loc[0.90, 'mean_interval_width'])}；"
            f"Ridge B 为 {_fmt_float(ridge_b.set_index('nominal_coverage').loc[0.80, 'mean_interval_width'])}/"
            f"{_fmt_float(ridge_b.set_index('nominal_coverage').loc[0.90, 'mean_interval_width'])}。"
            "宽度、覆盖与 interval score 必须合并解释，不能只因区间更宽而认为更好。",
            "Historical Beat 相对 Midpoint 只略窄，且二者覆盖同为10/10；"
            "因此没有证据表明 Historical Beat 在当前校准样本上形成了实质更紧的区间。"
            "Ridge B 的区间反而最窄、score最低，并未表现为因系数漂移而更宽；"
            "但其 80%/90% 也都覆盖10/10，且最大score选择频繁，不能据此宣称校准更可靠。",
            "Ridge B 在两个覆盖水平都没有 miss，因此当前样本无法检验其正 Bias 是否会系统性造成"
            "below-lower 或 above-upper miss。Historical Beat 仍是 Phase 4B.5 点预测最优中心，"
            "但区间层面的数值最优是 Ridge B；两者都不足以形成生产结论。",
            "",
            "## 防泄漏审计",
            "",
            f"- 全部 {len(diagnostics)} 条 model-fold-coverage 诊断的 leakage_check_status 均为 passed：{all_leakage_passed}。",
            "- Outer test及后续quarter没有进入校准残差。",
            "- 每条inner residual均来自inner one-step-ahead预测；inner test没有进入自己的训练集。",
            "- Historical Beat inner中心只使用更早且在inner forecast_as_of可用的actual。",
            "- Ridge B在每个inner fold内单独fit scaler；诊断文件保存其训练季度、均值和标准差。",
            f"- Phase 4B.5 outer point复现：{result.outer_point_reproduction_rows}/30；"
            f"Phase 4A冻结预测复现：{phase4a_matched}/66。",
            "",
            "## 小样本限制与分类",
            "",
            "10个OOS无法证明统计校准；覆盖率每个季度跳动10个百分点。"
            f"80%区间有 {maximum_80}/10 个fold、90%区间有 {maximum_90}/10 个fold直接选择当时最大历史score。"
            "这种机械保守性解释了10/10覆盖的一部分，且不能根据当前结果重选区间方法或覆盖水平。"
            "本阶段只能称为 small-sample uncertainty research。",
            "",
            *[
                f"- {model}: {classification}"
                for model, classification in classifications.items()
            ],
            f"- 综合研究分类：{overall}。即使为 research_promising，也不代表 production calibrated。",
            "",
            "## 结论",
            "",
            "当前结果可用于比较三个既定中心在严格nested校准下的coverage、width和score，"
            "但不足以支持生产区间。下一步应先扩展官方历史样本，再在预先固定的方法上复验校准稳定性。",
            "",
        ]
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-csv", default="data/processed/nvda_modeling_dataset_phase4b1.csv"
    )
    parser.add_argument(
        "--lineage-csv", default="data/processed/nvda_phase4b1_lineage.csv"
    )
    parser.add_argument(
        "--phase4b5-predictions-csv",
        default="data/processed/nvda_phase4b5_walkforward_predictions.csv",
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
        "--intervals-csv",
        default="data/processed/nvda_phase4c1_prediction_intervals.csv",
    )
    parser.add_argument(
        "--diagnostics-csv",
        default="data/processed/nvda_phase4c1_calibration_diagnostics.csv",
    )
    parser.add_argument(
        "--metrics-csv", default="data/processed/nvda_phase4c1_interval_metrics.csv"
    )
    parser.add_argument(
        "--report-md", default="docs/phase4c1_small_sample_interval_report.md"
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = run_phase4c1_interval_study(
        dataset=pd.read_csv(args.dataset_csv),
        lineage=pd.read_csv(args.lineage_csv),
        phase4b5_predictions=pd.read_csv(args.phase4b5_predictions_csv),
    )
    reproduction = reproduce_phase4a_predictions(
        phase3c_modeling_df=pd.read_csv(args.phase4a_frozen_modeling_csv),
        old_phase4a_predictions_df=pd.read_csv(args.phase4a_predictions_csv),
    )
    matched = int((reproduction["reproduction_status"] == "matched").sum())
    if len(reproduction) != 66 or matched != 66 or reproduction["max_abs_diff"].max() > 1e-10:
        raise ValueError("Phase 4A frozen predictions no longer reproduce")

    outputs = [
        (Path(args.intervals_csv), result.prediction_intervals),
        (Path(args.diagnostics_csv), result.calibration_diagnostics),
        (Path(args.metrics_csv), result.interval_metrics),
    ]
    for path, frame in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
    report_path = Path(args.report_md)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_report(result, phase4a_matched=matched), encoding="utf-8")

    summary = {
        "interval_rows": len(result.prediction_intervals),
        "diagnostic_rows": len(result.calibration_diagnostics),
        "metric_rows": len(result.interval_metrics),
        "outer_point_reproduction_rows": result.outer_point_reproduction_rows,
        "phase4a_reproduction_matched": matched,
        "research_classification": result.research_classification,
        "outputs": [str(path) for path, _ in outputs] + [str(report_path)],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
