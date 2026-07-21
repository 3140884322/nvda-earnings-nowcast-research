"""Build phase 2B NVIDIA baseline predictions and report."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.backtesting.baseline_backtest import (  # noqa: E402
    build_history_diagnostics,
    build_and_evaluate_from_csv,
)


def _fmt_float(value: object, digits: int = 3) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{float(value):.{digits}f}"


def _fmt_pct(value: object, digits: int = 2) -> str:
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


def _target_label(row: pd.Series) -> str:
    return f"FY{int(row['target_fiscal_year'])} {row['target_fiscal_quarter']}"


def _metrics_rows(evaluation: dict[str, object]) -> list[list[str]]:
    rows = []
    labels = [
        ("Midpoint", "all quarters", evaluation["midpoint_all"]),
        ("Midpoint", "historical-available subset", evaluation["midpoint_comparable"]),
        ("Historical Beat", "historical-available subset", evaluation["historical_beat"]),
    ]
    for model, scope, metrics in labels:
        rows.append(
            [
                model,
                scope,
                str(int(metrics["count"])),
                _fmt_float(metrics["mae"]),
                _fmt_pct(metrics["mape"]),
                _fmt_float(metrics["rmse"]),
                _fmt_float(metrics["mean_error_bias"]),
            ]
        )
    return rows


def render_report(
    *,
    predictions: pd.DataFrame,
    evaluation: dict[str, object],
    min_history_quarters: int,
) -> str:
    available = predictions.loc[predictions["historical_beat_status"] == "available"].copy()
    actual_beat_pct = (
        (predictions["actual_revenue"] - predictions["guidance_midpoint"])
        / predictions["guidance_midpoint"]
    )
    diagnostic = predictions.copy()
    diagnostic["actual_guidance_beat_pct"] = actual_beat_pct

    metric_table = _markdown_table(
        ["Baseline", "Scope", "N", "MAE", "MAPE", "RMSE", "Mean Error / Bias"],
        _metrics_rows(evaluation),
    )

    improvement_mae = evaluation["historical_mae_improvement_pct"]
    improvement_mape = evaluation["historical_mape_improvement_pct"]
    midpoint_fair = evaluation["midpoint_comparable"]
    historical = evaluation["historical_beat"]
    historical_won_mae = historical["mae"] < midpoint_fair["mae"]
    historical_won_mape = historical["mape"] < midpoint_fair["mape"]
    if historical_won_mae and historical_won_mape:
        comparison_sentence = (
            "Historical Beat Baseline beats Midpoint on both MAE and MAPE "
            "within the fair comparison subset."
        )
    else:
        comparison_sentence = (
            "Historical Beat Baseline does not beat Midpoint on both MAE and "
            "MAPE within the fair comparison subset."
        )

    beat_rows = []
    for _, row in diagnostic.iterrows():
        beat_rows.append(
            [
                _target_label(row),
                _fmt_float(row["guidance_midpoint"]),
                _fmt_float(row["actual_revenue"]),
                _fmt_pct(row["actual_guidance_beat_pct"]),
                _fmt_pct(row["historical_beat_pct_used"]),
                int(row["history_quarters_used"]),
                row["historical_beat_status"],
            ]
        )

    error_rows = []
    for _, row in predictions.iterrows():
        error_rows.append(
            [
                _target_label(row),
                _fmt_float(row["midpoint_error"]),
                _fmt_float(row["historical_beat_error"]),
                _fmt_float(row["midpoint_absolute_error"]),
                _fmt_float(row["historical_beat_absolute_error"]),
            ]
        )

    midpoint_worst = predictions.nlargest(3, "midpoint_absolute_error")
    historical_worst = available.nlargest(3, "historical_beat_absolute_error")
    worst_rows = []
    for _, row in midpoint_worst.iterrows():
        worst_rows.append(
            [
                "Midpoint",
                _target_label(row),
                _fmt_float(row["midpoint_forecast"]),
                _fmt_float(row["actual_revenue"]),
                _fmt_float(row["midpoint_error"]),
                _fmt_float(row["midpoint_absolute_error"]),
            ]
        )
    for _, row in historical_worst.iterrows():
        worst_rows.append(
            [
                "Historical Beat",
                _target_label(row),
                _fmt_float(row["historical_beat_forecast"]),
                _fmt_float(row["actual_revenue"]),
                _fmt_float(row["historical_beat_error"]),
                _fmt_float(row["historical_beat_absolute_error"]),
            ]
        )

    probability_rows = []
    for _, row in available.iterrows():
        probability_rows.append(
            [
                _target_label(row),
                int(row["history_quarters_used"]),
                _fmt_pct(row["empirical_probability_above_midpoint"]),
                _fmt_pct(row["empirical_probability_above_high"]),
            ]
        )

    diagnostics_df = build_history_diagnostics(
        predictions,
        min_history_quarters=min_history_quarters,
    )
    history_diagnostic_rows = []
    for _, row in diagnostics_df.iterrows():
        history_diagnostic_rows.append(
            [
                f"FY{int(row['target_fiscal_year'])} {row['target_fiscal_quarter']}",
                row["forecast_as_of_date"],
                int(row["history_quarters_available"]),
                int(row["history_quarters_used"]),
                row["historical_beat_status"],
                row["excluded_history_quarters"],
                row["exclusion_reason"],
            ]
        )

    return "\n".join(
        [
            "# Phase 2B Guidance Baseline Report",
            "",
            "This report only evaluates two simple public-data baselines. It does not "
            "implement external features, Ridge regression, complex machine learning, "
            "Streamlit, options data, trading, or buy/sell advice.",
            "",
            "## Definitions",
            "",
            "- Guidance Midpoint Baseline: `point_forecast = guidance_midpoint`.",
            "- Historical Guidance Beat Baseline: for target quarter `t`, compute the "
            "mean historical beat percentage from previously completed quarters whose "
            "`actual_available_at` is earlier than or equal to `forecast_as_of_date`, then "
            "apply it to the current guidance midpoint.",
            f"- `min_history_quarters = {min_history_quarters}`.",
            "- Error is defined as forecast minus actual revenue. Negative bias means "
            "under-forecasting actual revenue.",
            "- Probability outputs are empirical historical frequencies, not machine "
            "learning probabilities.",
            "",
            "## Coverage",
            "",
            f"- Input quarters: {len(predictions)}.",
            f"- Historical Beat evaluable quarters: {len(available)}.",
            f"- First target quarter: {_target_label(predictions.iloc[0])}.",
            f"- Last target quarter: {_target_label(predictions.iloc[-1])}.",
            "",
            "## Metrics",
            "",
            metric_table,
            "",
            "## Fair Comparison",
            "",
            comparison_sentence,
            "",
            f"- MAE improvement: {_fmt_pct(improvement_mae)}.",
            f"- MAPE improvement: {_fmt_pct(improvement_mape)}.",
            "",
            "## Actual Beat And Expanding Historical Beat",
            "",
            _markdown_table(
                [
                    "Quarter",
                    "Guidance midpoint",
                    "Actual revenue",
                    "Actual beat pct",
                    "Historical beat pct used",
                    "History quarters",
                    "Historical status",
                ],
                beat_rows,
            ),
            "",
            "## Quarterly Forecast Errors",
            "",
            _markdown_table(
                [
                    "Quarter",
                    "Midpoint error",
                    "Historical Beat error",
                    "Midpoint absolute error",
                    "Historical Beat absolute error",
                ],
                error_rows,
            ),
            "",
            "## Worst Forecast Quarters",
            "",
            _markdown_table(
                [
                    "Baseline",
                    "Quarter",
                    "Forecast",
                    "Actual",
                    "Error",
                    "Absolute error",
                ],
                worst_rows,
            ),
            "",
            "## Empirical Probability Baseline",
            "",
            _markdown_table(
                [
                    "Quarter",
                    "History quarters",
                    "P(actual > midpoint)",
                    "P(actual > guidance high)",
                ],
                probability_rows,
            ),
            "",
            "## Historical Availability Diagnostics",
            "",
            _markdown_table(
                [
                    "Quarter",
                    "Forecast as-of",
                    "History quarters available",
                    "History quarters used",
                    "Historical status",
                    "Excluded history quarters",
                    "Exclusion reason",
                ],
                history_diagnostic_rows,
            ),
            "",
            "## Diagnostics",
            "",
            "- Midpoint Baseline has negative bias in this dataset because actual revenue "
            "exceeded guidance midpoint in every included quarter.",
            "- Historical Beat can over-adjust when earlier beat percentages are larger "
            "than the beat percentage realized in later quarters.",
            "- The 12-quarter sample is small, and the AI infrastructure growth period "
            "may make the historical relationship unstable.",
            "- Rows with `data_status` other than `validated` are rejected before "
            "calculation rather than silently entering the baseline.",
            "",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Build NVIDIA phase 2B baselines.")
    parser.add_argument(
        "--input-csv",
        default="data/processed/nvda_guidance_actuals.csv",
    )
    parser.add_argument(
        "--output-csv",
        default="data/processed/nvda_baseline_predictions.csv",
    )
    parser.add_argument(
        "--report-md",
        default="docs/phase2b_baseline_report.md",
    )
    parser.add_argument("--min-history-quarters", type=int, default=3)
    args = parser.parse_args()

    predictions, evaluation = build_and_evaluate_from_csv(
        input_csv=args.input_csv,
        output_csv=args.output_csv,
        min_history_quarters=args.min_history_quarters,
    )
    report = render_report(
        predictions=predictions,
        evaluation=evaluation,
        min_history_quarters=args.min_history_quarters,
    )
    report_path = Path(args.report_md)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")

    print(f"rows={len(predictions)}")
    print(f"historical_available_quarters={evaluation['historical_available_quarters']}")
    print(f"output_csv={args.output_csv}")
    print(f"report_md={args.report_md}")
    print(
        "historical_mae_improvement_pct="
        f"{evaluation['historical_mae_improvement_pct']:.6f}"
    )
    print(
        "historical_mape_improvement_pct="
        f"{evaluation['historical_mape_improvement_pct']:.6f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
