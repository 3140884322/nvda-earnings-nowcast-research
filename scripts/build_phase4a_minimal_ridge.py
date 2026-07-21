"""Build Phase 4A minimal Ridge feasibility outputs."""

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

from src.backtesting.phase4a_walkforward import (  # noqa: E402
    PRIMARY_ALPHA,
    PRIMARY_MODEL_NAMES,
    common_test_quarters,
    quarter_label,
    run_phase4a_experiment,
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
            ]
        )
    return rows


def _beat_rows(metrics: pd.DataFrame) -> list[list[object]]:
    rows: list[list[object]] = []
    for _, row in metrics.iterrows():
        rows.append(
            [
                row["model_name"],
                _fmt_float(row["alpha"], 1),
                _fmt_pct(row["beat_pct_mae"], 2),
                _fmt_pct(row["beat_pct_rmse"], 2),
                _fmt_pct(row["beat_pct_bias"], 2),
                _fmt_pct(row["above_midpoint_accuracy"], 1),
                _fmt_pct(row["above_high_accuracy"], 1),
            ]
        )
    return rows


def _prediction_rows(predictions: pd.DataFrame) -> list[list[object]]:
    primary = predictions[
        (
            predictions["model_name"].isin(
                ["Guidance Midpoint Baseline", "Historical Guidance Beat Baseline"]
            )
            | (
                predictions["model_name"].str.startswith("Ridge")
                & (pd.to_numeric(predictions["alpha"], errors="coerce") == PRIMARY_ALPHA)
            )
        )
        & (predictions["prediction_status"] == "available")
    ].copy()
    primary["test_quarter"] = primary.apply(quarter_label, axis=1)
    rows: list[list[object]] = []
    for _, row in primary.iterrows():
        rows.append(
            [
                row["test_quarter"],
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
                _fmt_float(row["coefficient_min"], 4),
                _fmt_float(row["coefficient_max"], 4),
                _fmt_float(row["coefficient_range"], 4),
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
                _fmt_pct(row["beat_pct_mae"], 2),
            ]
        )
    return rows


def _loo_rows(loo: pd.DataFrame) -> list[list[object]]:
    rows: list[list[object]] = []
    for _, row in loo.iterrows():
        rows.append(
            [
                row["model_name"],
                row["excluded_quarter"],
                int(row["remaining_rows"]),
                _fmt_float(row["revenue_mae_without_quarter"]),
            ]
        )
    return rows


def _contribution_rows(contributions: pd.DataFrame, model_name: str) -> list[list[object]]:
    subset = contributions[contributions["model_name"] == model_name]
    rows: list[list[object]] = []
    for _, row in subset.iterrows():
        rows.append(
            [
                row["test_quarter"],
                _fmt_float(row["midpoint_absolute_error"]),
                _fmt_float(row["model_absolute_error"]),
                _fmt_float(row["mae_improvement_contribution"]),
            ]
        )
    return rows


def _fold_rows(diagnostics: pd.DataFrame) -> list[list[object]]:
    primary = diagnostics[pd.to_numeric(diagnostics["alpha"]) == PRIMARY_ALPHA]
    rows: list[list[object]] = []
    for _, row in primary.iterrows():
        rows.append(
            [
                row["model_name"],
                row["test_quarter"],
                int(row["train_rows"]),
                row["feature_names"],
                row["feature_means"],
                row["feature_stds"],
                row["coefficients"],
            ]
        )
    return rows


def _best_and_worst(predictions: pd.DataFrame, model_name: str) -> tuple[str, str]:
    subset = predictions[
        (predictions["model_name"] == model_name)
        & (pd.to_numeric(predictions["alpha"], errors="coerce") == PRIMARY_ALPHA)
        & (predictions["prediction_status"] == "available")
    ].copy()
    if subset.empty:
        return "n/a", "n/a"
    subset["test_quarter"] = subset.apply(quarter_label, axis=1)
    best = subset.nsmallest(1, "revenue_absolute_error").iloc[0]
    worst = subset.nlargest(1, "revenue_absolute_error").iloc[0]
    return str(best["test_quarter"]), str(worst["test_quarter"])


def render_report(
    *,
    predictions: pd.DataFrame,
    fold_diagnostics: pd.DataFrame,
    metrics: pd.DataFrame,
    sensitivity_metrics: pd.DataFrame,
    coefficient_stability: pd.DataFrame,
    leave_one_out_mae: pd.DataFrame,
    improvement_contributions: pd.DataFrame,
    feasibility: dict[str, object],
) -> str:
    test_quarters = common_test_quarters(predictions)
    best_model = str(feasibility["best_ridge_model"])
    best_quarter, worst_quarter = _best_and_worst(predictions, best_model)
    negative_statement = str(feasibility["required_negative_statement"])
    if not negative_statement:
        negative_statement = (
            "The external-feature Ridge model met the pre-specified engineering "
            "feasibility checks, but this is not a statistical significance claim."
        )

    return "\n".join(
        [
            "# Phase 4A Minimal Ridge Feasibility Experiment",
            "",
            "This report is a strict walk-forward feasibility experiment. It does not "
            "create a production nowcast model, prediction interval, Streamlit page, "
            "options module, automated trading system, or trading recommendation.",
            "",
            "## Purpose and Limits",
            "",
            "- Target: `guidance_beat_pct = (actual_revenue - guidance_midpoint) / guidance_midpoint`.",
            "- Revenue reconstruction: `guidance_midpoint * (1 + predicted_guidance_beat_pct)`.",
            "- Out-of-sample design: expanding-window one-step-ahead, `min_train_quarters=6`.",
            "- Primary Ridge setting: `alpha=1.0`, `fit_intercept=True`.",
            "- `alpha=0.1` and `alpha=10.0` are sensitivity checks only, not tuning.",
            "- The dataset has only 12 rows, so no statistical significance claim is made.",
            "",
            "## Out-of-sample Quarters",
            "",
            _markdown_table(["test_quarter"], [[quarter] for quarter in test_quarters]),
            "",
            "## Model Definitions",
            "",
            _markdown_table(
                ["model", "definition"],
                [
                    ["Guidance Midpoint Baseline", "`predicted_guidance_beat_pct = 0`"],
                    [
                        "Historical Guidance Beat Baseline",
                        "Mean prior guidance beat pct from quarters available before or on the forecast date",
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
            "## Revenue Metrics",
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
                    "MAE improvement vs midpoint",
                    "MAPE improvement vs midpoint",
                ],
                _metrics_rows(metrics),
            ),
            "",
            "## Guidance Beat Pct Metrics",
            "",
            _markdown_table(
                [
                    "model",
                    "alpha",
                    "beat MAE",
                    "beat RMSE",
                    "beat Bias",
                    "above midpoint acc",
                    "above high acc",
                ],
                _beat_rows(metrics),
            ),
            "",
            "Direction accuracy is reported only as a diagnostic. NVIDIA exceeded "
            "guidance in most historical quarters, so high direction accuracy is not "
            "evidence that a model is useful.",
            "",
            "## Quarter-level Predictions",
            "",
            _markdown_table(
                [
                    "test_quarter",
                    "model",
                    "predicted beat pct",
                    "predicted revenue",
                    "actual revenue",
                    "revenue error",
                    "absolute error",
                ],
                _prediction_rows(predictions),
            ),
            "",
            "## Fold Diagnostics",
            "",
            _markdown_table(
                [
                    "model",
                    "test_quarter",
                    "train_rows",
                    "feature_names",
                    "feature_means",
                    "feature_stds",
                    "coefficients",
                ],
                _fold_rows(fold_diagnostics),
            ),
            "",
            "## Coefficient Stability",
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
                _stability_rows(coefficient_stability),
            ),
            "",
            "## Alpha Sensitivity",
            "",
            _markdown_table(
                ["model", "alpha", "revenue MAE", "revenue MAPE", "revenue Bias", "beat MAE"],
                _alpha_rows(sensitivity_metrics),
            ),
            "",
            "Sensitivity results are not used to select the official model. The primary "
            "comparison remains alpha=1.0.",
            "",
            "## Single-quarter Influence",
            "",
            _markdown_table(
                ["model", "excluded_quarter", "remaining_rows", "MAE without quarter"],
                _loo_rows(leave_one_out_mae),
            ),
            "",
            f"Best Ridge model by primary MAE: `{best_model}`. Best quarter for that model: "
            f"{best_quarter}. Worst quarter: {worst_quarter}.",
            "",
            "### MAE Improvement Contribution vs Midpoint",
            "",
            _markdown_table(
                [
                    "test_quarter",
                    "midpoint_abs_error",
                    "model_abs_error",
                    "improvement_contribution",
                ],
                _contribution_rows(improvement_contributions, best_model),
            ),
            "",
            "## Pre-specified Feasibility Gate",
            "",
            _markdown_table(
                ["check", "result"],
                [
                    [
                        "Best Ridge model",
                        best_model,
                    ],
                    [
                        "MAE improvement >= 5%",
                        str(
                            float(feasibility["best_ridge_mae_improvement_vs_midpoint"])
                            >= 0.05
                        ),
                    ],
                    [
                        "MAPE improvement >= 5%",
                        str(
                            float(feasibility["best_ridge_mape_improvement_vs_midpoint"])
                            >= 0.05
                        ),
                    ],
                    [
                        "Bias not materially worse",
                        str(not feasibility["bias_worse_than_midpoint_threshold"]),
                    ],
                    [
                        "No frequent coefficient sign flips",
                        str(not feasibility["frequent_coefficient_sign_flips"]),
                    ],
                    [
                        "Not single-quarter dominated",
                        str(not feasibility["single_quarter_dominated"]),
                    ],
                    [
                        "Model C no clear overfit flag",
                        str(not feasibility["model_c_overfit_flag"]),
                    ],
                    ["Overall gate met", str(feasibility["thresholds_met"])],
                ],
            ),
            "",
            negative_statement,
            "",
            "## Phase 4B Readiness",
            "",
            "Phase 4B is worth considering only as an extension of sample size and "
            "uncertainty research, not as production deployment. A responsible next step "
            "would expand historical coverage, review whether YoY/QoQ CapEx features can "
            "be made available, and then revisit prediction interval methodology.",
            "",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Phase 4A minimal Ridge outputs.")
    parser.add_argument(
        "--modeling-csv",
        default="data/processed/nvda_modeling_dataset_phase3c.csv",
    )
    parser.add_argument(
        "--lineage-csv",
        default="data/processed/nvda_phase3c_lineage.csv",
    )
    parser.add_argument(
        "--predictions-csv",
        default="data/processed/nvda_phase4a_walkforward_predictions.csv",
    )
    parser.add_argument(
        "--fold-diagnostics-csv",
        default="data/processed/nvda_phase4a_fold_diagnostics.csv",
    )
    parser.add_argument(
        "--report-md",
        default="docs/phase4a_minimal_model_report.md",
    )
    parser.add_argument("--min-train-quarters", type=int, default=6)
    args = parser.parse_args()

    result = run_phase4a_experiment(
        modeling_df=pd.read_csv(args.modeling_csv),
        lineage_df=pd.read_csv(args.lineage_csv),
        min_train_quarters=args.min_train_quarters,
    )

    for path_text in [args.predictions_csv, args.fold_diagnostics_csv, args.report_md]:
        Path(path_text).parent.mkdir(parents=True, exist_ok=True)
    result.predictions.to_csv(args.predictions_csv, index=False)
    result.fold_diagnostics.to_csv(args.fold_diagnostics_csv, index=False)
    Path(args.report_md).write_text(
        render_report(
            predictions=result.predictions,
            fold_diagnostics=result.fold_diagnostics,
            metrics=result.metrics,
            sensitivity_metrics=result.sensitivity_metrics,
            coefficient_stability=result.coefficient_stability,
            leave_one_out_mae=result.leave_one_out_mae,
            improvement_contributions=result.improvement_contributions,
            feasibility=result.feasibility,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "prediction_rows": len(result.predictions),
                "fold_diagnostic_rows": len(result.fold_diagnostics),
                "common_test_quarters": common_test_quarters(result.predictions),
                "best_ridge_model": result.feasibility["best_ridge_model"],
                "thresholds_met": result.feasibility["thresholds_met"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

