"""Build Phase 4B.4 targeted Cloud Growth backfill outputs.

This script is intentionally offline-only. It rebuilds official text signals
from already-saved official snapshots, refreshes Phase 3C and Phase 4B.1 data
dependencies, writes targeted gap diagnostics, and stops before any Ridge or
production model workflow.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Iterable

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_phase3b_official_text_signals import (  # noqa: E402
    render_quality_report as render_phase3b_report,
)
from scripts.build_phase3c_unified_features import (  # noqa: E402
    render_quality_report as render_phase3c_report,
)
from scripts.build_phase4b1_sample_extension import (  # noqa: E402
    _markdown_table,
    render_quality_report as render_phase4b1_quality_report,
)
from src.datasets.official_text_signals import (  # noqa: E402
    DOCUMENT_MANIFEST_COLUMNS,
    OFFICIAL_SIGNAL_COLUMNS,
    REVIEW_COLUMNS,
    build_official_text_signal_tables,
)
from src.datasets.phase4b1_extension import (  # noqa: E402
    assess_extension_readiness,
    build_phase4b1_modeling_dataset,
)
from src.features.official_text_feature_builder import build_official_text_features  # noqa: E402
from src.features.phase3c_unified_feature_builder import (  # noqa: E402
    CANDIDATE_FEATURES,
    build_unified_phase3c_dataset,
)
from src.validation.official_text_signal_validation import assert_valid_official_text_outputs  # noqa: E402
from src.validation.phase3c_validation import assert_valid_phase3c_outputs  # noqa: E402


TARGETS = [
    (2022, "Q4"),
    (2023, "Q1"),
    (2023, "Q2"),
    (2023, "Q3"),
    (2023, "Q4"),
    (2024, "Q1"),
]

EXPECTED_SOURCE_PERIODS = {
    ("MSFT", 2022, "Q4"): "MSFT FY2022 Q1",
    ("MSFT", 2023, "Q1"): "MSFT FY2022 Q2",
    ("MSFT", 2023, "Q2"): "MSFT FY2022 Q3",
    ("MSFT", 2023, "Q3"): "MSFT FY2022 Q4",
    ("MSFT", 2023, "Q4"): "MSFT FY2023 Q1",
    ("MSFT", 2024, "Q1"): "MSFT FY2023 Q2",
    ("AMZN", 2022, "Q4"): "AMZN 2021 Q3",
    ("AMZN", 2023, "Q1"): "AMZN 2021 Q4",
    ("AMZN", 2023, "Q2"): "AMZN 2022 Q1",
    ("AMZN", 2023, "Q3"): "AMZN 2022 Q2",
    ("AMZN", 2023, "Q4"): "AMZN 2022 Q3",
    ("AMZN", 2024, "Q1"): "AMZN 2022 Q4",
}

FEATURE_SPECS = {
    "msft_azure_growth_reported": {
        "ticker": "MSFT",
        "metric_name": "azure_and_other_cloud_services_growth",
        "growth_basis": "reported",
        "comparison_basis": "yoy",
    },
    "amzn_aws_growth": {
        "ticker": "AMZN",
        "metric_name": "aws_growth",
        "growth_basis": "reported",
        "comparison_basis": "yoy",
    },
}


def _write_csv(path: str | Path, df: pd.DataFrame) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)


def _write_text(path: str | Path, text: str) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")


def _target_label(year: int, quarter: str) -> str:
    return f"FY{year} {quarter}"


def _as_datetime(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True, errors="coerce")


def _matching_signals(
    signals: pd.DataFrame,
    *,
    spec: dict[str, str],
    forecast_as_of: pd.Timestamp,
) -> pd.DataFrame:
    if signals.empty:
        return signals.copy()
    subset = signals[
        (signals["ticker"].astype(str).str.upper() == spec["ticker"])
        & (signals["metric_name"].astype(str) == spec["metric_name"])
        & (signals["growth_basis"].astype(str) == spec["growth_basis"])
        & (signals["comparison_basis"].astype(str) == spec["comparison_basis"])
        & (signals["data_status"].astype(str) == "validated")
    ].copy()
    if subset.empty:
        return subset
    subset["_published_dt"] = _as_datetime(subset["published_at"])
    return subset[subset["_published_dt"] <= forecast_as_of].copy()


def _document_candidates(
    manifest: pd.DataFrame,
    *,
    ticker: str,
    forecast_as_of: pd.Timestamp,
) -> pd.DataFrame:
    if manifest.empty:
        return manifest.copy()
    subset = manifest[
        (manifest["ticker"].astype(str).str.upper() == ticker)
        & (manifest["parse_status"].astype(str) == "parsed")
    ].copy()
    if subset.empty:
        return subset
    subset["_published_dt"] = _as_datetime(subset["published_at"])
    return subset[subset["_published_dt"] <= forecast_as_of].copy()


def _included_lineage(
    phase4b1_lineage: pd.DataFrame,
    *,
    fiscal_year: int,
    fiscal_quarter: str,
    feature_name: str,
) -> pd.DataFrame:
    if phase4b1_lineage.empty:
        return phase4b1_lineage.copy()
    return phase4b1_lineage[
        (phase4b1_lineage["target_fiscal_year"].astype(int) == fiscal_year)
        & (phase4b1_lineage["target_fiscal_quarter"].astype(str) == fiscal_quarter)
        & (phase4b1_lineage["feature_name"].astype(str) == feature_name)
        & (phase4b1_lineage["included"].astype(str).str.lower() == "true")
    ].copy()


def build_gap_diagnostics(
    *,
    guidance_actuals: pd.DataFrame,
    manifest: pd.DataFrame,
    signals: pd.DataFrame,
    phase4b1_dataset: pd.DataFrame,
    phase4b1_lineage: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    target_source = guidance_actuals[
        guidance_actuals[["target_fiscal_year", "target_fiscal_quarter"]]
        .apply(lambda row: (int(row["target_fiscal_year"]), str(row["target_fiscal_quarter"])), axis=1)
        .isin(TARGETS)
    ].copy()
    dataset = phase4b1_dataset.set_index(["target_fiscal_year", "target_fiscal_quarter"], drop=False)
    for _, target in target_source.iterrows():
        fiscal_year = int(target["target_fiscal_year"])
        fiscal_quarter = str(target["target_fiscal_quarter"])
        forecast_as_of_text = str(target["guidance_published_at"])
        forecast_as_of = pd.to_datetime(forecast_as_of_text, utc=True)
        for feature_name, spec in FEATURE_SPECS.items():
            docs = _document_candidates(
                manifest,
                ticker=spec["ticker"],
                forecast_as_of=forecast_as_of,
            )
            matching = _matching_signals(
                signals,
                spec=spec,
                forecast_as_of=forecast_as_of,
            )
            included = _included_lineage(
                phase4b1_lineage,
                fiscal_year=fiscal_year,
                fiscal_quarter=fiscal_quarter,
                feature_name=feature_name,
            )
            selected = included.iloc[0] if not included.empty else pd.Series(dtype=object)
            selected_value = (
                dataset.loc[(fiscal_year, fiscal_quarter), feature_name]
                if (fiscal_year, fiscal_quarter) in dataset.index
                else pd.NA
            )
            if pd.notna(selected_value):
                parse_status = "included"
                missing_reason = ""
                review_status = "validated"
            elif docs.empty:
                parse_status = "missing_document_snapshot"
                missing_reason = "official_document_snapshot_missing_before_forecast_as_of"
                review_status = "unavailable"
            elif matching.empty:
                parse_status = "no_validated_metric"
                missing_reason = "official_document_snapshot_present_but_required_metric_not_parsed"
                review_status = "review"
            else:
                parse_status = "not_selected"
                missing_reason = "validated_metric_exists_but_no_included_lineage"
                review_status = "review"
            rows.append(
                {
                    "target_fiscal_year": fiscal_year,
                    "target_fiscal_quarter": fiscal_quarter,
                    "forecast_as_of_date": forecast_as_of_text,
                    "feature_name": feature_name,
                    "company": spec["ticker"],
                    "metric_name": spec["metric_name"],
                    "required_growth_basis": spec["growth_basis"],
                    "required_comparison_basis": spec["comparison_basis"],
                    "expected_source_period": EXPECTED_SOURCE_PERIODS[
                        (spec["ticker"], fiscal_year, fiscal_quarter)
                    ],
                    "official_document_candidate_count": len(docs),
                    "validated_signal_candidate_count": len(matching),
                    "selected_metric_value": selected_value if pd.notna(selected_value) else "",
                    "selected_published_at": selected.get("published_at", ""),
                    "selected_source_period": selected.get("source_period", ""),
                    "selected_source_document": selected.get("source_document", ""),
                    "selected_source_url": selected.get("source_url", ""),
                    "selected_source_snapshot": selected.get("source_snapshot", ""),
                    "selected_accession_number": selected.get("accession_number", ""),
                    "selected_extraction_method": selected.get("extraction_method", ""),
                    "selected_metric_definition_version": selected.get(
                        "metric_definition_version", ""
                    ),
                    "selected_comparability_status": selected.get(
                        "comparability_status", ""
                    ),
                    "parse_status": parse_status,
                    "missing_reason": missing_reason,
                    "recommended_source": "official SEC/IR quarterly filing or earnings exhibit",
                    "review_status": review_status,
                    "validation_notes": selected.get("validation_notes", ""),
                }
            )
    return pd.DataFrame(rows)


def _coverage_rows(coverage: pd.DataFrame) -> list[list[object]]:
    rows = []
    for _, row in coverage.iterrows():
        rows.append(
            [
                _target_label(int(row["target_fiscal_year"]), str(row["target_fiscal_quarter"])),
                row["forecast_as_of_date"],
                row["msft_azure_growth_reported_available"],
                row["amzn_aws_growth_available"],
                row["joint_feature_available"],
                row["missing_reason"] if pd.notna(row["missing_reason"]) else "",
            ]
        )
    return rows


def _diagnostic_rows(diagnostics: pd.DataFrame) -> list[list[object]]:
    return [
        [
            _target_label(int(row["target_fiscal_year"]), str(row["target_fiscal_quarter"])),
            row["feature_name"],
            row["expected_source_period"],
            row["parse_status"],
            row["selected_metric_value"] if str(row["selected_metric_value"]) else "NA",
            row["selected_published_at"] or "NA",
            row["missing_reason"] or "none",
        ]
        for _, row in diagnostics.iterrows()
    ]


def render_phase4b4_report(
    *,
    diagnostics: pd.DataFrame,
    manifest: pd.DataFrame,
    signals: pd.DataFrame,
    review: pd.DataFrame,
    phase4b1_dataset: pd.DataFrame,
    coverage: pd.DataFrame,
) -> str:
    readiness = assess_extension_readiness(phase4b1_dataset)
    target_subset = phase4b1_dataset[
        phase4b1_dataset[["target_fiscal_year", "target_fiscal_quarter"]]
        .apply(lambda row: (int(row["target_fiscal_year"]), str(row["target_fiscal_quarter"])), axis=1)
        .isin(TARGETS)
    ]
    azure_target = int(target_subset["msft_azure_growth_reported"].notna().sum())
    aws_target = int(target_subset["amzn_aws_growth"].notna().sum())
    joint_target = int(
        target_subset[["msft_azure_growth_reported", "amzn_aws_growth"]]
        .notna()
        .all(axis=1)
        .sum()
    )
    no_trading_notice = (
        "本阶段未训练 Ridge、未构建 Prediction Interval、未保存 production model、"
        "未创建 Streamlit 页面，未使用期权数据，也不生成交易建议。"
    )
    blockers = []
    if not os.environ.get("SEC_USER_AGENT"):
        blockers.append("SEC_USER_AGENT_not_set_for_live_SEC_downloads")
    if readiness.joint_feature_coverage < readiness.row_count:
        blockers.append("not_all_18_quarters_have_joint_Azure_reported_and_AWS_YoY")
    if readiness.eligible_oos_quarters < 10:
        blockers.append("eligible_joint_OOS_less_than_10_after_min_train_8")
    return "\n".join(
        [
            "# Phase 4B.4 Cloud Growth 定向回填报告",
            "",
            no_trading_notice,
            "",
            "## 六个早期目标季度诊断",
            "",
            _markdown_table(
                [
                    "target",
                    "feature",
                    "expected_source_period",
                    "parse_status",
                    "value",
                    "published_at",
                    "missing_reason",
                ],
                _diagnostic_rows(diagnostics),
            ),
            "",
            "## 当前生产覆盖",
            "",
            f"- Manifest 行数：{len(manifest)}。",
            f"- validated 官方信号行数：{int((signals['data_status'] == 'validated').sum()) if not signals.empty else 0}。",
            f"- review 行数：{len(review)}。",
            f"- 18季度 Azure reported 覆盖：{readiness.azure_coverage}/{readiness.row_count}。",
            f"- 18季度 AWS YoY 覆盖：{readiness.aws_coverage}/{readiness.row_count}。",
            f"- 18季度 joint Cloud Growth 覆盖：{readiness.joint_feature_coverage}/{readiness.row_count}。",
            f"- 六个早期目标季度 Azure 覆盖：{azure_target}/6。",
            f"- 六个早期目标季度 AWS 覆盖：{aws_target}/6。",
            f"- 六个早期目标季度 joint 覆盖：{joint_target}/6。",
            f"- min_train=8 后共同 OOS：{readiness.eligible_oos_quarters}。",
            "",
            _markdown_table(
                [
                    "target",
                    "forecast_as_of",
                    "Azure available",
                    "AWS available",
                    "joint available",
                    "missing reason",
                ],
                _coverage_rows(coverage),
            ),
            "",
            "## 口径约束",
            "",
            "- Azure 仅使用 `Azure and other cloud services` 的 reported YoY；constant-currency 不会替代 reported。",
            "- AWS 仅使用 AWS YoY；若官方未直接给 YoY，可由同一官方文件的本期与上年同期 AWS revenue 计算并保留公式。",
            "- `published_at > forecast_as_of_date` 的记录不会进入特征；同日按日期级粒度允许 `<=`。",
            "- 缺失保持 NA，不填 0、不插值、不前向填充，也不当作 neutral。",
            "",
            "## 阻塞项",
            "",
            "\n".join(f"- `{item}`" for item in blockers) if blockers else "- 无阻塞项。",
            "",
            "## 结论",
            "",
            "- 已达到重新运行固定 Phase 4B.1 实验的数据门槛；本阶段按要求停止，未训练模型。"
            if readiness.meets_data_threshold
            else "- 尚未达到重新运行固定 Phase 4B.1 实验的数据门槛；不得进入模型阶段。",
            "",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Phase 4B.4 Cloud Growth backfill outputs.")
    parser.add_argument("--snapshot-dir", default="data/snapshots")
    parser.add_argument("--guidance-actuals-csv", default="data/processed/nvda_guidance_actuals.csv")
    parser.add_argument("--baseline-csv", default="data/processed/nvda_baseline_predictions.csv")
    parser.add_argument("--structured-features-csv", default="data/processed/nvda_external_features_structured.csv")
    parser.add_argument("--structured-lineage-csv", default="data/processed/nvda_external_feature_lineage.csv")
    parser.add_argument("--phase4a-reproduction-csv", default="data/processed/phase4a_reproduction_check.csv")
    parser.add_argument("--manifest-csv", default="data/processed/hyperscaler_ir_document_manifest.csv")
    parser.add_argument("--signals-csv", default="data/processed/hyperscaler_official_signals.csv")
    parser.add_argument("--review-csv", default="data/review/official_text_signal_review.csv")
    parser.add_argument("--text-features-csv", default="data/processed/nvda_official_text_features.csv")
    parser.add_argument("--text-lineage-csv", default="data/processed/nvda_official_text_feature_lineage.csv")
    parser.add_argument("--phase3c-modeling-csv", default="data/processed/nvda_modeling_dataset_phase3c.csv")
    parser.add_argument("--feature-inventory-csv", default="data/processed/nvda_feature_inventory.csv")
    parser.add_argument("--phase3c-lineage-csv", default="data/processed/nvda_phase3c_lineage.csv")
    parser.add_argument("--phase4b1-modeling-csv", default="data/processed/nvda_modeling_dataset_phase4b1.csv")
    parser.add_argument("--phase4b1-coverage-csv", default="data/processed/nvda_phase4b1_feature_coverage.csv")
    parser.add_argument("--phase4b1-lineage-csv", default="data/processed/nvda_phase4b1_lineage.csv")
    parser.add_argument("--diagnostics-csv", default="data/review/phase4b4_cloud_growth_gap_diagnostics.csv")
    parser.add_argument("--phase3b-report-md", default="docs/phase3b_official_text_signals_quality.md")
    parser.add_argument("--phase3c-report-md", default="docs/phase3c_unified_features_quality.md")
    parser.add_argument("--phase4b1-quality-md", default="docs/phase4b1_sample_extension_quality.md")
    parser.add_argument("--phase4b4-report-md", default="docs/phase4b4_cloud_growth_backfill_report.md")
    args = parser.parse_args()

    guidance_actuals = pd.read_csv(args.guidance_actuals_csv)
    baseline = pd.read_csv(args.baseline_csv)

    manifest, signals, review = build_official_text_signal_tables(snapshot_dir=args.snapshot_dir)
    if manifest.empty:
        manifest = pd.DataFrame(columns=DOCUMENT_MANIFEST_COLUMNS)
    if signals.empty:
        signals = pd.DataFrame(columns=OFFICIAL_SIGNAL_COLUMNS)
    if review.empty:
        review = pd.DataFrame(columns=REVIEW_COLUMNS)

    text_features, text_lineage = build_official_text_features(
        forecast_df=baseline,
        signals_df=signals,
    )
    assert_valid_official_text_outputs(signals, text_features, text_lineage)

    _write_csv(args.manifest_csv, manifest)
    _write_csv(args.signals_csv, signals)
    _write_csv(args.review_csv, review)
    _write_csv(args.text_features_csv, text_features)
    _write_csv(args.text_lineage_csv, text_lineage)
    _write_text(
        args.phase3b_report_md,
        render_phase3b_report(
            manifest_df=manifest,
            signals_df=signals,
            review_df=review,
            feature_df=text_features,
            lineage_df=text_lineage,
        ),
    )

    phase3c_modeling, inventory, phase3c_lineage, phase3c_diagnostics = build_unified_phase3c_dataset(
        guidance_actuals_df=guidance_actuals,
        baseline_predictions_df=baseline,
        structured_features_df=pd.read_csv(args.structured_features_csv),
        structured_lineage_df=pd.read_csv(args.structured_lineage_csv),
        official_text_features_df=text_features,
        official_text_lineage_df=text_lineage,
    )
    assert_valid_phase3c_outputs(
        modeling_df=phase3c_modeling,
        inventory_df=inventory,
        lineage_df=phase3c_lineage,
        candidate_features=CANDIDATE_FEATURES,
        expected_rows=len(guidance_actuals),
    )
    _write_csv(args.phase3c_modeling_csv, phase3c_modeling)
    _write_csv(args.feature_inventory_csv, inventory)
    _write_csv(args.phase3c_lineage_csv, phase3c_lineage)
    _write_text(
        args.phase3c_report_md,
        render_phase3c_report(
            modeling_df=phase3c_modeling,
            inventory_df=inventory,
            lineage_df=phase3c_lineage,
            diagnostics=phase3c_diagnostics,
        ),
    )

    phase4b1_dataset, phase4b1_lineage, coverage, readiness = build_phase4b1_modeling_dataset(
        guidance_actuals_df=guidance_actuals,
        text_lineage_df=text_lineage,
    )
    _write_csv(args.phase4b1_modeling_csv, phase4b1_dataset)
    _write_csv(args.phase4b1_lineage_csv, phase4b1_lineage)
    _write_csv(args.phase4b1_coverage_csv, coverage)
    _write_text(
        args.phase4b1_quality_md,
        render_phase4b1_quality_report(
            dataset=phase4b1_dataset,
            coverage_df=coverage,
            readiness=readiness,
            reproduction_df=pd.read_csv(args.phase4a_reproduction_csv),
        ),
    )

    diagnostics = build_gap_diagnostics(
        guidance_actuals=guidance_actuals,
        manifest=manifest,
        signals=signals,
        phase4b1_dataset=phase4b1_dataset,
        phase4b1_lineage=phase4b1_lineage,
    )
    _write_csv(args.diagnostics_csv, diagnostics)
    _write_text(
        args.phase4b4_report_md,
        render_phase4b4_report(
            diagnostics=diagnostics,
            manifest=manifest,
            signals=signals,
            review=review,
            phase4b1_dataset=phase4b1_dataset,
            coverage=coverage,
        ),
    )

    summary = {
        "diagnostic_rows": len(diagnostics),
        "manifest_rows": len(manifest),
        "signal_rows": len(signals),
        "review_rows": len(review),
        "feature_rows": len(text_features),
        "phase3c_rows": len(phase3c_modeling),
        "phase4b1_rows": len(phase4b1_dataset),
        "azure_coverage": readiness.azure_coverage,
        "aws_coverage": readiness.aws_coverage,
        "joint_feature_coverage": readiness.joint_feature_coverage,
        "eligible_oos_quarters": readiness.eligible_oos_quarters,
        "meets_data_threshold": readiness.meets_data_threshold,
        "sec_user_agent_set": bool(os.environ.get("SEC_USER_AGENT")),
    }
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
