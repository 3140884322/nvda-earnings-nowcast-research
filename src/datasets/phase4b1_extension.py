"""Phase 4B.1 historical sample extension and reproduction utilities."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.backtesting.baseline_backtest import build_baseline_predictions
from src.backtesting.phase4a_walkforward import (
    PRIMARY_ALPHA,
    PRIMARY_MODEL_NAMES,
    common_test_quarters,
    run_phase4a_experiment,
)


ALLOWED_CLOUD_FEATURES = {
    "msft_azure_growth_reported": {
        "ticker": "MSFT",
        "metric_name": "azure_and_other_cloud_services_growth",
        "growth_basis": "reported",
        "comparison_basis": "yoy",
        "metric_definition_version": "azure_and_other_cloud_services_reported_v1",
    },
    "amzn_aws_growth": {
        "ticker": "AMZN",
        "metric_name": "aws_growth",
        "growth_basis": "reported",
        "comparison_basis": "yoy",
        "metric_definition_version": "aws_reported_yoy_v1",
    },
}

PHASE4B1_LINEAGE_COLUMNS = [
    "target_fiscal_year",
    "target_fiscal_quarter",
    "feature_name",
    "feature_value",
    "company",
    "metric_name",
    "metric_unit",
    "growth_basis",
    "comparison_basis",
    "metric_definition_version",
    "comparability_status",
    "accession_number",
    "calculation_formula",
    "source_period",
    "published_at",
    "forecast_as_of_date",
    "exact_source_text",
    "source_document",
    "source_url",
    "source_snapshot",
    "extraction_method",
    "included",
    "exclusion_reason",
    "data_status",
    "validation_notes",
]

PHASE4B1_PREDICTION_COLUMNS = [
    "target_fiscal_year",
    "target_fiscal_quarter",
    "forecast_as_of_date",
    "actual_revenue",
    "guidance_midpoint",
    "actual_guidance_beat_pct",
    "model_name",
    "train_start_quarter",
    "train_end_quarter",
    "train_rows",
    "alpha",
    "predicted_guidance_beat_pct",
    "predicted_actual_revenue",
    "revenue_error",
    "revenue_absolute_error",
    "revenue_ape",
    "beat_pct_error",
    "beat_pct_absolute_error",
    "predicted_above_midpoint",
    "actual_above_midpoint",
    "predicted_above_high",
    "actual_above_high",
    "prediction_status",
]

PHASE4B1_DIAGNOSTIC_COLUMNS = [
    "model_name",
    "test_quarter",
    "train_rows",
    "feature_names",
    "feature_means",
    "feature_stds",
    "coefficients",
    "intercept",
    "alpha",
    "train_target_mean",
    "train_target_std",
    "prediction",
    "prediction_status",
    "train_start_quarter",
    "train_end_quarter",
]


@dataclass(frozen=True)
class ExtensionReadiness:
    row_count: int
    first_quarter: str
    last_quarter: str
    consecutive: bool
    azure_coverage: int
    aws_coverage: int
    joint_feature_coverage: int
    eligible_oos_quarters: int
    meets_data_threshold: bool
    blocking_reasons: list[str]


def _quarter_number(value: str) -> int:
    text = str(value).strip().upper()
    if text not in {"Q1", "Q2", "Q3", "Q4"}:
        raise ValueError(f"Invalid fiscal quarter: {value!r}")
    return int(text[1])


def quarter_label(row: pd.Series) -> str:
    return f"FY{int(row['target_fiscal_year'])} {row['target_fiscal_quarter']}"


def _next_quarter(label: str) -> str:
    year_text, quarter_text = label.replace("FY", "").split()
    year = int(year_text)
    quarter = _quarter_number(quarter_text)
    if quarter == 4:
        return f"FY{year + 1} Q1"
    return f"FY{year} Q{quarter + 1}"


def sort_target_quarters(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result["_period_end_sort"] = pd.to_datetime(
        result["target_period_end"], utc=True, errors="coerce"
    )
    result["_quarter_sort"] = result["target_fiscal_quarter"].map(_quarter_number)
    result = result.sort_values(
        ["_period_end_sort", "target_fiscal_year", "_quarter_sort"]
    )
    return result.drop(columns=["_period_end_sort", "_quarter_sort"]).reset_index(drop=True)


def consecutive_quarter_labels(df: pd.DataFrame) -> list[str]:
    ordered = sort_target_quarters(df)
    return [quarter_label(row) for _, row in ordered.iterrows()]


def is_consecutive_quarter_series(labels: list[str]) -> bool:
    if not labels:
        return False
    expected = labels[0]
    for label in labels:
        if label != expected:
            return False
        expected = _next_quarter(expected)
    return True


def _bool_series(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.lower().map({"true": True, "false": False}).fillna(False)


def _lineage_candidates_for_feature(
    text_lineage_df: pd.DataFrame,
    feature_name: str,
) -> pd.DataFrame:
    spec = ALLOWED_CLOUD_FEATURES[feature_name]
    candidates = text_lineage_df[text_lineage_df["feature_name"] == feature_name].copy()
    if candidates.empty:
        return candidates
    for column, default in [
        ("metric_definition_version", spec["metric_definition_version"]),
        ("comparability_status", "comparable"),
    ]:
        if column not in candidates.columns:
            candidates[column] = default
        else:
            candidates[column] = candidates[column].replace("", pd.NA).fillna(default)
    candidates = candidates[
        (candidates["source_company"].astype(str).str.upper() == spec["ticker"])
        & (candidates["metric_name"].astype(str) == spec["metric_name"])
        & (candidates["growth_basis"].astype(str) == spec["growth_basis"])
        & (candidates["comparison_basis"].astype(str) == spec["comparison_basis"])
        & (candidates["data_status"].astype(str) == "validated")
        & (candidates["comparability_status"].astype(str) == "comparable")
    ].copy()
    return candidates


def _empty_cloud_lineage_row(
    *,
    target: pd.Series,
    feature_name: str,
    exclusion_reason: str,
    validation_notes: str,
) -> dict[str, Any]:
    spec = ALLOWED_CLOUD_FEATURES[feature_name]
    return {
        "target_fiscal_year": int(target["target_fiscal_year"]),
        "target_fiscal_quarter": target["target_fiscal_quarter"],
        "feature_name": feature_name,
        "feature_value": math.nan,
        "company": spec["ticker"],
        "metric_name": spec["metric_name"],
        "metric_unit": "growth_rate_decimal",
        "growth_basis": spec["growth_basis"],
        "comparison_basis": spec["comparison_basis"],
        "metric_definition_version": spec["metric_definition_version"],
        "comparability_status": "unavailable",
        "accession_number": "",
        "calculation_formula": "",
        "source_period": "none",
        "published_at": "",
        "forecast_as_of_date": target["forecast_as_of_date"],
        "exact_source_text": "",
        "source_document": "",
        "source_url": "",
        "source_snapshot": "",
        "extraction_method": "",
        "included": False,
        "exclusion_reason": exclusion_reason,
        "data_status": "unavailable",
        "validation_notes": validation_notes,
    }


def _cloud_lineage_row_from_source(
    *,
    target: pd.Series,
    feature_name: str,
    source: pd.Series,
    included: bool,
    exclusion_reason: str,
) -> dict[str, Any]:
    return {
        "target_fiscal_year": int(target["target_fiscal_year"]),
        "target_fiscal_quarter": target["target_fiscal_quarter"],
        "feature_name": feature_name,
        "feature_value": source.get("metric_value", math.nan),
        "company": source.get("source_company", ""),
        "metric_name": source.get("metric_name", ""),
        "metric_unit": source.get("metric_unit", ""),
        "growth_basis": source.get("growth_basis", ""),
        "comparison_basis": source.get("comparison_basis", ""),
        "metric_definition_version": source.get(
            "metric_definition_version",
            ALLOWED_CLOUD_FEATURES[feature_name]["metric_definition_version"],
        ),
        "comparability_status": source.get("comparability_status", "comparable"),
        "accession_number": source.get("accession_number", ""),
        "calculation_formula": source.get("calculation_formula", ""),
        "source_period": source.get("source_period", ""),
        "published_at": source.get("published_at", ""),
        "forecast_as_of_date": target["forecast_as_of_date"],
        "exact_source_text": source.get("exact_source_text", ""),
        "source_document": source.get("source_document", ""),
        "source_url": source.get("source_url", ""),
        "source_snapshot": source.get("source_snapshot", ""),
        "extraction_method": source.get("extraction_method", ""),
        "included": included,
        "exclusion_reason": exclusion_reason,
        "data_status": source.get("data_status", ""),
        "validation_notes": source.get("validation_notes", ""),
    }


def build_cloud_growth_features(
    *,
    forecast_df: pd.DataFrame,
    text_lineage_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    lineage_rows: list[dict[str, Any]] = []
    targets = sort_target_quarters(forecast_df)
    candidates_by_feature = {
        feature: _lineage_candidates_for_feature(text_lineage_df, feature)
        for feature in ALLOWED_CLOUD_FEATURES
    }
    for _, target in targets.iterrows():
        forecast_as_of = pd.to_datetime(target["forecast_as_of_date"], utc=True)
        row = {
            "target_fiscal_year": int(target["target_fiscal_year"]),
            "target_fiscal_quarter": target["target_fiscal_quarter"],
        }
        for feature_name, candidates in candidates_by_feature.items():
            if candidates.empty:
                row[feature_name] = math.nan
                lineage_rows.append(
                    _empty_cloud_lineage_row(
                        target=target,
                        feature_name=feature_name,
                        exclusion_reason="no_validated_comparable_source",
                        validation_notes="No validated comparable official cloud growth source available",
                    )
                )
                continue
            enriched = candidates.copy()
            enriched["_published_dt"] = pd.to_datetime(
                enriched["published_at"], utc=True, errors="coerce"
            )
            available = enriched[
                enriched["_published_dt"].notna()
                & (enriched["_published_dt"] <= forecast_as_of)
            ].copy()
            selected_index = None
            if not available.empty:
                selected_index = available.sort_values(
                    ["_published_dt", "source_snapshot"]
                ).index[-1]
                row[feature_name] = float(enriched.loc[selected_index, "metric_value"])
            else:
                row[feature_name] = math.nan
            for index, source in enriched.iterrows():
                if selected_index is not None and index == selected_index:
                    included = True
                    reason = "included_latest_available"
                elif pd.isna(source["_published_dt"]) or source["_published_dt"] > forecast_as_of:
                    included = False
                    reason = "published_after_forecast_as_of"
                else:
                    included = False
                    reason = "superseded_by_later_available_signal"
                lineage_rows.append(
                    _cloud_lineage_row_from_source(
                        target=target,
                        feature_name=feature_name,
                        source=source,
                        included=included,
                        exclusion_reason=reason,
                    )
                )
        rows.append(row)
    return (
        pd.DataFrame(rows),
        pd.DataFrame(lineage_rows, columns=PHASE4B1_LINEAGE_COLUMNS),
    )


def _guidance_actual_lineage_rows(guidance_actuals_df: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for _, source in guidance_actuals_df.iterrows():
        for feature_name, value_col, published_col, document_col, url_col, snapshot_col in [
            (
                "guidance_midpoint",
                "guidance_midpoint",
                "guidance_published_at",
                "guidance_source_document",
                "guidance_source_url",
                "guidance_source_snapshot",
            ),
            (
                "actual_revenue",
                "actual_revenue",
                "actual_available_at",
                "actual_source_document",
                "actual_source_url",
                "actual_source_snapshot",
            ),
        ]:
            rows.append(
                {
                    "target_fiscal_year": int(source["target_fiscal_year"]),
                    "target_fiscal_quarter": source["target_fiscal_quarter"],
                    "feature_name": feature_name,
                    "feature_value": source[value_col],
                    "company": "NVDA",
                    "metric_name": feature_name,
                    "metric_unit": "USD billions",
                    "growth_basis": "not_applicable",
                    "comparison_basis": "not_applicable",
                    "metric_definition_version": "nvda_guidance_actuals_v1",
                    "comparability_status": "comparable",
                    "accession_number": source.get("guidance_accession_number", "")
                    if feature_name == "guidance_midpoint"
                    else source.get("actual_accession_number", ""),
                    "calculation_formula": source.get("actual_calculation_method", "")
                    if feature_name == "actual_revenue"
                    else "",
                    "source_period": quarter_label(source),
                    "published_at": source[published_col],
                    "forecast_as_of_date": source["guidance_published_at"],
                    "exact_source_text": source.get("guidance_raw_text", "")
                    if feature_name == "guidance_midpoint"
                    else "",
                    "source_document": source[document_col],
                    "source_url": source[url_col],
                    "source_snapshot": source[snapshot_col],
                    "extraction_method": source.get("guidance_extraction_method", "")
                    if feature_name == "guidance_midpoint"
                    else source.get("actual_calculation_method", ""),
                    "included": feature_name != "actual_revenue",
                    "exclusion_reason": "included_official_nvda_source"
                    if feature_name != "actual_revenue"
                    else "target_outcome_not_available_at_forecast",
                    "data_status": source["data_status"],
                    "validation_notes": source.get("validation_notes", ""),
                }
            )
    return rows


def build_phase4b1_modeling_dataset(
    *,
    guidance_actuals_df: pd.DataFrame,
    text_lineage_df: pd.DataFrame,
    baseline_min_history_quarters: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, ExtensionReadiness]:
    baseline = build_baseline_predictions(
        guidance_actuals_df,
        min_history_quarters=baseline_min_history_quarters,
    )
    baseline["guidance_beat_pct"] = (
        pd.to_numeric(baseline["actual_revenue"], errors="raise")
        - pd.to_numeric(baseline["guidance_midpoint"], errors="raise")
    ) / pd.to_numeric(baseline["guidance_midpoint"], errors="raise")
    cloud_features, cloud_lineage = build_cloud_growth_features(
        forecast_df=baseline,
        text_lineage_df=text_lineage_df,
    )
    dataset = baseline.merge(
        cloud_features,
        on=["target_fiscal_year", "target_fiscal_quarter"],
        how="left",
        validate="one_to_one",
    )
    dataset["actual_guidance_beat_pct"] = dataset["guidance_beat_pct"]
    dataset["cloud_growth_feature_count"] = dataset[
        ["msft_azure_growth_reported", "amzn_aws_growth"]
    ].notna().sum(axis=1)
    dataset["data_status"] = dataset["data_status"].where(
        dataset["cloud_growth_feature_count"] == 2,
        "partial",
    )
    dataset = sort_target_quarters(dataset)
    lineage = pd.concat(
        [
            pd.DataFrame(
                _guidance_actual_lineage_rows(guidance_actuals_df),
                columns=PHASE4B1_LINEAGE_COLUMNS,
            ),
            cloud_lineage,
        ],
        ignore_index=True,
    )
    coverage = build_feature_coverage(dataset)
    readiness = assess_extension_readiness(dataset)
    return dataset, lineage, coverage, readiness


def build_feature_coverage(dataset: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, row in sort_target_quarters(dataset).iterrows():
        azure_available = pd.notna(row.get("msft_azure_growth_reported"))
        aws_available = pd.notna(row.get("amzn_aws_growth"))
        reasons = []
        if not azure_available:
            reasons.append("msft_azure_growth_reported unavailable as of forecast date")
        if not aws_available:
            reasons.append("amzn_aws_growth unavailable as of forecast date")
        rows.append(
            {
                "target_fiscal_year": int(row["target_fiscal_year"]),
                "target_fiscal_quarter": row["target_fiscal_quarter"],
                "forecast_as_of_date": row["forecast_as_of_date"],
                "msft_azure_growth_reported_available": azure_available,
                "amzn_aws_growth_available": aws_available,
                "joint_feature_available": azure_available and aws_available,
                "missing_reason": "; ".join(reasons),
            }
        )
    return pd.DataFrame(rows)


def assess_extension_readiness(
    dataset: pd.DataFrame,
    *,
    min_rows: int = 18,
    min_train_quarters: int = 8,
    min_oos_quarters: int = 10,
) -> ExtensionReadiness:
    labels = consecutive_quarter_labels(dataset)
    consecutive = is_consecutive_quarter_series(labels)
    azure_coverage = int(dataset["msft_azure_growth_reported"].notna().sum())
    aws_coverage = int(dataset["amzn_aws_growth"].notna().sum())
    joint = int(
        dataset[["msft_azure_growth_reported", "amzn_aws_growth"]].notna().all(axis=1).sum()
    )
    eligible_oos = max(0, min(len(dataset), joint) - min_train_quarters)
    reasons: list[str] = []
    if len(dataset) < min_rows:
        reasons.append(f"only_{len(dataset)}_validated_quarters_less_than_{min_rows}")
    if not consecutive:
        reasons.append("validated_target_quarters_are_not_continuous")
    if eligible_oos < min_oos_quarters:
        reasons.append(
            f"only_{eligible_oos}_eligible_oos_quarters_less_than_{min_oos_quarters}"
        )
    if joint < len(dataset):
        reasons.append("not_all_quarters_have_both_fixed_cloud_growth_features")
    return ExtensionReadiness(
        row_count=len(dataset),
        first_quarter=labels[0] if labels else "",
        last_quarter=labels[-1] if labels else "",
        consecutive=consecutive,
        azure_coverage=azure_coverage,
        aws_coverage=aws_coverage,
        joint_feature_coverage=joint,
        eligible_oos_quarters=eligible_oos,
        meets_data_threshold=not reasons,
        blocking_reasons=reasons,
    )


def _prediction_key_columns(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result["alpha_key"] = pd.to_numeric(result["alpha"], errors="coerce").round(10)
    return result


def reproduce_phase4a_predictions(
    *,
    phase3c_modeling_df: pd.DataFrame,
    old_phase4a_predictions_df: pd.DataFrame,
    tolerance: float = 1e-10,
) -> pd.DataFrame:
    result = run_phase4a_experiment(modeling_df=phase3c_modeling_df, min_train_quarters=6)
    new_predictions = result.predictions
    old = _prediction_key_columns(old_phase4a_predictions_df)
    new = _prediction_key_columns(new_predictions)
    keys = ["target_fiscal_year", "target_fiscal_quarter", "model_name", "alpha_key"]
    merged = old.merge(
        new,
        on=keys,
        how="outer",
        suffixes=("_old", "_new"),
        indicator=True,
    )
    rows: list[dict[str, Any]] = []
    for _, row in merged.iterrows():
        diffs: list[float] = []
        for column in [
            "predicted_guidance_beat_pct",
            "predicted_actual_revenue",
            "revenue_error",
            "beat_pct_error",
        ]:
            old_value = pd.to_numeric(pd.Series([row.get(f"{column}_old")]), errors="coerce").iloc[0]
            new_value = pd.to_numeric(pd.Series([row.get(f"{column}_new")]), errors="coerce").iloc[0]
            if pd.isna(old_value) and pd.isna(new_value):
                diff = 0.0
            else:
                diff = abs(float(old_value) - float(new_value))
            diffs.append(diff)
        max_diff = max(diffs) if diffs else math.inf
        rows.append(
            {
                "target_fiscal_year": row.get("target_fiscal_year"),
                "target_fiscal_quarter": row.get("target_fiscal_quarter"),
                "model_name": row.get("model_name"),
                "alpha": row.get("alpha_key"),
                "merge_status": row["_merge"],
                "max_abs_diff": max_diff,
                "reproduction_status": "matched"
                if row["_merge"] == "both" and max_diff <= tolerance
                else "failed",
            }
        )
    return pd.DataFrame(rows)


def run_extended_experiment_if_ready(
    *,
    dataset: pd.DataFrame,
    lineage: pd.DataFrame,
    readiness: ExtensionReadiness,
    min_train_quarters: int = 8,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any] | None]:
    if not readiness.meets_data_threshold:
        return (
            pd.DataFrame(columns=PHASE4B1_PREDICTION_COLUMNS),
            pd.DataFrame(columns=PHASE4B1_DIAGNOSTIC_COLUMNS),
            None,
        )
    result = run_phase4a_experiment(
        modeling_df=dataset,
        lineage_df=lineage,
        min_train_quarters=min_train_quarters,
    )
    common = common_test_quarters(result.predictions)
    if len(common) < 10:
        return (
            pd.DataFrame(columns=PHASE4B1_PREDICTION_COLUMNS),
            pd.DataFrame(columns=PHASE4B1_DIAGNOSTIC_COLUMNS),
            {
                "skipped_reason": f"only_{len(common)}_common_oos_quarters_less_than_10",
            },
        )
    return result.predictions, result.fold_diagnostics, result.feasibility


def assert_phase4a_reproduced(reproduction_df: pd.DataFrame) -> None:
    if reproduction_df.empty:
        raise ValueError("Phase 4A reproduction check is empty")
    failed = reproduction_df[reproduction_df["reproduction_status"] != "matched"]
    if not failed.empty:
        raise ValueError("Phase 4A reproduction failed")


def primary_model_test_quarters(predictions: pd.DataFrame) -> list[str]:
    if predictions.empty:
        return []
    return common_test_quarters(predictions)
