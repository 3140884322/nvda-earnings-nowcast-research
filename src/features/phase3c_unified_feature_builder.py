"""Unified Phase 3C modeling dataset builder.

This module assembles already-validated Phase 2/3 source tables into one
as-of-aligned feature table. It deliberately does not train, tune, or evaluate
any predictive model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import pandas as pd


TARGET_KEY_COLUMNS = ["target_fiscal_year", "target_fiscal_quarter"]
TARGET_SORT_COLUMNS = ["target_period_end", "target_fiscal_year", "target_fiscal_quarter"]

TARGET_AND_GUIDANCE_COLUMNS = {
    "actual_revenue",
    "guidance_midpoint",
    "guidance_high",
    "guidance_beat_amount",
    "guidance_beat_pct",
    "beat_guidance_midpoint",
    "beat_guidance_high",
}


@dataclass(frozen=True)
class FeatureSpec:
    feature_name: str
    feature_group: str
    data_type: str
    source_dataset: str
    definition: str
    trend_risk: bool = False
    potential_leakage: bool = False
    metadata_feature: bool = False


FEATURE_SPECS: list[FeatureSpec] = [
    FeatureSpec(
        "aggregate_hyperscaler_capex",
        "structured_capex",
        "numeric",
        "nvda_external_features_structured",
        "Full four-company hyperscaler cash-flow CapEx sum in USD billions; only populated when MSFT, GOOGL, AMZN, and META are all available.",
        trend_risk=True,
    ),
    FeatureSpec(
        "partial_hyperscaler_capex",
        "structured_capex",
        "numeric",
        "nvda_external_features_structured",
        "Partial hyperscaler CapEx sum, kept separate from full aggregate and not recommended when full aggregate is available.",
        trend_risk=True,
    ),
    FeatureSpec(
        "aggregate_capex_yoy",
        "structured_capex_growth",
        "numeric",
        "nvda_external_features_structured",
        "YoY growth of the full hyperscaler CapEx aggregate; unavailable unless all four component YoY values are available.",
    ),
    FeatureSpec(
        "aggregate_capex_qoq",
        "structured_capex_growth",
        "numeric",
        "nvda_external_features_structured",
        "QoQ growth of the full hyperscaler CapEx aggregate; unavailable unless all four component QoQ values are available.",
    ),
    FeatureSpec(
        "hyperscalers_available_count",
        "coverage_metadata",
        "count",
        "nvda_external_features_structured",
        "Number of hyperscaler CapEx records available as of the NVIDIA forecast date.",
        metadata_feature=True,
    ),
    FeatureSpec(
        "tsmc_latest_month_revenue_yoy",
        "structured_tsmc",
        "numeric",
        "nvda_external_features_structured",
        "Latest official TSMC monthly revenue YoY available as of the NVIDIA forecast date.",
    ),
    FeatureSpec(
        "tsmc_three_month_average_yoy",
        "structured_tsmc",
        "numeric",
        "nvda_external_features_structured",
        "Average YoY growth for the latest three official TSMC monthly revenue records available as of forecast date.",
    ),
    FeatureSpec(
        "tsmc_three_month_momentum",
        "structured_tsmc",
        "numeric",
        "nvda_external_features_structured",
        "Latest three-month average TSMC YoY minus the prior three-month average YoY.",
    ),
    FeatureSpec(
        "tsmc_months_available",
        "coverage_metadata",
        "count",
        "nvda_external_features_structured",
        "Count of official TSMC monthly records available as of forecast date.",
        trend_risk=True,
        metadata_feature=True,
    ),
    FeatureSpec(
        "msft_azure_growth_reported",
        "official_text_cloud_growth",
        "numeric",
        "nvda_official_text_features",
        "Microsoft Azure and other cloud services reported YoY growth from official filings or IR text.",
    ),
    FeatureSpec(
        "msft_azure_growth_constant_currency",
        "official_text_cloud_growth",
        "numeric",
        "nvda_official_text_features",
        "Microsoft Azure and other cloud services constant-currency YoY growth when separately disclosed.",
    ),
    FeatureSpec(
        "googl_cloud_growth",
        "official_text_cloud_growth",
        "numeric",
        "nvda_official_text_features",
        "Google Cloud reported YoY growth from official filings or IR text.",
    ),
    FeatureSpec(
        "amzn_aws_growth",
        "official_text_cloud_growth",
        "numeric",
        "nvda_official_text_features",
        "AWS reported YoY growth from official filings or IR text.",
    ),
    FeatureSpec(
        "meta_infrastructure_demand_proxy",
        "official_text_cloud_growth",
        "numeric",
        "nvda_official_text_features",
        "Reviewed Meta infrastructure demand proxy from official text; not labeled as cloud growth.",
    ),
    FeatureSpec(
        "capex_guidance_revision_score",
        "official_text_capex_guidance",
        "numeric",
        "nvda_external_features_structured",
        "Reserved aggregate CapEx guidance revision score; remains unavailable until reviewed official text values exist.",
    ),
    FeatureSpec(
        "msft_capex_guidance_revision",
        "official_text_capex_guidance",
        "numeric",
        "nvda_official_text_features",
        "Microsoft CapEx guidance revision signal from official text.",
    ),
    FeatureSpec(
        "googl_capex_guidance_revision",
        "official_text_capex_guidance",
        "numeric",
        "nvda_official_text_features",
        "Alphabet CapEx guidance revision signal from official text.",
    ),
    FeatureSpec(
        "amzn_capex_guidance_revision",
        "official_text_capex_guidance",
        "numeric",
        "nvda_official_text_features",
        "Amazon CapEx guidance revision signal from official text.",
    ),
    FeatureSpec(
        "meta_capex_guidance_revision",
        "official_text_capex_guidance",
        "numeric",
        "nvda_official_text_features",
        "Meta CapEx guidance revision signal from official text.",
    ),
    FeatureSpec(
        "capex_guidance_positive_count",
        "coverage_metadata",
        "count",
        "nvda_official_text_features",
        "Count of positive CapEx guidance revisions among validated official text records.",
        metadata_feature=True,
    ),
    FeatureSpec(
        "capex_guidance_negative_count",
        "coverage_metadata",
        "count",
        "nvda_official_text_features",
        "Count of negative CapEx guidance revisions among validated official text records.",
        metadata_feature=True,
    ),
    FeatureSpec(
        "capex_guidance_available_count",
        "coverage_metadata",
        "count",
        "nvda_official_text_features",
        "Count of available CapEx guidance revision records; zero means no validated source, not neutral guidance.",
        metadata_feature=True,
    ),
    FeatureSpec(
        "ai_demand_signal_aggregate",
        "official_text_transparent_signal",
        "numeric",
        "nvda_official_text_features",
        "Average normalized AI demand text signal when enough validated company signals exist.",
    ),
    FeatureSpec(
        "supply_constraint_signal_aggregate",
        "official_text_transparent_signal",
        "numeric",
        "nvda_official_text_features",
        "Average normalized supply constraint text signal when enough validated company signals exist.",
    ),
    FeatureSpec(
        "capex_acceleration_signal_aggregate",
        "official_text_transparent_signal",
        "numeric",
        "nvda_official_text_features",
        "Average normalized CapEx acceleration text signal when enough validated company signals exist.",
    ),
    FeatureSpec(
        "datacenter_buildout_signal_aggregate",
        "official_text_transparent_signal",
        "numeric",
        "nvda_official_text_features",
        "Average normalized data-center buildout text signal when enough validated company signals exist.",
    ),
    FeatureSpec(
        "deployment_delay_signal_aggregate",
        "official_text_transparent_signal",
        "numeric",
        "nvda_official_text_features",
        "Reserved deployment delay text aggregate; unavailable until Phase 3B emits this aggregate.",
    ),
    FeatureSpec(
        "product_transition_signal_aggregate",
        "official_text_transparent_signal",
        "numeric",
        "nvda_official_text_features",
        "Reserved product transition text aggregate; unavailable until Phase 3B emits this aggregate.",
    ),
    FeatureSpec(
        "monetization_signal_aggregate",
        "official_text_transparent_signal",
        "numeric",
        "nvda_official_text_features",
        "Reserved monetization text aggregate; unavailable until Phase 3B emits this aggregate.",
    ),
    FeatureSpec(
        "text_signal_available_count",
        "coverage_metadata",
        "count",
        "nvda_official_text_features",
        "Count of validated transparent text signals available as of forecast date.",
        trend_risk=True,
        metadata_feature=True,
    ),
]

for prefix in ["msft", "googl", "amzn", "meta"]:
    company_label = {
        "msft": "Microsoft",
        "googl": "Alphabet",
        "amzn": "Amazon",
        "meta": "Meta",
    }[prefix]
    FEATURE_SPECS.extend(
        [
            FeatureSpec(
                f"{prefix}_capex",
                "structured_capex",
                "numeric",
                "nvda_external_features_structured",
                f"{company_label} latest available quarterly cash-flow CapEx in USD billions.",
                trend_risk=True,
            ),
            FeatureSpec(
                f"{prefix}_capex_yoy",
                "structured_capex_growth",
                "numeric",
                "nvda_external_features_structured",
                f"{company_label} quarterly CapEx YoY growth when computable from official SEC facts.",
            ),
            FeatureSpec(
                f"{prefix}_capex_qoq",
                "structured_capex_growth",
                "numeric",
                "nvda_external_features_structured",
                f"{company_label} quarterly CapEx QoQ growth when computable from official SEC facts.",
            ),
        ]
    )

CANDIDATE_FEATURES = [spec.feature_name for spec in FEATURE_SPECS]

PRIMARY_BUNDLE = [
    "aggregate_hyperscaler_capex",
    "tsmc_months_available",
]
CLOUD_BUNDLE = [
    "aggregate_hyperscaler_capex",
    "msft_azure_growth_reported",
    "amzn_aws_growth",
]
TEXT_BUNDLE = [
    "aggregate_hyperscaler_capex",
    "msft_azure_growth_reported",
    "amzn_aws_growth",
    "capex_acceleration_signal_aggregate",
]


def _is_true(value: object) -> bool:
    return str(value).strip().lower() == "true"


def _quarter_number(value: str) -> int:
    text = str(value).strip().upper()
    if text not in {"Q1", "Q2", "Q3", "Q4"}:
        raise ValueError(f"Invalid fiscal quarter: {value!r}")
    return int(text[1])


def _target_label(row: pd.Series) -> str:
    return f"FY{int(row['target_fiscal_year'])} {row['target_fiscal_quarter']}"


def _sort_targets(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result["_target_period_end_sort"] = pd.to_datetime(
        result["target_period_end"], utc=True, errors="coerce"
    )
    result["_target_fiscal_quarter_sort"] = result["target_fiscal_quarter"].map(
        _quarter_number
    )
    result = result.sort_values(
        ["_target_period_end_sort", "target_fiscal_year", "_target_fiscal_quarter_sort"]
    )
    return result.drop(columns=["_target_period_end_sort", "_target_fiscal_quarter_sort"]).reset_index(
        drop=True
    )


def validate_unique_targets(df: pd.DataFrame, *, source_name: str) -> None:
    missing = [column for column in TARGET_KEY_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"{source_name} missing target key columns: {missing}")
    if df.duplicated(TARGET_KEY_COLUMNS).any():
        raise ValueError(f"{source_name} has duplicate target fiscal quarters")


def _nonnull(value: object) -> bool:
    if value is None:
        return False
    if isinstance(value, float) and math.isnan(value):
        return False
    return not pd.isna(value)


def _safe_float(value: object) -> float | None:
    if not _nonnull(value):
        return None
    return float(value)


def _parse_datetime_series(values: pd.Series) -> pd.Series:
    return pd.to_datetime(values, utc=True, errors="coerce")


def _asof_included(row: pd.Series) -> bool:
    if not _is_true(row.get("included", False)):
        return False
    published_text = str(row.get("published_at", "")).strip()
    if not published_text:
        return True
    published = pd.to_datetime(published_text, utc=True, errors="coerce")
    forecast = pd.to_datetime(row.get("forecast_as_of_date", ""), utc=True, errors="coerce")
    if pd.isna(published) or pd.isna(forecast):
        return False
    return bool(published <= forecast)


def _phase3c_lineage_row(
    *,
    target_fiscal_year: int,
    target_fiscal_quarter: str,
    feature_name: str,
    feature_value: object = "",
    source_company: str = "",
    source_period: str = "",
    published_at: str = "",
    forecast_as_of_date: str = "",
    source_document: str = "",
    source_snapshot: str = "",
    included: bool = False,
    exclusion_reason: str = "",
    data_status: str = "unavailable",
    source_dataset: str = "",
    metric_name: str = "",
    source_url: str = "",
    extraction_method: str = "",
    validation_notes: str = "",
) -> dict[str, Any]:
    return {
        "target_fiscal_year": int(target_fiscal_year),
        "target_fiscal_quarter": target_fiscal_quarter,
        "feature_name": feature_name,
        "feature_value": feature_value,
        "source_company": source_company,
        "source_period": source_period,
        "published_at": published_at,
        "forecast_as_of_date": forecast_as_of_date,
        "source_document": source_document,
        "source_snapshot": source_snapshot,
        "included": bool(included),
        "exclusion_reason": exclusion_reason,
        "data_status": data_status,
        "source_dataset": source_dataset,
        "metric_name": metric_name,
        "source_url": source_url,
        "extraction_method": extraction_method,
        "validation_notes": validation_notes,
    }


def _transform_structured_lineage(structured_lineage_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if structured_lineage_df.empty:
        return pd.DataFrame(columns=PHASE3C_LINEAGE_COLUMNS)
    for _, row in structured_lineage_df.iterrows():
        included = _asof_included(row)
        reason = row.get("exclusion_reason", "")
        if _is_true(row.get("included", False)) and not included:
            reason = "published_after_forecast_as_of_phase3c_excluded"
        rows.append(
            _phase3c_lineage_row(
                target_fiscal_year=int(row["target_fiscal_year"]),
                target_fiscal_quarter=str(row["target_fiscal_quarter"]),
                feature_name=str(row["feature_name"]),
                feature_value=row.get("normalized_value", ""),
                source_company=str(row.get("source_company", "")),
                source_period=str(row.get("source_period", "")),
                published_at=str(row.get("published_at", "")),
                forecast_as_of_date=str(row.get("forecast_as_of_date", "")),
                source_document=str(row.get("source_document", "")),
                source_snapshot=str(row.get("source_snapshot", "")),
                included=included,
                exclusion_reason=str(reason),
                data_status=str(row.get("data_status", "")),
                source_dataset="nvda_external_feature_lineage",
                metric_name=str(row.get("metric_name", "")),
                source_url=str(row.get("source_url", "")),
                extraction_method=str(row.get("extraction_method", "")),
                validation_notes=str(row.get("validation_notes", "")),
            )
        )
    return pd.DataFrame(rows, columns=PHASE3C_LINEAGE_COLUMNS)


def _text_feature_value(row: pd.Series) -> object:
    for column in ["metric_value", "normalized_signal"]:
        value = row.get(column, "")
        if _nonnull(value) and str(value).strip() != "":
            return value
    return ""


def _transform_text_lineage(text_lineage_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if text_lineage_df.empty:
        return pd.DataFrame(columns=PHASE3C_LINEAGE_COLUMNS)
    for _, row in text_lineage_df.iterrows():
        included = _asof_included(row)
        reason = row.get("exclusion_reason", "")
        if _is_true(row.get("included", False)) and not included:
            reason = "published_after_forecast_as_of_phase3c_excluded"
        rows.append(
            _phase3c_lineage_row(
                target_fiscal_year=int(row["target_fiscal_year"]),
                target_fiscal_quarter=str(row["target_fiscal_quarter"]),
                feature_name=str(row["feature_name"]),
                feature_value=_text_feature_value(row),
                source_company=str(row.get("source_company", "")),
                source_period=str(row.get("source_period", "")),
                published_at=str(row.get("published_at", "")),
                forecast_as_of_date=str(row.get("forecast_as_of_date", "")),
                source_document=str(row.get("source_document", "")),
                source_snapshot=str(row.get("source_snapshot", "")),
                included=included,
                exclusion_reason=str(reason),
                data_status=str(row.get("data_status", "")),
                source_dataset="nvda_official_text_feature_lineage",
                metric_name=str(row.get("metric_name", "")),
                source_url=str(row.get("source_url", "")),
                extraction_method=str(row.get("extraction_method", "")),
                validation_notes="",
            )
        )
    return pd.DataFrame(rows, columns=PHASE3C_LINEAGE_COLUMNS)


PHASE3C_LINEAGE_COLUMNS = [
    "target_fiscal_year",
    "target_fiscal_quarter",
    "feature_name",
    "feature_value",
    "source_company",
    "source_period",
    "published_at",
    "forecast_as_of_date",
    "source_document",
    "source_snapshot",
    "included",
    "exclusion_reason",
    "data_status",
    "source_dataset",
    "metric_name",
    "source_url",
    "extraction_method",
    "validation_notes",
]

FEATURE_INVENTORY_COLUMNS = [
    "feature_name",
    "feature_group",
    "data_type",
    "source_dataset",
    "definition",
    "non_null_count",
    "missing_count",
    "coverage_pct",
    "unique_value_count",
    "mean",
    "std",
    "min",
    "max",
    "earliest_available_quarter",
    "latest_available_quarter",
    "as_of_valid",
    "lineage_complete",
    "constant_or_near_constant",
    "trend_risk",
    "potential_leakage",
    "eligibility_status",
    "ineligibility_reason",
    "recommended_role",
]


def _included_lineage_keys(lineage_df: pd.DataFrame, feature_name: str) -> set[tuple[int, str]]:
    if lineage_df.empty:
        return set()
    subset = lineage_df[
        (lineage_df["feature_name"] == feature_name)
        & (lineage_df["included"].astype(str).str.lower() == "true")
    ]
    return {
        (int(row["target_fiscal_year"]), str(row["target_fiscal_quarter"]))
        for _, row in subset.iterrows()
    }


def _has_included_lineage(
    lineage_df: pd.DataFrame,
    *,
    feature_name: str,
    target_fiscal_year: int,
    target_fiscal_quarter: str,
) -> bool:
    return (target_fiscal_year, target_fiscal_quarter) in _included_lineage_keys(
        lineage_df, feature_name
    )


def _valid_capex_components_for_target(
    lineage_df: pd.DataFrame,
    *,
    target_fiscal_year: int,
    target_fiscal_quarter: str,
) -> dict[str, float]:
    components: dict[str, float] = {}
    for prefix in ["msft", "googl", "amzn", "meta"]:
        feature_name = f"{prefix}_capex"
        subset = lineage_df[
            (lineage_df["target_fiscal_year"].astype(int) == int(target_fiscal_year))
            & (lineage_df["target_fiscal_quarter"].astype(str) == str(target_fiscal_quarter))
            & (lineage_df["feature_name"] == feature_name)
            & (lineage_df["included"].astype(str).str.lower() == "true")
        ]
        if subset.empty:
            continue
        value = pd.to_numeric(subset.iloc[-1]["feature_value"], errors="coerce")
        if pd.notna(value):
            components[prefix] = float(value)
    return components


def _add_aggregate_capex_lineage(
    *,
    lineage_rows: list[dict[str, Any]],
    base_lineage_df: pd.DataFrame,
    row: pd.Series,
    feature_name: str,
    components: dict[str, float],
    require_all_four: bool,
) -> None:
    if require_all_four and len(components) != 4:
        return
    if not require_all_four and not components:
        return
    target_filter = (
        (base_lineage_df["target_fiscal_year"].astype(int) == int(row["target_fiscal_year"]))
        & (base_lineage_df["target_fiscal_quarter"].astype(str) == str(row["target_fiscal_quarter"]))
        & (base_lineage_df["included"].astype(str).str.lower() == "true")
    )
    for prefix in components:
        source = base_lineage_df[target_filter & (base_lineage_df["feature_name"] == f"{prefix}_capex")]
        if source.empty:
            continue
        source_row = source.iloc[-1]
        lineage_rows.append(
            _phase3c_lineage_row(
                target_fiscal_year=int(row["target_fiscal_year"]),
                target_fiscal_quarter=str(row["target_fiscal_quarter"]),
                feature_name=feature_name,
                feature_value=components[prefix],
                source_company=str(source_row.get("source_company", "")),
                source_period=str(source_row.get("source_period", "")),
                published_at=str(source_row.get("published_at", "")),
                forecast_as_of_date=str(row["forecast_as_of_date"]),
                source_document=str(source_row.get("source_document", "")),
                source_snapshot=str(source_row.get("source_snapshot", "")),
                included=True,
                exclusion_reason="included_component_of_derived_feature",
                data_status=str(source_row.get("data_status", "validated")),
                source_dataset="phase3c_derived_from_structured_lineage",
                metric_name=str(source_row.get("metric_name", "")),
                source_url=str(source_row.get("source_url", "")),
                extraction_method="phase3c_component_aggregate",
                validation_notes="Derived aggregate uses included as-of component lineage; missing companies are not zero-filled.",
            )
        )


def _available_tsmc_lineage_for_target(
    lineage_df: pd.DataFrame,
    *,
    target_fiscal_year: int,
    target_fiscal_quarter: str,
) -> pd.DataFrame:
    subset = lineage_df[
        (lineage_df["target_fiscal_year"].astype(int) == int(target_fiscal_year))
        & (lineage_df["target_fiscal_quarter"].astype(str) == str(target_fiscal_quarter))
        & (lineage_df["feature_name"] == "tsmc_latest_month_revenue_yoy")
        & (lineage_df["data_status"] == "validated")
    ].copy()
    if subset.empty:
        return subset
    published = _parse_datetime_series(subset["published_at"])
    forecast = _parse_datetime_series(subset["forecast_as_of_date"])
    subset = subset[(published.notna()) & (forecast.notna()) & (published <= forecast)]
    subset["_source_period_sort"] = pd.to_datetime(subset["source_period"], errors="coerce")
    return subset.sort_values(["_source_period_sort", "published_at"]).drop(columns=["_source_period_sort"])


def _add_tsmc_derived_lineage(
    *,
    lineage_rows: list[dict[str, Any]],
    base_lineage_df: pd.DataFrame,
    row: pd.Series,
    feature_name: str,
    months: pd.DataFrame,
) -> None:
    for _, source_row in months.iterrows():
        lineage_rows.append(
            _phase3c_lineage_row(
                target_fiscal_year=int(row["target_fiscal_year"]),
                target_fiscal_quarter=str(row["target_fiscal_quarter"]),
                feature_name=feature_name,
                feature_value=source_row.get("feature_value", ""),
                source_company=str(source_row.get("source_company", "TSMC")),
                source_period=str(source_row.get("source_period", "")),
                published_at=str(source_row.get("published_at", "")),
                forecast_as_of_date=str(row["forecast_as_of_date"]),
                source_document=str(source_row.get("source_document", "")),
                source_snapshot=str(source_row.get("source_snapshot", "")),
                included=True,
                exclusion_reason="included_component_of_derived_feature",
                data_status=str(source_row.get("data_status", "validated")),
                source_dataset="phase3c_derived_from_structured_lineage",
                metric_name=str(source_row.get("metric_name", "tsmc_monthly_revenue_yoy")),
                source_url=str(source_row.get("source_url", "")),
                extraction_method="phase3c_tsmc_window",
                validation_notes="Derived TSMC feature uses only official months available as of forecast date.",
            )
        )


def _add_metadata_lineage(
    lineage_rows: list[dict[str, Any]],
    *,
    row: pd.Series,
    feature_name: str,
    feature_value: object,
    source_dataset: str,
    validation_notes: str,
) -> None:
    lineage_rows.append(
        _phase3c_lineage_row(
            target_fiscal_year=int(row["target_fiscal_year"]),
            target_fiscal_quarter=str(row["target_fiscal_quarter"]),
            feature_name=feature_name,
            feature_value=feature_value,
            source_company="derived",
            source_period=_target_label(row),
            published_at="",
            forecast_as_of_date=str(row["forecast_as_of_date"]),
            source_document=source_dataset,
            source_snapshot=source_dataset,
            included=True,
            exclusion_reason="included_derived_metadata",
            data_status="validated",
            source_dataset="phase3c_metadata",
            metric_name=feature_name,
            extraction_method="phase3c_metadata_count",
            validation_notes=validation_notes,
        )
    )


def _add_unavailable_placeholder_lineage(
    lineage_rows: list[dict[str, Any]],
    *,
    modeling_df: pd.DataFrame,
    feature_name: str,
    reason: str,
) -> None:
    for _, row in modeling_df.iterrows():
        lineage_rows.append(
            _phase3c_lineage_row(
                target_fiscal_year=int(row["target_fiscal_year"]),
                target_fiscal_quarter=str(row["target_fiscal_quarter"]),
                feature_name=feature_name,
                feature_value="",
                source_company="",
                source_period="none",
                published_at="",
                forecast_as_of_date=str(row["forecast_as_of_date"]),
                source_document="not_emitted_by_phase3b_feature_table",
                source_snapshot="",
                included=False,
                exclusion_reason=reason,
                data_status="unavailable",
                source_dataset="phase3c_placeholder",
                metric_name=feature_name,
                extraction_method="phase3c_schema_placeholder",
                validation_notes="Retained in feature schema as unavailable; no missing value was filled.",
            )
        )


def _lineage_asof_valid(lineage_df: pd.DataFrame, feature_name: str) -> bool:
    subset = lineage_df[
        (lineage_df["feature_name"] == feature_name)
        & (lineage_df["included"].astype(str).str.lower() == "true")
        & (lineage_df["published_at"].astype(str).str.strip() != "")
    ].copy()
    if subset.empty:
        return True
    published = _parse_datetime_series(subset["published_at"])
    forecast = _parse_datetime_series(subset["forecast_as_of_date"])
    return bool(((published.notna()) & (forecast.notna()) & (published <= forecast)).all())


def _feature_lineage_complete(
    modeling_df: pd.DataFrame,
    lineage_df: pd.DataFrame,
    feature_name: str,
) -> bool:
    if feature_name not in modeling_df.columns:
        return False
    nonnull_rows = modeling_df[modeling_df[feature_name].notna()]
    if nonnull_rows.empty:
        return False
    included_keys = _included_lineage_keys(lineage_df, feature_name)
    expected_keys = {
        (int(row["target_fiscal_year"]), str(row["target_fiscal_quarter"]))
        for _, row in nonnull_rows.iterrows()
    }
    return expected_keys.issubset(included_keys)


def classify_feature_eligibility(
    *,
    non_null_count: int,
    unique_value_count: int,
    as_of_valid: bool,
    lineage_complete: bool,
    constant_or_near_constant: bool,
    trend_risk: bool,
    potential_leakage: bool,
    metadata_feature: bool,
) -> tuple[str, str, str]:
    if potential_leakage:
        return "excluded", "potential_leakage", "exclude"
    if non_null_count < 6:
        return "insufficient_coverage", "coverage_below_6_of_12", "exclude"
    if not as_of_valid:
        return "excluded", "as_of_violation", "exclude"
    if not lineage_complete:
        return "excluded", "lineage_incomplete", "exclude"
    if constant_or_near_constant:
        return "excluded", "constant_or_near_constant", "exclude"
    if metadata_feature:
        return "eligible_exploratory", "metadata_feature_use_with_caution", "exploratory_feature"
    if trend_risk:
        return "eligible_exploratory", "trend_risk", "exploratory_feature"
    if non_null_count < 9:
        return "eligible_exploratory", "coverage_between_6_and_8_of_12", "exploratory_feature"
    if unique_value_count <= 1:
        return "excluded", "constant_or_near_constant", "exclude"
    return "eligible_primary", "", "primary_feature"


def build_feature_inventory(
    modeling_df: pd.DataFrame,
    lineage_df: pd.DataFrame,
    *,
    feature_specs: list[FeatureSpec] | None = None,
) -> pd.DataFrame:
    specs = feature_specs or FEATURE_SPECS
    rows: list[dict[str, Any]] = []
    total_rows = len(modeling_df)
    for spec in specs:
        if spec.feature_name not in modeling_df.columns:
            series = pd.Series([math.nan] * total_rows, name=spec.feature_name)
        else:
            series = modeling_df[spec.feature_name]
        numeric = pd.to_numeric(series, errors="coerce")
        non_null = numeric.notna()
        non_null_count = int(non_null.sum())
        missing_count = int(total_rows - non_null_count)
        unique_value_count = int(numeric[non_null].nunique(dropna=True))
        mean = float(numeric[non_null].mean()) if non_null_count else math.nan
        std = float(numeric[non_null].std(ddof=0)) if non_null_count else math.nan
        min_value = float(numeric[non_null].min()) if non_null_count else math.nan
        max_value = float(numeric[non_null].max()) if non_null_count else math.nan
        quarters = [
            _target_label(row)
            for _, row in modeling_df.loc[non_null].iterrows()
        ]
        as_of_valid = _lineage_asof_valid(lineage_df, spec.feature_name)
        lineage_complete = _feature_lineage_complete(
            modeling_df, lineage_df, spec.feature_name
        )
        constant = bool(non_null_count >= 2 and unique_value_count <= 1)
        eligibility_status, reason, role = classify_feature_eligibility(
            non_null_count=non_null_count,
            unique_value_count=unique_value_count,
            as_of_valid=as_of_valid,
            lineage_complete=lineage_complete,
            constant_or_near_constant=constant,
            trend_risk=spec.trend_risk,
            potential_leakage=spec.potential_leakage,
            metadata_feature=spec.metadata_feature,
        )
        rows.append(
            {
                "feature_name": spec.feature_name,
                "feature_group": spec.feature_group,
                "data_type": spec.data_type,
                "source_dataset": spec.source_dataset,
                "definition": spec.definition,
                "non_null_count": non_null_count,
                "missing_count": missing_count,
                "coverage_pct": non_null_count / total_rows if total_rows else math.nan,
                "unique_value_count": unique_value_count,
                "mean": mean,
                "std": std,
                "min": min_value,
                "max": max_value,
                "earliest_available_quarter": quarters[0] if quarters else "",
                "latest_available_quarter": quarters[-1] if quarters else "",
                "as_of_valid": as_of_valid,
                "lineage_complete": lineage_complete,
                "constant_or_near_constant": constant,
                "trend_risk": spec.trend_risk,
                "potential_leakage": spec.potential_leakage,
                "eligibility_status": eligibility_status,
                "ineligibility_reason": reason,
                "recommended_role": role,
            }
        )
    return pd.DataFrame(rows, columns=FEATURE_INVENTORY_COLUMNS)


def _complete_case_summary(modeling_df: pd.DataFrame, features: list[str]) -> dict[str, Any]:
    available_features = [feature for feature in features if feature in modeling_df.columns]
    mask = modeling_df[available_features].notna().all(axis=1)
    missing_rows = modeling_df.loc[~mask]
    return {
        "feature_names": available_features,
        "complete_case_rows": int(mask.sum()),
        "missing_quarters": [
            _target_label(row) for _, row in missing_rows.iterrows()
        ],
        "coverage_pct": float(mask.mean()) if len(mask) else math.nan,
    }


def build_feature_bundles(modeling_df: pd.DataFrame) -> list[dict[str, Any]]:
    bundles = [
        (
            "Bundle A minimal structured",
            PRIMARY_BUNDLE,
            "Keeps external dimensionality at two. Preferred CapEx YoY/QoQ fields are unavailable, so this uses the full CapEx level with explicit trend-risk warning plus TSMC availability metadata.",
            "CapEx level is trend-heavy; TSMC months_available is coverage metadata, not a demand signal.",
        ),
        (
            "Bundle B structured + cloud",
            CLOUD_BUNDLE,
            "Adds two validated cloud growth series while staying within three external features.",
            "MSFT Azure and AWS are not a complete hyperscaler cloud universe; feature count remains small for the current sample.",
        ),
        (
            "Bundle C structured + cloud + text",
            TEXT_BUNDLE,
            "Adds one transparent official text signal and caps external features at four.",
            "The text signal has only partial coverage and limited variation; use only as a stress-tested exploratory bundle.",
        ),
    ]
    result: list[dict[str, Any]] = []
    for name, features, rationale, risks in bundles:
        if len(features) > 4:
            raise ValueError(f"{name} has more than four external features")
        summary = _complete_case_summary(modeling_df, features)
        result.append(
            {
                "bundle_name": name,
                "feature_names": summary["feature_names"],
                "complete_case_rows": summary["complete_case_rows"],
                "missing_quarters": summary["missing_quarters"],
                "coverage_pct": summary["coverage_pct"],
                "selection_rationale": rationale,
                "known_risks": risks,
            }
        )
    return result


def build_correlation_diagnostics(modeling_df: pd.DataFrame) -> dict[str, Any]:
    numeric_features = [
        feature for feature in CANDIDATE_FEATURES if feature in modeling_df.columns
    ]
    numeric_df = modeling_df[numeric_features].apply(pd.to_numeric, errors="coerce")
    high_pairs: list[dict[str, Any]] = []
    corr = numeric_df.corr(min_periods=3)
    for left in corr.columns:
        for right in corr.columns:
            if left >= right:
                continue
            value = corr.loc[left, right]
            if pd.notna(value) and abs(float(value)) > 0.90:
                high_pairs.append(
                    {
                        "feature_a": left,
                        "feature_b": right,
                        "correlation": float(value),
                    }
                )

    trend_rows: list[dict[str, Any]] = []
    row_index = pd.Series(range(len(modeling_df)), dtype="float64")
    for feature in [
        "aggregate_hyperscaler_capex",
        "msft_capex",
        "googl_capex",
        "amzn_capex",
        "meta_capex",
    ]:
        if feature not in numeric_df:
            continue
        paired = pd.DataFrame({"feature": numeric_df[feature], "time": row_index}).dropna()
        if len(paired) >= 3 and paired["feature"].nunique() > 1:
            trend_rows.append(
                {
                    "feature_name": feature,
                    "time_correlation": float(paired["feature"].corr(paired["time"])),
                }
            )

    redundancy_rows: list[dict[str, Any]] = []
    aggregate = numeric_df.get("aggregate_hyperscaler_capex")
    if aggregate is not None:
        for feature in ["msft_capex", "googl_capex", "amzn_capex", "meta_capex"]:
            if feature not in numeric_df:
                continue
            paired = pd.DataFrame(
                {"aggregate": aggregate, "component": numeric_df[feature]}
            ).dropna()
            if len(paired) >= 3 and paired["component"].nunique() > 1:
                redundancy_rows.append(
                    {
                        "component_feature": feature,
                        "aggregate_correlation": float(
                            paired["aggregate"].corr(paired["component"])
                        ),
                    }
                )

    return {
        "high_correlation_pairs": sorted(
            high_pairs,
            key=lambda row: abs(row["correlation"]),
            reverse=True,
        ),
        "capex_time_trend": trend_rows,
        "capex_component_redundancy": redundancy_rows,
    }


def _merge_unique(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    source_name: str,
    columns: list[str],
) -> pd.DataFrame:
    validate_unique_targets(right, source_name=source_name)
    return left.merge(right[columns], on=TARGET_KEY_COLUMNS, how="left", validate="one_to_one")


def _validate_same_values(df: pd.DataFrame, left_column: str, right_column: str) -> None:
    left = pd.to_numeric(df[left_column], errors="coerce")
    right = pd.to_numeric(df[right_column], errors="coerce")
    if not (left.round(9) == right.round(9)).all():
        raise ValueError(f"{left_column} and {right_column} disagree after merge")


def build_unified_phase3c_dataset(
    *,
    guidance_actuals_df: pd.DataFrame,
    baseline_predictions_df: pd.DataFrame,
    structured_features_df: pd.DataFrame,
    structured_lineage_df: pd.DataFrame,
    official_text_features_df: pd.DataFrame,
    official_text_lineage_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    for name, df in [
        ("guidance_actuals", guidance_actuals_df),
        ("baseline_predictions", baseline_predictions_df),
        ("structured_features", structured_features_df),
        ("official_text_features", official_text_features_df),
    ]:
        validate_unique_targets(df, source_name=name)

    base_columns = [
        "target_fiscal_year",
        "target_fiscal_quarter",
        "target_period_end",
        "guidance_published_at",
        "guidance_midpoint",
        "guidance_high",
        "actual_revenue",
        "beat_guidance_midpoint",
        "beat_guidance_high",
        "data_status",
    ]
    modeling = _sort_targets(guidance_actuals_df[base_columns].copy())
    modeling = modeling.rename(columns={"data_status": "guidance_actuals_data_status"})

    baseline_columns = [
        "target_fiscal_year",
        "target_fiscal_quarter",
        "target_period_end",
        "guidance_midpoint",
        "guidance_high",
        "actual_revenue",
        "midpoint_forecast",
        "historical_beat_forecast",
        "historical_beat_pct_used",
        "history_quarters_used",
        "historical_beat_status",
        "forecast_as_of_date",
        "data_status",
    ]
    modeling = _merge_unique(
        modeling,
        baseline_predictions_df,
        source_name="baseline_predictions",
        columns=baseline_columns,
    )
    _validate_same_values(modeling, "guidance_midpoint_x", "guidance_midpoint_y")
    _validate_same_values(modeling, "guidance_high_x", "guidance_high_y")
    _validate_same_values(modeling, "actual_revenue_x", "actual_revenue_y")
    modeling = modeling.rename(
        columns={
            "guidance_midpoint_x": "guidance_midpoint",
            "guidance_high_x": "guidance_high",
            "actual_revenue_x": "actual_revenue",
            "target_period_end_x": "target_period_end",
            "data_status": "baseline_data_status",
        }
    ).drop(
        columns=[
            "guidance_midpoint_y",
            "guidance_high_y",
            "actual_revenue_y",
            "target_period_end_y",
        ]
    )

    structured_columns = [
        column
        for column in structured_features_df.columns
        if column
        not in {
            "target_period_end",
            "forecast_as_of_date",
            "schema_status",
            "coverage_status",
            "validation_notes",
            "msft_cloud_growth",
            "googl_cloud_growth",
            "amzn_aws_growth",
            "meta_growth_proxy",
            "capex_guidance_revision_available_count",
        }
    ]
    structured_columns.extend(
        [
            "target_period_end",
            "forecast_as_of_date",
            "schema_status",
            "coverage_status",
            "validation_notes",
        ]
    )
    modeling = _merge_unique(
        modeling,
        structured_features_df,
        source_name="structured_features",
        columns=structured_columns,
    )
    modeling = modeling.rename(
        columns={
            "target_period_end_x": "target_period_end",
            "target_period_end_y": "structured_target_period_end",
            "forecast_as_of_date_y": "structured_forecast_as_of_date",
            "schema_status": "structured_schema_status",
            "coverage_status": "structured_coverage_status",
            "validation_notes": "structured_validation_notes",
        }
    )
    if "forecast_as_of_date_x" in modeling.columns:
        modeling = modeling.rename(columns={"forecast_as_of_date_x": "forecast_as_of_date"})

    text_columns = [
        column
        for column in official_text_features_df.columns
        if column not in {"forecast_as_of_date", "schema_status", "coverage_status", "validation_notes"}
    ]
    text_columns.extend(["forecast_as_of_date", "schema_status", "coverage_status", "validation_notes"])
    modeling = _merge_unique(
        modeling,
        official_text_features_df,
        source_name="official_text_features",
        columns=text_columns,
    )
    modeling = modeling.rename(
        columns={
            "forecast_as_of_date_y": "text_forecast_as_of_date",
            "schema_status": "text_schema_status",
            "coverage_status": "text_coverage_status",
            "validation_notes": "text_validation_notes",
        }
    )
    if "forecast_as_of_date_x" in modeling.columns:
        modeling = modeling.rename(columns={"forecast_as_of_date_x": "forecast_as_of_date"})

    modeling["guidance_beat_amount"] = (
        pd.to_numeric(modeling["actual_revenue"], errors="raise")
        - pd.to_numeric(modeling["guidance_midpoint"], errors="raise")
    )
    modeling["guidance_beat_pct"] = (
        modeling["guidance_beat_amount"]
        / pd.to_numeric(modeling["guidance_midpoint"], errors="raise")
    )

    for spec in FEATURE_SPECS:
        if spec.feature_name not in modeling.columns:
            modeling[spec.feature_name] = math.nan

    structured_phase_lineage = _transform_structured_lineage(structured_lineage_df)
    text_phase_lineage = _transform_text_lineage(official_text_lineage_df)
    derived_rows: list[dict[str, Any]] = []

    for index, row in modeling.iterrows():
        components = _valid_capex_components_for_target(
            structured_phase_lineage,
            target_fiscal_year=int(row["target_fiscal_year"]),
            target_fiscal_quarter=str(row["target_fiscal_quarter"]),
        )
        for prefix in ["msft", "googl", "amzn", "meta"]:
            if prefix in components:
                modeling.loc[index, f"{prefix}_capex"] = components[prefix]
            else:
                modeling.loc[index, f"{prefix}_capex"] = math.nan
        modeling.loc[index, "hyperscalers_available_count"] = len(components)
        modeling.loc[index, "partial_hyperscaler_capex"] = (
            sum(components.values()) if components else math.nan
        )
        modeling.loc[index, "aggregate_hyperscaler_capex"] = (
            sum(components.values()) if len(components) == 4 else math.nan
        )
        _add_aggregate_capex_lineage(
            lineage_rows=derived_rows,
            base_lineage_df=structured_phase_lineage,
            row=modeling.loc[index],
            feature_name="partial_hyperscaler_capex",
            components=components,
            require_all_four=False,
        )
        _add_aggregate_capex_lineage(
            lineage_rows=derived_rows,
            base_lineage_df=structured_phase_lineage,
            row=modeling.loc[index],
            feature_name="aggregate_hyperscaler_capex",
            components=components,
            require_all_four=True,
        )
        _add_metadata_lineage(
            derived_rows,
            row=modeling.loc[index],
            feature_name="hyperscalers_available_count",
            feature_value=len(components),
            source_dataset="data/processed/nvda_external_feature_lineage.csv",
            validation_notes="Count derived from included Phase 3A CapEx lineage.",
        )

        tsmc_available = _available_tsmc_lineage_for_target(
            structured_phase_lineage,
            target_fiscal_year=int(row["target_fiscal_year"]),
            target_fiscal_quarter=str(row["target_fiscal_quarter"]),
        )
        _add_metadata_lineage(
            derived_rows,
            row=modeling.loc[index],
            feature_name="tsmc_months_available",
            feature_value=len(tsmc_available),
            source_dataset="data/processed/nvda_external_feature_lineage.csv",
            validation_notes="Count derived from official TSMC monthly rows with published_at <= forecast_as_of_date.",
        )
        latest_three = tsmc_available.tail(3)
        latest_six = tsmc_available.tail(6)
        if len(latest_three) == 3 and pd.notna(row["tsmc_three_month_average_yoy"]):
            _add_tsmc_derived_lineage(
                lineage_rows=derived_rows,
                base_lineage_df=structured_phase_lineage,
                row=modeling.loc[index],
                feature_name="tsmc_three_month_average_yoy",
                months=latest_three,
            )
        if len(latest_six) == 6 and pd.notna(row["tsmc_three_month_momentum"]):
            _add_tsmc_derived_lineage(
                lineage_rows=derived_rows,
                base_lineage_df=structured_phase_lineage,
                row=modeling.loc[index],
                feature_name="tsmc_three_month_momentum",
                months=latest_six,
            )
        for count_feature in [
            "capex_guidance_positive_count",
            "capex_guidance_negative_count",
            "capex_guidance_available_count",
            "text_signal_available_count",
        ]:
            _add_metadata_lineage(
                derived_rows,
                row=modeling.loc[index],
                feature_name=count_feature,
                feature_value=modeling.loc[index, count_feature],
                source_dataset="data/processed/nvda_official_text_feature_lineage.csv",
                validation_notes="Count derived from included Phase 3B official text lineage; zero is coverage metadata, not a neutral signal.",
            )

    placeholder_features = [
        "deployment_delay_signal_aggregate",
        "product_transition_signal_aggregate",
        "monetization_signal_aggregate",
    ]
    for feature_name in placeholder_features:
        _add_unavailable_placeholder_lineage(
            derived_rows,
            modeling_df=modeling,
            feature_name=feature_name,
            reason="phase3b_feature_not_emitted",
        )

    derived_lineage = pd.DataFrame(derived_rows, columns=PHASE3C_LINEAGE_COLUMNS)
    lineage = pd.concat(
        [structured_phase_lineage, text_phase_lineage, derived_lineage],
        ignore_index=True,
    )

    for feature_name in CANDIDATE_FEATURES:
        if feature_name not in modeling.columns:
            continue
        for index, row in modeling[modeling[feature_name].notna()].iterrows():
            if not _has_included_lineage(
                lineage,
                feature_name=feature_name,
                target_fiscal_year=int(row["target_fiscal_year"]),
                target_fiscal_quarter=str(row["target_fiscal_quarter"]),
            ):
                modeling.loc[index, feature_name] = math.nan

    modeling = _sort_targets(modeling)
    inventory = build_feature_inventory(modeling, lineage)
    diagnostics = {
        "bundles": build_feature_bundles(modeling),
        "correlations": build_correlation_diagnostics(modeling),
        "input_row_counts": {
            "guidance_actuals": len(guidance_actuals_df),
            "baseline_predictions": len(baseline_predictions_df),
            "structured_features": len(structured_features_df),
            "official_text_features": len(official_text_features_df),
        },
        "candidate_features": CANDIDATE_FEATURES,
    }
    return modeling, inventory, lineage, diagnostics
