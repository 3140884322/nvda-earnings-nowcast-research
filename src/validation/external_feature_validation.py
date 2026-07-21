"""Validation for phase 3A structured external feature outputs."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


REQUIRED_FEATURE_COLUMNS = [
    "target_fiscal_year",
    "target_fiscal_quarter",
    "target_period_end",
    "forecast_as_of_date",
    "aggregate_hyperscaler_capex",
    "partial_hyperscaler_capex",
    "hyperscalers_available_count",
    "tsmc_three_month_momentum",
    "schema_status",
    "coverage_status",
    "validation_notes",
]

REQUIRED_LINEAGE_COLUMNS = [
    "target_fiscal_year",
    "target_fiscal_quarter",
    "feature_name",
    "source_company",
    "metric_name",
    "source_period",
    "period_start",
    "period_end",
    "source_fiscal_year",
    "source_fiscal_quarter",
    "published_at",
    "retrieved_at",
    "as_of_date",
    "forecast_as_of_date",
    "raw_value",
    "normalized_value",
    "currency",
    "unit",
    "source_url",
    "source_document",
    "extraction_method",
    "data_status",
    "validation_notes",
    "sec_concept",
    "source_form",
    "accession_number",
    "calculation_method",
    "calculation_basis",
    "included",
    "exclusion_reason",
    "source_snapshot",
]


@dataclass(frozen=True)
class ExternalFeatureValidationResult:
    is_valid: bool
    errors: list[str]


def validate_external_features(
    feature_df: pd.DataFrame,
    lineage_df: pd.DataFrame,
) -> ExternalFeatureValidationResult:
    errors: list[str] = []
    feature_missing = [col for col in REQUIRED_FEATURE_COLUMNS if col not in feature_df]
    lineage_missing = [col for col in REQUIRED_LINEAGE_COLUMNS if col not in lineage_df]
    if feature_missing:
        errors.append(f"Missing feature columns: {feature_missing}")
    if lineage_missing:
        errors.append(f"Missing lineage columns: {lineage_missing}")
    if errors:
        return ExternalFeatureValidationResult(False, errors)

    if feature_df.empty:
        errors.append("Feature table is empty")
    if feature_df.duplicated(["target_fiscal_year", "target_fiscal_quarter"]).any():
        errors.append("Each target fiscal quarter must be unique")

    invalid_schema_status = set(feature_df["schema_status"]) - {"validated", "invalid"}
    if invalid_schema_status:
        errors.append(
            f"Unexpected feature schema_status values: {sorted(invalid_schema_status)}"
        )
    invalid_coverage_status = set(feature_df["coverage_status"]) - {
        "complete",
        "partial",
        "unavailable",
        "conflict",
    }
    if invalid_coverage_status:
        errors.append(
            f"Unexpected feature coverage_status values: {sorted(invalid_coverage_status)}"
        )
    if (feature_df["schema_status"] != "validated").any():
        errors.append("Feature rows must have schema_status=validated")

    available_count = pd.to_numeric(
        feature_df["hyperscalers_available_count"], errors="raise"
    )
    aggregate = pd.to_numeric(
        feature_df["aggregate_hyperscaler_capex"], errors="coerce"
    )
    if ((available_count < 4) & aggregate.notna()).any():
        errors.append("Full aggregate CapEx must be blank unless all four hyperscalers are available")
    partial_aggregate = pd.to_numeric(
        feature_df["partial_hyperscaler_capex"], errors="coerce"
    )
    if ((available_count == 0) & partial_aggregate.notna()).any():
        errors.append("Partial aggregate CapEx must be blank when no hyperscalers are available")
    expected_status = available_count.map(
        lambda count: "unavailable" if count == 0 else "partial" if count < 4 else "complete"
    )
    mismatched_status = feature_df["coverage_status"] != expected_status
    if mismatched_status.any():
        errors.append("coverage_status does not match hyperscalers_available_count")

    included = lineage_df["included"].astype(str).str.lower().map(
        {"true": True, "false": False}
    )
    included = lineage_df["included"] if lineage_df["included"].dtype == bool else included
    included_with_no_snapshot = lineage_df.loc[
        included.fillna(False) & (lineage_df["source_snapshot"].astype(str).str.strip() == "")
    ]
    if not included_with_no_snapshot.empty:
        errors.append("Included lineage rows must keep source_snapshot")

    lineage_with_dates = lineage_df.loc[
        lineage_df["published_at"].astype(str).str.strip() != ""
    ].copy()
    if not lineage_with_dates.empty:
        published = pd.to_datetime(lineage_with_dates["published_at"], utc=True)
        forecast = pd.to_datetime(lineage_with_dates["forecast_as_of_date"], utc=True)
        included_dates = included.loc[lineage_with_dates.index]
        if (included_dates & (published > forecast)).any():
            errors.append("Lineage includes data published after forecast_as_of_date")

    return ExternalFeatureValidationResult(not errors, errors)


def assert_valid_external_features(feature_df: pd.DataFrame, lineage_df: pd.DataFrame) -> None:
    result = validate_external_features(feature_df, lineage_df)
    if not result.is_valid:
        raise ValueError("; ".join(result.errors))
