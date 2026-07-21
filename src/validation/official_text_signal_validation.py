"""Validation helpers for phase 3B official text signal outputs."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class OfficialTextValidationResult:
    is_valid: bool
    errors: list[str]


REQUIRED_SIGNAL_COLUMNS = [
    "company",
    "ticker",
    "signal_category",
    "metric_name",
    "published_at",
    "exact_source_text",
    "source_document",
    "source_url",
    "source_snapshot",
    "review_status",
    "data_status",
]

REQUIRED_FEATURE_COLUMNS = [
    "target_fiscal_year",
    "target_fiscal_quarter",
    "forecast_as_of_date",
    "schema_status",
    "coverage_status",
    "validation_notes",
]

REQUIRED_LINEAGE_COLUMNS = [
    "target_fiscal_year",
    "target_fiscal_quarter",
    "forecast_as_of_date",
    "feature_name",
    "published_at",
    "source_snapshot",
    "data_status",
    "included",
    "exclusion_reason",
]


def validate_official_signals(signals_df: pd.DataFrame) -> OfficialTextValidationResult:
    errors: list[str] = []
    missing = [column for column in REQUIRED_SIGNAL_COLUMNS if column not in signals_df]
    if missing:
        errors.append(f"Missing official signal columns: {missing}")
        return OfficialTextValidationResult(False, errors)
    if signals_df.empty:
        return OfficialTextValidationResult(True, errors)

    non_unavailable = signals_df["data_status"].isin(["validated", "review", "conflict"])
    if (non_unavailable & (signals_df["exact_source_text"].astype(str).str.strip() == "")).any():
        errors.append("Official text signals require exact_source_text")
    if (non_unavailable & (signals_df["source_snapshot"].astype(str).str.strip() == "")).any():
        errors.append("Official text signals require source_snapshot")
    if (signals_df["data_status"] == "validated").any():
        validated = signals_df[signals_df["data_status"] == "validated"]
        if validated["published_at"].astype(str).str.strip().eq("").any():
            errors.append("Validated official text signals require published_at")
    duplicate_subset = [
        "ticker",
        "signal_category",
        "metric_name",
        "growth_basis",
        "published_at",
        "exact_source_text",
    ]
    if all(column in signals_df for column in duplicate_subset):
        if signals_df.duplicated(duplicate_subset).any():
            errors.append("Duplicate official text signal rows found")
    return OfficialTextValidationResult(not errors, errors)


def validate_official_text_features(
    feature_df: pd.DataFrame,
    lineage_df: pd.DataFrame,
) -> OfficialTextValidationResult:
    errors: list[str] = []
    missing_features = [column for column in REQUIRED_FEATURE_COLUMNS if column not in feature_df]
    missing_lineage = [column for column in REQUIRED_LINEAGE_COLUMNS if column not in lineage_df]
    if missing_features:
        errors.append(f"Missing official text feature columns: {missing_features}")
    if missing_lineage:
        errors.append(f"Missing official text lineage columns: {missing_lineage}")
    if errors:
        return OfficialTextValidationResult(False, errors)

    if feature_df.empty:
        errors.append("Official text feature table is empty")
    if feature_df.duplicated(["target_fiscal_year", "target_fiscal_quarter"]).any():
        errors.append("Each NVDA target fiscal quarter must be unique")
    invalid_schema = set(feature_df["schema_status"]) - {"validated", "invalid"}
    if invalid_schema:
        errors.append(f"Unexpected schema_status values: {sorted(invalid_schema)}")
    invalid_coverage = set(feature_df["coverage_status"]) - {
        "complete",
        "partial",
        "unavailable",
        "conflict",
    }
    if invalid_coverage:
        errors.append(f"Unexpected coverage_status values: {sorted(invalid_coverage)}")

    if not lineage_df.empty:
        included = lineage_df["included"].astype(str).str.lower().map({"true": True, "false": False})
        with_snapshot = lineage_df["source_snapshot"].astype(str).str.strip() != ""
        if (included.fillna(False) & ~with_snapshot).any():
            errors.append("Included official text lineage rows require source_snapshot")
        dated = lineage_df[lineage_df["published_at"].astype(str).str.strip() != ""]
        if not dated.empty:
            published = pd.to_datetime(dated["published_at"], utc=True, errors="coerce")
            forecast = pd.to_datetime(dated["forecast_as_of_date"], utc=True, errors="coerce")
            dated_included = included.loc[dated.index].fillna(False)
            if (dated_included & (published > forecast)).any():
                errors.append("Included official text lineage uses data after forecast_as_of_date")

    return OfficialTextValidationResult(not errors, errors)


def assert_valid_official_text_outputs(
    signals_df: pd.DataFrame,
    feature_df: pd.DataFrame,
    lineage_df: pd.DataFrame,
) -> None:
    signal_result = validate_official_signals(signals_df)
    feature_result = validate_official_text_features(feature_df, lineage_df)
    errors = [*signal_result.errors, *feature_result.errors]
    if errors:
        raise ValueError("; ".join(errors))

