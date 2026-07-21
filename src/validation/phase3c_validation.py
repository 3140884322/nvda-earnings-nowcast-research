"""Validation helpers for Phase 3C unified feature outputs."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


REQUIRED_MODELING_COLUMNS = [
    "target_fiscal_year",
    "target_fiscal_quarter",
    "target_period_end",
    "forecast_as_of_date",
    "actual_revenue",
    "guidance_midpoint",
    "guidance_high",
    "guidance_beat_amount",
    "guidance_beat_pct",
    "beat_guidance_midpoint",
    "beat_guidance_high",
]

REQUIRED_INVENTORY_COLUMNS = [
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

REQUIRED_LINEAGE_COLUMNS = [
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
]

VALID_ELIGIBILITY_STATUSES = {
    "eligible_primary",
    "eligible_exploratory",
    "insufficient_coverage",
    "excluded",
}


@dataclass(frozen=True)
class Phase3CValidationResult:
    is_valid: bool
    errors: list[str]


def _is_included(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().map({"true": True, "false": False}).fillna(False)


def _target_keys(df: pd.DataFrame) -> set[tuple[int, str]]:
    return {
        (int(row["target_fiscal_year"]), str(row["target_fiscal_quarter"]))
        for _, row in df.iterrows()
    }


def validate_phase3c_outputs(
    *,
    modeling_df: pd.DataFrame,
    inventory_df: pd.DataFrame,
    lineage_df: pd.DataFrame,
    candidate_features: list[str],
    expected_rows: int | None = None,
) -> Phase3CValidationResult:
    errors: list[str] = []
    missing_modeling = [
        column for column in REQUIRED_MODELING_COLUMNS if column not in modeling_df.columns
    ]
    missing_inventory = [
        column for column in REQUIRED_INVENTORY_COLUMNS if column not in inventory_df.columns
    ]
    missing_lineage = [
        column for column in REQUIRED_LINEAGE_COLUMNS if column not in lineage_df.columns
    ]
    if missing_modeling:
        errors.append(f"Missing modeling columns: {missing_modeling}")
    if missing_inventory:
        errors.append(f"Missing inventory columns: {missing_inventory}")
    if missing_lineage:
        errors.append(f"Missing lineage columns: {missing_lineage}")
    if errors:
        return Phase3CValidationResult(False, errors)

    if modeling_df.empty:
        errors.append("Unified modeling dataset is empty")
    if expected_rows is not None and len(modeling_df) != expected_rows:
        errors.append(f"Unified modeling dataset must have {expected_rows} rows")
    if modeling_df.duplicated(["target_fiscal_year", "target_fiscal_quarter"]).any():
        errors.append("Each target fiscal quarter must be unique")

    target_like = {
        "actual_revenue",
        "guidance_midpoint",
        "guidance_high",
        "guidance_beat_amount",
        "guidance_beat_pct",
        "beat_guidance_midpoint",
        "beat_guidance_high",
    }
    leaked = sorted(set(candidate_features) & target_like)
    if leaked:
        errors.append(f"Target or realized guidance fields may not be candidate features: {leaked}")

    guidance_midpoint = pd.to_numeric(modeling_df["guidance_midpoint"], errors="coerce")
    actual_revenue = pd.to_numeric(modeling_df["actual_revenue"], errors="coerce")
    beat_amount = pd.to_numeric(modeling_df["guidance_beat_amount"], errors="coerce")
    beat_pct = pd.to_numeric(modeling_df["guidance_beat_pct"], errors="coerce")
    if not (beat_amount.round(9) == (actual_revenue - guidance_midpoint).round(9)).all():
        errors.append("guidance_beat_amount does not equal actual_revenue - guidance_midpoint")
    if not (beat_pct.round(9) == ((actual_revenue - guidance_midpoint) / guidance_midpoint).round(9)).all():
        errors.append("guidance_beat_pct does not match guidance beat percentage")

    included = _is_included(lineage_df["included"])
    dated = lineage_df[
        included
        & (lineage_df["published_at"].astype(str).str.strip() != "")
    ].copy()
    if not dated.empty:
        published = pd.to_datetime(dated["published_at"], utc=True, errors="coerce")
        forecast = pd.to_datetime(dated["forecast_as_of_date"], utc=True, errors="coerce")
        if (published.isna() | forecast.isna() | (published > forecast)).any():
            errors.append("Included lineage contains data published after forecast_as_of_date")

    invalid_status = set(inventory_df["eligibility_status"]) - VALID_ELIGIBILITY_STATUSES
    if invalid_status:
        errors.append(f"Unexpected eligibility_status values: {sorted(invalid_status)}")

    low_coverage = inventory_df[pd.to_numeric(inventory_df["non_null_count"]) < 6]
    bad_low = low_coverage[
        low_coverage["eligibility_status"] != "insufficient_coverage"
    ]
    if not bad_low.empty:
        errors.append("Features with coverage below 6/12 must be insufficient_coverage")

    constant_primary = inventory_df[
        (inventory_df["constant_or_near_constant"].astype(str).str.lower() == "true")
        & (inventory_df["eligibility_status"] == "eligible_primary")
    ]
    if not constant_primary.empty:
        errors.append("Constant or near-constant features cannot be eligible_primary")

    incomplete_primary = inventory_df[
        (inventory_df["lineage_complete"].astype(str).str.lower() != "true")
        & (inventory_df["eligibility_status"] == "eligible_primary")
    ]
    if not incomplete_primary.empty:
        errors.append("Features with incomplete lineage cannot be eligible_primary")

    leakage_not_excluded = inventory_df[
        (inventory_df["potential_leakage"].astype(str).str.lower() == "true")
        & (inventory_df["eligibility_status"] != "excluded")
    ]
    if not leakage_not_excluded.empty:
        errors.append("Potential leakage features must be excluded")

    included_lineage = lineage_df[included]
    for feature in candidate_features:
        if feature not in modeling_df.columns:
            continue
        non_null_rows = modeling_df[modeling_df[feature].notna()]
        if non_null_rows.empty:
            continue
        lineage_keys = _target_keys(
            included_lineage[included_lineage["feature_name"] == feature]
        )
        feature_keys = _target_keys(non_null_rows)
        missing_keys = feature_keys - lineage_keys
        if missing_keys:
            errors.append(f"Feature {feature} has non-null rows without included lineage")

    return Phase3CValidationResult(not errors, errors)


def assert_valid_phase3c_outputs(
    *,
    modeling_df: pd.DataFrame,
    inventory_df: pd.DataFrame,
    lineage_df: pd.DataFrame,
    candidate_features: list[str],
    expected_rows: int | None = None,
) -> None:
    result = validate_phase3c_outputs(
        modeling_df=modeling_df,
        inventory_df=inventory_df,
        lineage_df=lineage_df,
        candidate_features=candidate_features,
        expected_rows=expected_rows,
    )
    if not result.is_valid:
        raise ValueError("; ".join(result.errors))
