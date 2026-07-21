"""As-of-safe lineage selection for the Phase 5A dashboard."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


MODEL_FEATURES = {
    "Guidance Midpoint Baseline": ["guidance_midpoint"],
    "Historical Guidance Beat Baseline": ["guidance_midpoint"],
    "Ridge Model A": ["msft_azure_growth_reported"],
    "Ridge Model B": ["amzn_aws_growth"],
    "Ridge Model C": ["msft_azure_growth_reported", "amzn_aws_growth"],
}


DISPLAY_COLUMNS = [
    "forecast_as_of_date",
    "company",
    "source_period",
    "published_at",
    "exact_source_text",
    "source_document",
    "source_snapshot",
    "included",
    "exclusion_reason",
]


def as_of_safe_lineage(lineage: pd.DataFrame) -> pd.DataFrame:
    required = {"published_at", "forecast_as_of_date"}
    missing = required - set(lineage.columns)
    if missing:
        raise ValueError(f"Lineage is missing as-of fields: {sorted(missing)}")
    published = pd.to_datetime(lineage["published_at"], utc=True, errors="coerce")
    forecast = pd.to_datetime(lineage["forecast_as_of_date"], utc=True, errors="coerce")
    return lineage[published.notna() & forecast.notna() & (published <= forecast)].copy()


def features_for_model(model_name: str) -> list[str]:
    if model_name not in MODEL_FEATURES:
        raise ValueError(f"Unknown point model: {model_name}")
    return MODEL_FEATURES[model_name].copy()


def safe_source_reference(value: object) -> str:
    """Return a project-relative display label without exposing a local path."""

    if value is None or pd.isna(value):
        return ""
    raw = str(value).strip()
    path = Path(raw)
    if not raw:
        return ""
    if path.is_absolute() or ".." in path.parts:
        return path.name
    return path.as_posix()


def validate_safe_snapshot_references(lineage: pd.DataFrame) -> None:
    if "source_snapshot" not in lineage.columns:
        raise ValueError("Lineage is missing source_snapshot")
    unsafe = []
    for raw in lineage["source_snapshot"].dropna().astype(str):
        path = Path(raw)
        if path.is_absolute() or ".." in path.parts:
            unsafe.append(raw)
    if unsafe:
        raise ValueError("Lineage contains an unsafe local snapshot reference")


def query_lineage(
    lineage: pd.DataFrame,
    *,
    target_fiscal_year: int,
    target_fiscal_quarter: str,
    feature_name: str,
) -> pd.DataFrame:
    safe = as_of_safe_lineage(lineage)
    result = safe[
        (pd.to_numeric(safe["target_fiscal_year"], errors="coerce") == int(target_fiscal_year))
        & (safe["target_fiscal_quarter"] == target_fiscal_quarter)
        & (safe["feature_name"] == feature_name)
    ].copy()
    result["included"] = result["included"].astype(str).str.lower().map(
        {"true": True, "false": False}
    )
    sort_columns = [column for column in ["included", "published_at"] if column in result]
    if sort_columns:
        result = result.sort_values(sort_columns, ascending=[False, False])
    if "source_snapshot" in result.columns:
        result["source_snapshot"] = result["source_snapshot"].map(safe_source_reference)
    return result.reset_index(drop=True)
