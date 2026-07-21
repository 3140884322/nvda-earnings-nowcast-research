"""Validation rules for NVIDIA guidance-vs-actual rows."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


REQUIRED_COLUMNS = [
    "target_fiscal_year",
    "target_fiscal_quarter",
    "target_period_end",
    "guidance_published_at",
    "guidance_raw_text",
    "guidance_source_url",
    "guidance_source_snapshot",
    "actual_revenue",
    "actual_ir_published_at",
    "actual_ir_source_url",
    "actual_ir_source_document",
    "actual_ir_source_snapshot",
    "actual_sec_filed_at",
    "actual_available_at",
    "actual_available_source",
    "actual_source_url",
    "actual_source_snapshot",
    "data_status",
]


@dataclass(frozen=True)
class ValidationResult:
    is_valid: bool
    errors: list[str]


def validate_guidance_actuals(df: pd.DataFrame) -> ValidationResult:
    errors: list[str] = []
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing_columns:
        errors.append(f"Missing required columns: {missing_columns}")
        return ValidationResult(False, errors)

    if df.empty:
        errors.append("Dataset is empty")
        return ValidationResult(False, errors)

    duplicated = df.duplicated(["target_fiscal_year", "target_fiscal_quarter"])
    if duplicated.any():
        errors.append("Each target fiscal quarter must be unique")

    for column in [
        "guidance_raw_text",
        "guidance_source_url",
        "guidance_source_snapshot",
        "actual_ir_source_url",
        "actual_ir_source_document",
        "actual_ir_source_snapshot",
        "actual_source_url",
        "actual_source_snapshot",
    ]:
        if df[column].isna().any() or (df[column].astype(str).str.strip() == "").any():
            errors.append(f"Missing required source/text field: {column}")

    guidance_dates = pd.to_datetime(df["guidance_published_at"], utc=True)
    actual_ir_dates = pd.to_datetime(df["actual_ir_published_at"], utc=True)
    actual_sec_dates = pd.to_datetime(df["actual_sec_filed_at"], utc=True)
    actual_available_dates = pd.to_datetime(df["actual_available_at"], utc=True)
    if (actual_available_dates <= guidance_dates).any():
        errors.append(
            "actual_available_at must be after guidance_published_at for the same target quarter"
        )

    expected_available_dates = pd.concat(
        [actual_ir_dates, actual_sec_dates], axis=1
    ).min(axis=1)
    if not (actual_available_dates == expected_available_dates).all():
        errors.append("actual_available_at must equal the earlier of IR publication and SEC filing")

    expected_sources = [
        "nvidia_ir" if ir <= sec else "sec"
        for ir, sec in zip(actual_ir_dates, actual_sec_dates)
    ]
    if df["actual_available_source"].tolist() != expected_sources:
        errors.append("actual_available_source must identify the earliest official source")

    if (df["data_status"] == "test").any():
        errors.append("Dataset contains fictional test rows")

    invalid_statuses = set(df["data_status"]) - {"validated", "unavailable", "conflict"}
    if invalid_statuses:
        errors.append(f"Unexpected data_status values: {sorted(invalid_statuses)}")

    return ValidationResult(not errors, errors)


def assert_valid_guidance_actuals(df: pd.DataFrame) -> None:
    result = validate_guidance_actuals(df)
    if not result.is_valid:
        raise ValueError("; ".join(result.errors))
