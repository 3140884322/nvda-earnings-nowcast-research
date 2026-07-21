"""Phase 1 current-quarter forecast orchestration with strict as-of controls."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from hashlib import sha256
from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd
import yaml

from src.models.historical_guidance_beat_baseline import (
    calculate_historical_guidance_beat,
)

from .confidence import (
    EVIDENCE_STRENGTH_DISCLAIMER,
    EvidenceStrengthThresholds,
    determine_evidence_strength,
)
from .expectations_gap import calculate_expectations_gap
from .models import (
    AsOfValidationResult,
    AvailabilityPrecision,
    CodeSnapshotHash,
    CurrentQuarterForecastInput,
    CurrentQuarterForecastResult,
    HistoricalBeatResult,
)
from .money import quantize_amount, quantize_percentage, to_decimal


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "current_forecast.yaml"


def load_current_forecast_config(path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("current_forecast.yaml must contain a mapping")
    return config


def source_is_available(
    *,
    source_available_at: datetime,
    forecast_as_of_at: datetime,
    availability_precision: AvailabilityPrecision,
) -> bool:
    """Apply v1.1 exact-time or conservative date-only availability rules."""

    if source_available_at.tzinfo is None or source_available_at.utcoffset() is None:
        raise ValueError("source_available_at must be timezone-aware")
    if forecast_as_of_at.tzinfo is None or forecast_as_of_at.utcoffset() is None:
        raise ValueError("forecast_as_of_at must be timezone-aware")
    source_utc = source_available_at.astimezone(timezone.utc)
    forecast_utc = forecast_as_of_at.astimezone(timezone.utc)
    if availability_precision == AvailabilityPrecision.EXACT_TIME:
        return source_utc <= forecast_utc
    return source_utc.date() < forecast_utc.date()


def validate_current_input_as_of(
    current_input: CurrentQuarterForecastInput,
) -> AsOfValidationResult:
    normalized = current_input.normalized()
    violations: list[str] = []
    warnings: list[str] = []
    if not source_is_available(
        source_available_at=normalized.guidance_published_at,
        forecast_as_of_at=normalized.forecast_as_of_at,
        availability_precision=normalized.guidance_availability_precision,
    ):
        violations.append("guidance_not_available_as_of_forecast")
    if normalized.consensus_revenue is not None:
        if not source_is_available(
            source_available_at=normalized.consensus_observed_at,
            forecast_as_of_at=normalized.forecast_as_of_at,
            availability_precision=normalized.consensus_availability_precision,
        ):
            violations.append("consensus_not_available_as_of_forecast")
        if (
            normalized.analyst_low is not None
            and normalized.consensus_revenue < normalized.analyst_low
        ) or (
            normalized.analyst_high is not None
            and normalized.consensus_revenue > normalized.analyst_high
        ):
            warnings.append("consensus_outside_analyst_range")
    return AsOfValidationResult(
        is_valid=not violations,
        violations=violations,
        warnings=warnings,
    )


def _quarter_order(fiscal_year: int, fiscal_quarter: str) -> int:
    if fiscal_quarter not in {"Q1", "Q2", "Q3", "Q4"}:
        raise ValueError(f"Invalid fiscal quarter: {fiscal_quarter}")
    return fiscal_year * 4 + int(fiscal_quarter[1]) - 1


def _quarter_label(fiscal_year: int, fiscal_quarter: str) -> str:
    return f"FY{fiscal_year} {fiscal_quarter}"


def _coerce_aware_datetime(value: Any, *, field_name: str) -> datetime:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        raise ValueError(f"{field_name} must be timezone-aware")
    return timestamp.to_pydatetime().astimezone(timezone.utc)


def _historical_beat_for_current_quarter(
    history_df: pd.DataFrame,
    *,
    current_input: CurrentQuarterForecastInput,
    min_history_quarters: int,
    as_of_valid: bool,
) -> HistoricalBeatResult:
    normalized = current_input.normalized()
    required = {
        "target_fiscal_year",
        "target_fiscal_quarter",
        "guidance_midpoint",
        "actual_revenue",
        "actual_available_at",
        "data_status",
    }
    missing = sorted(required - set(history_df.columns))
    if missing:
        raise ValueError(f"Historical data missing required columns: {missing}")

    target_order = _quarter_order(
        normalized.target_fiscal_year, normalized.target_fiscal_quarter
    )
    candidates: list[
        tuple[int, str, Decimal, Decimal, datetime, AvailabilityPrecision]
    ] = []
    excluded: dict[str, str] = {}
    for row in history_df.to_dict(orient="records"):
        fiscal_year = int(row["target_fiscal_year"])
        fiscal_quarter = str(row["target_fiscal_quarter"])
        label = _quarter_label(fiscal_year, fiscal_quarter)
        row_order = _quarter_order(fiscal_year, fiscal_quarter)
        if row_order >= target_order:
            excluded[label] = (
                "target_quarter_excluded" if row_order == target_order else "future_quarter_excluded"
            )
            continue
        if str(row["data_status"]).strip().lower() != "validated":
            excluded[label] = "data_status_not_validated"
            continue
        if pd.isna(row["guidance_midpoint"]) or pd.isna(row["actual_revenue"]):
            excluded[label] = "required_value_missing"
            continue
        actual_available_at = _coerce_aware_datetime(
            row["actual_available_at"], field_name="actual_available_at"
        )
        precision_value = row.get("actual_availability_precision", "date_only")
        precision = AvailabilityPrecision(str(precision_value))
        if not source_is_available(
            source_available_at=actual_available_at,
            forecast_as_of_at=normalized.forecast_as_of_at,
            availability_precision=precision,
        ):
            excluded[label] = "actual_not_available_as_of_forecast"
            continue
        candidates.append(
            (
                row_order,
                label,
                to_decimal(row["guidance_midpoint"], field_name="guidance_midpoint"),
                to_decimal(row["actual_revenue"], field_name="actual_revenue"),
                actual_available_at,
                precision,
            )
        )

    candidates.sort(key=lambda item: item[0])
    history_labels = [item[1] for item in candidates]
    history_count = len(candidates)
    if not as_of_valid:
        return HistoricalBeatResult(
            status="as_of_validation_failed",
            history_quarters_used=history_count,
            history_quarter_list=history_labels,
            history_actual_available_at={item[1]: item[4] for item in candidates},
            history_availability_precision={item[1]: item[5] for item in candidates},
            excluded_history_quarters=excluded,
        )
    if history_count < min_history_quarters:
        return HistoricalBeatResult(
            status="insufficient_history",
            history_quarters_used=history_count,
            history_quarter_list=history_labels,
            history_actual_available_at={item[1]: item[4] for item in candidates},
            history_availability_precision={item[1]: item[5] for item in candidates},
            excluded_history_quarters=excluded,
        )

    calculation = calculate_historical_guidance_beat(
        historical_guidance_midpoints=[item[2] for item in candidates],
        historical_actual_revenues=[item[3] for item in candidates],
        target_guidance_midpoint=normalized.guidance_midpoint,
    )
    return HistoricalBeatResult(
        status="available",
        historical_beat_pct_used=quantize_percentage(
            calculation.historical_beat_pct
        ),
        point_forecast=quantize_amount(calculation.point_forecast),
        history_quarters_used=history_count,
        history_quarter_list=history_labels,
        history_actual_available_at={item[1]: item[4] for item in candidates},
        history_availability_precision={item[1]: item[5] for item in candidates},
        excluded_history_quarters=excluded,
    )


def calculate_code_snapshot_hash(
    *,
    project_root: Path,
    included_paths: list[str],
) -> CodeSnapshotHash:
    """Hash sorted ``relative_path + NUL + file_bytes`` sequences with SHA-256."""

    normalized_paths: list[str] = []
    digest = sha256()
    for raw_path in sorted(included_paths):
        relative = PurePosixPath(raw_path)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Code snapshot paths must be project-relative")
        normalized = relative.as_posix()
        file_path = project_root.joinpath(*relative.parts)
        if not file_path.is_file():
            raise FileNotFoundError(f"Code snapshot file missing: {normalized}")
        digest.update(normalized.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_path.read_bytes())
        normalized_paths.append(normalized)
    if not normalized_paths:
        raise ValueError("Code snapshot must include at least one file")
    return CodeSnapshotHash(value=digest.hexdigest(), included_paths=normalized_paths)


def build_current_quarter_forecast(
    *,
    current_input: CurrentQuarterForecastInput,
    historical_quarters: pd.DataFrame,
    generated_at: datetime | None = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
    project_root: Path = PROJECT_ROOT,
) -> CurrentQuarterForecastResult:
    """Build the Phase 1 baseline-only current-quarter forecast result."""

    config = load_current_forecast_config(config_path)
    normalized = current_input.normalized()
    as_of_validation = validate_current_input_as_of(current_input)
    thresholds_config = config["evidence_strength"]
    thresholds = EvidenceStrengthThresholds(
        high_min_history=int(thresholds_config["high_min_history"]),
        medium_min_history=int(thresholds_config["medium_min_history"]),
        low_min_history=int(thresholds_config["low_min_history"]),
    )
    historical_beat = _historical_beat_for_current_quarter(
        historical_quarters,
        current_input=current_input,
        min_history_quarters=int(config["historical_beat"]["min_history_quarters"]),
        as_of_valid=as_of_validation.is_valid,
    )
    midpoint_forecast = (
        normalized.guidance_midpoint if as_of_validation.is_valid else None
    )
    reference_forecast = (
        historical_beat.point_forecast
        if historical_beat.status == "available"
        else midpoint_forecast
    )
    consensus_for_gap = (
        normalized.consensus_revenue if as_of_validation.is_valid else None
    )
    gap = calculate_expectations_gap(
        reference_forecast=reference_forecast,
        consensus_revenue=consensus_for_gap,
        near_consensus_relative_threshold=Decimal(
            str(config["expectations_gap"]["near_consensus_relative_threshold"])
        ),
    )
    evidence_strength = determine_evidence_strength(
        history_count=historical_beat.history_quarters_used,
        as_of_valid=as_of_validation.is_valid,
        required_data_complete=midpoint_forecast is not None,
        thresholds=thresholds,
    )
    snapshot_hash = calculate_code_snapshot_hash(
        project_root=project_root,
        included_paths=list(config["code_snapshot"]["included_paths"]),
    )
    generated = generated_at or datetime.now(timezone.utc)
    if generated.tzinfo is None or generated.utcoffset() is None:
        raise ValueError("generated_at must be timezone-aware")
    generated = generated.astimezone(timezone.utc)

    return CurrentQuarterForecastResult(
        forecast_version=str(config["forecast_version"]),
        generated_at=generated,
        raw_input=current_input,
        normalized_input=normalized,
        as_of_validation=as_of_validation,
        midpoint_forecast=midpoint_forecast,
        historical_beat=historical_beat,
        expectations_gap=gap,
        evidence_strength=evidence_strength,
        confidence_basis=list(thresholds_config["basis"]),
        evidence_strength_disclaimer=EVIDENCE_STRENGTH_DISCLAIMER,
        warnings=as_of_validation.warnings,
        code_snapshot_hash=snapshot_hash,
    )
