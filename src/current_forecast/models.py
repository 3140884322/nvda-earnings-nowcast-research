"""Validated schemas for v1.1 current-quarter forecast research."""

from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .money import (
    AMOUNT_QUANTUM,
    CANONICAL_CURRENCY,
    CANONICAL_UNIT,
    canonical_decimal_string,
    normalize_revenue_to_usd_billions,
    quantize_amount,
)


class AvailabilityPrecision(StrEnum):
    EXACT_TIME = "exact_time"
    DATE_ONLY = "date_only"


class EvidenceStrength(StrEnum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INSUFFICIENT = "insufficient"


class ExpectationsGapClassification(StrEnum):
    ABOVE_CONSENSUS = "above_consensus"
    NEAR_CONSENSUS = "near_consensus"
    BELOW_CONSENSUS = "below_consensus"
    CONSENSUS_UNAVAILABLE = "consensus_unavailable"
    EVIDENCE_INSUFFICIENT = "evidence_insufficient"


def normalize_utc(value: datetime, *, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware")
    return value.astimezone(timezone.utc)


def isoformat_utc(value: datetime) -> str:
    return normalize_utc(value, field_name="datetime").isoformat().replace("+00:00", "Z")


class CurrentQuarterForecastInput(BaseModel):
    """Raw user inputs. Monetary values retain their submitted unit here."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    target_fiscal_year: int = Field(ge=2000, le=2200)
    target_fiscal_quarter: str = Field(pattern=r"^Q[1-4]$")
    forecast_as_of_at: datetime

    guidance_low: Decimal
    guidance_high: Decimal
    guidance_midpoint: Decimal | None = None
    guidance_currency: Literal["USD"] = CANONICAL_CURRENCY
    guidance_unit: Literal["USD", "USD_millions", "USD_billions"] = CANONICAL_UNIT
    guidance_published_at: datetime
    guidance_availability_precision: AvailabilityPrecision
    guidance_source_url: str | None = None
    guidance_source: str | None = None

    consensus_revenue: Decimal | None = None
    consensus_eps: Decimal | None = None
    consensus_observed_at: datetime | None = None
    consensus_source: str | None = None
    consensus_availability_precision: AvailabilityPrecision | None = None
    analyst_low: Decimal | None = None
    analyst_high: Decimal | None = None
    consensus_unit: Literal["USD", "USD_millions", "USD_billions"] = CANONICAL_UNIT

    notes: str | None = None

    @field_validator("forecast_as_of_at", "guidance_published_at", mode="after")
    @classmethod
    def _required_times_are_utc(cls, value: datetime, info: Any) -> datetime:
        return normalize_utc(value, field_name=info.field_name)

    @field_validator("consensus_observed_at", mode="after")
    @classmethod
    def _optional_time_is_utc(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        return normalize_utc(value, field_name="consensus_observed_at")

    @field_validator("guidance_source_url", "guidance_source", "consensus_source")
    @classmethod
    def _blank_strings_are_missing(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.strip():
            raise ValueError("source fields cannot be blank")
        return value.strip()

    @model_validator(mode="after")
    def _validate_dependencies_and_ranges(self) -> "CurrentQuarterForecastInput":
        if self.guidance_source_url is None and self.guidance_source is None:
            raise ValueError("guidance_source_url or guidance_source is required")

        low = normalize_revenue_to_usd_billions(self.guidance_low, self.guidance_unit)
        high = normalize_revenue_to_usd_billions(self.guidance_high, self.guidance_unit)
        if low <= 0 or high <= 0:
            raise ValueError("guidance values must be positive")
        if low > high:
            raise ValueError("guidance_low cannot exceed guidance_high")
        calculated_midpoint = quantize_amount((low + high) / Decimal("2"))
        if self.guidance_midpoint is not None:
            submitted_midpoint = normalize_revenue_to_usd_billions(
                self.guidance_midpoint, self.guidance_unit
            )
            if submitted_midpoint != calculated_midpoint:
                raise ValueError(
                    "guidance_midpoint disagrees with (guidance_low + guidance_high) / 2"
                )

        consensus_dependency_values = (
            self.consensus_revenue,
            self.consensus_observed_at,
            self.consensus_source,
            self.consensus_availability_precision,
        )
        consensus_supplied = any(value is not None for value in consensus_dependency_values)
        related_consensus_supplied = any(
            value is not None
            for value in (self.consensus_eps, self.analyst_low, self.analyst_high)
        )
        if consensus_supplied or related_consensus_supplied:
            if not all(value is not None for value in consensus_dependency_values):
                raise ValueError(
                    "consensus_revenue, consensus_observed_at, consensus_source, and "
                    "consensus_availability_precision must be supplied together"
                )
            normalized_consensus = normalize_revenue_to_usd_billions(
                self.consensus_revenue, self.consensus_unit
            )
            if normalized_consensus <= 0:
                raise ValueError("consensus_revenue must be positive")

        if self.analyst_low is not None and self.analyst_high is not None:
            normalized_analyst_low = normalize_revenue_to_usd_billions(
                self.analyst_low, self.consensus_unit
            )
            normalized_analyst_high = normalize_revenue_to_usd_billions(
                self.analyst_high, self.consensus_unit
            )
            if normalized_analyst_low > normalized_analyst_high:
                raise ValueError("analyst_low cannot exceed analyst_high")
        return self

    def normalized(self) -> "NormalizedCurrentQuarterForecastInput":
        low = normalize_revenue_to_usd_billions(self.guidance_low, self.guidance_unit)
        high = normalize_revenue_to_usd_billions(self.guidance_high, self.guidance_unit)
        midpoint = quantize_amount((low + high) / Decimal("2"))
        consensus = (
            normalize_revenue_to_usd_billions(self.consensus_revenue, self.consensus_unit)
            if self.consensus_revenue is not None
            else None
        )
        analyst_low = (
            normalize_revenue_to_usd_billions(self.analyst_low, self.consensus_unit)
            if self.analyst_low is not None
            else None
        )
        analyst_high = (
            normalize_revenue_to_usd_billions(self.analyst_high, self.consensus_unit)
            if self.analyst_high is not None
            else None
        )
        return NormalizedCurrentQuarterForecastInput(
            target_fiscal_year=self.target_fiscal_year,
            target_fiscal_quarter=self.target_fiscal_quarter,
            forecast_as_of_at=self.forecast_as_of_at,
            forecast_as_of_date=self.forecast_as_of_at.date(),
            guidance_low=low,
            guidance_midpoint=midpoint,
            guidance_high=high,
            guidance_published_at=self.guidance_published_at,
            guidance_availability_precision=self.guidance_availability_precision,
            guidance_source_url=self.guidance_source_url,
            guidance_source=self.guidance_source,
            consensus_revenue=consensus,
            consensus_eps=self.consensus_eps,
            consensus_observed_at=self.consensus_observed_at,
            consensus_source=self.consensus_source,
            consensus_availability_precision=self.consensus_availability_precision,
            analyst_low=analyst_low,
            analyst_high=analyst_high,
        )


class NormalizedCurrentQuarterForecastInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_fiscal_year: int
    target_fiscal_quarter: str
    forecast_as_of_at: datetime
    forecast_as_of_date: date
    guidance_low: Decimal
    guidance_midpoint: Decimal
    guidance_high: Decimal
    guidance_currency: Literal["USD"] = CANONICAL_CURRENCY
    guidance_unit: Literal["USD_billions"] = CANONICAL_UNIT
    guidance_published_at: datetime
    guidance_availability_precision: AvailabilityPrecision
    guidance_source_url: str | None
    guidance_source: str | None
    consensus_revenue: Decimal | None
    consensus_eps: Decimal | None
    consensus_observed_at: datetime | None
    consensus_source: str | None
    consensus_availability_precision: AvailabilityPrecision | None
    analyst_low: Decimal | None
    analyst_high: Decimal | None


class AsOfValidationResult(BaseModel):
    is_valid: bool
    violations: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class HistoricalBeatResult(BaseModel):
    status: Literal["available", "insufficient_history", "as_of_validation_failed"]
    historical_beat_pct_used: Decimal | None = None
    point_forecast: Decimal | None = None
    history_quarters_used: int = 0
    history_quarter_list: list[str] = Field(default_factory=list)
    history_actual_available_at: dict[str, datetime] = Field(default_factory=dict)
    history_availability_precision: dict[str, AvailabilityPrecision] = Field(
        default_factory=dict
    )
    excluded_history_quarters: dict[str, str] = Field(default_factory=dict)


class ExpectationsGapResult(BaseModel):
    classification: ExpectationsGapClassification
    reference_forecast: Decimal | None = None
    consensus_revenue: Decimal | None = None
    amount_gap: Decimal | None = None
    percentage_gap: Decimal | None = None


class CodeSnapshotHash(BaseModel):
    algorithm: Literal["sha256"] = "sha256"
    value: str
    included_paths: list[str]


class GitCommitInfo(BaseModel):
    status: Literal["available", "unavailable"]
    value: str | None = None

    @model_validator(mode="after")
    def _value_matches_status(self) -> "GitCommitInfo":
        if self.status == "available":
            if self.value is None or len(self.value) != 40:
                raise ValueError("available git commit must contain a 40-character hash")
        elif self.value is not None:
            raise ValueError("unavailable git commit value must be null")
        return self


class LockedForecastInputPayload(BaseModel):
    raw_input: CurrentQuarterForecastInput
    normalized_input: NormalizedCurrentQuarterForecastInput


class GuidanceLineage(BaseModel):
    source_url: str | None = None
    source: str | None = None
    published_at: datetime
    availability_precision: AvailabilityPrecision


class ConsensusLineage(BaseModel):
    status: Literal["available", "unavailable"]
    source: str | None = None
    observed_at: datetime | None = None
    availability_precision: AvailabilityPrecision | None = None

    @model_validator(mode="after")
    def _validate_consensus_group(self) -> "ConsensusLineage":
        values = (self.source, self.observed_at, self.availability_precision)
        if self.status == "available" and not all(value is not None for value in values):
            raise ValueError("available consensus lineage requires source and observation time")
        if self.status == "unavailable" and any(value is not None for value in values):
            raise ValueError("unavailable consensus lineage cannot contain observation fields")
        return self


class HistoricalActualLineage(BaseModel):
    fiscal_quarter: str = Field(pattern=r"^FY\d{4} Q[1-4]$")
    actual_available_at: datetime
    availability_precision: AvailabilityPrecision


class HistoricalBeatParameters(BaseModel):
    aggregation: Literal["simple_expanding_mean"]
    min_history_quarters: int = Field(ge=1)
    history_quarters_used: int = Field(ge=0)


class LockedForecastLineage(BaseModel):
    guidance: GuidanceLineage
    consensus: ConsensusLineage
    forecast_as_of_at: datetime
    included_historical_actuals: list[HistoricalActualLineage]
    excluded_historical_quarters: dict[str, str]
    as_of_validation: AsOfValidationResult
    historical_beat_parameters: HistoricalBeatParameters
    currency: Literal["USD"] = "USD"
    unit: Literal["USD_billions"] = "USD_billions"
    code_snapshot_hash: CodeSnapshotHash


class LockedForecastManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    forecast_id: str
    fiscal_quarter: str = Field(pattern=r"^FY\d{4}_Q[1-4]$")
    project_version: str
    schema_version: str
    created_at: datetime
    forecast_as_of_at: datetime
    model_name: str
    model_version: str
    historical_sample_count: int = Field(ge=0)
    included_historical_quarters: list[str]
    evidence_strength: EvidenceStrength
    as_of_validation_status: Literal["valid", "invalid"]
    consensus_status: Literal["available", "unavailable"]
    code_snapshot_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    code_snapshot_files: list[str]
    git_commit: GitCommitInfo
    supersedes: str | None = None
    content_hashes: dict[str, str]
    manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @field_validator("forecast_id", "supersedes")
    @classmethod
    def _valid_uuid4(cls, value: str | None) -> str | None:
        if value is None:
            return None
        parsed = UUID(value)
        if parsed.version != 4 or str(parsed) != value:
            raise ValueError("forecast references must be canonical UUID4 values")
        return value

    @field_validator("content_hashes")
    @classmethod
    def _content_hash_contract(cls, value: dict[str, str]) -> dict[str, str]:
        expected = {"input.json", "forecast.json", "lineage.json"}
        if set(value) != expected:
            raise ValueError(f"content_hashes must contain exactly {sorted(expected)}")
        if any(len(item) != 64 or any(ch not in "0123456789abcdef" for ch in item) for item in value.values()):
            raise ValueError("content hashes must be lowercase SHA-256 values")
        return value

    @field_validator("code_snapshot_files")
    @classmethod
    def _snapshot_files_are_relative(cls, value: list[str]) -> list[str]:
        for item in value:
            path = Path(item)
            if path.is_absolute() or ".." in path.parts or item.startswith("data/"):
                raise ValueError("code snapshot files must be safe project-relative code paths")
        return value


class LockedForecastVerificationReport(BaseModel):
    package_name: str
    is_trusted: bool
    status: Literal[
        "valid",
        "missing_file",
        "content_hash_mismatch",
        "manifest_hash_mismatch",
        "schema_invalid",
        "unsafe_path",
        "supersedes_invalid",
        "code_snapshot_unverifiable",
    ]
    issues: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    unexpected_files: list[str] = Field(default_factory=list)


class LockedForecastSummary(BaseModel):
    forecast_id: str
    fiscal_quarter: str
    created_at: datetime
    package_path: Path
    supersedes: str | None = None
    superseded_by: list[str] = Field(default_factory=list)
    verification: LockedForecastVerificationReport


class LockedForecastPackage(BaseModel):
    package_path: Path
    input_payload: LockedForecastInputPayload
    forecast: "CurrentQuarterForecastResult"
    lineage: LockedForecastLineage
    manifest: LockedForecastManifest
    superseded_by: list[str] = Field(default_factory=list)
    verification: LockedForecastVerificationReport


class CurrentQuarterForecastResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    forecast_version: str
    generated_at: datetime
    raw_input: CurrentQuarterForecastInput
    normalized_input: NormalizedCurrentQuarterForecastInput
    as_of_validation: AsOfValidationResult
    midpoint_forecast: Decimal | None
    historical_beat: HistoricalBeatResult
    expectations_gap: ExpectationsGapResult
    evidence_strength: EvidenceStrength
    confidence_basis: list[str]
    evidence_strength_disclaimer: str
    warnings: list[str] = Field(default_factory=list)
    ridge_exploratory_status: Literal["not_implemented_phase1"] = "not_implemented_phase1"
    code_snapshot_hash: CodeSnapshotHash
    git_commit: dict[str, str | None] = Field(
        default_factory=lambda: {"status": "unavailable", "value": None}
    )

    def canonical_dict(self) -> dict[str, Any]:
        """Return lock-ready primitives with UTC timestamps and Decimal strings."""

        def convert(value: Any, field_name: str = "") -> Any:
            if isinstance(value, datetime):
                return isoformat_utc(value)
            if isinstance(value, date):
                return value.isoformat()
            if isinstance(value, Decimal):
                return canonical_decimal_string(
                    value,
                    percentage="pct" in field_name or "percentage" in field_name,
                )
            if isinstance(value, BaseModel):
                return {
                    key: convert(item, key)
                    for key, item in value.__dict__.items()
                }
            if isinstance(value, dict):
                return {str(key): convert(item, str(key)) for key, item in value.items()}
            if isinstance(value, list):
                return [convert(item, field_name) for item in value]
            if isinstance(value, StrEnum):
                return value.value
            return value

        return convert(self)


LockedForecastPackage.model_rebuild()
