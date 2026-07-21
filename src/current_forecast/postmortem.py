"""Post-earnings evaluation of an already locked revenue forecast."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from enum import StrEnum
from hashlib import sha256
from pathlib import Path
import re
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .locked_store import (
    canonical_json_bytes,
    get_locked_forecast,
)
from .models import (
    AvailabilityPrecision,
    CodeSnapshotHash,
    EvidenceStrength,
    GitCommitInfo,
    LockedForecastPackage,
    isoformat_utc,
    normalize_utc,
)
from .money import (
    CANONICAL_CURRENCY,
    CANONICAL_UNIT,
    canonical_decimal_string,
    normalize_revenue_to_usd_billions,
    quantize_amount,
    quantize_percentage,
    to_decimal,
)
from .service import (
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    calculate_code_snapshot_hash,
    load_current_forecast_config,
)


FORMULA_VERSION = "postmortem_revenue_error_v1"
FISCAL_QUARTER_PATTERN = re.compile(r"^FY(?P<year>\d{4})[ _](?P<quarter>Q[1-4])$")


class PostmortemValidationError(ValueError):
    """Raised when an actual result cannot be evaluated safely."""


class RevenueResultClassification(StrEnum):
    VERY_CLOSE = "very_close"
    CLOSE = "close"
    MODERATE_ERROR = "moderate_error"
    LARGE_ERROR = "large_error"


def canonical_fiscal_quarter(value: str) -> str:
    match = FISCAL_QUARTER_PATTERN.fullmatch(value.strip())
    if match is None:
        raise ValueError("fiscal_quarter must match FY#### Q# or FY####_Q#")
    return f"FY{match.group('year')}_{match.group('quarter')}"


class PostEarningsActualInput(BaseModel):
    """Raw official actual input before canonical USD-billions normalization."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    fiscal_quarter: str
    actual_revenue: Decimal
    actual_revenue_currency: Literal["USD"] = CANONICAL_CURRENCY
    actual_revenue_unit: Literal["USD", "USD_millions", "USD_billions"] = (
        CANONICAL_UNIT
    )
    actual_eps: Decimal | None = None
    actual_published_at: datetime
    actual_availability_precision: AvailabilityPrecision
    actual_source: str
    actual_source_url: str | None = None

    next_quarter_guidance_low: Decimal | None = None
    next_quarter_guidance_high: Decimal | None = None
    next_quarter_guidance_currency: Literal["USD"] = CANONICAL_CURRENCY
    next_quarter_guidance_unit: Literal[
        "USD", "USD_millions", "USD_billions"
    ] | None = None
    next_quarter_guidance_published_at: datetime | None = None
    next_quarter_guidance_source: str | None = None
    notes: str | None = None

    @field_validator("fiscal_quarter", mode="after")
    @classmethod
    def _canonical_quarter(cls, value: str) -> str:
        return canonical_fiscal_quarter(value)

    @field_validator("actual_published_at", mode="after")
    @classmethod
    def _actual_time_is_utc(cls, value: datetime) -> datetime:
        return normalize_utc(value, field_name="actual_published_at")

    @field_validator("next_quarter_guidance_published_at", mode="after")
    @classmethod
    def _optional_guidance_time_is_utc(
        cls, value: datetime | None
    ) -> datetime | None:
        if value is None:
            return None
        return normalize_utc(value, field_name="next_quarter_guidance_published_at")

    @field_validator(
        "actual_source",
        "actual_source_url",
        "next_quarter_guidance_source",
        "notes",
    )
    @classmethod
    def _nonblank_optional_text(cls, value: str | None, info: Any) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError(f"{info.field_name} cannot be blank")
        return stripped

    @field_validator("actual_eps", mode="after")
    @classmethod
    def _finite_eps(cls, value: Decimal | None) -> Decimal | None:
        if value is None:
            return None
        return to_decimal(value, field_name="actual_eps")

    @model_validator(mode="after")
    def _validate_amounts_and_dependencies(self) -> "PostEarningsActualInput":
        actual = normalize_revenue_to_usd_billions(
            self.actual_revenue, self.actual_revenue_unit
        )
        if actual <= 0:
            raise ValueError("actual_revenue must be positive")

        guidance_fields = (
            self.next_quarter_guidance_low,
            self.next_quarter_guidance_high,
            self.next_quarter_guidance_unit,
            self.next_quarter_guidance_published_at,
            self.next_quarter_guidance_source,
        )
        if any(value is not None for value in guidance_fields):
            if not all(value is not None for value in guidance_fields):
                raise ValueError(
                    "next-quarter guidance low, high, unit, published_at, and source "
                    "must be supplied together"
                )
            low = normalize_revenue_to_usd_billions(
                self.next_quarter_guidance_low, self.next_quarter_guidance_unit
            )
            high = normalize_revenue_to_usd_billions(
                self.next_quarter_guidance_high, self.next_quarter_guidance_unit
            )
            if low <= 0 or high <= 0:
                raise ValueError("next-quarter guidance values must be positive")
            if low > high:
                raise ValueError(
                    "next_quarter_guidance_low cannot exceed guidance_high"
                )
        return self

    def normalized(self) -> "NormalizedPostEarningsActualInput":
        next_low = (
            normalize_revenue_to_usd_billions(
                self.next_quarter_guidance_low, self.next_quarter_guidance_unit
            )
            if self.next_quarter_guidance_low is not None
            else None
        )
        next_high = (
            normalize_revenue_to_usd_billions(
                self.next_quarter_guidance_high, self.next_quarter_guidance_unit
            )
            if self.next_quarter_guidance_high is not None
            else None
        )
        return NormalizedPostEarningsActualInput(
            fiscal_quarter=self.fiscal_quarter,
            actual_revenue=normalize_revenue_to_usd_billions(
                self.actual_revenue, self.actual_revenue_unit
            ),
            actual_eps=self.actual_eps,
            actual_published_at=self.actual_published_at,
            actual_availability_precision=self.actual_availability_precision,
            actual_source=self.actual_source,
            actual_source_url=self.actual_source_url,
            next_quarter_guidance_low=next_low,
            next_quarter_guidance_high=next_high,
            next_quarter_guidance_published_at=(
                self.next_quarter_guidance_published_at
            ),
            next_quarter_guidance_source=self.next_quarter_guidance_source,
        )


class NormalizedPostEarningsActualInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fiscal_quarter: str = Field(pattern=r"^FY\d{4}_Q[1-4]$")
    actual_revenue: Decimal
    actual_revenue_currency: Literal["USD"] = CANONICAL_CURRENCY
    actual_revenue_unit: Literal["USD_billions"] = CANONICAL_UNIT
    actual_eps: Decimal | None = None
    actual_published_at: datetime
    actual_availability_precision: AvailabilityPrecision
    actual_source: str
    actual_source_url: str | None = None
    next_quarter_guidance_low: Decimal | None = None
    next_quarter_guidance_high: Decimal | None = None
    next_quarter_guidance_currency: Literal["USD"] = CANONICAL_CURRENCY
    next_quarter_guidance_unit: Literal["USD_billions"] = CANONICAL_UNIT
    next_quarter_guidance_published_at: datetime | None = None
    next_quarter_guidance_source: str | None = None


class PostmortemActualInputPayload(BaseModel):
    raw_input: PostEarningsActualInput
    normalized_input: NormalizedPostEarningsActualInput


class PostmortemEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    forecast_id: str
    fiscal_quarter: str
    source_forecast_manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    model_name: str
    forecast_as_of_at: datetime
    locked_forecast_revenue: Decimal
    guidance_midpoint: Decimal
    consensus_revenue: Decimal | None
    actual_revenue: Decimal
    actual_published_at: datetime

    forecast_signed_error: Decimal
    absolute_error: Decimal
    absolute_percentage_error: Decimal
    guidance_midpoint_signed_error: Decimal
    guidance_midpoint_absolute_error: Decimal
    forecast_improvement_vs_guidance: Decimal
    consensus_signed_error: Decimal | None
    consensus_absolute_error: Decimal | None
    forecast_improvement_vs_consensus: Decimal | None

    predicted_above_guidance: bool
    actual_above_guidance: bool
    guidance_direction_correct: bool
    predicted_above_consensus: bool | None
    actual_above_consensus: bool | None
    consensus_direction_correct: bool | None
    consensus_status: Literal["available", "unavailable"]

    result_classification: RevenueResultClassification
    evidence_strength_at_forecast: EvidenceStrength
    formula_version: str = FORMULA_VERSION
    classification_rule_version: str
    code_snapshot_hash: CodeSnapshotHash


class PostmortemLineage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    forecast_id: str
    source_forecast_manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    locked_forecast_as_of_at: datetime
    locked_forecast_created_at: datetime
    locked_model_name: str
    locked_model_version: str
    guidance_source_url: str | None
    guidance_source: str | None
    guidance_published_at: datetime
    consensus_status: Literal["available", "unavailable"]
    consensus_source: str | None
    consensus_observed_at: datetime | None
    actual_source: str
    actual_source_url: str | None
    actual_published_at: datetime
    actual_availability_precision: AvailabilityPrecision
    actual_original_unit: str
    actual_normalized_currency: Literal["USD"] = "USD"
    actual_normalized_unit: Literal["USD_billions"] = "USD_billions"
    locked_forecast_revenue: Decimal
    actual_revenue: Decimal
    formula_version: str
    classification_rule_version: str
    code_snapshot_hash: CodeSnapshotHash
    git_commit: GitCommitInfo


class PostmortemManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    postmortem_id: str
    forecast_id: str
    fiscal_quarter: str = Field(pattern=r"^FY\d{4}_Q[1-4]$")
    source_forecast_manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    project_version: str
    schema_version: str
    created_at: datetime
    actual_published_at: datetime
    actual_source: str
    forecast_as_of_at: datetime
    model_name: str
    absolute_error: Decimal
    absolute_percentage_error: Decimal
    result_classification: RevenueResultClassification
    guidance_direction_correct: bool
    consensus_direction_correct: bool | None
    forecast_improvement_vs_guidance: Decimal
    forecast_improvement_vs_consensus: Decimal | None
    code_snapshot_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    code_snapshot_files: list[str]
    git_commit: GitCommitInfo
    supersedes: str | None = None
    content_hashes: dict[str, str]
    manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @field_validator("postmortem_id", "forecast_id", "supersedes")
    @classmethod
    def _canonical_uuid4(cls, value: str | None, info: Any) -> str | None:
        if value is None:
            return None
        parsed = UUID(value)
        if parsed.version != 4 or str(parsed) != value:
            raise ValueError(f"{info.field_name} must be a canonical UUID4")
        return value

    @field_validator("content_hashes")
    @classmethod
    def _content_hash_contract(cls, value: dict[str, str]) -> dict[str, str]:
        expected = {"actual_input.json", "evaluation.json", "lineage.json"}
        if set(value) != expected:
            raise ValueError("postmortem content hashes have unexpected files")
        if any(not re.fullmatch(r"[0-9a-f]{64}", item) for item in value.values()):
            raise ValueError("postmortem content hashes must be lowercase SHA-256")
        return value


class PostmortemVerificationReport(BaseModel):
    package_name: str
    is_trusted: bool
    status: Literal[
        "valid",
        "missing_file",
        "content_hash_mismatch",
        "manifest_hash_mismatch",
        "schema_invalid",
        "source_forecast_invalid",
        "source_forecast_manifest_mismatch",
        "unexpected_file_warning",
        "supersedes_invalid",
        "unsafe_path",
        "code_snapshot_unverifiable",
    ]
    issues: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    unexpected_files: list[str] = Field(default_factory=list)


class PostmortemSummary(BaseModel):
    postmortem_id: str
    forecast_id: str
    fiscal_quarter: str
    created_at: datetime
    package_path: Path
    supersedes: str | None = None
    superseded_by: list[str] = Field(default_factory=list)
    verification: PostmortemVerificationReport


class PostmortemPackage(BaseModel):
    package_path: Path
    actual_input_payload: PostmortemActualInputPayload
    evaluation: PostmortemEvaluation
    lineage: PostmortemLineage
    manifest: PostmortemManifest
    superseded_by: list[str] = Field(default_factory=list)
    verification: PostmortemVerificationReport


@dataclass(frozen=True)
class PostmortemPreview:
    source_forecast: LockedForecastPackage
    actual_input: PostEarningsActualInput
    evaluation: PostmortemEvaluation
    preview_hash: str
    code_snapshot_hash: CodeSnapshotHash


def _classification_config(config: dict[str, Any]) -> tuple[Decimal, Decimal, Decimal]:
    thresholds = config["postmortem"]["classification_thresholds_pct"]
    values = tuple(to_decimal(thresholds[key]) for key in ("very_close", "close", "moderate"))
    if not (Decimal("0") < values[0] < values[1] < values[2]):
        raise PostmortemValidationError("Postmortem classification thresholds are invalid")
    return values


def classify_revenue_error(
    absolute_percentage_error: Decimal,
    *,
    thresholds: tuple[Decimal, Decimal, Decimal],
) -> RevenueResultClassification:
    very_close, close, moderate = thresholds
    if absolute_percentage_error <= very_close:
        return RevenueResultClassification.VERY_CLOSE
    if absolute_percentage_error <= close:
        return RevenueResultClassification.CLOSE
    if absolute_percentage_error <= moderate:
        return RevenueResultClassification.MODERATE_ERROR
    return RevenueResultClassification.LARGE_ERROR


def validate_actual_against_locked_forecast(
    actual: NormalizedPostEarningsActualInput,
    source_forecast: LockedForecastPackage,
) -> None:
    manifest = source_forecast.manifest
    if not source_forecast.verification.is_trusted:
        raise PostmortemValidationError("Locked forecast integrity verification failed")
    if actual.fiscal_quarter != manifest.fiscal_quarter:
        raise PostmortemValidationError("Actual fiscal quarter does not match locked forecast")
    forecast_at = manifest.forecast_as_of_at.astimezone(timezone.utc)
    actual_at = actual.actual_published_at.astimezone(timezone.utc)
    if actual.actual_availability_precision == AvailabilityPrecision.DATE_ONLY:
        if actual_at.date() <= forecast_at.date():
            raise PostmortemValidationError(
                "Date-only actual must be published on a later UTC date"
            )
    elif actual_at <= forecast_at:
        raise PostmortemValidationError(
            "Actual publication time must be later than forecast as-of"
        )


def postmortem_preview_hash(
    *,
    actual_input: PostEarningsActualInput,
    source_forecast_manifest_hash: str,
    code_snapshot_hash: str,
) -> str:
    payload = {
        "actual_input": actual_input,
        "normalized_actual_input": actual_input.normalized(),
        "source_forecast_manifest_hash": source_forecast_manifest_hash,
        "code_snapshot_hash": code_snapshot_hash,
    }
    return sha256(canonical_json_bytes(payload)).hexdigest()


def calculate_postmortem_evaluation(
    *,
    actual_input: PostEarningsActualInput,
    source_forecast: LockedForecastPackage,
    code_snapshot_hash: CodeSnapshotHash,
    config: dict[str, Any],
) -> PostmortemEvaluation:
    """Evaluate stored forecast numbers without rerunning any forecast model."""

    normalized = actual_input.normalized()
    validate_actual_against_locked_forecast(normalized, source_forecast)
    forecast_value = source_forecast.forecast.historical_beat.point_forecast
    if forecast_value is None:
        raise PostmortemValidationError("Locked Historical Beat forecast is unavailable")
    midpoint = source_forecast.forecast.normalized_input.guidance_midpoint
    consensus = source_forecast.forecast.normalized_input.consensus_revenue
    actual = normalized.actual_revenue

    signed_error = quantize_amount(forecast_value - actual)
    absolute_error = quantize_amount(abs(signed_error))
    ape = quantize_percentage((absolute_error / actual) * Decimal("100"))
    guidance_signed = quantize_amount(midpoint - actual)
    guidance_absolute = quantize_amount(abs(guidance_signed))
    improvement_guidance = quantize_amount(guidance_absolute - absolute_error)

    consensus_signed = (
        quantize_amount(consensus - actual) if consensus is not None else None
    )
    consensus_absolute = (
        quantize_amount(abs(consensus_signed)) if consensus_signed is not None else None
    )
    improvement_consensus = (
        quantize_amount(consensus_absolute - absolute_error)
        if consensus_absolute is not None
        else None
    )
    predicted_above_consensus = (
        forecast_value > consensus if consensus is not None else None
    )
    actual_above_consensus = actual > consensus if consensus is not None else None
    return PostmortemEvaluation(
        forecast_id=source_forecast.manifest.forecast_id,
        fiscal_quarter=source_forecast.manifest.fiscal_quarter,
        source_forecast_manifest_hash=source_forecast.manifest.manifest_hash,
        model_name=source_forecast.manifest.model_name,
        forecast_as_of_at=source_forecast.manifest.forecast_as_of_at,
        locked_forecast_revenue=quantize_amount(forecast_value),
        guidance_midpoint=quantize_amount(midpoint),
        consensus_revenue=quantize_amount(consensus) if consensus is not None else None,
        actual_revenue=actual,
        actual_published_at=normalized.actual_published_at,
        forecast_signed_error=signed_error,
        absolute_error=absolute_error,
        absolute_percentage_error=ape,
        guidance_midpoint_signed_error=guidance_signed,
        guidance_midpoint_absolute_error=guidance_absolute,
        forecast_improvement_vs_guidance=improvement_guidance,
        consensus_signed_error=consensus_signed,
        consensus_absolute_error=consensus_absolute,
        forecast_improvement_vs_consensus=improvement_consensus,
        predicted_above_guidance=forecast_value > midpoint,
        actual_above_guidance=actual > midpoint,
        guidance_direction_correct=(forecast_value > midpoint) == (actual > midpoint),
        predicted_above_consensus=predicted_above_consensus,
        actual_above_consensus=actual_above_consensus,
        consensus_direction_correct=(
            predicted_above_consensus == actual_above_consensus
            if consensus is not None
            else None
        ),
        consensus_status="available" if consensus is not None else "unavailable",
        result_classification=classify_revenue_error(
            ape, thresholds=_classification_config(config)
        ),
        evidence_strength_at_forecast=source_forecast.manifest.evidence_strength,
        classification_rule_version=str(
            config["postmortem"]["classification_rule_version"]
        ),
        code_snapshot_hash=code_snapshot_hash,
    )


def build_postmortem_preview(
    *,
    forecast_id: str,
    actual_input: PostEarningsActualInput,
    locked_storage_root: Path,
    project_root: Path = PROJECT_ROOT,
    config_path: Path = DEFAULT_CONFIG_PATH,
    expected_source_forecast_manifest_hash: str | None = None,
) -> PostmortemPreview:
    source = get_locked_forecast(
        forecast_id,
        storage_root=locked_storage_root,
        project_root=project_root,
        strict=True,
    )
    if not isinstance(source, LockedForecastPackage):
        raise PostmortemValidationError("Locked forecast did not pass strict verification")
    if (
        expected_source_forecast_manifest_hash is not None
        and source.manifest.manifest_hash != expected_source_forecast_manifest_hash
    ):
        raise PostmortemValidationError("Source forecast manifest hash mismatch")
    config = load_current_forecast_config(config_path)
    code_paths = config["postmortem"]["code_snapshot_paths"]
    code_hash = calculate_code_snapshot_hash(
        project_root=project_root,
        included_paths=code_paths,
    )
    evaluation = calculate_postmortem_evaluation(
        actual_input=actual_input,
        source_forecast=source,
        code_snapshot_hash=code_hash,
        config=config,
    )
    return PostmortemPreview(
        source_forecast=source,
        actual_input=actual_input,
        evaluation=evaluation,
        preview_hash=postmortem_preview_hash(
            actual_input=actual_input,
            source_forecast_manifest_hash=source.manifest.manifest_hash,
            code_snapshot_hash=code_hash.value,
        ),
        code_snapshot_hash=code_hash,
    )


def preview_is_stale(
    preview: PostmortemPreview,
    *,
    actual_input: PostEarningsActualInput,
    selected_forecast_id: str,
    project_root: Path = PROJECT_ROOT,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> bool:
    if selected_forecast_id != preview.source_forecast.manifest.forecast_id:
        return True
    config = load_current_forecast_config(config_path)
    current_code = calculate_code_snapshot_hash(
        project_root=project_root,
        included_paths=config["postmortem"]["code_snapshot_paths"],
    )
    current_hash = postmortem_preview_hash(
        actual_input=actual_input,
        source_forecast_manifest_hash=preview.source_forecast.manifest.manifest_hash,
        code_snapshot_hash=current_code.value,
    )
    return current_hash != preview.preview_hash


def build_postmortem_lineage(
    *,
    preview: PostmortemPreview,
    git_commit: GitCommitInfo,
) -> PostmortemLineage:
    source = preview.source_forecast
    normalized = preview.actual_input.normalized()
    forecast_input = source.forecast.normalized_input
    return PostmortemLineage(
        forecast_id=source.manifest.forecast_id,
        source_forecast_manifest_hash=source.manifest.manifest_hash,
        locked_forecast_as_of_at=source.manifest.forecast_as_of_at,
        locked_forecast_created_at=source.manifest.created_at,
        locked_model_name=source.manifest.model_name,
        locked_model_version=source.manifest.model_version,
        guidance_source_url=forecast_input.guidance_source_url,
        guidance_source=forecast_input.guidance_source,
        guidance_published_at=forecast_input.guidance_published_at,
        consensus_status=preview.evaluation.consensus_status,
        consensus_source=forecast_input.consensus_source,
        consensus_observed_at=forecast_input.consensus_observed_at,
        actual_source=normalized.actual_source,
        actual_source_url=normalized.actual_source_url,
        actual_published_at=normalized.actual_published_at,
        actual_availability_precision=normalized.actual_availability_precision,
        actual_original_unit=preview.actual_input.actual_revenue_unit,
        locked_forecast_revenue=preview.evaluation.locked_forecast_revenue,
        actual_revenue=normalized.actual_revenue,
        formula_version=preview.evaluation.formula_version,
        classification_rule_version=preview.evaluation.classification_rule_version,
        code_snapshot_hash=preview.code_snapshot_hash,
        git_commit=git_commit,
    )


def canonical_postmortem_dict(value: BaseModel) -> dict[str, Any]:
    """Return UI-safe canonical primitives for deterministic comparisons."""

    def convert(item: Any, field_name: str = "") -> Any:
        if isinstance(item, datetime):
            return isoformat_utc(item)
        if isinstance(item, Decimal):
            return canonical_decimal_string(
                item, percentage="pct" in field_name or "percentage" in field_name
            )
        if isinstance(item, BaseModel):
            return {key: convert(val, key) for key, val in item.__dict__.items()}
        if isinstance(item, dict):
            return {str(key): convert(val, str(key)) for key, val in item.items()}
        if isinstance(item, list):
            return [convert(val, field_name) for val in item]
        if isinstance(item, StrEnum):
            return item.value
        return item

    return convert(value)


PostmortemPackage.model_rebuild()
