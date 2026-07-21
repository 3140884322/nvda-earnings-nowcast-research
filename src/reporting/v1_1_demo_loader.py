"""Strict, read-only loader for the explicitly synthetic v1.1 demo bundle."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.current_forecast.locked_store import canonical_json_bytes
from src.current_forecast.models import EvidenceStrength, ExpectationsGapClassification
from src.current_forecast.money import quantize_amount, quantize_percentage
from src.current_forecast.postmortem import RevenueResultClassification


DEMO_FILES = ("synthetic_current_forecast.json", "synthetic_postmortem.json")
EXPECTED_BUNDLE_FILES = frozenset((*DEMO_FILES, "manifest.json"))


class SyntheticDemoError(ValueError):
    """Raised when the read-only synthetic bundle is missing or inconsistent."""


class SyntheticCurrentForecastView(BaseModel):
    model_config = ConfigDict(extra="forbid")

    record_type: Literal["synthetic_current_forecast"]
    schema_version: str
    is_synthetic: Literal[True]
    demo_forecast_reference: str
    display_period: str
    forecast_as_of_at: datetime
    guidance_low: Decimal
    guidance_midpoint: Decimal
    guidance_high: Decimal
    historical_beat_pct: Decimal
    historical_beat_forecast: Decimal
    consensus_revenue: Decimal
    expectations_gap_amount: Decimal
    expectations_gap_percentage: Decimal
    expectations_gap_classification: ExpectationsGapClassification
    evidence_strength: EvidenceStrength
    historical_sample_count: int = Field(ge=0)
    as_of_validation_status: Literal["illustrative_passed"]
    code_snapshot_hash_status: Literal["synthetic_example_only"]
    currency: Literal["USD"]
    unit: Literal["USD_billions"]
    disclaimer: str

    @model_validator(mode="after")
    def _validate_illustrative_math(self) -> "SyntheticCurrentForecastView":
        midpoint = quantize_amount((self.guidance_low + self.guidance_high) / Decimal("2"))
        expected_forecast = quantize_amount(
            midpoint * (Decimal("1") + self.historical_beat_pct)
        )
        expected_gap = quantize_amount(expected_forecast - self.consensus_revenue)
        expected_gap_pct = quantize_percentage(
            expected_gap / self.consensus_revenue * Decimal("100")
        )
        if self.guidance_midpoint != midpoint:
            raise ValueError("Synthetic guidance midpoint is inconsistent")
        if self.historical_beat_forecast != expected_forecast:
            raise ValueError("Synthetic Historical Beat forecast is inconsistent")
        if self.expectations_gap_amount != expected_gap:
            raise ValueError("Synthetic Expectations Gap amount is inconsistent")
        if self.expectations_gap_percentage != expected_gap_pct:
            raise ValueError("Synthetic Expectations Gap percentage is inconsistent")
        return self


class SyntheticPostmortemView(BaseModel):
    model_config = ConfigDict(extra="forbid")

    record_type: Literal["synthetic_postmortem"]
    schema_version: str
    is_synthetic: Literal[True]
    source_forecast_is_synthetic: Literal[True]
    source_forecast_reference: str
    display_period: str
    locked_forecast_revenue: Decimal
    actual_revenue: Decimal
    forecast_signed_error: Decimal
    absolute_error: Decimal
    absolute_percentage_error: Decimal
    guidance_midpoint: Decimal
    guidance_midpoint_signed_error: Decimal
    guidance_midpoint_absolute_error: Decimal
    forecast_improvement_vs_guidance: Decimal
    consensus_revenue: Decimal
    consensus_signed_error: Decimal
    consensus_absolute_error: Decimal
    forecast_improvement_vs_consensus: Decimal
    predicted_above_guidance: bool
    actual_above_guidance: bool
    guidance_direction_correct: bool
    predicted_above_consensus: bool
    actual_above_consensus: bool
    consensus_direction_correct: bool
    result_classification: RevenueResultClassification
    currency: Literal["USD"]
    unit: Literal["USD_billions"]
    disclaimer: str

    @model_validator(mode="after")
    def _validate_illustrative_math(self) -> "SyntheticPostmortemView":
        signed = quantize_amount(self.locked_forecast_revenue - self.actual_revenue)
        absolute = quantize_amount(abs(signed))
        ape = quantize_percentage(absolute / self.actual_revenue * Decimal("100"))
        guidance_signed = quantize_amount(self.guidance_midpoint - self.actual_revenue)
        guidance_absolute = quantize_amount(abs(guidance_signed))
        consensus_signed = quantize_amount(self.consensus_revenue - self.actual_revenue)
        consensus_absolute = quantize_amount(abs(consensus_signed))
        checks = {
            "forecast_signed_error": self.forecast_signed_error == signed,
            "absolute_error": self.absolute_error == absolute,
            "absolute_percentage_error": self.absolute_percentage_error == ape,
            "guidance_midpoint_signed_error": (
                self.guidance_midpoint_signed_error == guidance_signed
            ),
            "guidance_midpoint_absolute_error": (
                self.guidance_midpoint_absolute_error == guidance_absolute
            ),
            "forecast_improvement_vs_guidance": (
                self.forecast_improvement_vs_guidance
                == quantize_amount(guidance_absolute - absolute)
            ),
            "consensus_signed_error": self.consensus_signed_error == consensus_signed,
            "consensus_absolute_error": (
                self.consensus_absolute_error == consensus_absolute
            ),
            "forecast_improvement_vs_consensus": (
                self.forecast_improvement_vs_consensus
                == quantize_amount(consensus_absolute - absolute)
            ),
            "guidance_direction_correct": (
                self.guidance_direction_correct
                == (
                    (self.locked_forecast_revenue > self.guidance_midpoint)
                    == (self.actual_revenue > self.guidance_midpoint)
                )
            ),
            "consensus_direction_correct": (
                self.consensus_direction_correct
                == (
                    (self.locked_forecast_revenue > self.consensus_revenue)
                    == (self.actual_revenue > self.consensus_revenue)
                )
            ),
        }
        failed = [name for name, passed in checks.items() if not passed]
        if failed:
            raise ValueError(f"Synthetic Postmortem math is inconsistent: {failed}")
        return self


class SyntheticDemoManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    record_type: Literal["synthetic_demo_bundle"]
    schema_version: str
    demo_version: str
    created_at: datetime
    is_synthetic: Literal[True]
    files: list[str]
    content_hashes: dict[str, str]
    manifest_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    disclaimer: str

    @model_validator(mode="after")
    def _validate_file_contract(self) -> "SyntheticDemoManifest":
        if self.files != list(DEMO_FILES):
            raise ValueError("Synthetic demo manifest has unexpected file order")
        if set(self.content_hashes) != set(DEMO_FILES):
            raise ValueError("Synthetic demo manifest has unexpected content hashes")
        if any(len(value) != 64 for value in self.content_hashes.values()):
            raise ValueError("Synthetic demo content hashes must be SHA-256")
        return self


class SyntheticDemoBundle(BaseModel):
    current_forecast: SyntheticCurrentForecastView
    postmortem: SyntheticPostmortemView
    manifest: SyntheticDemoManifest


def _read_canonical_json(path: Path) -> dict:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SyntheticDemoError(f"Synthetic demo file is unreadable: {path.name}") from exc
    if canonical_json_bytes(raw) != path.read_bytes():
        raise SyntheticDemoError(f"Synthetic demo file is not canonical JSON: {path.name}")
    return raw


def load_synthetic_demo_bundle(
    *,
    project_root: Path | None = None,
    demo_root: Path | None = None,
) -> SyntheticDemoBundle:
    """Load only the fixed synthetic bundle; never inspect private forecast stores."""

    if demo_root is None:
        if project_root is None:
            raise SyntheticDemoError("project_root is required when demo_root is omitted")
        root = Path(project_root) / "data/demo/v1_1"
    else:
        root = Path(demo_root)
    if not root.is_dir() or root.is_symlink():
        raise SyntheticDemoError("Synthetic demo bundle directory is unavailable or unsafe")
    present = {item.name for item in root.iterdir()}
    if present != EXPECTED_BUNDLE_FILES:
        raise SyntheticDemoError("Synthetic demo bundle file set is incomplete")
    if any((root / filename).is_symlink() for filename in EXPECTED_BUNDLE_FILES):
        raise SyntheticDemoError("Synthetic demo bundle cannot contain symbolic links")

    manifest_raw = _read_canonical_json(root / "manifest.json")
    manifest = SyntheticDemoManifest.model_validate(manifest_raw)
    manifest_preimage = dict(manifest_raw)
    supplied_hash = manifest_preimage.pop("manifest_hash")
    expected_manifest_hash = sha256(canonical_json_bytes(manifest_preimage)).hexdigest()
    if supplied_hash != expected_manifest_hash:
        raise SyntheticDemoError("Synthetic demo manifest hash mismatch")
    payloads: dict[str, dict] = {}
    for filename in DEMO_FILES:
        path = root / filename
        content = path.read_bytes()
        if sha256(content).hexdigest() != manifest.content_hashes[filename]:
            raise SyntheticDemoError(f"Synthetic demo content hash mismatch: {filename}")
        payloads[filename] = _read_canonical_json(path)
    current = SyntheticCurrentForecastView.model_validate(
        payloads["synthetic_current_forecast.json"]
    )
    postmortem = SyntheticPostmortemView.model_validate(
        payloads["synthetic_postmortem.json"]
    )
    if postmortem.source_forecast_reference != current.demo_forecast_reference:
        raise SyntheticDemoError("Synthetic Postmortem does not reference Synthetic Forecast")
    return SyntheticDemoBundle(
        current_forecast=current,
        postmortem=postmortem,
        manifest=manifest,
    )
