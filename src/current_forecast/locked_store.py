"""Append-only, non-overwriting, tamper-evident forecast package storage."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from datetime import date, datetime, timezone
from decimal import Decimal
from enum import Enum
from hashlib import sha256
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import subprocess
import tempfile
from typing import Any
from uuid import UUID, uuid4

import fcntl

import pandas as pd
from pydantic import BaseModel, ValidationError

from .models import (
    AvailabilityPrecision,
    ConsensusLineage,
    CurrentQuarterForecastInput,
    CurrentQuarterForecastResult,
    EvidenceStrength,
    GitCommitInfo,
    GuidanceLineage,
    HistoricalActualLineage,
    HistoricalBeatParameters,
    LockedForecastInputPayload,
    LockedForecastLineage,
    LockedForecastManifest,
    LockedForecastPackage,
    LockedForecastSummary,
    LockedForecastVerificationReport,
    isoformat_utc,
)
from .money import canonical_decimal_string
from .service import (
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    build_current_quarter_forecast,
    calculate_code_snapshot_hash,
    load_current_forecast_config,
)


CONTENT_FILES = ("input.json", "forecast.json", "lineage.json")
EXPECTED_FILES = frozenset((*CONTENT_FILES, "manifest.json"))
FISCAL_QUARTER_PATTERN = re.compile(r"^FY(?P<year>\d{4})[ _](?P<quarter>Q[1-4])$")
PACKAGE_PATTERN = re.compile(
    r"^(?P<timestamp>\d{8}T\d{12}Z)_"
    r"(?P<forecast_id>[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-"
    r"[89ab][0-9a-f]{3}-[0-9a-f]{12})$"
)
EMAIL_PATTERN = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
FORBIDDEN_KEY_PARTS = ("password", "secret", "token", "sec_user_agent")


class LockedForecastError(RuntimeError):
    """Base error for locked forecast operations."""


class LockedForecastPreconditionError(LockedForecastError):
    """Raised before storage when a forecast is not eligible to lock."""


class LockedForecastIntegrityError(LockedForecastError):
    """Raised when strict verification encounters an untrusted package."""

    def __init__(self, report: LockedForecastVerificationReport):
        self.report = report
        super().__init__(f"Locked forecast integrity verification failed: {report.status}")


def _canonical_value(value: Any, *, field_name: str = "") -> Any:
    if isinstance(value, BaseModel):
        return {
            key: _canonical_value(item, field_name=key)
            for key, item in value.__dict__.items()
        }
    if isinstance(value, Mapping):
        return {
            str(key): _canonical_value(item, field_name=str(key))
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_canonical_value(item, field_name=field_name) for item in value]
    if isinstance(value, datetime):
        return isoformat_utc(value)
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Decimal):
        is_percentage = "pct" in field_name or "percentage" in field_name
        return canonical_decimal_string(value, percentage=is_percentage)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Canonical JSON cannot contain NaN or Infinity")
    if isinstance(value, Path):
        raise ValueError("Canonical locked JSON cannot contain filesystem paths")
    return value


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize stable UTF-8 JSON with one trailing LF byte."""

    canonical = _canonical_value(value)
    text = json.dumps(
        canonical,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    return (text + "\n").encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return sha256(value).hexdigest()


def _manifest_hash(manifest_without_hash: Mapping[str, Any]) -> str:
    return _sha256_bytes(canonical_json_bytes(manifest_without_hash))


def normalize_fiscal_quarter_directory(fiscal_quarter: str) -> str:
    """Convert a validated fiscal-quarter label to one safe path component."""

    match = FISCAL_QUARTER_PATTERN.fullmatch(fiscal_quarter)
    if match is None:
        raise ValueError("Fiscal quarter must match 'FY#### Q#' or 'FY####_Q#'")
    return f"FY{match.group('year')}_{match.group('quarter')}"


def _is_single_safe_component(value: str) -> bool:
    return (
        bool(value)
        and value not in {".", ".."}
        and "/" not in value
        and "\\" not in value
        and not Path(value).is_absolute()
        and not PureWindowsPath(value).is_absolute()
    )


def safe_path_under_root(storage_root: Path, *components: str) -> Path:
    """Build a path below storage_root while rejecting traversal and symlinks."""

    root = Path(storage_root)
    if root.exists() and root.is_symlink():
        raise LockedForecastPreconditionError("Storage root cannot be a symbolic link")
    if not all(_is_single_safe_component(component) for component in components):
        raise LockedForecastPreconditionError("Unsafe storage path component")
    resolved_root = root.resolve(strict=False)
    candidate = root.joinpath(*components)
    current = root
    for component in components:
        current = current / component
        if current.exists() and current.is_symlink():
            raise LockedForecastPreconditionError("Symbolic-link path escape rejected")
    try:
        candidate.resolve(strict=False).relative_to(resolved_root)
    except ValueError as exc:
        raise LockedForecastPreconditionError("Target path escapes storage root") from exc
    return candidate


def _assert_safe_package_values(value: Any, *, key_path: str = "root") -> None:
    if isinstance(value, BaseModel):
        _assert_safe_package_values(value.__dict__, key_path=key_path)
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            normalized_key = str(key).lower()
            if any(part in normalized_key for part in FORBIDDEN_KEY_PARTS):
                raise LockedForecastPreconditionError(
                    f"Sensitive field is not permitted in locked packages: {key_path}.{key}"
                )
            _assert_safe_package_values(item, key_path=f"{key_path}.{key}")
        return
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for position, item in enumerate(value):
            _assert_safe_package_values(item, key_path=f"{key_path}[{position}]")
        return
    if isinstance(value, Path):
        raise LockedForecastPreconditionError("Filesystem paths cannot enter locked JSON")
    if isinstance(value, str):
        if value.startswith("/") or PureWindowsPath(value).is_absolute():
            raise LockedForecastPreconditionError(
                f"Local absolute path is not permitted at {key_path}"
            )
        if "SEC_USER_AGENT" in value or EMAIL_PATTERN.search(value):
            raise LockedForecastPreconditionError(
                f"Environment or personal contact value is not permitted at {key_path}"
            )


def _parse_uuid4(value: str) -> str:
    try:
        parsed = UUID(value)
    except ValueError as exc:
        raise LockedForecastPreconditionError("forecast_id must be a canonical UUID4") from exc
    if parsed.version != 4 or str(parsed) != value:
        raise LockedForecastPreconditionError("forecast_id must be a canonical UUID4")
    return value


def _package_name(created_at: datetime, forecast_id: str) -> str:
    if created_at.tzinfo is None or created_at.utcoffset() is None:
        raise LockedForecastPreconditionError("created_at must be timezone-aware")
    utc_created = created_at.astimezone(timezone.utc)
    return f"{utc_created.strftime('%Y%m%dT%H%M%S%fZ')}_{forecast_id}"


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@contextmanager
def _exclusive_quarter_write_lock(quarter_path: Path):
    """Serialize the final existence check and rename across local processes."""

    lock_path = quarter_path / ".locked_store.write.lock"
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def _write_bytes_exclusive(path: Path, content: bytes) -> None:
    with path.open("xb") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def detect_git_commit(
    *, project_root: Path, included_paths: Sequence[str]
) -> GitCommitInfo:
    """Return a commit only when every snapshot file is represented by HEAD."""

    try:
        root_result = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
            timeout=3,
        )
        commit_result = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
            timeout=3,
        )
        git_root = Path(root_result.stdout.strip()).resolve()
        commit = commit_result.stdout.strip().lower()
        if not re.fullmatch(r"[0-9a-f]{40}", commit):
            return GitCommitInfo(status="unavailable", value=None)
        tracked_paths = [
            str((project_root / PurePosixPath(item)).resolve().relative_to(git_root))
            for item in included_paths
        ]
        for tracked_path in tracked_paths:
            subprocess.run(
                ["git", "ls-files", "--error-unmatch", "--", tracked_path],
                cwd=git_root,
                check=True,
                capture_output=True,
                text=True,
                timeout=3,
            )
    except (OSError, subprocess.SubprocessError, ValueError):
        return GitCommitInfo(status="unavailable", value=None)
    return GitCommitInfo(status="available", value=commit)


def _build_lineage(
    *,
    result: CurrentQuarterForecastResult,
    min_history_quarters: int,
) -> LockedForecastLineage:
    normalized = result.normalized_input
    consensus = (
        ConsensusLineage(
            status="available",
            source=normalized.consensus_source,
            observed_at=normalized.consensus_observed_at,
            availability_precision=normalized.consensus_availability_precision,
        )
        if normalized.consensus_revenue is not None
        else ConsensusLineage(status="unavailable")
    )
    historical_actuals = [
        HistoricalActualLineage(
            fiscal_quarter=quarter,
            actual_available_at=result.historical_beat.history_actual_available_at[quarter],
            availability_precision=result.historical_beat.history_availability_precision[
                quarter
            ],
        )
        for quarter in result.historical_beat.history_quarter_list
    ]
    return LockedForecastLineage(
        guidance=GuidanceLineage(
            source_url=normalized.guidance_source_url,
            source=normalized.guidance_source,
            published_at=normalized.guidance_published_at,
            availability_precision=normalized.guidance_availability_precision,
        ),
        consensus=consensus,
        forecast_as_of_at=normalized.forecast_as_of_at,
        included_historical_actuals=historical_actuals,
        excluded_historical_quarters=result.historical_beat.excluded_history_quarters,
        as_of_validation=result.as_of_validation,
        historical_beat_parameters=HistoricalBeatParameters(
            aggregation="simple_expanding_mean",
            min_history_quarters=min_history_quarters,
            history_quarters_used=result.historical_beat.history_quarters_used,
        ),
        code_snapshot_hash=result.code_snapshot_hash,
    )


def _validate_lock_preconditions(result: CurrentQuarterForecastResult) -> None:
    if not result.as_of_validation.is_valid:
        raise LockedForecastPreconditionError("as-of validation must pass before locking")
    if result.historical_beat.status != "available":
        raise LockedForecastPreconditionError(
            "Historical Beat requires sufficient validated history before locking"
        )
    if result.evidence_strength == EvidenceStrength.INSUFFICIENT:
        raise LockedForecastPreconditionError("evidence_strength is insufficient")
    normalized = result.normalized_input
    if normalized.guidance_currency != "USD" or normalized.guidance_unit != "USD_billions":
        raise LockedForecastPreconditionError("Forecast amounts are not normalized")
    target_label = (
        f"FY{normalized.target_fiscal_year} {normalized.target_fiscal_quarter}"
    )
    if target_label in result.historical_beat.history_quarter_list:
        raise LockedForecastPreconditionError("Target fiscal quarter entered history")
    target_order = normalized.target_fiscal_year * 4 + int(
        normalized.target_fiscal_quarter[1]
    )
    for quarter in result.historical_beat.history_quarter_list:
        match = FISCAL_QUARTER_PATTERN.fullmatch(quarter)
        if match is None:
            raise LockedForecastPreconditionError("Historical quarter label is invalid")
        order = int(match.group("year")) * 4 + int(match.group("quarter")[1])
        if order >= target_order:
            raise LockedForecastPreconditionError("Current or future quarter entered history")
    if not result.code_snapshot_hash.value or not result.code_snapshot_hash.included_paths:
        raise LockedForecastPreconditionError("code_snapshot_hash is unavailable")


def _iter_package_directories(storage_root: Path) -> list[Path]:
    root = Path(storage_root)
    if not root.exists():
        return []
    if root.is_symlink():
        raise LockedForecastPreconditionError("Storage root cannot be a symbolic link")
    packages: list[Path] = []
    for quarter_dir in sorted(root.iterdir(), key=lambda item: item.name):
        if not quarter_dir.is_dir() or quarter_dir.is_symlink():
            continue
        if FISCAL_QUARTER_PATTERN.fullmatch(quarter_dir.name) is None:
            continue
        for package_dir in sorted(quarter_dir.iterdir(), key=lambda item: item.name):
            if package_dir.is_dir() and not package_dir.is_symlink():
                if PACKAGE_PATTERN.fullmatch(package_dir.name):
                    packages.append(package_dir)
    return packages


def _locate_forecast_id(storage_root: Path, forecast_id: str) -> Path:
    canonical_id = _parse_uuid4(forecast_id)
    matches = [
        path
        for path in _iter_package_directories(storage_root)
        if PACKAGE_PATTERN.fullmatch(path.name).group("forecast_id") == canonical_id
    ]
    if len(matches) != 1:
        raise LockedForecastPreconditionError(
            "Referenced forecast does not exist or is not unique"
        )
    return matches[0]


def _safe_existing_package_path(package_path: Path, storage_root: Path) -> Path:
    root = Path(storage_root)
    package = Path(package_path)
    if root.exists() and root.is_symlink():
        raise LockedForecastPreconditionError("Storage root cannot be a symbolic link")
    if package.is_symlink() or package.parent.is_symlink():
        raise LockedForecastPreconditionError("Symbolic-link package escape rejected")
    try:
        package.resolve(strict=False).relative_to(root.resolve(strict=False))
    except ValueError as exc:
        raise LockedForecastPreconditionError("Package path escapes storage root") from exc
    if FISCAL_QUARTER_PATTERN.fullmatch(package.parent.name) is None:
        raise LockedForecastPreconditionError("Unsafe fiscal-quarter directory")
    if PACKAGE_PATTERN.fullmatch(package.name) is None:
        raise LockedForecastPreconditionError("Unsafe package directory name")
    return package


def _resolve_package_reference(
    forecast: str | Path, *, storage_root: Path
) -> Path:
    if isinstance(forecast, Path):
        return _safe_existing_package_path(forecast, storage_root)
    try:
        return _locate_forecast_id(storage_root, forecast)
    except LockedForecastPreconditionError:
        path_candidate = Path(forecast)
        if path_candidate.is_absolute() or len(path_candidate.parts) > 1:
            return _safe_existing_package_path(path_candidate, storage_root)
        raise


def _verification_report(
    *,
    package_name: str,
    status: str,
    issues: list[str] | None = None,
    warnings: list[str] | None = None,
    unexpected_files: list[str] | None = None,
    trusted: bool | None = None,
) -> LockedForecastVerificationReport:
    issue_values = issues or []
    return LockedForecastVerificationReport(
        package_name=package_name,
        is_trusted=(not issue_values if trusted is None else trusted),
        status=status,
        issues=issue_values,
        warnings=warnings or [],
        unexpected_files=unexpected_files or [],
    )


def _raise_if_strict(
    report: LockedForecastVerificationReport, *, strict: bool
) -> LockedForecastVerificationReport:
    if strict and not report.is_trusted:
        raise LockedForecastIntegrityError(report)
    return report


def verify_locked_forecast(
    forecast: str | Path,
    *,
    storage_root: Path,
    project_root: Path = PROJECT_ROOT,
    strict: bool = False,
    verify_code_snapshot: bool = True,
    _check_supersedes: bool = True,
) -> LockedForecastVerificationReport:
    """Verify package bytes, schemas, relationships, and optional code reproducibility."""

    try:
        package = _resolve_package_reference(forecast, storage_root=storage_root)
    except LockedForecastPreconditionError as exc:
        return _raise_if_strict(
            _verification_report(
                package_name=Path(str(forecast)).name,
                status="unsafe_path",
                issues=[str(exc)],
            ),
            strict=strict,
        )
    if not package.is_dir():
        return _raise_if_strict(
            _verification_report(
                package_name=package.name,
                status="missing_file",
                issues=["package_directory_missing"],
            ),
            strict=strict,
        )

    present = {item.name for item in package.iterdir()}
    missing = sorted(EXPECTED_FILES - present)
    unexpected = sorted(present - EXPECTED_FILES)
    if missing:
        return _raise_if_strict(
            _verification_report(
                package_name=package.name,
                status="missing_file",
                issues=[f"missing:{name}" for name in missing],
                unexpected_files=unexpected,
            ),
            strict=strict,
        )
    if any((package / name).is_symlink() for name in EXPECTED_FILES):
        return _raise_if_strict(
            _verification_report(
                package_name=package.name,
                status="unsafe_path",
                issues=["locked_content_file_is_symlink"],
                unexpected_files=unexpected,
            ),
            strict=strict,
        )

    try:
        manifest_raw = _read_json(package / "manifest.json")
        manifest = LockedForecastManifest.model_validate(manifest_raw)
    except (OSError, json.JSONDecodeError, ValidationError, ValueError) as exc:
        return _raise_if_strict(
            _verification_report(
                package_name=package.name,
                status="schema_invalid",
                issues=[f"manifest_schema_invalid:{type(exc).__name__}"],
                unexpected_files=unexpected,
            ),
            strict=strict,
        )

    manifest_preimage = dict(manifest_raw)
    supplied_manifest_hash = manifest_preimage.pop("manifest_hash", None)
    if supplied_manifest_hash != _manifest_hash(manifest_preimage):
        return _raise_if_strict(
            _verification_report(
                package_name=package.name,
                status="manifest_hash_mismatch",
                issues=["manifest_hash_mismatch"],
                unexpected_files=unexpected,
            ),
            strict=strict,
        )
    if canonical_json_bytes(manifest_raw) != (package / "manifest.json").read_bytes():
        return _raise_if_strict(
            _verification_report(
                package_name=package.name,
                status="schema_invalid",
                issues=["manifest_is_not_canonical_json"],
                unexpected_files=unexpected,
            ),
            strict=strict,
        )

    mismatches = [
        name
        for name in CONTENT_FILES
        if _sha256_bytes((package / name).read_bytes()) != manifest.content_hashes[name]
    ]
    if mismatches:
        return _raise_if_strict(
            _verification_report(
                package_name=package.name,
                status="content_hash_mismatch",
                issues=[f"content_hash_mismatch:{name}" for name in mismatches],
                unexpected_files=unexpected,
            ),
            strict=strict,
        )

    try:
        input_raw = _read_json(package / "input.json")
        forecast_raw = _read_json(package / "forecast.json")
        lineage_raw = _read_json(package / "lineage.json")
        input_payload = LockedForecastInputPayload.model_validate(input_raw)
        forecast_result = CurrentQuarterForecastResult.model_validate(forecast_raw)
        lineage = LockedForecastLineage.model_validate(lineage_raw)
        for filename, raw_value in (
            ("input.json", input_raw),
            ("forecast.json", forecast_raw),
            ("lineage.json", lineage_raw),
        ):
            if canonical_json_bytes(raw_value) != (package / filename).read_bytes():
                raise ValueError(f"{filename} is not canonical JSON")
            _assert_safe_package_values(raw_value, key_path=filename)
    except (
        OSError,
        json.JSONDecodeError,
        ValidationError,
        ValueError,
        LockedForecastPreconditionError,
    ) as exc:
        return _raise_if_strict(
            _verification_report(
                package_name=package.name,
                status="schema_invalid",
                issues=[f"locked_payload_invalid:{exc}"],
                unexpected_files=unexpected,
            ),
            strict=strict,
        )

    package_match = PACKAGE_PATTERN.fullmatch(package.name)
    expected_fiscal_quarter = normalize_fiscal_quarter_directory(
        f"FY{forecast_result.normalized_input.target_fiscal_year} "
        f"{forecast_result.normalized_input.target_fiscal_quarter}"
    )
    package_created_at = datetime.strptime(
        package_match.group("timestamp"), "%Y%m%dT%H%M%S%fZ"
    ).replace(tzinfo=timezone.utc)
    if (
        manifest.forecast_id != package_match.group("forecast_id")
        or manifest.fiscal_quarter != package.parent.name
        or manifest.fiscal_quarter != expected_fiscal_quarter
        or manifest.created_at != package_created_at
    ):
        return _raise_if_strict(
            _verification_report(
                package_name=package.name,
                status="schema_invalid",
                issues=["manifest_identity_does_not_match_package_path"],
                unexpected_files=unexpected,
            ),
            strict=strict,
        )

    included_lineage_quarters = [
        item.fiscal_quarter for item in lineage.included_historical_actuals
    ]
    consensus_status = (
        "available"
        if forecast_result.normalized_input.consensus_revenue is not None
        else "unavailable"
    )
    cross_file_checks = {
        "input_target_matches_forecast": (
            input_payload.raw_input.target_fiscal_year
            == forecast_result.normalized_input.target_fiscal_year
            and input_payload.raw_input.target_fiscal_quarter
            == forecast_result.normalized_input.target_fiscal_quarter
        ),
        "input_normalized_matches_forecast": (
            input_payload.normalized_input == forecast_result.normalized_input
        ),
        "created_at_matches_forecast": (
            manifest.created_at == forecast_result.generated_at
        ),
        "forecast_as_of_matches": (
            manifest.forecast_as_of_at
            == forecast_result.normalized_input.forecast_as_of_at
            == lineage.forecast_as_of_at
        ),
        "model_version_matches": (
            manifest.model_version == forecast_result.forecast_version
        ),
        "history_count_matches": (
            manifest.historical_sample_count
            == forecast_result.historical_beat.history_quarters_used
            == len(lineage.included_historical_actuals)
        ),
        "history_quarters_match": (
            manifest.included_historical_quarters
            == forecast_result.historical_beat.history_quarter_list
            == included_lineage_quarters
        ),
        "evidence_strength_matches": (
            manifest.evidence_strength == forecast_result.evidence_strength
        ),
        "as_of_status_matches": (
            manifest.as_of_validation_status == "valid"
            and forecast_result.as_of_validation.is_valid
            and lineage.as_of_validation.is_valid
        ),
        "consensus_status_matches": (
            manifest.consensus_status == consensus_status == lineage.consensus.status
        ),
        "code_snapshot_hash_matches": (
            manifest.code_snapshot_hash
            == forecast_result.code_snapshot_hash.value
            == lineage.code_snapshot_hash.value
        ),
        "code_snapshot_files_match": (
            manifest.code_snapshot_files
            == forecast_result.code_snapshot_hash.included_paths
            == lineage.code_snapshot_hash.included_paths
        ),
        "git_commit_matches": (
            manifest.git_commit.model_dump(mode="python")
            == forecast_result.git_commit
        ),
    }
    failed_checks = [name for name, passed in cross_file_checks.items() if not passed]
    if failed_checks:
        return _raise_if_strict(
            _verification_report(
                package_name=package.name,
                status="schema_invalid",
                issues=[f"cross_file_mismatch:{name}" for name in failed_checks],
                unexpected_files=unexpected,
            ),
            strict=strict,
        )

    if _check_supersedes and manifest.supersedes is not None:
        try:
            _validate_supersedes_reference(
                storage_root=storage_root,
                forecast_id=manifest.forecast_id,
                fiscal_quarter=manifest.fiscal_quarter,
                created_at=manifest.created_at,
                supersedes=manifest.supersedes,
            )
        except LockedForecastError as exc:
            return _raise_if_strict(
                _verification_report(
                    package_name=package.name,
                    status="supersedes_invalid",
                    issues=[str(exc)],
                    unexpected_files=unexpected,
                ),
                strict=strict,
            )

    warnings = [f"unexpected_file:{name}" for name in unexpected]
    status = "valid"
    if verify_code_snapshot:
        try:
            current_hash = calculate_code_snapshot_hash(
                project_root=project_root,
                included_paths=manifest.code_snapshot_files,
            )
            if current_hash.value != manifest.code_snapshot_hash:
                status = "code_snapshot_unverifiable"
                warnings.append("current_code_snapshot_differs_from_locked_snapshot")
        except (OSError, ValueError):
            status = "code_snapshot_unverifiable"
            warnings.append("current_code_snapshot_cannot_be_recomputed")
    return _verification_report(
        package_name=package.name,
        status=status,
        warnings=warnings,
        unexpected_files=unexpected,
        trusted=True,
    )


def _validate_supersedes_reference(
    *,
    storage_root: Path,
    forecast_id: str,
    fiscal_quarter: str,
    created_at: datetime,
    supersedes: str,
) -> None:
    if forecast_id == supersedes:
        raise LockedForecastPreconditionError("A forecast cannot supersede itself")
    seen = {forecast_id}
    cursor_id: str | None = supersedes
    referenced_manifests: list[LockedForecastManifest] = []
    while cursor_id is not None:
        if cursor_id in seen:
            raise LockedForecastPreconditionError("Supersedes relationship would form a cycle")
        seen.add(cursor_id)
        referenced_path = _locate_forecast_id(storage_root, cursor_id)
        verify_locked_forecast(
            referenced_path,
            storage_root=storage_root,
            strict=True,
            verify_code_snapshot=False,
            _check_supersedes=False,
        )
        referenced = LockedForecastManifest.model_validate(
            _read_json(referenced_path / "manifest.json")
        )
        if referenced.fiscal_quarter != fiscal_quarter:
            raise LockedForecastPreconditionError(
                "Supersedes must reference the same fiscal quarter"
            )
        referenced_manifests.append(referenced)
        cursor_id = referenced.supersedes
    for referenced in referenced_manifests:
        if referenced.created_at > created_at:
            raise LockedForecastPreconditionError(
                "Supersedes cannot reference a future forecast"
            )


def create_locked_forecast(
    *,
    current_input: CurrentQuarterForecastInput,
    historical_quarters: pd.DataFrame,
    storage_root: Path | None = None,
    project_root: Path = PROJECT_ROOT,
    config_path: Path = DEFAULT_CONFIG_PATH,
    supersedes: str | None = None,
    created_at: datetime | None = None,
    forecast_id: str | None = None,
    _failure_injector: Callable[[str], None] | None = None,
) -> LockedForecastPackage:
    """Recalculate and atomically create a new non-overwriting forecast package."""

    config = load_current_forecast_config(config_path)
    locked_config = config["locked_store"]
    root = Path(storage_root) if storage_root is not None else project_root / locked_config[
        "default_root"
    ]
    created = (created_at or datetime.now(timezone.utc)).astimezone(timezone.utc)
    identifier = _parse_uuid4(forecast_id or str(uuid4()))
    fiscal_quarter = normalize_fiscal_quarter_directory(
        f"FY{current_input.target_fiscal_year} {current_input.target_fiscal_quarter}"
    )
    package_name = _package_name(created, identifier)

    result = build_current_quarter_forecast(
        current_input=current_input,
        historical_quarters=historical_quarters,
        generated_at=created,
        config_path=config_path,
        project_root=project_root,
    )
    _validate_lock_preconditions(result)
    if supersedes is not None:
        _validate_supersedes_reference(
            storage_root=root,
            forecast_id=identifier,
            fiscal_quarter=fiscal_quarter,
            created_at=created,
            supersedes=_parse_uuid4(supersedes),
        )
    if root.exists() and any(
        PACKAGE_PATTERN.fullmatch(path.name).group("forecast_id") == identifier
        for path in _iter_package_directories(root)
    ):
        raise LockedForecastPreconditionError("forecast_id already exists")

    git_commit = detect_git_commit(
        project_root=project_root,
        included_paths=result.code_snapshot_hash.included_paths,
    )
    result.git_commit = git_commit.model_dump(mode="python")
    raw_input = current_input.model_copy(deep=True)
    if not bool(locked_config.get("include_private_notes", False)):
        raw_input.notes = None
        result.raw_input.notes = None
    input_payload = LockedForecastInputPayload(
        raw_input=raw_input,
        normalized_input=current_input.normalized(),
    )
    lineage = _build_lineage(
        result=result,
        min_history_quarters=int(config["historical_beat"]["min_history_quarters"]),
    )
    for value in (input_payload, result, lineage):
        _assert_safe_package_values(value)

    content_bytes = {
        "input.json": canonical_json_bytes(input_payload),
        "forecast.json": canonical_json_bytes(result),
        "lineage.json": canonical_json_bytes(lineage),
    }
    content_hashes = {
        filename: _sha256_bytes(value) for filename, value in content_bytes.items()
    }
    consensus_status = (
        "available" if result.normalized_input.consensus_revenue is not None else "unavailable"
    )
    manifest_preimage: dict[str, Any] = {
        "forecast_id": identifier,
        "fiscal_quarter": fiscal_quarter,
        "project_version": str(config["project_version"]),
        "schema_version": str(config["schema_version"]),
        "created_at": created,
        "forecast_as_of_at": result.normalized_input.forecast_as_of_at,
        "model_name": str(locked_config["model_name"]),
        "model_version": result.forecast_version,
        "historical_sample_count": result.historical_beat.history_quarters_used,
        "included_historical_quarters": result.historical_beat.history_quarter_list,
        "evidence_strength": result.evidence_strength,
        "as_of_validation_status": "valid",
        "consensus_status": consensus_status,
        "code_snapshot_hash": result.code_snapshot_hash.value,
        "code_snapshot_files": result.code_snapshot_hash.included_paths,
        "git_commit": git_commit,
        "supersedes": supersedes,
        "content_hashes": content_hashes,
    }
    manifest_payload = {
        **manifest_preimage,
        "manifest_hash": _manifest_hash(manifest_preimage),
    }
    manifest = LockedForecastManifest.model_validate(manifest_payload)
    _assert_safe_package_values(manifest)
    manifest_bytes = canonical_json_bytes(manifest)

    root_created = False
    quarter_created = False
    temp_path: Path | None = None
    quarter_path = safe_path_under_root(root, fiscal_quarter)
    final_path = safe_path_under_root(root, fiscal_quarter, package_name)
    if final_path.exists():
        raise FileExistsError(f"Locked forecast already exists: {package_name}")
    try:
        if not root.exists():
            root.mkdir(parents=True, exist_ok=False)
            root_created = True
        if root.is_symlink():
            raise LockedForecastPreconditionError("Storage root cannot be a symbolic link")
        if not quarter_path.exists():
            quarter_path.mkdir(exist_ok=False)
            quarter_created = True
        if quarter_path.is_symlink():
            raise LockedForecastPreconditionError("Fiscal-quarter directory cannot be a symlink")
        temp_path = Path(tempfile.mkdtemp(prefix=".tmp_locked_", dir=quarter_path))
        for filename in CONTENT_FILES:
            _write_bytes_exclusive(temp_path / filename, content_bytes[filename])
            if _failure_injector is not None:
                _failure_injector(f"after_{filename}")
        for filename, expected_hash in content_hashes.items():
            if _sha256_bytes((temp_path / filename).read_bytes()) != expected_hash:
                raise LockedForecastError(f"Written content hash failed: {filename}")
        _write_bytes_exclusive(temp_path / "manifest.json", manifest_bytes)
        if _failure_injector is not None:
            _failure_injector("after_manifest.json")
        written_manifest = _read_json(temp_path / "manifest.json")
        written_preimage = dict(written_manifest)
        written_hash = written_preimage.pop("manifest_hash")
        if written_hash != _manifest_hash(written_preimage):
            raise LockedForecastError("Written manifest hash failed")
        _fsync_directory(temp_path)
        if _failure_injector is not None:
            _failure_injector("before_rename")
        with _exclusive_quarter_write_lock(quarter_path):
            if final_path.exists():
                raise FileExistsError(
                    f"Locked forecast already exists: {package_name}"
                )
            os.rename(temp_path, final_path)
        temp_path = None
        _fsync_directory(quarter_path)
    except Exception:
        if temp_path is not None and temp_path.exists():
            shutil.rmtree(temp_path)
        if quarter_created and quarter_path.exists() and not any(quarter_path.iterdir()):
            quarter_path.rmdir()
        if root_created and root.exists() and not any(root.iterdir()):
            root.rmdir()
        raise

    return get_locked_forecast(
        final_path,
        storage_root=root,
        project_root=project_root,
        strict=True,
    )


def derive_superseded_by(
    forecast_id: str,
    *,
    storage_root: Path,
    project_root: Path = PROJECT_ROOT,
) -> list[str]:
    """Derive reverse version links without mutating any older manifest."""

    target_path = _locate_forecast_id(storage_root, forecast_id)
    verify_locked_forecast(
        target_path,
        storage_root=storage_root,
        project_root=project_root,
        strict=True,
        verify_code_snapshot=False,
    )
    target = LockedForecastManifest.model_validate(_read_json(target_path / "manifest.json"))
    children: list[tuple[datetime, str]] = []
    for package in _iter_package_directories(storage_root):
        if package == target_path:
            continue
        report = verify_locked_forecast(
            package,
            storage_root=storage_root,
            project_root=project_root,
            strict=False,
            verify_code_snapshot=False,
        )
        if not report.is_trusted:
            continue
        manifest = LockedForecastManifest.model_validate(_read_json(package / "manifest.json"))
        if (
            manifest.supersedes == target.forecast_id
            and manifest.fiscal_quarter == target.fiscal_quarter
        ):
            children.append((manifest.created_at, manifest.forecast_id))
    return [forecast for _, forecast in sorted(children)]


def get_locked_forecast(
    forecast: str | Path,
    *,
    storage_root: Path,
    project_root: Path = PROJECT_ROOT,
    strict: bool = True,
) -> LockedForecastPackage | LockedForecastVerificationReport:
    """Read a package after integrity verification; strict verification is default."""

    package = _resolve_package_reference(forecast, storage_root=storage_root)
    report = verify_locked_forecast(
        package,
        storage_root=storage_root,
        project_root=project_root,
        strict=strict,
    )
    if not report.is_trusted:
        if strict:
            raise LockedForecastIntegrityError(report)
        return report
    input_payload = LockedForecastInputPayload.model_validate(_read_json(package / "input.json"))
    forecast_result = CurrentQuarterForecastResult.model_validate(
        _read_json(package / "forecast.json")
    )
    lineage = LockedForecastLineage.model_validate(_read_json(package / "lineage.json"))
    manifest = LockedForecastManifest.model_validate(_read_json(package / "manifest.json"))
    superseded_by = derive_superseded_by(
        manifest.forecast_id,
        storage_root=storage_root,
        project_root=project_root,
    )
    return LockedForecastPackage(
        package_path=package,
        input_payload=input_payload,
        forecast=forecast_result,
        lineage=lineage,
        manifest=manifest,
        superseded_by=superseded_by,
        verification=report,
    )


def list_locked_forecasts(
    *,
    storage_root: Path,
    project_root: Path = PROJECT_ROOT,
    strict: bool = True,
) -> list[LockedForecastSummary]:
    """List valid forecast packages in deterministic creation order."""

    summaries: list[LockedForecastSummary] = []
    for package in _iter_package_directories(storage_root):
        report = verify_locked_forecast(
            package,
            storage_root=storage_root,
            project_root=project_root,
            strict=False,
        )
        if not report.is_trusted:
            if strict:
                raise LockedForecastIntegrityError(report)
            continue
        manifest = LockedForecastManifest.model_validate(_read_json(package / "manifest.json"))
        summaries.append(
            LockedForecastSummary(
                forecast_id=manifest.forecast_id,
                fiscal_quarter=manifest.fiscal_quarter,
                created_at=manifest.created_at,
                package_path=package,
                supersedes=manifest.supersedes,
                superseded_by=derive_superseded_by(
                    manifest.forecast_id,
                    storage_root=storage_root,
                    project_root=project_root,
                ),
                verification=report,
            )
        )
    return sorted(summaries, key=lambda item: (item.created_at, item.forecast_id))
