"""Append-only, tamper-evident storage for post-earnings reviews."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any
from uuid import UUID, uuid4

import fcntl
from pydantic import ValidationError

from .locked_store import (
    LockedForecastError,
    LockedForecastIntegrityError,
    LockedForecastPackage,
    LockedForecastPreconditionError,
    _assert_safe_package_values,
    _fsync_directory,
    _read_json,
    _write_bytes_exclusive,
    canonical_json_bytes,
    detect_git_commit,
    get_locked_forecast,
    safe_path_under_root,
)
from .postmortem import (
    PostEarningsActualInput,
    PostmortemActualInputPayload,
    PostmortemEvaluation,
    PostmortemLineage,
    PostmortemManifest,
    PostmortemPackage,
    PostmortemSummary,
    PostmortemVerificationReport,
    PostmortemValidationError,
    build_postmortem_lineage,
    build_postmortem_preview,
)
from .service import DEFAULT_CONFIG_PATH, PROJECT_ROOT, calculate_code_snapshot_hash, load_current_forecast_config


CONTENT_FILES = ("actual_input.json", "evaluation.json", "lineage.json")
EXPECTED_FILES = frozenset((*CONTENT_FILES, "manifest.json"))
FISCAL_QUARTER_PATTERN = re.compile(r"^FY\d{4}_Q[1-4]$")
UUID4_PATTERN = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$"
)
PACKAGE_PATTERN = re.compile(
    r"^(?P<timestamp>\d{8}T\d{12}Z)_(?P<postmortem_id>"
    r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12})$"
)


class PostmortemStoreError(RuntimeError):
    """Base error for Postmortem storage operations."""


class PostmortemPreconditionError(PostmortemStoreError):
    """Raised before storage when a review is not eligible."""


class PostmortemIntegrityError(PostmortemStoreError):
    """Raised when strict verification encounters an untrusted review."""

    def __init__(self, report: PostmortemVerificationReport):
        self.report = report
        super().__init__(f"Postmortem integrity verification failed: {report.status}")


def _sha256_bytes(content: bytes) -> str:
    return sha256(content).hexdigest()


def _manifest_hash(payload: Mapping[str, Any]) -> str:
    return _sha256_bytes(canonical_json_bytes(payload))


def _parse_uuid4(value: str, *, field_name: str) -> str:
    try:
        parsed = UUID(value)
    except ValueError as exc:
        raise PostmortemPreconditionError(
            f"{field_name} must be a canonical UUID4"
        ) from exc
    if parsed.version != 4 or str(parsed) != value:
        raise PostmortemPreconditionError(f"{field_name} must be a canonical UUID4")
    return value


def _package_name(created_at: datetime, postmortem_id: str) -> str:
    if created_at.tzinfo is None or created_at.utcoffset() is None:
        raise PostmortemPreconditionError("created_at must be timezone-aware")
    utc_value = created_at.astimezone(timezone.utc)
    return f"{utc_value.strftime('%Y%m%dT%H%M%S%fZ')}_{postmortem_id}"


@contextmanager
def _exclusive_postmortem_write_lock(forecast_path: Path):
    lock_path = forecast_path / ".postmortem_store.write.lock"
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def _iter_package_directories(storage_root: Path) -> list[Path]:
    root = Path(storage_root)
    if not root.exists():
        return []
    if root.is_symlink():
        raise PostmortemPreconditionError("Postmortem storage root cannot be a symlink")
    packages: list[Path] = []
    for quarter_path in sorted(root.iterdir(), key=lambda item: item.name):
        if (
            not quarter_path.is_dir()
            or quarter_path.is_symlink()
            or FISCAL_QUARTER_PATTERN.fullmatch(quarter_path.name) is None
        ):
            continue
        for forecast_path in sorted(quarter_path.iterdir(), key=lambda item: item.name):
            if (
                not forecast_path.is_dir()
                or forecast_path.is_symlink()
                or UUID4_PATTERN.fullmatch(forecast_path.name) is None
            ):
                continue
            for package_path in sorted(forecast_path.iterdir(), key=lambda item: item.name):
                if (
                    package_path.is_dir()
                    and not package_path.is_symlink()
                    and PACKAGE_PATTERN.fullmatch(package_path.name)
                ):
                    packages.append(package_path)
    return packages


def _locate_postmortem_id(storage_root: Path, postmortem_id: str) -> Path:
    identifier = _parse_uuid4(postmortem_id, field_name="postmortem_id")
    matches = [
        path
        for path in _iter_package_directories(storage_root)
        if PACKAGE_PATTERN.fullmatch(path.name).group("postmortem_id") == identifier
    ]
    if len(matches) != 1:
        raise PostmortemPreconditionError(
            "Referenced Postmortem does not exist or is not unique"
        )
    return matches[0]


def _safe_existing_package_path(package_path: Path, storage_root: Path) -> Path:
    root = Path(storage_root)
    package = Path(package_path)
    if root.exists() and root.is_symlink():
        raise PostmortemPreconditionError("Postmortem storage root cannot be a symlink")
    if package.is_symlink() or package.parent.is_symlink() or package.parent.parent.is_symlink():
        raise PostmortemPreconditionError("Symbolic-link Postmortem path rejected")
    try:
        package.resolve(strict=False).relative_to(root.resolve(strict=False))
    except ValueError as exc:
        raise PostmortemPreconditionError("Postmortem path escapes storage root") from exc
    if (
        FISCAL_QUARTER_PATTERN.fullmatch(package.parent.parent.name) is None
        or UUID4_PATTERN.fullmatch(package.parent.name) is None
        or PACKAGE_PATTERN.fullmatch(package.name) is None
    ):
        raise PostmortemPreconditionError("Unsafe Postmortem package path")
    return package


def _resolve_package_reference(
    postmortem: str | Path, *, storage_root: Path
) -> Path:
    if isinstance(postmortem, Path):
        return _safe_existing_package_path(postmortem, storage_root)
    return _locate_postmortem_id(storage_root, postmortem)


def _report(
    *,
    package_name: str,
    status: str,
    issues: list[str] | None = None,
    warnings: list[str] | None = None,
    unexpected_files: list[str] | None = None,
    trusted: bool | None = None,
) -> PostmortemVerificationReport:
    issue_values = issues or []
    return PostmortemVerificationReport(
        package_name=package_name,
        is_trusted=(not issue_values if trusted is None else trusted),
        status=status,
        issues=issue_values,
        warnings=warnings or [],
        unexpected_files=unexpected_files or [],
    )


def _strict_or_return(
    report: PostmortemVerificationReport, *, strict: bool
) -> PostmortemVerificationReport:
    if strict and not report.is_trusted:
        raise PostmortemIntegrityError(report)
    return report


def verify_postmortem(
    postmortem: str | Path,
    *,
    storage_root: Path,
    locked_storage_root: Path,
    project_root: Path = PROJECT_ROOT,
    config_path: Path = DEFAULT_CONFIG_PATH,
    strict: bool = False,
    verify_code_snapshot: bool = True,
    _check_supersedes: bool = True,
) -> PostmortemVerificationReport:
    """Verify review bytes, schemas, source forecast binding, and version links."""

    try:
        package = _resolve_package_reference(postmortem, storage_root=storage_root)
    except PostmortemPreconditionError as exc:
        return _strict_or_return(
            _report(
                package_name=Path(str(postmortem)).name,
                status="unsafe_path",
                issues=[str(exc)],
            ),
            strict=strict,
        )
    if not package.is_dir():
        return _strict_or_return(
            _report(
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
        return _strict_or_return(
            _report(
                package_name=package.name,
                status="missing_file",
                issues=[f"missing:{name}" for name in missing],
                unexpected_files=unexpected,
            ),
            strict=strict,
        )
    if any((package / name).is_symlink() for name in EXPECTED_FILES):
        return _strict_or_return(
            _report(
                package_name=package.name,
                status="unsafe_path",
                issues=["postmortem_content_file_is_symlink"],
                unexpected_files=unexpected,
            ),
            strict=strict,
        )

    try:
        manifest_raw = _read_json(package / "manifest.json")
        manifest = PostmortemManifest.model_validate(manifest_raw)
    except (OSError, json.JSONDecodeError, ValidationError, ValueError) as exc:
        return _strict_or_return(
            _report(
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
        return _strict_or_return(
            _report(
                package_name=package.name,
                status="manifest_hash_mismatch",
                issues=["manifest_hash_mismatch"],
                unexpected_files=unexpected,
            ),
            strict=strict,
        )
    if canonical_json_bytes(manifest_raw) != (package / "manifest.json").read_bytes():
        return _strict_or_return(
            _report(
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
        return _strict_or_return(
            _report(
                package_name=package.name,
                status="content_hash_mismatch",
                issues=[f"content_hash_mismatch:{name}" for name in mismatches],
                unexpected_files=unexpected,
            ),
            strict=strict,
        )

    try:
        actual_raw = _read_json(package / "actual_input.json")
        evaluation_raw = _read_json(package / "evaluation.json")
        lineage_raw = _read_json(package / "lineage.json")
        actual_payload = PostmortemActualInputPayload.model_validate(actual_raw)
        evaluation = PostmortemEvaluation.model_validate(evaluation_raw)
        lineage = PostmortemLineage.model_validate(lineage_raw)
        for filename, raw_value in (
            ("actual_input.json", actual_raw),
            ("evaluation.json", evaluation_raw),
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
        return _strict_or_return(
            _report(
                package_name=package.name,
                status="schema_invalid",
                issues=[f"postmortem_payload_invalid:{type(exc).__name__}"],
                unexpected_files=unexpected,
            ),
            strict=strict,
        )

    package_match = PACKAGE_PATTERN.fullmatch(package.name)
    package_created_at = datetime.strptime(
        package_match.group("timestamp"), "%Y%m%dT%H%M%S%fZ"
    ).replace(tzinfo=timezone.utc)
    cross_file_checks = {
        "identity_matches_path": (
            manifest.postmortem_id == package_match.group("postmortem_id")
            and manifest.forecast_id == package.parent.name
            and manifest.fiscal_quarter == package.parent.parent.name
            and manifest.created_at == package_created_at
        ),
        "actual_input_normalizes_consistently": (
            actual_payload.raw_input.normalized() == actual_payload.normalized_input
        ),
        "fiscal_quarter_matches": (
            actual_payload.normalized_input.fiscal_quarter
            == evaluation.fiscal_quarter
            == manifest.fiscal_quarter
        ),
        "forecast_id_matches": (
            evaluation.forecast_id == lineage.forecast_id == manifest.forecast_id
        ),
        "source_manifest_hash_matches": (
            evaluation.source_forecast_manifest_hash
            == lineage.source_forecast_manifest_hash
            == manifest.source_forecast_manifest_hash
        ),
        "actual_values_match": (
            actual_payload.normalized_input.actual_revenue
            == evaluation.actual_revenue
            == lineage.actual_revenue
        ),
        "actual_times_match": (
            actual_payload.normalized_input.actual_published_at
            == evaluation.actual_published_at
            == lineage.actual_published_at
            == manifest.actual_published_at
        ),
        "evaluation_summary_matches_manifest": (
            evaluation.absolute_error == manifest.absolute_error
            and evaluation.absolute_percentage_error
            == manifest.absolute_percentage_error
            and evaluation.result_classification == manifest.result_classification
            and evaluation.guidance_direction_correct
            == manifest.guidance_direction_correct
            and evaluation.consensus_direction_correct
            == manifest.consensus_direction_correct
            and evaluation.forecast_improvement_vs_guidance
            == manifest.forecast_improvement_vs_guidance
            and evaluation.forecast_improvement_vs_consensus
            == manifest.forecast_improvement_vs_consensus
        ),
        "code_snapshot_matches": (
            evaluation.code_snapshot_hash.value
            == lineage.code_snapshot_hash.value
            == manifest.code_snapshot_hash
            and evaluation.code_snapshot_hash.included_paths
            == lineage.code_snapshot_hash.included_paths
            == manifest.code_snapshot_files
        ),
        "git_commit_matches": lineage.git_commit == manifest.git_commit,
    }
    failed = [name for name, passed in cross_file_checks.items() if not passed]
    if failed:
        return _strict_or_return(
            _report(
                package_name=package.name,
                status="schema_invalid",
                issues=[f"cross_file_mismatch:{name}" for name in failed],
                unexpected_files=unexpected,
            ),
            strict=strict,
        )

    try:
        source = get_locked_forecast(
            manifest.forecast_id,
            storage_root=locked_storage_root,
            project_root=project_root,
            strict=True,
        )
    except (LockedForecastError, LockedForecastIntegrityError):
        return _strict_or_return(
            _report(
                package_name=package.name,
                status="source_forecast_invalid",
                issues=["source_forecast_integrity_failed"],
                unexpected_files=unexpected,
            ),
            strict=strict,
        )
    if not isinstance(source, LockedForecastPackage):
        return _strict_or_return(
            _report(
                package_name=package.name,
                status="source_forecast_invalid",
                issues=["source_forecast_untrusted"],
                unexpected_files=unexpected,
            ),
            strict=strict,
        )
    if source.manifest.manifest_hash != manifest.source_forecast_manifest_hash:
        return _strict_or_return(
            _report(
                package_name=package.name,
                status="source_forecast_manifest_mismatch",
                issues=["source_forecast_manifest_hash_mismatch"],
                unexpected_files=unexpected,
            ),
            strict=strict,
        )

    if _check_supersedes and manifest.supersedes is not None:
        try:
            _validate_supersedes_reference(
                storage_root=storage_root,
                locked_storage_root=locked_storage_root,
                postmortem_id=manifest.postmortem_id,
                forecast_id=manifest.forecast_id,
                fiscal_quarter=manifest.fiscal_quarter,
                created_at=manifest.created_at,
                supersedes=manifest.supersedes,
                project_root=project_root,
                config_path=config_path,
            )
        except PostmortemStoreError as exc:
            return _strict_or_return(
                _report(
                    package_name=package.name,
                    status="supersedes_invalid",
                    issues=[str(exc)],
                    unexpected_files=unexpected,
                ),
                strict=strict,
            )

    warnings = [f"unexpected_file:{name}" for name in unexpected]
    status = "unexpected_file_warning" if unexpected else "valid"
    if verify_code_snapshot:
        try:
            current = calculate_code_snapshot_hash(
                project_root=project_root,
                included_paths=manifest.code_snapshot_files,
            )
            if current.value != manifest.code_snapshot_hash:
                status = "code_snapshot_unverifiable"
                warnings.append("current_postmortem_code_differs_from_record")
        except (OSError, ValueError):
            status = "code_snapshot_unverifiable"
            warnings.append("current_postmortem_code_cannot_be_recomputed")
    return _report(
        package_name=package.name,
        status=status,
        warnings=warnings,
        unexpected_files=unexpected,
        trusted=True,
    )


def _validate_supersedes_reference(
    *,
    storage_root: Path,
    locked_storage_root: Path,
    postmortem_id: str,
    forecast_id: str,
    fiscal_quarter: str,
    created_at: datetime,
    supersedes: str,
    project_root: Path,
    config_path: Path,
) -> None:
    if postmortem_id == supersedes:
        raise PostmortemPreconditionError("A Postmortem cannot supersede itself")
    seen = {postmortem_id}
    cursor: str | None = supersedes
    while cursor is not None:
        if cursor in seen:
            raise PostmortemPreconditionError("Supersedes relationship would form a cycle")
        seen.add(cursor)
        path = _locate_postmortem_id(storage_root, cursor)
        verify_postmortem(
            path,
            storage_root=storage_root,
            locked_storage_root=locked_storage_root,
            project_root=project_root,
            config_path=config_path,
            strict=True,
            verify_code_snapshot=False,
            _check_supersedes=False,
        )
        referenced = PostmortemManifest.model_validate(_read_json(path / "manifest.json"))
        if referenced.forecast_id != forecast_id or referenced.fiscal_quarter != fiscal_quarter:
            raise PostmortemPreconditionError(
                "Supersedes must reference the same locked forecast"
            )
        if referenced.created_at > created_at:
            raise PostmortemPreconditionError(
                "Supersedes cannot reference a future Postmortem"
            )
        cursor = referenced.supersedes


def create_postmortem(
    *,
    forecast_id: str,
    actual_input: PostEarningsActualInput,
    locked_storage_root: Path,
    storage_root: Path | None = None,
    project_root: Path = PROJECT_ROOT,
    config_path: Path = DEFAULT_CONFIG_PATH,
    expected_source_forecast_manifest_hash: str | None = None,
    supersedes: str | None = None,
    created_at: datetime | None = None,
    postmortem_id: str | None = None,
    _failure_injector: Callable[[str], None] | None = None,
) -> PostmortemPackage:
    """Create one atomically written review without changing its source forecast."""

    config = load_current_forecast_config(config_path)
    postmortem_config = config["postmortem"]
    root = (
        Path(storage_root)
        if storage_root is not None
        else project_root / str(postmortem_config["default_root"])
    )
    created = (created_at or datetime.now(timezone.utc)).astimezone(timezone.utc)
    identifier = _parse_uuid4(
        postmortem_id or str(uuid4()), field_name="postmortem_id"
    )
    forecast_identifier = _parse_uuid4(forecast_id, field_name="forecast_id")
    preview = build_postmortem_preview(
        forecast_id=forecast_identifier,
        actual_input=actual_input,
        locked_storage_root=locked_storage_root,
        project_root=project_root,
        config_path=config_path,
        expected_source_forecast_manifest_hash=(
            expected_source_forecast_manifest_hash
        ),
    )
    fiscal_quarter = preview.source_forecast.manifest.fiscal_quarter
    package_name = _package_name(created, identifier)
    if supersedes is not None:
        _validate_supersedes_reference(
            storage_root=root,
            locked_storage_root=locked_storage_root,
            postmortem_id=identifier,
            forecast_id=forecast_identifier,
            fiscal_quarter=fiscal_quarter,
            created_at=created,
            supersedes=_parse_uuid4(supersedes, field_name="supersedes"),
            project_root=project_root,
            config_path=config_path,
        )
    if root.exists() and any(
        PACKAGE_PATTERN.fullmatch(path.name).group("postmortem_id") == identifier
        for path in _iter_package_directories(root)
    ):
        raise PostmortemPreconditionError("postmortem_id already exists")

    git_commit = detect_git_commit(
        project_root=project_root,
        included_paths=preview.code_snapshot_hash.included_paths,
    )
    raw_input = actual_input.model_copy(deep=True)
    if not bool(postmortem_config.get("include_private_notes", False)):
        raw_input.notes = None
    actual_payload = PostmortemActualInputPayload(
        raw_input=raw_input,
        normalized_input=actual_input.normalized(),
    )
    lineage = build_postmortem_lineage(preview=preview, git_commit=git_commit)
    for value in (actual_payload, preview.evaluation, lineage):
        _assert_safe_package_values(value)
    content_bytes = {
        "actual_input.json": canonical_json_bytes(actual_payload),
        "evaluation.json": canonical_json_bytes(preview.evaluation),
        "lineage.json": canonical_json_bytes(lineage),
    }
    content_hashes = {
        filename: _sha256_bytes(content) for filename, content in content_bytes.items()
    }
    evaluation = preview.evaluation
    manifest_preimage: dict[str, Any] = {
        "postmortem_id": identifier,
        "forecast_id": forecast_identifier,
        "fiscal_quarter": fiscal_quarter,
        "source_forecast_manifest_hash": preview.source_forecast.manifest.manifest_hash,
        "project_version": str(config["project_version"]),
        "schema_version": str(postmortem_config["schema_version"]),
        "created_at": created,
        "actual_published_at": evaluation.actual_published_at,
        "actual_source": actual_input.actual_source,
        "forecast_as_of_at": evaluation.forecast_as_of_at,
        "model_name": evaluation.model_name,
        "absolute_error": evaluation.absolute_error,
        "absolute_percentage_error": evaluation.absolute_percentage_error,
        "result_classification": evaluation.result_classification,
        "guidance_direction_correct": evaluation.guidance_direction_correct,
        "consensus_direction_correct": evaluation.consensus_direction_correct,
        "forecast_improvement_vs_guidance": (
            evaluation.forecast_improvement_vs_guidance
        ),
        "forecast_improvement_vs_consensus": (
            evaluation.forecast_improvement_vs_consensus
        ),
        "code_snapshot_hash": preview.code_snapshot_hash.value,
        "code_snapshot_files": preview.code_snapshot_hash.included_paths,
        "git_commit": git_commit,
        "supersedes": supersedes,
        "content_hashes": content_hashes,
    }
    manifest_payload = {
        **manifest_preimage,
        "manifest_hash": _manifest_hash(manifest_preimage),
    }
    manifest = PostmortemManifest.model_validate(manifest_payload)
    _assert_safe_package_values(manifest)
    manifest_bytes = canonical_json_bytes(manifest)

    root_created = False
    quarter_created = False
    forecast_created = False
    temp_path: Path | None = None
    quarter_path = safe_path_under_root(root, fiscal_quarter)
    forecast_path = safe_path_under_root(root, fiscal_quarter, forecast_identifier)
    final_path = safe_path_under_root(
        root, fiscal_quarter, forecast_identifier, package_name
    )
    if final_path.exists():
        raise FileExistsError(f"Postmortem already exists: {package_name}")
    try:
        if not root.exists():
            root.mkdir(parents=True, exist_ok=False)
            root_created = True
        if root.is_symlink():
            raise PostmortemPreconditionError("Storage root cannot be a symlink")
        if not quarter_path.exists():
            quarter_path.mkdir(exist_ok=False)
            quarter_created = True
        if not forecast_path.exists():
            forecast_path.mkdir(exist_ok=False)
            forecast_created = True
        if quarter_path.is_symlink() or forecast_path.is_symlink():
            raise PostmortemPreconditionError("Postmortem parent cannot be a symlink")
        temp_path = Path(tempfile.mkdtemp(prefix=".tmp_postmortem_", dir=forecast_path))
        for filename in CONTENT_FILES:
            _write_bytes_exclusive(temp_path / filename, content_bytes[filename])
            if _failure_injector is not None:
                _failure_injector(f"after_{filename}")
        for filename, expected_hash in content_hashes.items():
            if _sha256_bytes((temp_path / filename).read_bytes()) != expected_hash:
                raise PostmortemStoreError(f"Written content hash failed: {filename}")
        _write_bytes_exclusive(temp_path / "manifest.json", manifest_bytes)
        if _failure_injector is not None:
            _failure_injector("after_manifest.json")
        written = _read_json(temp_path / "manifest.json")
        written_preimage = dict(written)
        written_hash = written_preimage.pop("manifest_hash")
        if written_hash != _manifest_hash(written_preimage):
            raise PostmortemStoreError("Written manifest hash failed")
        _fsync_directory(temp_path)
        if _failure_injector is not None:
            _failure_injector("before_rename")
        with _exclusive_postmortem_write_lock(forecast_path):
            if final_path.exists():
                raise FileExistsError(f"Postmortem already exists: {package_name}")
            os.rename(temp_path, final_path)
        temp_path = None
        _fsync_directory(forecast_path)
    except Exception:
        if temp_path is not None and temp_path.exists():
            shutil.rmtree(temp_path)
        if forecast_created and forecast_path.exists() and not any(forecast_path.iterdir()):
            forecast_path.rmdir()
        if quarter_created and quarter_path.exists() and not any(quarter_path.iterdir()):
            quarter_path.rmdir()
        if root_created and root.exists() and not any(root.iterdir()):
            root.rmdir()
        raise
    package = get_postmortem(
        final_path,
        storage_root=root,
        locked_storage_root=locked_storage_root,
        project_root=project_root,
        config_path=config_path,
        strict=True,
    )
    if not isinstance(package, PostmortemPackage):
        raise PostmortemStoreError("Created Postmortem failed strict verification")
    return package


def derive_postmortem_superseded_by(
    postmortem_id: str,
    *,
    storage_root: Path,
    locked_storage_root: Path,
    project_root: Path = PROJECT_ROOT,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> list[str]:
    target_path = _locate_postmortem_id(storage_root, postmortem_id)
    verify_postmortem(
        target_path,
        storage_root=storage_root,
        locked_storage_root=locked_storage_root,
        project_root=project_root,
        config_path=config_path,
        strict=True,
        verify_code_snapshot=False,
    )
    target = PostmortemManifest.model_validate(_read_json(target_path / "manifest.json"))
    children: list[tuple[datetime, str]] = []
    for package in _iter_package_directories(storage_root):
        if package == target_path:
            continue
        report = verify_postmortem(
            package,
            storage_root=storage_root,
            locked_storage_root=locked_storage_root,
            project_root=project_root,
            config_path=config_path,
            strict=False,
            verify_code_snapshot=False,
        )
        if not report.is_trusted:
            continue
        manifest = PostmortemManifest.model_validate(_read_json(package / "manifest.json"))
        if (
            manifest.supersedes == target.postmortem_id
            and manifest.forecast_id == target.forecast_id
        ):
            children.append((manifest.created_at, manifest.postmortem_id))
    return [identifier for _, identifier in sorted(children)]


def get_postmortem(
    postmortem: str | Path,
    *,
    storage_root: Path,
    locked_storage_root: Path,
    project_root: Path = PROJECT_ROOT,
    config_path: Path = DEFAULT_CONFIG_PATH,
    strict: bool = True,
) -> PostmortemPackage | PostmortemVerificationReport:
    package = _resolve_package_reference(postmortem, storage_root=storage_root)
    report = verify_postmortem(
        package,
        storage_root=storage_root,
        locked_storage_root=locked_storage_root,
        project_root=project_root,
        config_path=config_path,
        strict=strict,
    )
    if not report.is_trusted:
        return report
    payload = PostmortemActualInputPayload.model_validate(
        _read_json(package / "actual_input.json")
    )
    evaluation = PostmortemEvaluation.model_validate(
        _read_json(package / "evaluation.json")
    )
    lineage = PostmortemLineage.model_validate(_read_json(package / "lineage.json"))
    manifest = PostmortemManifest.model_validate(_read_json(package / "manifest.json"))
    return PostmortemPackage(
        package_path=package,
        actual_input_payload=payload,
        evaluation=evaluation,
        lineage=lineage,
        manifest=manifest,
        superseded_by=derive_postmortem_superseded_by(
            manifest.postmortem_id,
            storage_root=storage_root,
            locked_storage_root=locked_storage_root,
            project_root=project_root,
            config_path=config_path,
        ),
        verification=report,
    )


def list_postmortems(
    *,
    storage_root: Path,
    locked_storage_root: Path,
    project_root: Path = PROJECT_ROOT,
    config_path: Path = DEFAULT_CONFIG_PATH,
    strict: bool = True,
) -> list[PostmortemSummary]:
    summaries: list[PostmortemSummary] = []
    for package in _iter_package_directories(storage_root):
        report = verify_postmortem(
            package,
            storage_root=storage_root,
            locked_storage_root=locked_storage_root,
            project_root=project_root,
            config_path=config_path,
            strict=False,
        )
        if not report.is_trusted:
            if strict:
                raise PostmortemIntegrityError(report)
            continue
        manifest = PostmortemManifest.model_validate(_read_json(package / "manifest.json"))
        summaries.append(
            PostmortemSummary(
                postmortem_id=manifest.postmortem_id,
                forecast_id=manifest.forecast_id,
                fiscal_quarter=manifest.fiscal_quarter,
                created_at=manifest.created_at,
                package_path=package,
                supersedes=manifest.supersedes,
                superseded_by=derive_postmortem_superseded_by(
                    manifest.postmortem_id,
                    storage_root=storage_root,
                    locked_storage_root=locked_storage_root,
                    project_root=project_root,
                    config_path=config_path,
                ),
                verification=report,
            )
        )
    return sorted(summaries, key=lambda item: (item.created_at, item.postmortem_id))
