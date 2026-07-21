from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from hashlib import sha256
import inspect
import json
from pathlib import Path
import shutil
from uuid import uuid4

import pandas as pd
import pytest

from src.current_forecast.locked_store import (
    EXPECTED_FILES,
    LockedForecastIntegrityError,
    LockedForecastPreconditionError,
    canonical_json_bytes,
    create_locked_forecast,
    derive_superseded_by,
    detect_git_commit,
    get_locked_forecast,
    list_locked_forecasts,
    normalize_fiscal_quarter_directory,
    safe_path_under_root,
    verify_locked_forecast,
)
from src.current_forecast.models import (
    CurrentQuarterForecastInput,
    LockedForecastPackage,
    LockedForecastVerificationReport,
)
from src.current_forecast.service import (
    PROJECT_ROOT,
    build_current_quarter_forecast,
    calculate_code_snapshot_hash,
    load_current_forecast_config,
)


UTC = timezone.utc
CREATED_AT = datetime(2026, 7, 21, 12, tzinfo=UTC)


def _current_input(**overrides: object) -> CurrentQuarterForecastInput:
    values: dict[str, object] = {
        "target_fiscal_year": 2027,
        "target_fiscal_quarter": "Q2",
        "forecast_as_of_at": datetime(2026, 5, 21, 12, tzinfo=UTC),
        "guidance_low": "88.2",
        "guidance_high": "91.8",
        "guidance_midpoint": "90",
        "guidance_published_at": datetime(2026, 5, 20, 20, tzinfo=UTC),
        "guidance_availability_precision": "exact_time",
        "guidance_source_url": "https://www.sec.gov/Archives/edgar/example",
    }
    values.update(overrides)
    return CurrentQuarterForecastInput(**values)


def _historical_rows(count: int = 10) -> pd.DataFrame:
    quarter_keys = [
        (2024, "Q4"),
        (2025, "Q1"),
        (2025, "Q2"),
        (2025, "Q3"),
        (2025, "Q4"),
        (2026, "Q1"),
        (2026, "Q2"),
        (2026, "Q3"),
        (2026, "Q4"),
        (2027, "Q1"),
    ]
    return pd.DataFrame(
        [
            {
                "target_fiscal_year": year,
                "target_fiscal_quarter": quarter,
                "guidance_midpoint": "100",
                "actual_revenue": "110",
                "actual_available_at": (
                    datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=position)
                ).isoformat(),
                "actual_availability_precision": "exact_time",
                "data_status": "validated",
            }
            for position, (year, quarter) in enumerate(quarter_keys[:count])
        ]
    )


@pytest.fixture
def storage_root(tmp_path: Path) -> Path:
    return tmp_path / "locked"


def _create(
    storage_root: Path,
    *,
    current_input: CurrentQuarterForecastInput | None = None,
    history: pd.DataFrame | None = None,
    created_at: datetime = CREATED_AT,
    forecast_id: str | None = None,
    supersedes: str | None = None,
    failure_injector=None,
) -> LockedForecastPackage:
    package = create_locked_forecast(
        current_input=current_input or _current_input(),
        historical_quarters=_historical_rows() if history is None else history,
        storage_root=storage_root,
        created_at=created_at,
        forecast_id=forecast_id or str(uuid4()),
        supersedes=supersedes,
        _failure_injector=failure_injector,
    )
    assert isinstance(package, LockedForecastPackage)
    return package


def _rewrite_manifest(package_path: Path, mutate) -> None:
    manifest_path = package_path / "manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    mutate(payload)
    preimage = dict(payload)
    preimage.pop("manifest_hash", None)
    payload["manifest_hash"] = sha256(canonical_json_bytes(preimage)).hexdigest()
    manifest_path.write_bytes(canonical_json_bytes(payload))


def test_successful_lock_creates_exactly_four_complete_files(storage_root):
    package = _create(storage_root)

    assert {item.name for item in package.package_path.iterdir()} == EXPECTED_FILES
    assert package.verification.is_trusted
    assert package.verification.status == "valid"
    assert package.manifest.fiscal_quarter == "FY2027_Q2"


def test_existing_forecast_id_cannot_be_overwritten(storage_root):
    forecast_id = str(uuid4())
    first = _create(storage_root, forecast_id=forecast_id)
    original_manifest = (first.package_path / "manifest.json").read_bytes()

    with pytest.raises(LockedForecastPreconditionError, match="already exists"):
        _create(storage_root, forecast_id=forecast_id)

    assert (first.package_path / "manifest.json").read_bytes() == original_manifest
    assert len(list_locked_forecasts(storage_root=storage_root)) == 1


def test_same_quarter_accepts_multiple_append_only_versions(storage_root):
    first = _create(storage_root)
    second = _create(storage_root, created_at=CREATED_AT + timedelta(seconds=1))

    assert first.manifest.forecast_id != second.manifest.forecast_id
    assert len(list_locked_forecasts(storage_root=storage_root)) == 2


def test_same_microsecond_does_not_collide_when_uuid_differs(storage_root):
    first = _create(storage_root, created_at=CREATED_AT)
    second = _create(storage_root, created_at=CREATED_AT)

    assert first.package_path != second.package_path
    assert first.package_path.exists() and second.package_path.exists()


def test_mid_write_failure_leaves_no_final_or_temporary_directory(storage_root):
    def fail(stage: str) -> None:
        if stage == "after_forecast.json":
            raise OSError("injected write failure")

    with pytest.raises(OSError, match="injected"):
        _create(storage_root, failure_injector=fail)

    assert not storage_root.exists() or not list(storage_root.rglob("*"))


def test_failure_before_rename_cleans_temporary_directory(storage_root):
    def fail(stage: str) -> None:
        if stage == "before_rename":
            raise RuntimeError("stop before atomic rename")

    with pytest.raises(RuntimeError, match="before atomic rename"):
        _create(storage_root, failure_injector=fail)

    assert not storage_root.exists() or not any(
        item.name.startswith(".tmp_locked_") for item in storage_root.rglob("*")
    )
    assert not list(storage_root.rglob("manifest.json")) if storage_root.exists() else True


@pytest.mark.parametrize("filename", ["input.json", "forecast.json", "lineage.json"])
def test_content_file_modification_is_detected(storage_root, filename):
    package = _create(storage_root)
    path = package.package_path / filename
    path.write_bytes(path.read_bytes() + b" ")

    report = verify_locked_forecast(package.package_path, storage_root=storage_root)

    assert not report.is_trusted
    assert report.status == "content_hash_mismatch"
    assert f"content_hash_mismatch:{filename}" in report.issues


def test_manifest_modification_is_detected(storage_root):
    package = _create(storage_root)
    path = package.package_path / "manifest.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["model_name"] = "tampered"
    path.write_bytes(canonical_json_bytes(payload))

    report = verify_locked_forecast(package.package_path, storage_root=storage_root)

    assert not report.is_trusted
    assert report.status == "manifest_hash_mismatch"


def test_schema_invalid_is_distinct_after_hashes_are_consistently_rewritten(storage_root):
    package = _create(storage_root)
    forecast_path = package.package_path / "forecast.json"
    forecast_payload = json.loads(forecast_path.read_text(encoding="utf-8"))
    forecast_payload.pop("midpoint_forecast")
    rewritten = canonical_json_bytes(forecast_payload)
    forecast_path.write_bytes(rewritten)

    def update_manifest(payload):
        payload["content_hashes"]["forecast.json"] = sha256(rewritten).hexdigest()

    _rewrite_manifest(package.package_path, update_manifest)
    report = verify_locked_forecast(package.package_path, storage_root=storage_root)

    assert not report.is_trusted
    assert report.status == "schema_invalid"


@pytest.mark.parametrize("filename", sorted(EXPECTED_FILES))
def test_deleted_required_file_is_reported(storage_root, filename):
    package = _create(storage_root)
    (package.package_path / filename).unlink()

    report = verify_locked_forecast(package.package_path, storage_root=storage_root)

    assert report.status == "missing_file"
    assert not report.is_trusted


def test_unknown_file_produces_warning_without_becoming_trusted_content(storage_root):
    package = _create(storage_root)
    (package.package_path / "unexpected.txt").write_text("not hashed", encoding="utf-8")

    report = verify_locked_forecast(package.package_path, storage_root=storage_root)

    assert report.is_trusted
    assert report.status == "valid"
    assert report.unexpected_files == ["unexpected.txt"]
    assert report.warnings == ["unexpected_file:unexpected.txt"]


def test_manifest_hash_excludes_its_own_field(storage_root):
    package = _create(storage_root)
    payload = json.loads((package.package_path / "manifest.json").read_text())
    supplied = payload.pop("manifest_hash")

    assert sha256(canonical_json_bytes(payload)).hexdigest() == supplied


def test_canonical_json_ignores_dictionary_insertion_order():
    first = {"z": 1, "a": {"y": 2, "b": 3}}
    second = {"a": {"b": 3, "y": 2}, "z": 1}

    assert canonical_json_bytes(first) == canonical_json_bytes(second)
    assert canonical_json_bytes(first).endswith(b"\n")


def test_canonical_json_decimal_and_datetime_are_stable():
    payload = canonical_json_bytes(
        {
            "amount": Decimal("90"),
            "beat_pct": Decimal("0.1"),
            "created_at": datetime(2026, 7, 21, 20, tzinfo=timezone(timedelta(hours=8))),
        }
    )

    assert payload == (
        b'{"amount":"90.000000","beat_pct":"0.10000000",'
        b'"created_at":"2026-07-21T12:00:00Z"}\n'
    )


def test_canonical_json_rejects_nan_and_infinity():
    with pytest.raises(ValueError, match="NaN or Infinity"):
        canonical_json_bytes({"bad": float("nan")})


def test_locked_bytes_do_not_contain_project_absolute_path(storage_root):
    package = _create(storage_root)
    combined = b"".join(path.read_bytes() for path in package.package_path.iterdir())

    assert str(PROJECT_ROOT).encode() not in combined
    assert str(Path.home()).encode() not in combined


@pytest.mark.parametrize(
    "unsafe",
    ["../FY2027_Q2", "FY2027_Q2/../../escape", "/tmp/FY2027_Q2", "FY2027-Q2"],
)
def test_fiscal_quarter_path_traversal_and_invalid_labels_are_rejected(unsafe):
    with pytest.raises(ValueError, match="Fiscal quarter"):
        normalize_fiscal_quarter_directory(unsafe)


def test_target_path_component_cannot_escape_storage_root(tmp_path):
    with pytest.raises(LockedForecastPreconditionError, match="Unsafe"):
        safe_path_under_root(tmp_path / "locked", "FY2027_Q2", "../escape")
    with pytest.raises(LockedForecastPreconditionError, match="Unsafe"):
        safe_path_under_root(tmp_path / "locked", "/absolute")


def test_symlink_escape_is_rejected_without_writing_outside(storage_root, tmp_path):
    storage_root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (storage_root / "FY2027_Q2").symlink_to(outside, target_is_directory=True)

    with pytest.raises(LockedForecastPreconditionError, match="Symbolic-link"):
        _create(storage_root)

    assert not list(outside.iterdir())


def test_valid_supersedes_link_and_dynamic_reverse_link(storage_root):
    first = _create(storage_root)
    old_manifest = (first.package_path / "manifest.json").read_bytes()
    second = _create(
        storage_root,
        created_at=CREATED_AT + timedelta(minutes=1),
        supersedes=first.manifest.forecast_id,
    )

    assert second.manifest.supersedes == first.manifest.forecast_id
    assert derive_superseded_by(
        first.manifest.forecast_id, storage_root=storage_root
    ) == [second.manifest.forecast_id]
    assert (first.package_path / "manifest.json").read_bytes() == old_manifest
    assert "superseded_by" not in json.loads(old_manifest)


def test_forecast_cannot_supersede_itself(storage_root):
    forecast_id = str(uuid4())

    with pytest.raises(LockedForecastPreconditionError, match="itself"):
        _create(
            storage_root,
            forecast_id=forecast_id,
            supersedes=forecast_id,
        )

    assert not storage_root.exists()


def test_nonexistent_supersedes_reference_is_rejected_without_writes(storage_root):
    with pytest.raises(LockedForecastPreconditionError, match="does not exist"):
        _create(storage_root, supersedes=str(uuid4()))

    assert not storage_root.exists()


def test_cross_quarter_supersedes_is_rejected(storage_root):
    first = _create(storage_root)
    q3_input = _current_input(target_fiscal_quarter="Q3")

    with pytest.raises(LockedForecastPreconditionError, match="same fiscal quarter"):
        _create(
            storage_root,
            current_input=q3_input,
            created_at=CREATED_AT + timedelta(minutes=1),
            supersedes=first.manifest.forecast_id,
        )

    assert len(list_locked_forecasts(storage_root=storage_root)) == 1


def test_future_supersedes_reference_is_rejected(storage_root):
    future = _create(storage_root, created_at=CREATED_AT + timedelta(days=1))

    with pytest.raises(LockedForecastPreconditionError, match="future forecast"):
        _create(
            storage_root,
            created_at=CREATED_AT,
            supersedes=future.manifest.forecast_id,
        )


def test_supersedes_cycle_is_detected(storage_root):
    first = _create(storage_root)
    second = _create(
        storage_root,
        created_at=CREATED_AT + timedelta(minutes=1),
        supersedes=first.manifest.forecast_id,
    )
    _rewrite_manifest(
        first.package_path,
        lambda payload: payload.update({"supersedes": second.manifest.forecast_id}),
    )

    report = verify_locked_forecast(first.package_path, storage_root=storage_root)

    assert not report.is_trusted
    assert report.status == "supersedes_invalid"
    assert "cycle" in " ".join(report.issues).lower()


def test_get_defaults_to_strict_integrity_verification(storage_root):
    package = _create(storage_root)
    (package.package_path / "input.json").write_bytes(b"{}\n")

    with pytest.raises(LockedForecastIntegrityError):
        get_locked_forecast(package.manifest.forecast_id, storage_root=storage_root)


def test_non_strict_get_returns_untrusted_structured_report(storage_root):
    package = _create(storage_root)
    (package.package_path / "forecast.json").write_bytes(b"{}\n")

    result = get_locked_forecast(
        package.manifest.forecast_id,
        storage_root=storage_root,
        strict=False,
    )

    assert isinstance(result, LockedForecastVerificationReport)
    assert not result.is_trusted
    assert result.status == "content_hash_mismatch"


def _copy_code_snapshot(source_root: Path, target_root: Path, paths: list[str]) -> None:
    for relative in paths:
        source = source_root / relative
        target = target_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def test_code_snapshot_file_content_change_changes_hash(tmp_path):
    paths = load_current_forecast_config()["code_snapshot"]["included_paths"]
    copied = tmp_path / "copy"
    _copy_code_snapshot(PROJECT_ROOT, copied, paths)
    before = calculate_code_snapshot_hash(project_root=copied, included_paths=paths)
    target = copied / paths[-1]
    target.write_bytes(target.read_bytes() + b"\n")
    after = calculate_code_snapshot_hash(project_root=copied, included_paths=paths)

    assert before.value != after.value


def test_code_snapshot_order_and_absolute_project_root_do_not_change_hash(tmp_path):
    paths = load_current_forecast_config()["code_snapshot"]["included_paths"]
    first_root = tmp_path / "first"
    second_root = tmp_path / "different" / "absolute" / "root"
    _copy_code_snapshot(PROJECT_ROOT, first_root, paths)
    _copy_code_snapshot(PROJECT_ROOT, second_root, paths)

    first = calculate_code_snapshot_hash(project_root=first_root, included_paths=paths)
    second = calculate_code_snapshot_hash(
        project_root=second_root, included_paths=list(reversed(paths))
    )

    assert first.value == second.value
    assert first.included_paths == sorted(paths)


def test_code_snapshot_unverifiable_is_reported_without_faking_content_tamper(
    storage_root, tmp_path
):
    package = _create(storage_root)
    report = verify_locked_forecast(
        package.package_path,
        storage_root=storage_root,
        project_root=tmp_path / "missing_current_code",
    )

    assert report.is_trusted
    assert report.status == "code_snapshot_unverifiable"
    assert report.warnings == ["current_code_snapshot_cannot_be_recomputed"]


def test_missing_code_snapshot_file_rejects_lock_before_storage(tmp_path, storage_root):
    with pytest.raises(FileNotFoundError, match="Code snapshot file missing"):
        create_locked_forecast(
            current_input=_current_input(),
            historical_quarters=_historical_rows(),
            storage_root=storage_root,
            project_root=tmp_path / "missing_project",
            config_path=PROJECT_ROOT / "config/current_forecast.yaml",
        )

    assert not storage_root.exists()


def test_git_commit_unavailable_is_recorded_honestly(storage_root, tmp_path):
    package = _create(storage_root)
    standalone = tmp_path / "not_git"
    standalone.mkdir()
    (standalone / "core.py").write_text("x = 1\n", encoding="utf-8")

    assert package.manifest.git_commit.status == "unavailable"
    assert package.manifest.git_commit.value is None
    assert detect_git_commit(
        project_root=standalone, included_paths=["core.py"]
    ).status == "unavailable"


def test_consensus_missing_does_not_block_lock_and_is_explicit(storage_root):
    package = _create(storage_root)

    assert package.manifest.consensus_status == "unavailable"
    assert package.lineage.consensus.status == "unavailable"
    assert package.forecast.expectations_gap.classification == "consensus_unavailable"


def test_available_consensus_is_preserved_with_observation_lineage(storage_root):
    current = _current_input(
        consensus_revenue="95",
        consensus_observed_at=datetime(2026, 5, 20, 18, tzinfo=UTC),
        consensus_source="Audited consensus observation",
        consensus_availability_precision="exact_time",
    )
    package = _create(storage_root, current_input=current)

    assert package.manifest.consensus_status == "available"
    assert package.lineage.consensus.source == "Audited consensus observation"
    assert package.lineage.consensus.observed_at == datetime(2026, 5, 20, 18, tzinfo=UTC)


def test_as_of_failure_rejects_lock_without_creating_storage(storage_root):
    current = _current_input(
        guidance_published_at=datetime(2026, 5, 21, 12, 1, tzinfo=UTC)
    )

    with pytest.raises(LockedForecastPreconditionError, match="as-of"):
        _create(storage_root, current_input=current)

    assert not storage_root.exists()


def test_insufficient_evidence_rejects_lock_without_creating_storage(storage_root):
    with pytest.raises(LockedForecastPreconditionError, match="sufficient"):
        _create(storage_root, history=_historical_rows(7))

    assert not storage_root.exists()


def test_current_target_actual_is_excluded_from_locked_forecast(storage_root):
    history = pd.concat(
        [
            _historical_rows(),
            pd.DataFrame(
                [
                    {
                        "target_fiscal_year": 2027,
                        "target_fiscal_quarter": "Q2",
                        "guidance_midpoint": "1",
                        "actual_revenue": "9999",
                        "actual_available_at": "2026-05-01T00:00:00+00:00",
                        "actual_availability_precision": "exact_time",
                        "data_status": "validated",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    package = _create(storage_root, history=history)

    assert package.manifest.historical_sample_count == 10
    assert "FY2027 Q2" not in package.manifest.included_historical_quarters
    assert package.lineage.excluded_historical_quarters["FY2027 Q2"] == (
        "target_quarter_excluded"
    )


def test_actual_after_forecast_as_of_is_excluded_from_locked_forecast(storage_root):
    history = _historical_rows()
    history.loc[9, "actual_available_at"] = "2026-05-21T12:00:01+00:00"
    package = _create(storage_root, history=history)

    assert package.manifest.historical_sample_count == 9
    assert "FY2027 Q1" not in package.manifest.included_historical_quarters


def test_date_only_same_day_actual_is_excluded_from_locked_forecast(storage_root):
    history = _historical_rows()
    history.loc[9, "actual_available_at"] = "2026-05-21T00:00:00+00:00"
    history.loc[9, "actual_availability_precision"] = "date_only"
    package = _create(storage_root, history=history)

    assert package.manifest.historical_sample_count == 9
    assert package.lineage.excluded_historical_quarters["FY2027 Q1"] == (
        "actual_not_available_as_of_forecast"
    )


def test_lock_recalculates_authoritative_forecast_instead_of_accepting_preview(storage_root):
    history = _historical_rows()
    preview = build_current_quarter_forecast(
        current_input=_current_input(),
        historical_quarters=history,
        generated_at=CREATED_AT,
    )
    changed_history = history.copy()
    changed_history.loc[0, "actual_revenue"] = "200"

    package = _create(storage_root, history=changed_history)

    assert preview.historical_beat.point_forecast == Decimal("99.000000")
    assert package.forecast.historical_beat.point_forecast != (
        preview.historical_beat.point_forecast
    )
    assert "forecast_result" not in inspect.signature(create_locked_forecast).parameters


def test_lineage_records_all_included_history_dates_and_precision(storage_root):
    package = _create(storage_root)

    assert len(package.lineage.included_historical_actuals) == 10
    assert all(
        row.availability_precision == "exact_time"
        for row in package.lineage.included_historical_actuals
    )
    assert package.lineage.code_snapshot_hash.value == package.manifest.code_snapshot_hash


def test_private_notes_are_excluded_by_default(storage_root):
    package = _create(storage_root, current_input=_current_input(notes="private memo"))
    combined = b"".join(path.read_bytes() for path in package.package_path.iterdir())

    assert b"private memo" not in combined
    assert package.input_payload.raw_input.notes is None


def test_personal_email_or_local_path_is_rejected_before_write(storage_root):
    with pytest.raises(LockedForecastPreconditionError, match="contact value"):
        _create(storage_root, current_input=_current_input(guidance_source="person@example.com"))
    assert not storage_root.exists()

    with pytest.raises(LockedForecastPreconditionError, match="absolute path"):
        _create(
            storage_root,
            current_input=_current_input(guidance_source_url=None, guidance_source="/tmp/private"),
        )
    assert not storage_root.exists()


def test_list_and_get_return_structured_models(storage_root):
    package = _create(storage_root)
    listed = list_locked_forecasts(storage_root=storage_root)
    loaded = get_locked_forecast(package.manifest.forecast_id, storage_root=storage_root)

    assert len(listed) == 1
    assert listed[0].forecast_id == package.manifest.forecast_id
    assert isinstance(loaded, LockedForecastPackage)


def test_manifest_contains_required_audit_fields_and_safe_package_name(storage_root):
    package = _create(storage_root)
    manifest = package.manifest

    assert manifest.model_name == "Historical Guidance Beat Baseline"
    assert manifest.historical_sample_count == len(
        manifest.included_historical_quarters
    )
    assert set(manifest.content_hashes) == {
        "input.json",
        "forecast.json",
        "lineage.json",
    }
    assert ":" not in package.package_path.name
    assert " " not in package.package_path.name
    assert all(not Path(item).is_absolute() for item in manifest.code_snapshot_files)


def test_gitignore_has_private_forecast_rules_without_ignoring_source():
    rules = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")

    assert "data/forecasts/locked/" in rules
    assert "data/forecasts/private/" in rules
    assert "data/manual_consensus.csv" in rules
    assert "src/current_forecast/" not in rules
    assert "config/current_forecast.yaml" not in rules
    assert "tests/" not in rules


def test_locked_store_remains_decoupled_from_streamlit():
    import src.current_forecast.locked_store as locked_store

    source = inspect.getsource(locked_store)
    assert "import streamlit" not in source
    assert "import app" not in source


def test_locked_store_does_not_use_network(monkeypatch, storage_root):
    def fail_network(*_args, **_kwargs):
        raise AssertionError("locked forecast tests must remain offline")

    monkeypatch.setattr("requests.sessions.Session.request", fail_network)

    assert _create(storage_root).verification.is_trusted
