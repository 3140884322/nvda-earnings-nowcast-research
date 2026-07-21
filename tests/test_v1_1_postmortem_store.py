from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

import pandas as pd
import pytest

from src.current_forecast.locked_store import canonical_json_bytes, create_locked_forecast
from src.current_forecast.models import CurrentQuarterForecastInput
from src.current_forecast.postmortem import PostEarningsActualInput, PostmortemPackage
from src.current_forecast.postmortem_store import (
    EXPECTED_FILES,
    PostmortemIntegrityError,
    PostmortemPreconditionError,
    create_postmortem,
    derive_postmortem_superseded_by,
    get_postmortem,
    list_postmortems,
    verify_postmortem,
)


UTC = timezone.utc
FORECAST_CREATED = datetime(2026, 5, 21, 13, tzinfo=UTC)
POSTMORTEM_CREATED = datetime(2026, 8, 20, 21, tzinfo=UTC)


def _history() -> pd.DataFrame:
    quarters = [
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
                    datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=index)
                ).isoformat(),
                "actual_availability_precision": "exact_time",
                "data_status": "validated",
            }
            for index, (year, quarter) in enumerate(quarters)
        ]
    )


def _forecast_input(*, target_quarter: str = "Q2") -> CurrentQuarterForecastInput:
    return CurrentQuarterForecastInput(
        target_fiscal_year=2027,
        target_fiscal_quarter=target_quarter,
        forecast_as_of_at=datetime(2026, 5, 21, 12, tzinfo=UTC),
        guidance_low="88.2",
        guidance_high="91.8",
        guidance_published_at=datetime(2026, 5, 20, 20, tzinfo=UTC),
        guidance_availability_precision="exact_time",
        guidance_source="Official NVIDIA earnings release",
    )


def _actual(*, quarter: str = "FY2027 Q2", **overrides) -> PostEarningsActualInput:
    values = {
        "fiscal_quarter": quarter,
        "actual_revenue": "95",
        "actual_published_at": datetime(2026, 8, 20, 20, tzinfo=UTC),
        "actual_availability_precision": "exact_time",
        "actual_source": "Official NVIDIA earnings release",
    }
    values.update(overrides)
    return PostEarningsActualInput(**values)


@pytest.fixture
def roots(tmp_path: Path):
    locked_root = tmp_path / "locked"
    postmortem_root = tmp_path / "postmortems"
    forecast = create_locked_forecast(
        current_input=_forecast_input(),
        historical_quarters=_history(),
        storage_root=locked_root,
        created_at=FORECAST_CREATED,
    )
    return locked_root, postmortem_root, forecast


def _create(
    roots,
    *,
    actual_input: PostEarningsActualInput | None = None,
    created_at: datetime = POSTMORTEM_CREATED,
    postmortem_id: str | None = None,
    supersedes: str | None = None,
    failure_injector=None,
) -> PostmortemPackage:
    locked_root, postmortem_root, forecast = roots
    package = create_postmortem(
        forecast_id=forecast.manifest.forecast_id,
        actual_input=actual_input or _actual(),
        locked_storage_root=locked_root,
        storage_root=postmortem_root,
        created_at=created_at,
        postmortem_id=postmortem_id or str(uuid4()),
        supersedes=supersedes,
        _failure_injector=failure_injector,
    )
    assert isinstance(package, PostmortemPackage)
    return package


def _rewrite_manifest(package_path: Path, mutate) -> None:
    path = package_path / "manifest.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    mutate(payload)
    preimage = dict(payload)
    preimage.pop("manifest_hash", None)
    payload["manifest_hash"] = sha256(canonical_json_bytes(preimage)).hexdigest()
    path.write_bytes(canonical_json_bytes(payload))


def test_successful_postmortem_creates_exactly_four_files(roots):
    package = _create(roots)
    assert {item.name for item in package.package_path.iterdir()} == EXPECTED_FILES
    assert package.verification.is_trusted
    assert package.verification.status == "valid"


def test_postmortem_does_not_modify_locked_forecast_bytes(roots):
    _, _, forecast = roots
    before = {
        item.name: sha256(item.read_bytes()).hexdigest()
        for item in forecast.package_path.iterdir()
        if item.is_file()
    }
    _create(roots)
    after = {
        item.name: sha256(item.read_bytes()).hexdigest()
        for item in forecast.package_path.iterdir()
        if item.is_file()
    }
    assert after == before


def test_source_forecast_manifest_hash_is_bound_in_all_files(roots):
    package = _create(roots)
    expected = roots[2].manifest.manifest_hash
    assert package.manifest.source_forecast_manifest_hash == expected
    assert package.evaluation.source_forecast_manifest_hash == expected
    assert package.lineage.source_forecast_manifest_hash == expected


@pytest.mark.parametrize(
    "filename", ["actual_input.json", "evaluation.json", "lineage.json"]
)
def test_content_modification_is_detected(roots, filename):
    package = _create(roots)
    path = package.package_path / filename
    path.write_bytes(path.read_bytes() + b" ")
    report = verify_postmortem(
        package.package_path,
        storage_root=roots[1],
        locked_storage_root=roots[0],
    )
    assert not report.is_trusted
    assert report.status == "content_hash_mismatch"


def test_manifest_modification_is_detected(roots):
    package = _create(roots)
    path = package.package_path / "manifest.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["actual_source"] = "tampered"
    path.write_bytes(canonical_json_bytes(payload))
    report = verify_postmortem(
        package.package_path,
        storage_root=roots[1],
        locked_storage_root=roots[0],
    )
    assert report.status == "manifest_hash_mismatch"
    assert not report.is_trusted


@pytest.mark.parametrize("filename", sorted(EXPECTED_FILES))
def test_missing_required_file_is_detected(roots, filename):
    package = _create(roots)
    (package.package_path / filename).unlink()
    report = verify_postmortem(
        package.package_path,
        storage_root=roots[1],
        locked_storage_root=roots[0],
    )
    assert report.status == "missing_file"
    assert not report.is_trusted


def test_unknown_file_is_warning_not_trusted_content(roots):
    package = _create(roots)
    (package.package_path / "unexpected.txt").write_text("ignored", encoding="utf-8")
    report = verify_postmortem(
        package.package_path,
        storage_root=roots[1],
        locked_storage_root=roots[0],
    )
    assert report.is_trusted
    assert report.status == "unexpected_file_warning"
    assert report.unexpected_files == ["unexpected.txt"]
    assert report.warnings == ["unexpected_file:unexpected.txt"]


@pytest.mark.parametrize("nonempty", [False, True])
def test_existing_final_directory_is_not_overwritten(roots, nonempty):
    identifier = str(uuid4())
    locked_root, postmortem_root, forecast = roots
    package_name = f"20260820T210000000000Z_{identifier}"
    final = (
        postmortem_root
        / forecast.manifest.fiscal_quarter
        / forecast.manifest.forecast_id
        / package_name
    )
    final.mkdir(parents=True)
    if nonempty:
        (final / "sentinel.txt").write_text("keep", encoding="utf-8")

    with pytest.raises((FileExistsError, PostmortemPreconditionError)):
        _create(roots, postmortem_id=identifier)

    if nonempty:
        assert (final / "sentinel.txt").read_text(encoding="utf-8") == "keep"
    else:
        assert not any(final.iterdir())


def test_write_failure_leaves_no_partial_package(roots):
    def fail(stage: str) -> None:
        if stage == "after_evaluation.json":
            raise OSError("injected failure")

    with pytest.raises(OSError, match="injected"):
        _create(roots, failure_injector=fail)

    assert not list(roots[1].rglob("manifest.json")) if roots[1].exists() else True
    assert not any(
        item.name.startswith(".tmp_postmortem_") for item in roots[1].rglob("*")
    ) if roots[1].exists() else True


def test_concurrent_same_id_cannot_overwrite(roots):
    identifier = str(uuid4())

    def create_once():
        return _create(roots, postmortem_id=identifier)

    outcomes = []
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(create_once) for _ in range(2)]
        for future in futures:
            try:
                outcomes.append(future.result())
            except (FileExistsError, PostmortemPreconditionError):
                outcomes.append("collision")
    assert sum(isinstance(item, PostmortemPackage) for item in outcomes) == 1
    assert sum(item == "collision" for item in outcomes) == 1
    assert len(list(roots[1].rglob("manifest.json"))) == 1


def test_same_forecast_can_have_append_only_superseding_version(roots):
    first = _create(roots)
    first_manifest = (first.package_path / "manifest.json").read_bytes()
    second = _create(
        roots,
        created_at=POSTMORTEM_CREATED + timedelta(seconds=1),
        supersedes=first.manifest.postmortem_id,
    )
    assert second.manifest.supersedes == first.manifest.postmortem_id
    assert (first.package_path / "manifest.json").read_bytes() == first_manifest
    assert derive_postmortem_superseded_by(
        first.manifest.postmortem_id,
        storage_root=roots[1],
        locked_storage_root=roots[0],
    ) == [second.manifest.postmortem_id]


def test_cross_forecast_supersedes_is_rejected(tmp_path):
    locked_root = tmp_path / "locked"
    postmortem_root = tmp_path / "postmortems"
    first_forecast = create_locked_forecast(
        current_input=_forecast_input(),
        historical_quarters=_history(),
        storage_root=locked_root,
        created_at=FORECAST_CREATED,
    )
    second_forecast = create_locked_forecast(
        current_input=_forecast_input(target_quarter="Q3"),
        historical_quarters=_history(),
        storage_root=locked_root,
        created_at=FORECAST_CREATED + timedelta(seconds=1),
    )
    first = create_postmortem(
        forecast_id=first_forecast.manifest.forecast_id,
        actual_input=_actual(),
        locked_storage_root=locked_root,
        storage_root=postmortem_root,
        created_at=POSTMORTEM_CREATED,
    )
    with pytest.raises(PostmortemPreconditionError, match="same locked forecast"):
        create_postmortem(
            forecast_id=second_forecast.manifest.forecast_id,
            actual_input=_actual(quarter="FY2027 Q3"),
            locked_storage_root=locked_root,
            storage_root=postmortem_root,
            created_at=POSTMORTEM_CREATED + timedelta(seconds=1),
            supersedes=first.manifest.postmortem_id,
        )


def test_self_supersedes_is_rejected(roots):
    identifier = str(uuid4())
    with pytest.raises(PostmortemPreconditionError, match="cannot supersede itself"):
        _create(roots, postmortem_id=identifier, supersedes=identifier)


def test_supersedes_cycle_is_detected(roots):
    first = _create(roots)
    second = _create(
        roots,
        created_at=POSTMORTEM_CREATED + timedelta(seconds=1),
        supersedes=first.manifest.postmortem_id,
    )
    _rewrite_manifest(
        first.package_path,
        lambda payload: payload.update(supersedes=second.manifest.postmortem_id),
    )
    report = verify_postmortem(
        second.package_path,
        storage_root=roots[1],
        locked_storage_root=roots[0],
    )
    assert report.status == "supersedes_invalid"
    assert not report.is_trusted


def test_source_forecast_corruption_invalidates_postmortem(roots):
    package = _create(roots)
    source_path = roots[2].package_path / "forecast.json"
    source_path.write_bytes(source_path.read_bytes() + b" ")
    report = verify_postmortem(
        package.package_path,
        storage_root=roots[1],
        locked_storage_root=roots[0],
    )
    assert report.status == "source_forecast_invalid"
    assert not report.is_trusted


def test_source_forecast_manifest_mismatch_is_distinct(roots):
    package = _create(roots)
    fake_hash = "0" * 64
    for filename in ("evaluation.json", "lineage.json"):
        path = package.package_path / filename
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["source_forecast_manifest_hash"] = fake_hash
        path.write_bytes(canonical_json_bytes(payload))

    def update_manifest(payload):
        payload["source_forecast_manifest_hash"] = fake_hash
        for filename in ("evaluation.json", "lineage.json"):
            payload["content_hashes"][filename] = sha256(
                (package.package_path / filename).read_bytes()
            ).hexdigest()

    _rewrite_manifest(package.package_path, update_manifest)
    report = verify_postmortem(
        package.package_path,
        storage_root=roots[1],
        locked_storage_root=roots[0],
    )
    assert report.status == "source_forecast_manifest_mismatch"
    assert not report.is_trusted


def test_get_is_strict_by_default(roots):
    package = _create(roots)
    (package.package_path / "evaluation.json").write_bytes(b"{}\n")
    with pytest.raises(PostmortemIntegrityError):
        get_postmortem(
            package.manifest.postmortem_id,
            storage_root=roots[1],
            locked_storage_root=roots[0],
        )


def test_list_returns_strict_verified_summaries(roots):
    package = _create(roots)
    summaries = list_postmortems(
        storage_root=roots[1], locked_storage_root=roots[0]
    )
    assert [item.postmortem_id for item in summaries] == [package.manifest.postmortem_id]
    assert summaries[0].verification.is_trusted


def test_private_notes_are_excluded_by_default(roots):
    package = _create(roots, actual_input=_actual(notes="private note"))
    assert package.actual_input_payload.raw_input.notes is None
    assert b"private note" not in (package.package_path / "actual_input.json").read_bytes()


@pytest.mark.parametrize(
    "unsafe_source",
    ["/Users/example/private.txt", "person@example.com", "SEC_USER_AGENT=value"],
)
def test_sensitive_values_are_rejected_before_write(roots, unsafe_source):
    with pytest.raises(Exception):
        _create(roots, actual_input=_actual(actual_source=unsafe_source))
    assert not roots[1].exists() or not list(roots[1].rglob("manifest.json"))


def test_manifest_contains_required_audit_fields(roots):
    package = _create(roots)
    manifest = package.manifest
    assert manifest.forecast_id == roots[2].manifest.forecast_id
    assert manifest.actual_source == "Official NVIDIA earnings release"
    assert manifest.absolute_error == package.evaluation.absolute_error
    assert manifest.code_snapshot_hash == package.lineage.code_snapshot_hash.value
    assert manifest.git_commit.status in {"available", "unavailable"}


def test_unsafe_package_path_is_rejected(roots, tmp_path):
    report = verify_postmortem(
        tmp_path / "outside" / "package",
        storage_root=roots[1],
        locked_storage_root=roots[0],
    )
    assert report.status == "unsafe_path"
    assert not report.is_trusted


def test_storage_does_not_use_network_or_model_training():
    source = Path("src/current_forecast/postmortem_store.py").read_text(encoding="utf-8")
    assert "requests" not in source
    assert "fit(" not in source
    assert "train_test_split" not in source
