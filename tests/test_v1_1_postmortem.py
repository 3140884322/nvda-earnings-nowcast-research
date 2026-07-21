from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from src.current_forecast.locked_store import (
    LockedForecastIntegrityError,
    create_locked_forecast,
)
from src.current_forecast.models import CurrentQuarterForecastInput
from src.current_forecast.postmortem import (
    PostEarningsActualInput,
    PostmortemValidationError,
    RevenueResultClassification,
    build_postmortem_preview,
    classify_revenue_error,
    preview_is_stale,
)


UTC = timezone.utc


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


def _forecast_input(*, consensus: bool = False) -> CurrentQuarterForecastInput:
    values: dict[str, object] = {
        "target_fiscal_year": 2027,
        "target_fiscal_quarter": "Q2",
        "forecast_as_of_at": datetime(2026, 5, 21, 12, tzinfo=UTC),
        "guidance_low": "88.2",
        "guidance_high": "91.8",
        "guidance_published_at": datetime(2026, 5, 20, 20, tzinfo=UTC),
        "guidance_availability_precision": "exact_time",
        "guidance_source": "Official NVIDIA earnings release",
    }
    if consensus:
        values.update(
            consensus_revenue="96",
            consensus_observed_at=datetime(2026, 5, 21, 10, tzinfo=UTC),
            consensus_source="Documented consensus snapshot",
            consensus_availability_precision="exact_time",
        )
    return CurrentQuarterForecastInput(**values)


def _actual(**overrides: object) -> PostEarningsActualInput:
    values: dict[str, object] = {
        "fiscal_quarter": "FY2027 Q2",
        "actual_revenue": "95",
        "actual_revenue_unit": "USD_billions",
        "actual_published_at": datetime(2026, 8, 20, 20, tzinfo=UTC),
        "actual_availability_precision": "exact_time",
        "actual_source": "Official NVIDIA earnings release",
    }
    values.update(overrides)
    return PostEarningsActualInput(**values)


@pytest.fixture
def locked_package(tmp_path: Path):
    root = tmp_path / "locked"
    package = create_locked_forecast(
        current_input=_forecast_input(),
        historical_quarters=_history(),
        storage_root=root,
        created_at=datetime(2026, 5, 21, 13, tzinfo=UTC),
    )
    return root, package


def test_valid_locked_forecast_generates_postmortem_preview(locked_package):
    root, package = locked_package

    preview = build_postmortem_preview(
        forecast_id=package.manifest.forecast_id,
        actual_input=_actual(),
        locked_storage_root=root,
    )

    assert preview.evaluation.locked_forecast_revenue == Decimal("99.000000")
    assert preview.evaluation.actual_revenue == Decimal("95.000000")
    assert preview.evaluation.source_forecast_manifest_hash == package.manifest.manifest_hash


def test_postmortem_uses_stored_forecast_and_does_not_rerun_model(
    locked_package, monkeypatch
):
    root, package = locked_package
    stored = package.forecast.historical_beat.point_forecast
    monkeypatch.setattr(
        "src.models.historical_guidance_beat_baseline.calculate_historical_guidance_beat",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("must not run")),
    )

    preview = build_postmortem_preview(
        forecast_id=package.manifest.forecast_id,
        actual_input=_actual(),
        locked_storage_root=root,
    )

    assert preview.evaluation.locked_forecast_revenue == stored


def test_corrupt_locked_forecast_is_rejected(locked_package):
    root, package = locked_package
    forecast_path = package.package_path / "forecast.json"
    forecast_path.write_bytes(forecast_path.read_bytes() + b" ")

    with pytest.raises(LockedForecastIntegrityError):
        build_postmortem_preview(
            forecast_id=package.manifest.forecast_id,
            actual_input=_actual(),
            locked_storage_root=root,
        )


def test_expected_source_manifest_hash_mismatch_is_rejected(locked_package):
    root, package = locked_package

    with pytest.raises(PostmortemValidationError, match="manifest hash mismatch"):
        build_postmortem_preview(
            forecast_id=package.manifest.forecast_id,
            actual_input=_actual(),
            locked_storage_root=root,
            expected_source_forecast_manifest_hash="0" * 64,
        )


def test_actual_fiscal_quarter_must_match_locked_target(locked_package):
    root, package = locked_package

    with pytest.raises(PostmortemValidationError, match="does not match"):
        build_postmortem_preview(
            forecast_id=package.manifest.forecast_id,
            actual_input=_actual(fiscal_quarter="FY2027 Q3"),
            locked_storage_root=root,
        )


def test_actual_exact_time_after_forecast_is_allowed(locked_package):
    root, package = locked_package
    preview = build_postmortem_preview(
        forecast_id=package.manifest.forecast_id,
        actual_input=_actual(
            actual_published_at=datetime(2026, 5, 21, 12, 0, 1, tzinfo=UTC)
        ),
        locked_storage_root=root,
    )
    assert preview.evaluation.actual_published_at > package.manifest.forecast_as_of_at


@pytest.mark.parametrize(
    "published_at",
    [
        datetime(2026, 5, 21, 11, 59, tzinfo=UTC),
        datetime(2026, 5, 21, 12, 0, tzinfo=UTC),
    ],
)
def test_actual_exact_time_not_after_forecast_is_rejected(
    locked_package, published_at
):
    root, package = locked_package
    with pytest.raises(PostmortemValidationError, match="later than"):
        build_postmortem_preview(
            forecast_id=package.manifest.forecast_id,
            actual_input=_actual(actual_published_at=published_at),
            locked_storage_root=root,
        )


def test_actual_date_only_same_day_is_rejected(locked_package):
    root, package = locked_package
    with pytest.raises(PostmortemValidationError, match="later UTC date"):
        build_postmortem_preview(
            forecast_id=package.manifest.forecast_id,
            actual_input=_actual(
                actual_published_at=datetime(2026, 5, 21, tzinfo=UTC),
                actual_availability_precision="date_only",
            ),
            locked_storage_root=root,
        )


def test_actual_date_only_later_date_is_allowed(locked_package):
    root, package = locked_package
    preview = build_postmortem_preview(
        forecast_id=package.manifest.forecast_id,
        actual_input=_actual(
            actual_published_at=datetime(2026, 5, 22, tzinfo=UTC),
            actual_availability_precision="date_only",
        ),
        locked_storage_root=root,
    )
    assert preview.evaluation.actual_revenue == Decimal("95.000000")


@pytest.mark.parametrize(
    ("value", "unit", "expected"),
    [
        ("95", "USD_billions", Decimal("95.000000")),
        ("95000", "USD_millions", Decimal("95.000000")),
        ("95000000000", "USD", Decimal("95.000000")),
    ],
)
def test_actual_revenue_units_normalize_to_usd_billions(
    locked_package, value, unit, expected
):
    root, package = locked_package
    preview = build_postmortem_preview(
        forecast_id=package.manifest.forecast_id,
        actual_input=_actual(actual_revenue=value, actual_revenue_unit=unit),
        locked_storage_root=root,
    )
    assert preview.evaluation.actual_revenue == expected


@pytest.mark.parametrize("value", ["0", "-1", "NaN", "Infinity"])
def test_invalid_actual_revenue_is_rejected(value):
    with pytest.raises((ValidationError, ValueError)):
        _actual(actual_revenue=value)


@pytest.mark.parametrize("source", ["", "   "])
def test_actual_source_is_required(source):
    with pytest.raises(ValidationError, match="cannot be blank"):
        _actual(actual_source=source)


def test_eps_is_optional(locked_package):
    root, package = locked_package
    preview = build_postmortem_preview(
        forecast_id=package.manifest.forecast_id,
        actual_input=_actual(actual_eps=None),
        locked_storage_root=root,
    )
    assert preview.actual_input.actual_eps is None


def test_consensus_missing_produces_null_consensus_metrics(locked_package):
    root, package = locked_package
    evaluation = build_postmortem_preview(
        forecast_id=package.manifest.forecast_id,
        actual_input=_actual(),
        locked_storage_root=root,
    ).evaluation
    assert evaluation.consensus_status == "unavailable"
    assert evaluation.consensus_signed_error is None
    assert evaluation.consensus_absolute_error is None
    assert evaluation.forecast_improvement_vs_consensus is None
    assert evaluation.consensus_direction_correct is None


def test_forecast_error_formulas_and_positive_sign_mean_overestimate(locked_package):
    root, package = locked_package
    evaluation = build_postmortem_preview(
        forecast_id=package.manifest.forecast_id,
        actual_input=_actual(actual_revenue="95"),
        locked_storage_root=root,
    ).evaluation
    assert evaluation.forecast_signed_error == Decimal("4.000000")
    assert evaluation.absolute_error == Decimal("4.000000")
    assert evaluation.absolute_percentage_error == Decimal("4.21052632")
    assert evaluation.guidance_midpoint_signed_error == Decimal("-5.000000")
    assert evaluation.guidance_midpoint_absolute_error == Decimal("5.000000")
    assert evaluation.forecast_improvement_vs_guidance == Decimal("1.000000")


def test_negative_signed_error_means_underestimate(locked_package):
    root, package = locked_package
    evaluation = build_postmortem_preview(
        forecast_id=package.manifest.forecast_id,
        actual_input=_actual(actual_revenue="101"),
        locked_storage_root=root,
    ).evaluation
    assert evaluation.forecast_signed_error == Decimal("-2.000000")
    assert evaluation.absolute_error == Decimal("2.000000")


def test_negative_improvement_vs_guidance_means_forecast_is_worse(locked_package):
    root, package = locked_package
    evaluation = build_postmortem_preview(
        forecast_id=package.manifest.forecast_id,
        actual_input=_actual(actual_revenue="91"),
        locked_storage_root=root,
    ).evaluation
    assert evaluation.forecast_improvement_vs_guidance == Decimal("-7.000000")


def test_consensus_errors_and_improvement_are_explicit(tmp_path):
    root = tmp_path / "locked"
    package = create_locked_forecast(
        current_input=_forecast_input(consensus=True),
        historical_quarters=_history(),
        storage_root=root,
        created_at=datetime(2026, 5, 21, 13, tzinfo=UTC),
    )
    evaluation = build_postmortem_preview(
        forecast_id=package.manifest.forecast_id,
        actual_input=_actual(actual_revenue="95"),
        locked_storage_root=root,
    ).evaluation
    assert evaluation.consensus_signed_error == Decimal("1.000000")
    assert evaluation.consensus_absolute_error == Decimal("1.000000")
    assert evaluation.forecast_improvement_vs_consensus == Decimal("-3.000000")


def test_guidance_direction_is_separate_from_value_accuracy(locked_package):
    root, package = locked_package
    evaluation = build_postmortem_preview(
        forecast_id=package.manifest.forecast_id,
        actual_input=_actual(actual_revenue="95"),
        locked_storage_root=root,
    ).evaluation
    assert evaluation.predicted_above_guidance is True
    assert evaluation.actual_above_guidance is True
    assert evaluation.guidance_direction_correct is True
    assert evaluation.absolute_error != 0


def test_consensus_direction_fields_are_calculated_when_available(tmp_path):
    root = tmp_path / "locked"
    package = create_locked_forecast(
        current_input=_forecast_input(consensus=True),
        historical_quarters=_history(),
        storage_root=root,
        created_at=datetime(2026, 5, 21, 13, tzinfo=UTC),
    )
    evaluation = build_postmortem_preview(
        forecast_id=package.manifest.forecast_id,
        actual_input=_actual(actual_revenue="95"),
        locked_storage_root=root,
    ).evaluation
    assert evaluation.predicted_above_consensus is True
    assert evaluation.actual_above_consensus is False
    assert evaluation.consensus_direction_correct is False


@pytest.mark.parametrize(
    ("ape", "expected"),
    [
        ("0", RevenueResultClassification.VERY_CLOSE),
        ("1", RevenueResultClassification.VERY_CLOSE),
        ("1.00000001", RevenueResultClassification.CLOSE),
        ("3", RevenueResultClassification.CLOSE),
        ("3.00000001", RevenueResultClassification.MODERATE_ERROR),
        ("5", RevenueResultClassification.MODERATE_ERROR),
        ("5.00000001", RevenueResultClassification.LARGE_ERROR),
    ],
)
def test_result_classification_threshold_boundaries(ape, expected):
    assert classify_revenue_error(
        Decimal(ape),
        thresholds=(Decimal("1"), Decimal("3"), Decimal("5")),
    ) == expected


def test_partial_next_quarter_guidance_is_rejected():
    with pytest.raises(ValidationError, match="must be supplied together"):
        _actual(next_quarter_guidance_low="98")


def test_complete_next_quarter_guidance_is_normalized():
    actual = _actual(
        next_quarter_guidance_low="98000",
        next_quarter_guidance_high="102000",
        next_quarter_guidance_unit="USD_millions",
        next_quarter_guidance_published_at=datetime(2026, 8, 20, 20, tzinfo=UTC),
        next_quarter_guidance_source="Official outlook",
    )
    normalized = actual.normalized()
    assert normalized.next_quarter_guidance_low == Decimal("98.000000")
    assert normalized.next_quarter_guidance_high == Decimal("102.000000")


def test_actual_input_change_marks_preview_stale(locked_package):
    root, package = locked_package
    preview = build_postmortem_preview(
        forecast_id=package.manifest.forecast_id,
        actual_input=_actual(),
        locked_storage_root=root,
    )
    assert preview_is_stale(
        preview,
        actual_input=_actual(actual_revenue="96"),
        selected_forecast_id=package.manifest.forecast_id,
    )


def test_forecast_selection_change_marks_preview_stale(locked_package):
    root, package = locked_package
    preview = build_postmortem_preview(
        forecast_id=package.manifest.forecast_id,
        actual_input=_actual(),
        locked_storage_root=root,
    )
    assert preview_is_stale(
        preview,
        actual_input=_actual(),
        selected_forecast_id="00000000-0000-4000-8000-000000000000",
    )


def test_postmortem_contract_documents_formulas_and_sign_meanings():
    contract = Path("docs/v1_1_postmortem.md").read_text(encoding="utf-8")
    assert "forecast_signed_error = locked_forecast_revenue - actual_revenue" in contract
    assert "forecast_improvement_vs_guidance" in contract
    assert "positive means the reference forecast overestimated" in contract
    assert "positive means the locked forecast was more accurate" in contract
    assert "does not measure" in contract
