from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from src.current_forecast.confidence import (
    EVIDENCE_STRENGTH_DISCLAIMER,
    EvidenceStrengthThresholds,
    determine_evidence_strength,
)
from src.current_forecast.expectations_gap import calculate_expectations_gap
from src.current_forecast.models import (
    AvailabilityPrecision,
    CurrentQuarterForecastInput,
    EvidenceStrength,
    ExpectationsGapClassification,
)
from src.current_forecast.money import (
    canonical_decimal_string,
    normalize_revenue_to_usd_billions,
)
from src.current_forecast.service import (
    PROJECT_ROOT,
    build_current_quarter_forecast,
    calculate_code_snapshot_hash,
    load_current_forecast_config,
    source_is_available,
)


UTC = timezone.utc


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
        "guidance_source_url": "https://www.sec.gov/Archives/example",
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
                "target_fiscal_year": fiscal_year,
                "target_fiscal_quarter": fiscal_quarter,
                "guidance_midpoint": "100",
                "actual_revenue": "110",
                "actual_available_at": (
                    datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=position)
                ).isoformat(),
                "actual_availability_precision": "exact_time",
                "data_status": "validated",
            }
            for position, (fiscal_year, fiscal_quarter) in enumerate(
                quarter_keys[:count]
            )
        ]
    )


def test_timezone_aware_fields_are_required_and_normalized_to_utc():
    with pytest.raises(ValidationError, match="timezone-aware"):
        _current_input(forecast_as_of_at=datetime(2026, 5, 21, 12))

    eastern = timezone(timedelta(hours=-4))
    current_input = _current_input(
        forecast_as_of_at=datetime(2026, 5, 21, 8, tzinfo=eastern)
    )

    assert current_input.forecast_as_of_at == datetime(2026, 5, 21, 12, tzinfo=UTC)


def test_exact_time_source_is_available_at_the_same_instant():
    instant = datetime(2026, 5, 21, 12, tzinfo=UTC)

    assert source_is_available(
        source_available_at=instant,
        forecast_as_of_at=instant,
        availability_precision=AvailabilityPrecision.EXACT_TIME,
    )


def test_exact_time_source_after_forecast_is_excluded():
    forecast = datetime(2026, 5, 21, 12, tzinfo=UTC)

    assert not source_is_available(
        source_available_at=forecast + timedelta(seconds=1),
        forecast_as_of_at=forecast,
        availability_precision=AvailabilityPrecision.EXACT_TIME,
    )


def test_date_only_source_on_same_utc_date_is_conservatively_excluded():
    assert not source_is_available(
        source_available_at=datetime(2026, 5, 21, 0, tzinfo=UTC),
        forecast_as_of_at=datetime(2026, 5, 21, 23, 59, tzinfo=UTC),
        availability_precision=AvailabilityPrecision.DATE_ONLY,
    )


def test_date_only_source_from_prior_utc_date_is_available():
    assert source_is_available(
        source_available_at=datetime(2026, 5, 20, 0, tzinfo=UTC),
        forecast_as_of_at=datetime(2026, 5, 21, 0, tzinfo=UTC),
        availability_precision=AvailabilityPrecision.DATE_ONLY,
    )


def test_guidance_midpoint_is_computed_from_normalized_bounds():
    normalized = _current_input(
        guidance_low="88200",
        guidance_high="91800",
        guidance_midpoint="90000",
        guidance_unit="USD_millions",
    ).normalized()

    assert normalized.guidance_low == Decimal("88.200000")
    assert normalized.guidance_midpoint == Decimal("90.000000")
    assert normalized.guidance_high == Decimal("91.800000")
    assert normalized.guidance_unit == "USD_billions"


def test_inconsistent_submitted_guidance_midpoint_is_rejected():
    with pytest.raises(ValidationError, match="guidance_midpoint disagrees"):
        _current_input(guidance_midpoint="90.1")


@pytest.mark.parametrize(
    ("value", "unit", "expected"),
    [
        ("90", "USD_billions", Decimal("90.000000")),
        ("90000", "USD_millions", Decimal("90.000000")),
        ("90000000000", "USD", Decimal("90.000000")),
    ],
)
def test_revenue_units_normalize_to_decimal_usd_billions(value, unit, expected):
    assert normalize_revenue_to_usd_billions(value, unit) == expected


@pytest.mark.parametrize(
    "partial_consensus",
    [
        {"consensus_revenue": "95"},
        {"consensus_observed_at": datetime(2026, 5, 20, tzinfo=UTC)},
        {"consensus_source": "Visible Alpha"},
        {"consensus_eps": "1.2"},
    ],
)
def test_consensus_primary_fields_must_be_supplied_as_a_group(partial_consensus):
    with pytest.raises(ValidationError, match="must be supplied together"):
        _current_input(**partial_consensus)


def test_analyst_low_cannot_exceed_analyst_high():
    with pytest.raises(ValidationError, match="analyst_low cannot exceed"):
        _current_input(
            consensus_revenue="95",
            consensus_observed_at=datetime(2026, 5, 20, tzinfo=UTC),
            consensus_source="Officially observed consensus dataset",
            consensus_availability_precision="exact_time",
            analyst_low="100",
            analyst_high="90",
        )


def test_consensus_outside_analyst_range_is_warning_not_rejection():
    result = build_current_quarter_forecast(
        current_input=_current_input(
            consensus_revenue="105",
            consensus_observed_at=datetime(2026, 5, 20, tzinfo=UTC),
            consensus_source="Officially observed consensus dataset",
            consensus_availability_precision="exact_time",
            analyst_low="90",
            analyst_high="100",
        ),
        historical_quarters=_historical_rows(),
        generated_at=datetime(2026, 5, 21, 12, 1, tzinfo=UTC),
    )

    assert result.as_of_validation.is_valid
    assert result.warnings == ["consensus_outside_analyst_range"]


def test_consensus_missing_still_runs_both_baselines():
    result = build_current_quarter_forecast(
        current_input=_current_input(),
        historical_quarters=_historical_rows(),
        generated_at=datetime(2026, 5, 21, 12, 1, tzinfo=UTC),
    )

    assert result.midpoint_forecast == Decimal("90.000000")
    assert result.historical_beat.status == "available"
    assert result.historical_beat.historical_beat_pct_used == Decimal("0.10000000")
    assert result.historical_beat.point_forecast == Decimal("99.000000")
    assert (
        result.expectations_gap.classification
        == ExpectationsGapClassification.CONSENSUS_UNAVAILABLE
    )


def test_target_and_future_quarters_are_explicitly_excluded_from_history():
    rows = _historical_rows()
    rows = pd.concat(
        [
            rows,
            pd.DataFrame(
                [
                    {
                        "target_fiscal_year": 2027,
                        "target_fiscal_quarter": "Q2",
                        "guidance_midpoint": "1",
                        "actual_revenue": "999",
                        "actual_available_at": "2026-05-01T00:00:00+00:00",
                        "actual_availability_precision": "exact_time",
                        "data_status": "validated",
                    },
                    {
                        "target_fiscal_year": 2027,
                        "target_fiscal_quarter": "Q3",
                        "guidance_midpoint": "1",
                        "actual_revenue": "999",
                        "actual_available_at": "2026-05-01T00:00:00+00:00",
                        "actual_availability_precision": "exact_time",
                        "data_status": "validated",
                    },
                ]
            ),
        ],
        ignore_index=True,
    )

    result = build_current_quarter_forecast(
        current_input=_current_input(),
        historical_quarters=rows,
        generated_at=datetime(2026, 5, 21, 12, 1, tzinfo=UTC),
    )

    assert result.historical_beat.history_quarters_used == 10
    assert result.historical_beat.excluded_history_quarters["FY2027 Q2"] == (
        "target_quarter_excluded"
    )
    assert result.historical_beat.excluded_history_quarters["FY2027 Q3"] == (
        "future_quarter_excluded"
    )


def test_historical_actual_after_forecast_is_excluded():
    rows = _historical_rows()
    rows.loc[9, "actual_available_at"] = "2026-05-21T12:00:01+00:00"

    result = build_current_quarter_forecast(
        current_input=_current_input(),
        historical_quarters=rows,
        generated_at=datetime(2026, 5, 21, 12, 1, tzinfo=UTC),
    )

    assert result.historical_beat.history_quarters_used == 9
    assert result.historical_beat.excluded_history_quarters["FY2027 Q1"] == (
        "actual_not_available_as_of_forecast"
    )


def test_historical_date_only_actual_on_same_day_is_excluded():
    rows = _historical_rows()
    rows.loc[9, "actual_available_at"] = "2026-05-21T00:00:00+00:00"
    rows.loc[9, "actual_availability_precision"] = "date_only"

    result = build_current_quarter_forecast(
        current_input=_current_input(),
        historical_quarters=rows,
        generated_at=datetime(2026, 5, 21, 12, 1, tzinfo=UTC),
    )

    assert result.historical_beat.history_quarters_used == 9
    assert "FY2027 Q1" not in result.historical_beat.history_quarter_list


def test_guidance_after_forecast_blocks_point_forecasts_and_strength():
    result = build_current_quarter_forecast(
        current_input=_current_input(
            guidance_published_at=datetime(2026, 5, 21, 12, 1, tzinfo=UTC)
        ),
        historical_quarters=_historical_rows(),
        generated_at=datetime(2026, 5, 21, 12, 2, tzinfo=UTC),
    )

    assert not result.as_of_validation.is_valid
    assert result.midpoint_forecast is None
    assert result.historical_beat.status == "as_of_validation_failed"
    assert result.evidence_strength == EvidenceStrength.INSUFFICIENT


@pytest.mark.parametrize(
    ("history_count", "expected"),
    [
        (7, EvidenceStrength.INSUFFICIENT),
        (8, EvidenceStrength.LOW),
        (12, EvidenceStrength.MEDIUM),
        (20, EvidenceStrength.HIGH),
    ],
)
def test_evidence_strength_thresholds(history_count, expected):
    assert determine_evidence_strength(
        history_count=history_count,
        as_of_valid=True,
        required_data_complete=True,
        thresholds=EvidenceStrengthThresholds(),
    ) == expected
    assert "not a probability" in EVIDENCE_STRENGTH_DISCLAIMER


def test_expectations_gap_uses_consensus_as_percentage_denominator():
    gap = calculate_expectations_gap(
        reference_forecast=Decimal("99"),
        consensus_revenue=Decimal("95"),
        near_consensus_relative_threshold=Decimal("0.01"),
    )

    assert gap.classification == ExpectationsGapClassification.ABOVE_CONSENSUS
    assert gap.amount_gap == Decimal("4.000000")
    assert gap.percentage_gap == Decimal("0.04210526")


def test_canonical_output_uses_iso_utc_and_decimal_strings():
    result = build_current_quarter_forecast(
        current_input=_current_input(),
        historical_quarters=_historical_rows(),
        generated_at=datetime(2026, 5, 21, 12, 1, tzinfo=UTC),
    )
    payload = result.canonical_dict()

    assert payload["generated_at"] == "2026-05-21T12:01:00Z"
    assert payload["normalized_input"]["guidance_midpoint"] == "90.000000"
    assert payload["historical_beat"]["historical_beat_pct_used"] == "0.10000000"
    assert canonical_decimal_string(Decimal("90")) == "90.000000"


def test_code_snapshot_hash_is_stable_and_contains_only_relative_allowlist():
    config = load_current_forecast_config()
    first = calculate_code_snapshot_hash(
        project_root=PROJECT_ROOT,
        included_paths=config["code_snapshot"]["included_paths"],
    )
    second = calculate_code_snapshot_hash(
        project_root=PROJECT_ROOT,
        included_paths=list(reversed(config["code_snapshot"]["included_paths"])),
    )

    assert first.value == second.value
    assert len(first.value) == 64
    assert all(not Path(path).is_absolute() for path in first.included_paths)
    assert all(not path.startswith("data/") for path in first.included_paths)


def test_phase1_does_not_implement_current_ridge_forecast():
    result = build_current_quarter_forecast(
        current_input=_current_input(),
        historical_quarters=_historical_rows(),
        generated_at=datetime(2026, 5, 21, 12, 1, tzinfo=UTC),
    )

    assert result.ridge_exploratory_status == "not_implemented_phase1"
    assert result.git_commit == {"status": "unavailable", "value": None}

