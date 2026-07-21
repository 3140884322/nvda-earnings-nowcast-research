from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path

import pandas as pd
import pytest

import app
from src.backtesting.baseline_backtest import build_baseline_predictions
from src.models import historical_guidance_beat_baseline


ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "data" / "demo"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_v1_0_accepted_baseline_values_are_preserved_after_public_function_refactor():
    source = pd.read_csv(DEMO / "nvda_guidance_actuals.csv")
    accepted = pd.read_csv(DEMO / "nvda_baseline_predictions.csv")
    rebuilt = build_baseline_predictions(source, min_history_quarters=3)
    numeric_columns = [
        "midpoint_forecast",
        "historical_beat_forecast",
        "historical_beat_pct_used",
        "history_quarters_used",
        "historical_beat_error",
        "historical_beat_absolute_error",
        "historical_beat_absolute_percentage_error",
    ]

    assert rebuilt["historical_beat_status"].tolist() == accepted[
        "historical_beat_status"
    ].tolist()
    pd.testing.assert_frame_equal(
        rebuilt[numeric_columns].reset_index(drop=True),
        accepted[numeric_columns].reset_index(drop=True),
        check_exact=False,
        atol=1e-10,
        rtol=1e-10,
    )


def test_v1_0_date_level_same_day_availability_remains_inclusive():
    rows = pd.DataFrame(
        [
            {
                "target_fiscal_year": 2024,
                "target_fiscal_quarter": "Q2",
                "target_period_end": "2023-07-30",
                "guidance_published_at": "2023-05-24T00:00:00+00:00",
                "guidance_midpoint": 100.0,
                "guidance_high": 102.0,
                "actual_revenue": 110.0,
                "actual_ir_published_at": "2023-08-23T00:00:00+00:00",
                "actual_sec_filed_at": "2023-08-28T00:00:00+00:00",
                "actual_available_at": "2023-08-23T00:00:00+00:00",
                "actual_available_source": "nvidia_ir",
                "beat_guidance_midpoint": True,
                "beat_guidance_high": True,
                "data_status": "validated",
            },
            {
                "target_fiscal_year": 2024,
                "target_fiscal_quarter": "Q3",
                "target_period_end": "2023-10-29",
                "guidance_published_at": "2023-08-23T00:00:00+00:00",
                "guidance_midpoint": 100.0,
                "guidance_high": 102.0,
                "actual_revenue": 120.0,
                "actual_ir_published_at": "2023-11-21T00:00:00+00:00",
                "actual_sec_filed_at": "2023-11-27T00:00:00+00:00",
                "actual_available_at": "2023-11-21T00:00:00+00:00",
                "actual_available_source": "nvidia_ir",
                "beat_guidance_midpoint": True,
                "beat_guidance_high": True,
                "data_status": "validated",
            },
        ]
    )

    predictions = build_baseline_predictions(rows, min_history_quarters=1)

    assert predictions.loc[1, "history_quarters_used"] == 1
    assert predictions.loc[1, "historical_beat_pct_used"] == pytest.approx(0.10)


def test_v1_0_and_v1_1_share_public_historical_beat_calculation():
    source = inspect.getsource(
        historical_guidance_beat_baseline.add_historical_guidance_beat_baseline
    )

    assert "calculate_historical_guidance_beat" in source
    assert callable(historical_guidance_beat_baseline.calculate_historical_guidance_beat)


def test_phase4a_and_phase4b5_accepted_outputs_are_unchanged():
    manifest = json.loads((DEMO / "manifest.json").read_text(encoding="utf-8"))
    protected = {
        "phase4a_reproduction_check.csv": (
            "e30b908c31212c8e2376ef76bc5dfd95371279c734b834f379cee0acb7a76346"
        ),
        "nvda_phase4b5_walkforward_predictions.csv": (
            "49b1fbdd4a449bf95eed7853836d9267a99b31c9b9b9c8b9338ef85fd4490dee"
        ),
        "nvda_phase4c1_prediction_intervals.csv": (
            "55cc590a7ec24ad184043aabe04059981af446603062bf207af640fc240215a6"
        ),
    }

    for filename, expected_hash in protected.items():
        assert manifest["files"][filename]["sha256"] == expected_hash
        assert _sha256(DEMO / filename) == expected_hash


def test_v1_0_dashboard_renderers_remain_available_after_current_page_addition():
    legacy_renderers = (
        "_overview",
        "_point_forecasts",
        "_historical_beat",
        "_external_signals",
        "_interval_research",
        "_evidence",
        "_quality",
    )

    assert all(callable(getattr(app, name, None)) for name in legacy_renderers)
    source = inspect.getsource(app.main)
    positions = [source.index(f'"{key}"') for key in (
        "overview", "points", "historical", "external", "intervals", "evidence", "quality"
    )]
    assert positions == sorted(positions)


def test_v1_1_regression_guards_do_not_use_network(monkeypatch):
    def fail_network(*_args, **_kwargs):
        raise AssertionError("v1.1 Phase 1 tests must remain offline")

    monkeypatch.setattr("requests.sessions.Session.request", fail_network)
    source = pd.read_csv(DEMO / "nvda_guidance_actuals.csv")

    assert len(build_baseline_predictions(source, min_history_quarters=3)) == 18
