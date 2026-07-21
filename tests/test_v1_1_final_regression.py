from __future__ import annotations

from hashlib import sha256
import inspect
from pathlib import Path

import pandas as pd

import app
from src.current_forecast.models import LockedForecastManifest
from src.current_forecast.postmortem import PostmortemManifest
from src.reporting import current_forecast_page, postmortem_page
from src.reporting.dashboard_i18n import validate_translations


ROOT = Path(__file__).resolve().parents[1]
PROTECTED_HASHES = {
    "data/demo/phase4a_reproduction_check.csv": "e30b908c31212c8e2376ef76bc5dfd95371279c734b834f379cee0acb7a76346",
    "data/demo/nvda_phase4b5_walkforward_predictions.csv": "49b1fbdd4a449bf95eed7853836d9267a99b31c9b9b9c8b9338ef85fd4490dee",
    "data/demo/nvda_phase4c1_prediction_intervals.csv": "55cc590a7ec24ad184043aabe04059981af446603062bf207af640fc240215a6",
}


def test_phase4_protected_artifact_hashes_are_unchanged():
    for relative, expected in PROTECTED_HASHES.items():
        assert sha256((ROOT / relative).read_bytes()).hexdigest() == expected


def test_phase4a_frozen_reproduction_remains_exact():
    frame = pd.read_csv(ROOT / "data/demo/phase4a_reproduction_check.csv")
    assert len(frame) == 66
    assert frame["reproduction_status"].eq("matched").all()
    assert frame["max_abs_diff"].max() <= 1e-10


def test_phase4b5_and_phase4c1_accepted_results_remain_unchanged():
    point = pd.read_csv(ROOT / "data/demo/nvda_phase4b5_walkforward_predictions.csv")
    intervals = pd.read_csv(ROOT / "data/demo/nvda_phase4c1_prediction_intervals.csv")
    report = (ROOT / "docs/phase4c1_small_sample_interval_report.md").read_text(encoding="utf-8")
    assert point["test_quarter"].nunique() == 10
    assert set(point["model_name"].unique()) == {
        "Guidance Midpoint Baseline",
        "Historical Guidance Beat Baseline",
        "Ridge Model A",
        "Ridge Model B",
        "Ridge Model C",
    }
    assert len(intervals) == 60
    assert "research_inconclusive" in report


def test_locked_and_postmortem_manifest_contracts_keep_distinct_record_types():
    locked_fields = set(LockedForecastManifest.model_fields)
    postmortem_fields = set(PostmortemManifest.model_fields)
    assert {"forecast_id", "manifest_hash", "content_hashes"} <= locked_fields
    assert {"postmortem_id", "source_forecast_manifest_hash", "manifest_hash"} <= postmortem_fields
    assert "postmortem_id" not in locked_fields
    assert "forecast_id" in postmortem_fields


def test_dashboard_runtime_stays_offline_and_without_current_ridge_training():
    source = inspect.getsource(app) + inspect.getsource(current_forecast_page) + inspect.getsource(postmortem_page)
    assert "requests." not in source
    assert "Ridge(" not in source
    assert "StandardScaler(" not in source
    assert "download_" not in inspect.getsource(app)


def test_all_dashboard_translations_remain_complete():
    validate_translations()
