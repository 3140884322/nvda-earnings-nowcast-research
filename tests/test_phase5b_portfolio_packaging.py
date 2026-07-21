from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import json
import re
import shutil
import struct
from pathlib import Path

import pandas as pd
import pytest
from packaging.requirements import Requirement

import app
from scripts.build_dashboard_demo_data import DEMO_FILENAMES, LINEAGE_FILENAME
from src.reporting import dashboard_data_loader, dashboard_i18n
from src.reporting.dashboard_data_loader import load_dashboard_data
from src.reporting.dashboard_lineage import safe_source_reference
from src.reporting.dashboard_metrics import point_model_metrics


ROOT = Path(__file__).resolve().parents[1]
PUBLIC_DOCS = [
    ROOT / "README.md",
    ROOT / "docs/project_architecture.md",
    ROOT / "docs/research_findings.md",
    ROOT / "docs/demo_script.md",
    ROOT / "docs/deployment_safety_checklist.md",
    ROOT / "docs/resume_bullets.md",
]


def _public_text() -> str:
    files = PUBLIC_DOCS + [
        ROOT / "app.py",
        ROOT / "src/reporting/dashboard_data_loader.py",
        ROOT / "src/reporting/dashboard_i18n.py",
        ROOT / "src/reporting/dashboard_lineage.py",
    ]
    return "\n".join(path.read_text(encoding="utf-8") for path in files)


def _copy_demo_app_inputs(destination: Path) -> None:
    shutil.copytree(ROOT / "data/demo", destination / "data/demo")
    (destination / "docs").mkdir(parents=True)
    for name in (
        "phase4b5_extended_ridge_replication_report.md",
        "phase4c1_small_sample_interval_report.md",
    ):
        shutil.copy2(ROOT / "docs" / name, destination / "docs" / name)


def test_readme_starts_with_recruiter_summary_and_responsible_use_statement():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "An auditable NVIDIA earnings nowcast research system" in readme[:800]
    assert "Guidance Midpoint" in readme
    assert "future leakage" in readme.lower()
    assert "Research prototype" in readme
    assert "not investment advice" in readme.lower()


def test_portfolio_document_set_and_screenshot_links_exist():
    assert all(path.is_file() for path in PUBLIC_DOCS)
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "docs/assets/dashboard_overview.png" in readme
    assert (ROOT / "docs/assets/dashboard_overview.png").is_file()


def test_public_ui_and_docs_do_not_expose_local_paths_or_personal_contact_values():
    public = _public_text()
    assert "/Users/" not in public
    assert not re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", public)
    assert not re.search(r"SEC_USER_AGENT\s*=", public)


def test_dashboard_copy_contains_no_directional_trade_language():
    source = inspect.getsource(app) + inspect.getsource(dashboard_i18n)
    prohibited = (
        r"\bbuy\b",
        r"\bsell\b",
        r"\bbullish\b",
        r"\bbearish\b",
        r"target price",
        "买入",
        "卖出",
        "看涨",
        "看跌",
        "目标价",
    )
    assert all(not re.search(pattern, source, flags=re.IGNORECASE) for pattern in prohibited)


def test_demo_profile_loads_offline_without_processed_data(tmp_path, monkeypatch):
    _copy_demo_app_inputs(tmp_path)

    def fail_network(*_args, **_kwargs):
        raise AssertionError("Portfolio Dashboard must remain offline")

    monkeypatch.setattr("requests.sessions.Session.request", fail_network)
    data = load_dashboard_data(tmp_path)
    assert data.data_profile == "demo"
    assert len(data.guidance_actuals) == 18
    assert len(data.phase4b5_predictions) == 110


def test_loader_prefers_one_complete_profile_and_never_mixes_partial_files(tmp_path):
    _copy_demo_app_inputs(tmp_path)
    partial = tmp_path / "data/processed"
    partial.mkdir(parents=True)
    shutil.copy2(
        ROOT / "data/demo/nvda_guidance_actuals.csv",
        partial / "nvda_guidance_actuals.csv",
    )
    data = load_dashboard_data(tmp_path)
    assert data.data_profile == "demo"
    assert len(data.baseline_predictions) == 18


def test_requirements_are_parseable_bounded_and_current_environment_is_compatible():
    lines = [
        line.strip()
        for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    requirements = [Requirement(line) for line in lines]
    assert {item.name.lower() for item in requirements} >= {
        "pandas",
        "requests",
        "scikit-learn",
        "pydantic",
        "pytest",
        "streamlit",
        "plotly",
        "pyyaml",
        "lxml",
    }
    assert all(">=" in str(item.specifier) and "<" in str(item.specifier) for item in requirements)
    assert all(importlib.metadata.version(item.name) in item.specifier for item in requirements)


def test_demo_manifest_hashes_and_row_counts_match_files():
    manifest = json.loads((ROOT / "data/demo/manifest.json").read_text(encoding="utf-8"))
    expected = set(DEMO_FILENAMES) | {LINEAGE_FILENAME}
    assert set(manifest["files"]) == expected
    assert manifest["lineage_policy"] == "included_rows_only"
    for filename, metadata in manifest["files"].items():
        path = ROOT / "data/demo" / filename
        assert hashlib.sha256(path.read_bytes()).hexdigest() == metadata["sha256"]
        assert len(pd.read_csv(path)) == metadata["rows"]


def test_demo_data_contains_accepted_history_oos_and_lineage():
    data = load_dashboard_data(ROOT)
    demo = ROOT / "data/demo"
    actuals = pd.read_csv(demo / "nvda_guidance_actuals.csv")
    predictions = pd.read_csv(demo / "nvda_phase4b5_walkforward_predictions.csv")
    lineage = pd.read_csv(demo / LINEAGE_FILENAME)
    assert len(actuals) == 18
    assert predictions["test_quarter"].nunique() == 10
    assert len(lineage) == 54
    assert lineage["included"].astype(str).str.lower().eq("true").all()
    assert data.guidance_actuals["data_status"].eq("validated").all()


def test_demo_lineage_is_as_of_safe_and_has_official_evidence():
    lineage = pd.read_csv(ROOT / "data/demo" / LINEAGE_FILENAME)
    published = pd.to_datetime(lineage["published_at"], utc=True)
    forecast = pd.to_datetime(lineage["forecast_as_of_date"], utc=True)
    assert (published <= forecast).all()
    assert lineage["exact_source_text"].fillna("").str.strip().ne("").all()
    assert lineage["source_url"].str.startswith("https://").all()
    assert lineage["source_snapshot"].fillna("").str.strip().ne("").all()


def test_lineage_source_reference_hides_unsafe_local_path():
    assert safe_source_reference("data/snapshots/source.json") == "data/snapshots/source.json"
    assert safe_source_reference("/private/example/source.json") == "source.json"
    assert safe_source_reference("../source.json") == "source.json"


def test_streamlit_secret_and_environment_files_are_ignored():
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert ".env" in ignore
    assert ".streamlit/secrets.toml" in ignore
    assert (ROOT / ".streamlit/secrets.toml.example").is_file()
    assert not (ROOT / ".streamlit/secrets.toml").exists()


def test_dashboard_has_no_arbitrary_path_reader_live_download_or_training_entrypoint():
    source = inspect.getsource(app) + inspect.getsource(dashboard_data_loader)
    assert "file_uploader" not in source
    assert "text_input" not in source
    assert "requests." not in source
    assert "download_" not in source
    assert "Ridge(" not in source
    assert "StandardScaler" not in source


def test_english_and_chinese_deployment_copy_is_complete():
    for key in (
        "page_title",
        "disclaimer_1",
        "current_unavailable",
        "profile_full",
        "profile_demo",
        "interval_warning",
    ):
        assert dashboard_i18n.TRANSLATIONS["English"][key]
        assert dashboard_i18n.TRANSLATIONS["中文"][key]


def test_phase4a_frozen_reproduction_remains_exact():
    reproduction = pd.read_csv(ROOT / "data/demo/phase4a_reproduction_check.csv")
    assert len(reproduction) == 66
    assert reproduction["reproduction_status"].eq("matched").all()
    assert reproduction["max_abs_diff"].max() <= 1e-10


def test_phase4b5_accepted_point_results_are_unchanged():
    predictions = pd.read_csv(ROOT / "data/demo/nvda_phase4b5_walkforward_predictions.csv")
    metrics = point_model_metrics(predictions).set_index("model_name")
    assert metrics.loc["Guidance Midpoint Baseline", "revenue_mae"] == pytest.approx(2.3153)
    assert metrics.loc["Historical Guidance Beat Baseline", "revenue_mae"] == pytest.approx(
        0.688486796643901
    )
    assert metrics.loc["Ridge Model B", "revenue_mae"] == pytest.approx(1.494342, abs=1e-6)


def test_phase4c1_conclusion_remains_research_inconclusive():
    report = (ROOT / "docs/phase4c1_small_sample_interval_report.md").read_text(encoding="utf-8")
    assert "research_inconclusive" in report
    metrics = pd.read_csv(ROOT / "data/demo/nvda_phase4c1_interval_metrics.csv")
    assert metrics["empirical_coverage_pct"].eq(1.0).all()


def test_dashboard_screenshot_is_valid_nonempty_png():
    path = ROOT / "docs/assets/dashboard_overview.png"
    payload = path.read_bytes()
    assert payload[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", payload[16:24])
    assert width >= 1200
    assert height >= 700
    assert len(payload) > 50_000
