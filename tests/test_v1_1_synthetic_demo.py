from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import shutil
from uuid import UUID

import pytest
from streamlit.testing.v1 import AppTest

from src.current_forecast.locked_store import canonical_json_bytes
from src.reporting.dashboard_data_loader import load_dashboard_data
from src.reporting.v1_1_demo_loader import (
    DEMO_FILES,
    SyntheticDemoError,
    load_synthetic_demo_bundle,
)


ROOT = Path(__file__).resolve().parents[1]
DEMO_ROOT = ROOT / "data/demo/v1_1"


def test_synthetic_current_forecast_is_explicitly_synthetic():
    forecast = load_synthetic_demo_bundle(demo_root=DEMO_ROOT).current_forecast
    assert forecast.is_synthetic is True
    assert forecast.record_type == "synthetic_current_forecast"
    assert "Synthetic" in forecast.display_period


def test_synthetic_postmortem_is_explicitly_synthetic():
    postmortem = load_synthetic_demo_bundle(demo_root=DEMO_ROOT).postmortem
    assert postmortem.is_synthetic is True
    assert postmortem.source_forecast_is_synthetic is True
    assert postmortem.record_type == "synthetic_postmortem"


def test_synthetic_postmortem_references_only_the_synthetic_forecast():
    bundle = load_synthetic_demo_bundle(demo_root=DEMO_ROOT)
    assert bundle.postmortem.source_forecast_reference == bundle.current_forecast.demo_forecast_reference
    with pytest.raises(ValueError):
        UUID(bundle.current_forecast.demo_forecast_reference)


def test_synthetic_demo_contains_no_real_source_identity_or_local_path():
    content = "\n".join((DEMO_ROOT / name).read_text(encoding="utf-8") for name in (*DEMO_FILES, "manifest.json"))
    assert "https://" not in content
    assert "SEC_USER_AGENT" not in content
    assert "@" not in content
    assert "/" + "Users" + "/" not in content
    assert "forecast_id" not in content


def test_synthetic_guidance_and_expectations_math_is_consistent():
    forecast = load_synthetic_demo_bundle(demo_root=DEMO_ROOT).current_forecast
    assert forecast.guidance_midpoint == Decimal("95.000000")
    assert forecast.historical_beat_forecast == Decimal("99.750000")
    assert forecast.expectations_gap_amount == Decimal("1.750000")
    assert forecast.expectations_gap_percentage == Decimal("1.78571429")


def test_synthetic_postmortem_math_is_consistent():
    postmortem = load_synthetic_demo_bundle(demo_root=DEMO_ROOT).postmortem
    assert postmortem.forecast_signed_error == Decimal("-0.500000")
    assert postmortem.absolute_error == Decimal("0.500000")
    assert postmortem.forecast_improvement_vs_guidance == Decimal("4.750000")
    assert postmortem.forecast_improvement_vs_consensus == Decimal("1.750000")


def test_synthetic_demo_manifest_uses_distinct_record_type_and_hashes():
    bundle = load_synthetic_demo_bundle(demo_root=DEMO_ROOT)
    assert bundle.manifest.record_type == "synthetic_demo_bundle"
    assert bundle.manifest.is_synthetic is True
    for filename in DEMO_FILES:
        assert sha256((DEMO_ROOT / filename).read_bytes()).hexdigest() == bundle.manifest.content_hashes[filename]


def test_synthetic_demo_manifest_hash_is_reproducible():
    raw = json.loads((DEMO_ROOT / "manifest.json").read_text(encoding="utf-8"))
    supplied = raw.pop("manifest_hash")
    assert sha256(canonical_json_bytes(raw)).hexdigest() == supplied


def test_synthetic_demo_rejects_content_corruption(tmp_path):
    copied = tmp_path / "v1_1"
    shutil.copytree(DEMO_ROOT, copied)
    path = copied / "synthetic_current_forecast.json"
    path.write_bytes(path.read_bytes().replace(b"99.750000", b"99.760000"))
    with pytest.raises(SyntheticDemoError, match="hash mismatch"):
        load_synthetic_demo_bundle(demo_root=copied)


def test_synthetic_demo_rejects_unexpected_file(tmp_path):
    copied = tmp_path / "v1_1"
    shutil.copytree(DEMO_ROOT, copied)
    (copied / "private.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SyntheticDemoError, match="file set"):
        load_synthetic_demo_bundle(demo_root=copied)


def test_public_current_forecast_page_is_read_only_and_labeled_synthetic():
    script = "\n".join(
        [
            "from dataclasses import replace",
            "from pathlib import Path",
            "from src.reporting.dashboard_data_loader import load_dashboard_data",
            "from src.reporting.current_forecast_page import render_current_forecast_page",
            "data = replace(load_dashboard_data(Path.cwd()), data_profile='demo')",
            "render_current_forecast_page(data, 'English', project_root=Path.cwd())",
        ]
    )
    application = AppTest.from_string(script, default_timeout=20).run()
    visible = "\n".join(item.value for item in [*application.subheader, *application.warning, *application.caption])
    assert not application.exception
    assert "Synthetic Demo" in visible
    assert "not a real NVIDIA forecast" in visible
    assert not application.number_input
    assert not application.text_input
    assert not any(button.label == "Lock Forecast" for button in application.button)


def test_public_postmortem_page_is_read_only_and_not_an_investment_result():
    script = "\n".join(
        [
            "from dataclasses import replace",
            "from pathlib import Path",
            "from src.reporting.dashboard_data_loader import load_dashboard_data",
            "from src.reporting.postmortem_page import render_postmortem_page",
            "data = replace(load_dashboard_data(Path.cwd()), data_profile='demo')",
            "render_postmortem_page(data, 'English', project_root=Path.cwd())",
        ]
    )
    application = AppTest.from_string(script, default_timeout=20).run()
    visible = "\n".join(item.value for item in [*application.subheader, *application.warning, *application.info])
    assert not application.exception
    assert "Synthetic Demo" in visible
    assert "not an investment result" in visible
    assert not application.number_input
    assert not any(button.label == "Save Postmortem" for button in application.button)


def test_chinese_synthetic_postmortem_dynamic_copy_is_localized():
    script = "\n".join(
        [
            "from dataclasses import replace",
            "from pathlib import Path",
            "from src.reporting.dashboard_data_loader import load_dashboard_data",
            "from src.reporting.postmortem_page import render_postmortem_page",
            "data = replace(load_dashboard_data(Path.cwd()), data_profile='demo')",
            "render_postmortem_page(data, '中文', project_root=Path.cwd())",
        ]
    )
    application = AppTest.from_string(script, default_timeout=20).run()
    captions = "\n".join(item.value for item in application.caption)
    assert not application.exception
    assert "合成演示财季" in captions
    assert "Synthetic Demonstration Quarter" not in captions


def test_public_demo_render_does_not_create_private_store(tmp_path):
    project = tmp_path / "public"
    shutil.copytree(ROOT / "data/demo", project / "data/demo")
    before = {path.relative_to(project).as_posix(): sha256(path.read_bytes()).hexdigest() for path in project.rglob("*") if path.is_file()}
    bundle = load_synthetic_demo_bundle(project_root=project)
    after = {path.relative_to(project).as_posix(): sha256(path.read_bytes()).hexdigest() for path in project.rglob("*") if path.is_file()}
    assert bundle.current_forecast.is_synthetic
    assert before == after
    assert not (project / "data/forecasts").exists()


def test_local_profile_remains_distinct_from_synthetic_demo():
    data = load_dashboard_data(ROOT)
    synthetic = load_synthetic_demo_bundle(project_root=ROOT)
    actual_labels = {
        f"FY{int(row.target_fiscal_year)} {row.target_fiscal_quarter}"
        for row in data.guidance_actuals.itertuples()
    }
    assert synthetic.current_forecast.display_period not in actual_labels
    assert data.data_profile in {"full", "demo"}


def test_demo_data_profile_can_be_forced_without_changing_validated_data():
    data = load_dashboard_data(ROOT)
    demo = replace(data, data_profile="demo")
    assert demo.data_profile == "demo"
    assert len(demo.guidance_actuals) == 18
    assert demo.guidance_actuals.equals(data.guidance_actuals)
