from __future__ import annotations

from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]


def _read(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def test_readme_has_exact_public_clone_and_directory_commands():
    readme = _read("README.md")
    assert "git clone https://github.com/3140884322/nvda-earnings-nowcast-research.git" in readme
    assert "cd nvda-earnings-nowcast-research" in readme
    assert "cd 008-nvda_earnings_nowcast" not in readme


def test_readme_describes_v1_1_without_claiming_real_prospective_accuracy():
    readme = _read("README.md")
    assert "v1.1 Prospective Workflow" in readme
    assert "no real prospective forecast performance record" in readme
    assert "Synthetic Demo" in readme
    assert "not investment advice" in readme.lower()
    assert "accurately predicted the next" not in readme.lower()


def test_readme_has_no_outdated_test_count():
    readme = _read("README.md")
    assert "356 offline tests" not in readme
    assert "338 offline tests" not in readme


def test_user_guide_covers_all_twenty_operational_topics():
    guide = _read("docs/v1_1_user_guide.md")
    for number in range(1, 21):
        assert re.search(rf"^## {number}\. ", guide, flags=re.MULTILINE)
    for phrase in (
        "forecast_as_of_at",
        "exact_time",
        "date_only",
        "Evidence Strength",
        "append-only",
        "Forecast ID",
        "Postmortem",
        "Synthetic Demo",
    ):
        assert phrase in guide


def test_runbook_contains_before_wait_after_and_multi_quarter_controls():
    runbook = _read("docs/v1_1_real_earnings_cycle_runbook.md")
    for heading in ("Before Earnings", "Waiting Period", "After Earnings", "Multi-Quarter Evaluation"):
        assert heading in runbook
    assert "at least four consecutive real prospective quarters" in runbook
    assert "Eight or more" in runbook
    assert "manifest hash" in runbook


def test_architecture_separates_historical_prospective_and_synthetic_flows():
    architecture = _read("docs/project_architecture.md")
    assert "v1.0 historical research" in architecture
    assert "v1.1 prospective local workflow" in architecture
    assert "Public Synthetic Demo" in architecture
    assert "same-day `date_only` evidence is excluded" in architecture


def test_demo_script_has_requested_timing_and_honest_ai_assistance():
    script = _read("docs/demo_script.md")
    assert "30 Seconds" in script
    assert "2 Minutes: v1.0" in script
    assert "2 Minutes: Current Forecast" in script
    assert "1 Minute: Postmortem" in script
    assert "Codex assisted" in script
    assert "I defined the research question" in script


def test_release_notes_and_changelog_preserve_limits():
    notes = _read("docs/v1_1_release_notes.md")
    changelog = _read("CHANGELOG.md")
    assert "no real prospective forecast" in notes
    assert "Future real-world accuracy has not been validated" in notes
    assert "timezone-aware" in notes.lower()
    assert "Synthetic Public Demo" not in notes or "Synthetic" in notes
    assert "v1.1.0" in changelog
    assert "Preserved v1.0" in changelog


def test_public_demo_safety_documents_distinct_schema_and_no_persistence():
    safety = _read("docs/v1_1_public_demo_safety.md")
    assert "record_type=synthetic_demo_bundle" in safety
    assert "does not instantiate a Locked Forecast store" in safety
    assert "not a real NVIDIA forecast" in safety
    assert "not an investment result" in safety


def test_gitignore_keeps_demo_and_excludes_private_release_material():
    ignore = _read(".gitignore")
    for entry in (
        "data/forecasts/locked/",
        "data/forecasts/postmortems/",
        "data/forecasts/private/",
        "data/manual_consensus.csv",
        "dist/",
        ".env",
        ".streamlit/secrets.toml",
        ".venv/",
        "__pycache__/",
        ".pytest_cache/",
    ):
        assert entry in ignore
    assert "data/demo/v1_1" not in ignore


def test_public_documentation_has_no_local_user_path_or_real_email():
    paths = [ROOT / "README.md", ROOT / "CHANGELOG.md", *sorted((ROOT / "docs").glob("*.md"))]
    text = "\n".join(path.read_text(encoding="utf-8") for path in paths)
    local_path_pattern = "/" + "Users" + "/"
    assert local_path_pattern not in text
    emails = re.findall(r"[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})", text)
    assert not emails
