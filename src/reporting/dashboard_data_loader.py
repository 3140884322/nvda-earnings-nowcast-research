"""Read-only processed-data loader and version gate for the Phase 5A dashboard."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.backtesting.phase4b5_extended_ridge import EXPECTED_INPUT_QUARTERS, EXPECTED_OOS_QUARTERS
from src.reporting.dashboard_lineage import validate_safe_snapshot_references


EXPECTED_POINT_MODELS = {
    "Guidance Midpoint Baseline",
    "Historical Guidance Beat Baseline",
    "Ridge Model A",
    "Ridge Model B",
    "Ridge Model C",
}
EXPECTED_INTERVAL_MODELS = {
    "Guidance Midpoint Baseline",
    "Historical Guidance Beat Baseline",
    "Ridge Model B",
}


class DashboardDataError(ValueError):
    """Raised when validated processed artifacts are missing or inconsistent."""


@dataclass(frozen=True)
class DashboardPaths:
    data_profile: str
    guidance_actuals: Path
    baseline_predictions: Path
    phase4b5_predictions: Path
    phase4b5_diagnostics: Path
    phase4b5_influence: Path
    historical_audit: Path
    phase4c1_intervals: Path
    phase4c1_metrics: Path
    modeling_dataset: Path
    lineage: Path
    reproduction: Path
    phase4b5_report: Path
    phase4c1_report: Path


@dataclass(frozen=True)
class DashboardData:
    data_profile: str
    guidance_actuals: pd.DataFrame
    baseline_predictions: pd.DataFrame
    phase4b5_predictions: pd.DataFrame
    phase4b5_diagnostics: pd.DataFrame
    phase4b5_influence: pd.DataFrame
    historical_audit: pd.DataFrame
    phase4c1_intervals: pd.DataFrame
    phase4c1_metrics: pd.DataFrame
    modeling_dataset: pd.DataFrame
    lineage: pd.DataFrame
    reproduction: pd.DataFrame
    phase4b5_report_text: str
    phase4c1_report_text: str


DATA_FILENAMES = {
    "guidance_actuals": "nvda_guidance_actuals.csv",
    "baseline_predictions": "nvda_baseline_predictions.csv",
    "phase4b5_predictions": "nvda_phase4b5_walkforward_predictions.csv",
    "phase4b5_diagnostics": "nvda_phase4b5_fold_diagnostics.csv",
    "phase4b5_influence": "nvda_phase4b5_quarter_influence.csv",
    "historical_audit": "phase4b6_historical_beat_fold_audit.csv",
    "phase4c1_intervals": "nvda_phase4c1_prediction_intervals.csv",
    "phase4c1_metrics": "nvda_phase4c1_interval_metrics.csv",
    "modeling_dataset": "nvda_modeling_dataset_phase4b1.csv",
    "lineage": "nvda_phase4b1_lineage.csv",
    "reproduction": "phase4a_reproduction_check.csv",
}


def _select_data_profile(root: Path) -> tuple[str, Path]:
    profiles = (("full", root / "data/processed"), ("demo", root / "data/demo"))
    for profile_name, directory in profiles:
        if all((directory / filename).is_file() for filename in DATA_FILENAMES.values()):
            return profile_name, directory
    expected = ", ".join(DATA_FILENAMES.values())
    raise DashboardDataError(
        "Required Dashboard data profile is missing. "
        f"Restore data/processed or data/demo with: {expected}"
    )


def default_dashboard_paths(base_dir: str | Path) -> DashboardPaths:
    root = Path(base_dir)
    profile, data_dir = _select_data_profile(root)
    docs = root / "docs"
    return DashboardPaths(
        data_profile=profile,
        guidance_actuals=data_dir / DATA_FILENAMES["guidance_actuals"],
        baseline_predictions=data_dir / DATA_FILENAMES["baseline_predictions"],
        phase4b5_predictions=data_dir / DATA_FILENAMES["phase4b5_predictions"],
        phase4b5_diagnostics=data_dir / DATA_FILENAMES["phase4b5_diagnostics"],
        phase4b5_influence=data_dir / DATA_FILENAMES["phase4b5_influence"],
        historical_audit=data_dir / DATA_FILENAMES["historical_audit"],
        phase4c1_intervals=data_dir / DATA_FILENAMES["phase4c1_intervals"],
        phase4c1_metrics=data_dir / DATA_FILENAMES["phase4c1_metrics"],
        modeling_dataset=data_dir / DATA_FILENAMES["modeling_dataset"],
        lineage=data_dir / DATA_FILENAMES["lineage"],
        reproduction=data_dir / DATA_FILENAMES["reproduction"],
        phase4b5_report=docs / "phase4b5_extended_ridge_replication_report.md",
        phase4c1_report=docs / "phase4c1_small_sample_interval_report.md",
    )


def _display_path(path: Path) -> str:
    parts = path.parts
    for marker in ("data", "docs"):
        if marker in parts:
            return Path(*parts[parts.index(marker) :]).as_posix()
    return path.name


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise DashboardDataError(f"Required Dashboard artifact is missing: {_display_path(path)}")
    try:
        return pd.read_csv(path)
    except Exception as exc:
        raise DashboardDataError(f"Could not read Dashboard artifact {_display_path(path)}: {exc}") from exc


def _read_text(path: Path) -> str:
    if not path.is_file():
        raise DashboardDataError(f"Required Dashboard report is missing: {_display_path(path)}")
    return path.read_text(encoding="utf-8")


def _quarter_labels(df: pd.DataFrame) -> list[str]:
    required = {"target_fiscal_year", "target_fiscal_quarter"}
    if not required.issubset(df.columns):
        raise DashboardDataError(f"Quarter keys are missing: {sorted(required - set(df.columns))}")
    return [
        f"FY{int(row['target_fiscal_year'])} {row['target_fiscal_quarter']}"
        for _, row in df.iterrows()
    ]


def primary_point_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    alpha = pd.to_numeric(predictions["alpha"], errors="coerce")
    baseline = predictions["model_name"].isin(
        ["Guidance Midpoint Baseline", "Historical Guidance Beat Baseline"]
    )
    primary_ridge = predictions["model_name"].str.startswith("Ridge") & alpha.eq(1.0)
    return predictions[baseline | primary_ridge].copy()


def validate_dashboard_data(data: DashboardData) -> None:
    actuals = data.guidance_actuals
    if len(actuals) != 18:
        raise DashboardDataError(f"guidance actuals must contain 18 rows; found {len(actuals)}")
    if actuals.duplicated(["target_fiscal_year", "target_fiscal_quarter"]).any():
        raise DashboardDataError("guidance actuals contain duplicate target quarters")
    if _quarter_labels(actuals) != EXPECTED_INPUT_QUARTERS:
        raise DashboardDataError("guidance actuals do not match the validated 18-quarter range")
    if not actuals["data_status"].eq("validated").all():
        raise DashboardDataError("guidance actuals contain a non-validated row")

    modeling = data.modeling_dataset
    if len(modeling) != 18 or _quarter_labels(modeling) != EXPECTED_INPUT_QUARTERS:
        raise DashboardDataError("modeling dataset is not synchronized to the 18-quarter range")
    if modeling.duplicated(["target_fiscal_year", "target_fiscal_quarter"]).any():
        raise DashboardDataError("modeling dataset contains duplicate target quarters")

    predictions = data.phase4b5_predictions
    if set(predictions["model_name"].unique()) != EXPECTED_POINT_MODELS:
        raise DashboardDataError("Phase 4B.5 model names do not match the fixed protocol")
    primary = primary_point_predictions(predictions)
    if len(primary) != 50:
        raise DashboardDataError(f"Primary OOS prediction table must contain 50 rows; found {len(primary)}")
    for model_name in EXPECTED_POINT_MODELS:
        rows = primary[primary["model_name"] == model_name]
        if rows["test_quarter"].tolist() != EXPECTED_OOS_QUARTERS:
            raise DashboardDataError(f"Unexpected OOS quarters for {model_name}")
        if not rows["prediction_status"].eq("available").all():
            raise DashboardDataError(f"Unavailable Phase 4B.5 prediction for {model_name}")

    intervals = data.phase4c1_intervals
    if len(intervals) != 60:
        raise DashboardDataError(f"Phase 4C.1 interval table must contain 60 rows; found {len(intervals)}")
    if set(intervals["model_name"].unique()) != EXPECTED_INTERVAL_MODELS:
        raise DashboardDataError("Phase 4C.1 interval model names do not match the fixed protocol")
    if set(pd.to_numeric(intervals["nominal_coverage"])) != {0.8, 0.9}:
        raise DashboardDataError("Phase 4C.1 coverage levels must be 80% and 90%")
    if intervals.duplicated(["test_quarter", "model_name", "nominal_coverage"]).any():
        raise DashboardDataError("Phase 4C.1 interval table contains duplicate rows")
    interval_counts = intervals.groupby(["model_name", "nominal_coverage"]).size()
    if not interval_counts.eq(10).all():
        raise DashboardDataError("Every interval model and coverage level must contain 10 OOS rows")

    metric_rows = data.phase4c1_metrics
    if len(metric_rows) != 18 or set(metric_rows["segment"]) != {"all_10", "early_4", "late_6"}:
        raise DashboardDataError("Phase 4C.1 interval metrics are version-inconsistent")

    included = data.lineage[data.lineage["included"].astype(str).str.lower().eq("true")].copy()
    try:
        validate_safe_snapshot_references(included)
    except ValueError as exc:
        raise DashboardDataError(str(exc)) from exc
    published = pd.to_datetime(included["published_at"], utc=True, errors="coerce")
    forecast = pd.to_datetime(included["forecast_as_of_date"], utc=True, errors="coerce")
    if included.empty or published.isna().any() or forecast.isna().any() or (published > forecast).any():
        raise DashboardDataError("Included lineage contains missing dates or an as-of violation")

    reproduction = data.reproduction
    if len(reproduction) != 66:
        raise DashboardDataError(f"Phase 4A reproduction must contain 66 rows; found {len(reproduction)}")
    if not reproduction["reproduction_status"].eq("matched").all():
        raise DashboardDataError("Phase 4A frozen reproduction contains a mismatch")
    if pd.to_numeric(reproduction["max_abs_diff"], errors="coerce").max() > 1e-10:
        raise DashboardDataError("Phase 4A frozen reproduction exceeds tolerance")

    if "research_inconclusive" not in data.phase4c1_report_text:
        raise DashboardDataError("Phase 4C.1 quality report does not contain the accepted conclusion")


def load_dashboard_data(base_dir: str | Path) -> DashboardData:
    paths = default_dashboard_paths(base_dir)
    data = DashboardData(
        data_profile=paths.data_profile,
        guidance_actuals=_read_csv(paths.guidance_actuals),
        baseline_predictions=_read_csv(paths.baseline_predictions),
        phase4b5_predictions=_read_csv(paths.phase4b5_predictions),
        phase4b5_diagnostics=_read_csv(paths.phase4b5_diagnostics),
        phase4b5_influence=_read_csv(paths.phase4b5_influence),
        historical_audit=_read_csv(paths.historical_audit),
        phase4c1_intervals=_read_csv(paths.phase4c1_intervals),
        phase4c1_metrics=_read_csv(paths.phase4c1_metrics),
        modeling_dataset=_read_csv(paths.modeling_dataset),
        lineage=_read_csv(paths.lineage),
        reproduction=_read_csv(paths.reproduction),
        phase4b5_report_text=_read_text(paths.phase4b5_report),
        phase4c1_report_text=_read_text(paths.phase4c1_report),
    )
    validate_dashboard_data(data)
    return data
