"""Current-quarter forecast page with preview binding and safe lock orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timezone
from decimal import Decimal
from enum import StrEnum
from hashlib import sha256
from pathlib import Path, PurePosixPath
from typing import Any, MutableMapping
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd
from pydantic import ValidationError
import streamlit as st

from src.current_forecast.locked_store import (
    LockedForecastError,
    LockedForecastIntegrityError,
    LockedForecastPreconditionError,
    canonical_json_bytes,
    create_locked_forecast,
    get_locked_forecast,
    list_locked_forecasts,
)
from src.current_forecast.models import (
    AvailabilityPrecision,
    CurrentQuarterForecastInput,
    CurrentQuarterForecastResult,
    EvidenceStrength,
    LockedForecastPackage,
)
from src.current_forecast.money import quantize_amount
from src.current_forecast.service import (
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    build_current_quarter_forecast,
    calculate_code_snapshot_hash,
    load_current_forecast_config,
)
from src.fiscal_calendar import nvidia_fiscal_period, nvidia_fiscal_quarter_ends
from src.reporting.dashboard_data_loader import DashboardData
from src.reporting.dashboard_i18n import translate
from src.reporting.v1_1_demo_loader import (
    SyntheticCurrentForecastView,
    SyntheticDemoError,
    load_synthetic_demo_bundle,
)


SUPPORTED_TIMEZONES = ("UTC", "America/New_York", "Asia/Taipei")


class CurrentForecastMode(StrEnum):
    LOCAL_RESEARCH = "local_research"
    PUBLIC_DEMO = "public_demo"


class CheckStatus(StrEnum):
    PASSED = "passed"
    WARNING = "warning"
    FAILED = "failed"


@dataclass(frozen=True)
class FiscalQuarterOption:
    fiscal_year: int
    fiscal_quarter: str
    period_start: date
    period_end: date
    actual_exists: bool

    @property
    def label(self) -> str:
        return f"FY{self.fiscal_year} {self.fiscal_quarter}"


@dataclass(frozen=True)
class PreviewCheck:
    key: str
    status: CheckStatus
    detail: str


@dataclass(frozen=True)
class ForecastPreview:
    result: CurrentQuarterForecastResult
    input_hash: str
    history_hash: str
    checks: tuple[PreviewCheck, ...]
    eligible: bool
    lock_request_id: str


@dataclass(frozen=True)
class LockActionResult:
    package: LockedForecastPackage
    preview_matches_locked: bool
    reused_request: bool


class CurrentForecastPageError(ValueError):
    """Safe, user-presentable page-level validation error."""


def resolve_current_forecast_mode(
    data_profile: str,
    *,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> CurrentForecastMode:
    """Resolve mode from explicit profile allowlists, never filesystem writability."""

    ui_config = load_current_forecast_config(config_path)["current_forecast_ui"]
    if data_profile in set(ui_config["local_research_profiles"]):
        return CurrentForecastMode.LOCAL_RESEARCH
    if data_profile in set(ui_config["public_demo_profiles"]):
        return CurrentForecastMode.PUBLIC_DEMO
    return CurrentForecastMode.PUBLIC_DEMO


def configured_locked_storage_root(
    *,
    project_root: Path = PROJECT_ROOT,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> Path:
    raw = str(load_current_forecast_config(config_path)["locked_store"]["default_root"])
    relative = PurePosixPath(raw)
    if relative.is_absolute() or ".." in relative.parts:
        raise CurrentForecastPageError("Configured locked storage path is unsafe")
    expected_prefix = ("data", "forecasts", "locked")
    if tuple(relative.parts[:3]) != expected_prefix:
        raise CurrentForecastPageError("Locked storage must remain under data/forecasts/locked")
    return project_root.joinpath(*relative.parts)


def combine_iana_datetime(
    local_date: date,
    local_time: time,
    timezone_name: str,
) -> datetime:
    """Convert an unambiguous local wall time to timezone-aware UTC."""

    if timezone_name not in SUPPORTED_TIMEZONES:
        raise CurrentForecastPageError("Unsupported IANA timezone")
    try:
        zone = ZoneInfo(timezone_name)
    except ZoneInfoNotFoundError as exc:
        raise CurrentForecastPageError("IANA timezone data is unavailable") from exc
    naive = datetime.combine(local_date, local_time.replace(tzinfo=None))
    first = naive.replace(tzinfo=zone, fold=0)
    second = naive.replace(tzinfo=zone, fold=1)
    if first.utcoffset() != second.utcoffset():
        raise CurrentForecastPageError("Ambiguous daylight-saving wall time")
    utc_value = first.astimezone(timezone.utc)
    if utc_value.astimezone(zone).replace(tzinfo=None) != naive:
        raise CurrentForecastPageError("Nonexistent daylight-saving wall time")
    return utc_value


def source_timestamp_utc(
    source_date: date,
    source_time: time,
    timezone_name: str,
    precision: AvailabilityPrecision,
) -> datetime:
    """Represent date-only disclosures as their UTC calendar date marker."""

    if precision == AvailabilityPrecision.DATE_ONLY:
        return datetime.combine(source_date, time.min, tzinfo=timezone.utc)
    return combine_iana_datetime(source_date, source_time, timezone_name)


def _quarter_order(fiscal_year: int, fiscal_quarter: str) -> int:
    return fiscal_year * 4 + int(fiscal_quarter[1]) - 1


def _quarter_from_order(order: int) -> tuple[int, str]:
    return order // 4, f"Q{order % 4 + 1}"


def build_fiscal_quarter_options(
    guidance_actuals: pd.DataFrame,
    *,
    forward_quarters: int = 4,
) -> list[FiscalQuarterOption]:
    """Build only exact NVIDIA fiscal periods, including a small forward horizon."""

    required = {
        "target_fiscal_year",
        "target_fiscal_quarter",
        "target_period_end",
    }
    if not required.issubset(guidance_actuals.columns):
        raise CurrentForecastPageError("Validated fiscal-period columns are missing")
    options: dict[tuple[int, str], FiscalQuarterOption] = {}
    for row in guidance_actuals.to_dict(orient="records"):
        period_end = pd.Timestamp(row["target_period_end"]).date()
        period = nvidia_fiscal_period(period_end)
        year = int(row["target_fiscal_year"])
        quarter = str(row["target_fiscal_quarter"])
        if period.fiscal_year != year or period.fiscal_quarter != quarter:
            raise CurrentForecastPageError("Historical fiscal-period mapping is inconsistent")
        options[(year, quarter)] = FiscalQuarterOption(
            fiscal_year=year,
            fiscal_quarter=quarter,
            period_start=period.period_start,
            period_end=period.period_end,
            actual_exists=bool(
                pd.notna(row.get("actual_revenue"))
                and str(row.get("data_status", "")).lower() == "validated"
            ),
        )
    if not options:
        raise CurrentForecastPageError("No validated NVIDIA fiscal periods are available")
    latest_order = max(_quarter_order(*key) for key in options)
    for step in range(1, forward_quarters + 1):
        year, quarter = _quarter_from_order(latest_order + step)
        quarter_number = int(quarter[1])
        period_end = nvidia_fiscal_quarter_ends(year)[quarter_number - 1]
        period = nvidia_fiscal_period(period_end)
        options[(year, quarter)] = FiscalQuarterOption(
            fiscal_year=year,
            fiscal_quarter=quarter,
            period_start=period.period_start,
            period_end=period.period_end,
            actual_exists=False,
        )
    return sorted(
        options.values(),
        key=lambda item: _quarter_order(item.fiscal_year, item.fiscal_quarter),
    )


def historical_data_identifier(history: pd.DataFrame) -> str:
    columns = [
        "target_fiscal_year",
        "target_fiscal_quarter",
        "guidance_midpoint",
        "actual_revenue",
        "actual_available_at",
        "actual_availability_precision",
        "data_status",
    ]
    available_columns = [column for column in columns if column in history.columns]
    rows: list[dict[str, Any]] = []
    for row in history[available_columns].to_dict(orient="records"):
        rows.append(
            {
                key: None if pd.isna(value) else str(value)
                for key, value in row.items()
            }
        )
    rows.sort(
        key=lambda row: (
            int(row["target_fiscal_year"]),
            str(row["target_fiscal_quarter"]),
        )
    )
    return sha256(canonical_json_bytes(rows)).hexdigest()


def preview_input_hash(
    *,
    current_input: CurrentQuarterForecastInput,
    historical_quarters: pd.DataFrame,
    code_snapshot_hash: str,
) -> str:
    payload = {
        "normalized_input": current_input.normalized(),
        "history_identifier": historical_data_identifier(historical_quarters),
        "code_snapshot_hash": code_snapshot_hash,
    }
    return sha256(canonical_json_bytes(payload)).hexdigest()


def _is_same_utc_date_only_source(
    source_at: datetime | None,
    precision: AvailabilityPrecision | None,
    forecast_at: datetime,
) -> bool:
    return (
        source_at is not None
        and precision == AvailabilityPrecision.DATE_ONLY
        and source_at.astimezone(timezone.utc).date()
        == forecast_at.astimezone(timezone.utc).date()
    )


def build_preview_checks(result: CurrentQuarterForecastResult) -> tuple[PreviewCheck, ...]:
    normalized = result.normalized_input
    included = result.historical_beat.history_quarter_list
    target_order = _quarter_order(
        normalized.target_fiscal_year, normalized.target_fiscal_quarter
    )
    guidance_ok = "guidance_not_available_as_of_forecast" not in (
        result.as_of_validation.violations
    )
    consensus_present = normalized.consensus_revenue is not None
    consensus_ok = "consensus_not_available_as_of_forecast" not in (
        result.as_of_validation.violations
    )
    same_day_date_only = _is_same_utc_date_only_source(
        normalized.guidance_published_at,
        normalized.guidance_availability_precision,
        normalized.forecast_as_of_at,
    ) or _is_same_utc_date_only_source(
        normalized.consensus_observed_at,
        normalized.consensus_availability_precision,
        normalized.forecast_as_of_at,
    )
    target_label = (
        f"FY{normalized.target_fiscal_year} {normalized.target_fiscal_quarter}"
    )
    target_excluded = target_label not in included
    future_excluded = all(
        _quarter_order(int(item[2:6]), item[-2:]) < target_order for item in included
    )
    history_available = all(
        result.historical_beat.history_actual_available_at[item]
        <= normalized.forecast_as_of_at
        for item in included
    )
    units_ok = (
        normalized.guidance_currency == "USD"
        and normalized.guidance_unit == "USD_billions"
    )
    code_hash_ok = bool(
        result.code_snapshot_hash.value and result.code_snapshot_hash.included_paths
    )
    overall = (
        result.as_of_validation.is_valid
        and result.historical_beat.status == "available"
        and result.evidence_strength != EvidenceStrength.INSUFFICIENT
        and target_excluded
        and future_excluded
        and history_available
        and units_ok
        and code_hash_ok
    )
    return (
        PreviewCheck(
            "guidance_as_of",
            CheckStatus.PASSED if guidance_ok else CheckStatus.FAILED,
            "guidance_available" if guidance_ok else "guidance_unavailable",
        ),
        PreviewCheck(
            "consensus_as_of",
            (
                CheckStatus.WARNING
                if not consensus_present
                else CheckStatus.PASSED if consensus_ok else CheckStatus.FAILED
            ),
            (
                "consensus_optional_missing"
                if not consensus_present
                else "consensus_available" if consensus_ok else "consensus_unavailable_as_of"
            ),
        ),
        PreviewCheck(
            "target_excluded",
            CheckStatus.PASSED if target_excluded else CheckStatus.FAILED,
            "target_excluded_detail" if target_excluded else "target_included_error",
        ),
        PreviewCheck(
            "future_excluded",
            CheckStatus.PASSED if future_excluded else CheckStatus.FAILED,
            "future_excluded_detail" if future_excluded else "future_included_error",
        ),
        PreviewCheck(
            "date_only_same_day",
            CheckStatus.FAILED if same_day_date_only else CheckStatus.PASSED,
            "date_only_rule_passed" if not same_day_date_only else "date_only_rule_failed",
        ),
        PreviewCheck(
            "historical_availability",
            CheckStatus.PASSED if history_available else CheckStatus.FAILED,
            "historical_availability_passed" if history_available else "historical_availability_failed",
        ),
        PreviewCheck(
            "normalized_units",
            CheckStatus.PASSED if units_ok else CheckStatus.FAILED,
            "normalized_units_passed" if units_ok else "normalized_units_failed",
        ),
        PreviewCheck(
            "historical_sample_count",
            (
                CheckStatus.PASSED
                if result.historical_beat.status == "available"
                else CheckStatus.FAILED
            ),
            str(result.historical_beat.history_quarters_used),
        ),
        PreviewCheck(
            "code_snapshot",
            CheckStatus.PASSED if code_hash_ok else CheckStatus.FAILED,
            "code_snapshot_available" if code_hash_ok else "code_snapshot_missing",
        ),
        PreviewCheck(
            "overall_eligibility",
            CheckStatus.PASSED if overall else CheckStatus.FAILED,
            "preview_eligible" if overall else "preview_ineligible",
        ),
    )


def generate_forecast_preview(
    *,
    current_input: CurrentQuarterForecastInput,
    historical_quarters: pd.DataFrame,
    project_root: Path = PROJECT_ROOT,
    config_path: Path = DEFAULT_CONFIG_PATH,
    generated_at: datetime | None = None,
) -> ForecastPreview:
    result = build_current_quarter_forecast(
        current_input=current_input,
        historical_quarters=historical_quarters,
        generated_at=generated_at,
        project_root=project_root,
        config_path=config_path,
    )
    checks = build_preview_checks(result)
    eligible = all(
        item.status != CheckStatus.FAILED
        for item in checks
        if item.key != "consensus_as_of" or current_input.consensus_revenue is not None
    )
    return ForecastPreview(
        result=result,
        input_hash=preview_input_hash(
            current_input=current_input,
            historical_quarters=historical_quarters,
            code_snapshot_hash=result.code_snapshot_hash.value,
        ),
        history_hash=historical_data_identifier(historical_quarters),
        checks=checks,
        eligible=eligible,
        lock_request_id=str(uuid4()),
    )


def preview_is_stale(
    preview: ForecastPreview,
    *,
    current_input: CurrentQuarterForecastInput,
    historical_quarters: pd.DataFrame,
    project_root: Path = PROJECT_ROOT,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> bool:
    config = load_current_forecast_config(config_path)
    current_code = calculate_code_snapshot_hash(
        project_root=project_root,
        included_paths=config["code_snapshot"]["included_paths"],
    )
    return preview.input_hash != preview_input_hash(
        current_input=current_input,
        historical_quarters=historical_quarters,
        code_snapshot_hash=current_code.value,
    )


def _forecast_calculation_signature(result: CurrentQuarterForecastResult) -> bytes:
    return canonical_json_bytes(
        {
            "normalized_input": result.normalized_input,
            "midpoint_forecast": result.midpoint_forecast,
            "historical_beat_pct": result.historical_beat.historical_beat_pct_used,
            "historical_beat_forecast": result.historical_beat.point_forecast,
            "history_quarters": result.historical_beat.history_quarter_list,
            "expectations_gap": result.expectations_gap,
            "evidence_strength": result.evidence_strength,
            "code_snapshot_hash": result.code_snapshot_hash.value,
        }
    )


def lock_preview_forecast(
    *,
    preview: ForecastPreview,
    current_input: CurrentQuarterForecastInput,
    historical_quarters: pd.DataFrame,
    mode: CurrentForecastMode,
    confirmed: bool,
    completed_requests: MutableMapping[str, LockActionResult],
    storage_root: Path,
    project_root: Path = PROJECT_ROOT,
    config_path: Path = DEFAULT_CONFIG_PATH,
    supersedes: str | None = None,
) -> LockActionResult:
    """Perform one idempotent UI lock request through the authoritative store API."""

    if mode != CurrentForecastMode.LOCAL_RESEARCH:
        raise CurrentForecastPageError("Public demo is read-only")
    if preview.lock_request_id in completed_requests:
        previous = completed_requests[preview.lock_request_id]
        return LockActionResult(
            package=previous.package,
            preview_matches_locked=previous.preview_matches_locked,
            reused_request=True,
        )
    if not confirmed:
        raise CurrentForecastPageError("Explicit lock confirmation is required")
    if not preview.eligible:
        raise CurrentForecastPageError("Preview is not eligible for locking")
    if preview_is_stale(
        preview,
        current_input=current_input,
        historical_quarters=historical_quarters,
        project_root=project_root,
        config_path=config_path,
    ):
        raise CurrentForecastPageError("Preview is stale")
    package = create_locked_forecast(
        current_input=current_input,
        historical_quarters=historical_quarters,
        storage_root=storage_root,
        project_root=project_root,
        config_path=config_path,
        supersedes=supersedes,
    )
    if not isinstance(package, LockedForecastPackage):
        raise CurrentForecastPageError("Locked forecast did not pass strict verification")
    outcome = LockActionResult(
        package=package,
        preview_matches_locked=(
            _forecast_calculation_signature(preview.result)
            == _forecast_calculation_signature(package.forecast)
        ),
        reused_request=False,
    )
    completed_requests[preview.lock_request_id] = outcome
    return outcome


def load_locked_history_strict(
    *,
    mode: CurrentForecastMode,
    storage_root: Path,
    project_root: Path = PROJECT_ROOT,
) -> list[LockedForecastPackage]:
    if mode != CurrentForecastMode.LOCAL_RESEARCH:
        return []
    if not storage_root.exists():
        return []
    packages: list[LockedForecastPackage] = []
    for summary in list_locked_forecasts(
        storage_root=storage_root,
        project_root=project_root,
        strict=True,
    ):
        package = get_locked_forecast(
            summary.forecast_id,
            storage_root=storage_root,
            project_root=project_root,
            strict=True,
        )
        if not isinstance(package, LockedForecastPackage):
            raise LockedForecastIntegrityError(package)
        packages.append(package)
    return packages


def safe_locked_display_path(package: LockedForecastPackage) -> str:
    return (
        f"data/forecasts/locked/{package.manifest.fiscal_quarter}/"
        f"{package.manifest.forecast_id}/"
    )


def forecast_display_values(result: CurrentQuarterForecastResult) -> dict[str, Decimal | None]:
    forecast = result.historical_beat.point_forecast
    midpoint = result.normalized_input.guidance_midpoint
    analyst_high = result.normalized_input.analyst_high
    analyst_low = result.normalized_input.analyst_low
    return {
        "forecast_minus_midpoint": (
            quantize_amount(forecast - midpoint) if forecast is not None else None
        ),
        "forecast_minus_consensus": result.expectations_gap.amount_gap,
        "forecast_minus_analyst_high": (
            quantize_amount(forecast - analyst_high)
            if forecast is not None and analyst_high is not None
            else None
        ),
        "forecast_minus_analyst_low": (
            quantize_amount(forecast - analyst_low)
            if forecast is not None and analyst_low is not None
            else None
        ),
    }


def _format_money(value: Decimal | None) -> str:
    return "—" if value is None else f"${value:.3f}B"


def render_synthetic_current_forecast(
    demo: SyntheticCurrentForecastView, language: str
) -> None:
    """Render a read-only illustrative model that cannot enter production stores."""

    t = lambda key: translate(language, key)
    st.subheader(t("demo_synthetic_title"))
    st.warning(t("demo_current_disclaimer"))
    st.caption(f"{t('demo_display_period')}: {t('demo_display_period_value')}")
    columns = st.columns(4)
    for column, label, value in (
        (columns[0], t("demo_guidance_low"), demo.guidance_low),
        (columns[1], t("demo_guidance_midpoint"), demo.guidance_midpoint),
        (columns[2], t("demo_guidance_high"), demo.guidance_high),
        (columns[3], t("demo_historical_forecast"), demo.historical_beat_forecast),
    ):
        column.metric(label, _format_money(value))
    details = [
        {t("demo_field"): t("demo_consensus"), t("demo_value"): _format_money(demo.consensus_revenue)},
        {t("demo_field"): t("demo_expectations_gap"), t("demo_value"): _format_money(demo.expectations_gap_amount)},
        {t("demo_field"): t("demo_expectations_gap_pct"), t("demo_value"): f"{demo.expectations_gap_percentage:.3f}%"},
        {t("demo_field"): t("cf_evidence_strength"), t("demo_value"): t(f"cf_strength_{demo.evidence_strength.value}")},
        {t("demo_field"): t("cf_history_count"), t("demo_value"): str(demo.historical_sample_count)},
        {t("demo_field"): t("demo_asof_status"), t("demo_value"): t("demo_illustrative_passed")},
        {t("demo_field"): t("demo_code_hash_status"), t("demo_value"): t("demo_synthetic_hash_status")},
    ]
    st.dataframe(details, hide_index=True, width="stretch")
    st.info(t("cf_evidence_disclaimer"))


def _friendly_error_key(exc: Exception) -> str:
    text = str(exc).lower()
    if "midpoint" in text:
        return "cf_error_midpoint"
    if "guidance_low" in text or "guidance_high" in text or "guidance values" in text:
        return "cf_error_guidance_range"
    if "consensus" in text and "together" in text:
        return "cf_error_consensus_group"
    if "analyst_low" in text:
        return "cf_error_analyst_range"
    if "as-of" in text or "available_as_of" in text or "stale" in text:
        return "cf_error_asof_or_stale"
    if "history" in text or "sufficient" in text:
        return "cf_error_history"
    if isinstance(exc, LockedForecastIntegrityError):
        return "cf_integrity_failed"
    if isinstance(exc, PermissionError):
        return "cf_error_permission"
    if isinstance(exc, OSError):
        return "cf_error_storage"
    return "cf_error_generic"


def _render_checks(preview: ForecastPreview, language: str) -> None:
    t = lambda key: translate(language, key)
    rows = []
    for item in preview.checks:
        detail = item.detail if item.key == "historical_sample_count" else t(item.detail)
        rows.append(
            {
                t("cf_check"): t(f"cf_check_{item.key}"),
                t("cf_status"): t(f"cf_status_{item.status.value}"),
                t("cf_detail"): detail,
            }
        )
    st.subheader(t("cf_checks_title"))
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def _render_preview(preview: ForecastPreview, language: str, *, stale: bool) -> None:
    t = lambda key: translate(language, key)
    result = preview.result
    display = forecast_display_values(result)
    if stale:
        st.warning(t("cf_preview_stale"))
    st.subheader(t("cf_preview_title"))
    columns = st.columns(3)
    columns[0].metric(t("cf_midpoint_forecast"), _format_money(result.midpoint_forecast))
    historical_pct = result.historical_beat.historical_beat_pct_used
    columns[1].metric(
        t("cf_historical_beat_pct"),
        "—" if historical_pct is None else f"{historical_pct * 100:.3f}%",
    )
    columns[2].metric(
        t("cf_historical_forecast"),
        _format_money(result.historical_beat.point_forecast),
    )
    gap_columns = st.columns(4)
    for column, key in zip(
        gap_columns,
        (
            "forecast_minus_midpoint",
            "forecast_minus_consensus",
            "forecast_minus_analyst_high",
            "forecast_minus_analyst_low",
        ),
    ):
        column.metric(t(f"cf_{key}"), _format_money(display[key]))
    st.markdown(
        f"**{t('cf_expectations_gap')}:** "
        f"{t(f'cf_gap_{result.expectations_gap.classification.value}')}"
    )
    st.markdown(
        f"**{t('cf_evidence_strength')}:** "
        f"{t(f'cf_strength_{result.evidence_strength.value}')}"
    )
    st.caption(t("cf_evidence_disclaimer"))
    st.caption(
        f"{t('cf_history_count')}: {result.historical_beat.history_quarters_used} · "
        f"{t('cf_code_hash')}: {result.code_snapshot_hash.value}"
    )
    with st.expander(t("cf_included_quarters")):
        st.write(", ".join(result.historical_beat.history_quarter_list))
        if result.historical_beat.excluded_history_quarters:
            st.dataframe(
                pd.DataFrame(
                    [
                        {t("cf_quarter"): key, t("cf_exclusion_reason"): value}
                        for key, value in result.historical_beat.excluded_history_quarters.items()
                    ]
                ),
                hide_index=True,
                width="stretch",
            )
    _render_checks(preview, language)


def _render_locked_result(outcome: LockActionResult, language: str) -> None:
    t = lambda key: translate(language, key)
    package = outcome.package
    if outcome.reused_request:
        st.info(t("cf_duplicate_prevented"))
    st.success(t("cf_lock_success"))
    if outcome.preview_matches_locked:
        st.info(t("cf_preview_locked_match"))
    else:
        st.warning(t("cf_preview_locked_changed"))
    rows = [
        (t("cf_forecast_id"), package.manifest.forecast_id),
        (t("cf_quarter"), package.manifest.fiscal_quarter.replace("_", " ")),
        (t("cf_created_at"), package.manifest.created_at.isoformat()),
        (t("cf_forecast_as_of_utc"), package.manifest.forecast_as_of_at.isoformat()),
        (t("cf_historical_forecast"), _format_money(package.forecast.historical_beat.point_forecast)),
        (t("cf_evidence_strength"), t(f"cf_strength_{package.manifest.evidence_strength.value}")),
        (t("cf_manifest_hash"), package.manifest.manifest_hash),
        (t("cf_code_hash"), package.manifest.code_snapshot_hash),
        (t("cf_git_status"), package.manifest.git_commit.status),
        (t("cf_consensus_status"), t(f"cf_status_{package.manifest.consensus_status}")),
        (t("cf_storage_status"), t("cf_storage_append_only")),
        (t("cf_supersedes"), package.manifest.supersedes or "—"),
        (t("cf_integrity"), package.verification.status),
        (t("cf_safe_path"), safe_locked_display_path(package)),
    ]
    st.dataframe(
        pd.DataFrame(rows, columns=[t("cf_field"), t("cf_value")]),
        hide_index=True,
        width="stretch",
    )


def _render_locked_history(
    *,
    mode: CurrentForecastMode,
    storage_root: Path,
    project_root: Path,
    language: str,
) -> None:
    t = lambda key: translate(language, key)
    st.header(t("cf_history_title"))
    try:
        packages = load_locked_history_strict(
            mode=mode,
            storage_root=storage_root,
            project_root=project_root,
        )
    except LockedForecastIntegrityError:
        st.error(t("cf_integrity_failed"))
        return
    except (LockedForecastError, OSError):
        st.error(t("cf_error_storage"))
        return
    if not packages:
        st.info(t("cf_history_empty"))
        return
    packages_by_id = {item.manifest.forecast_id: item for item in packages}
    selected_id = st.selectbox(
        t("cf_history_select"),
        list(packages_by_id),
        format_func=lambda value: (
            f"{packages_by_id[value].manifest.fiscal_quarter.replace('_', ' ')} · "
            f"{value[:8]}"
        ),
        key="cf_history_selected",
    )
    rows = []
    for package in packages:
        manifest = package.manifest
        rows.append(
            {
                t("cf_quarter"): manifest.fiscal_quarter.replace("_", " "),
                t("cf_forecast_id"): manifest.forecast_id[:8],
                t("cf_forecast_as_of_utc"): manifest.forecast_as_of_at.isoformat(),
                t("cf_created_at"): manifest.created_at.isoformat(),
                t("cf_historical_forecast"): _format_money(package.forecast.historical_beat.point_forecast),
                t("cf_expectations_gap"): t(
                    f"cf_gap_{package.forecast.expectations_gap.classification.value}"
                ),
                t("cf_evidence_strength"): t(f"cf_strength_{manifest.evidence_strength.value}"),
                t("cf_supersedes"): manifest.supersedes or "—",
                t("cf_superseded_by"): ", ".join(package.superseded_by) or "—",
                t("cf_integrity"): package.verification.status,
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    selected = packages_by_id[selected_id]
    with st.expander(t("cf_history_details")):
        st.write(f"**{t('cf_safe_path')}:** {safe_locked_display_path(selected)}")
        st.write(
            f"**{t('cf_guidance_source')}:** "
            f"{selected.lineage.guidance.source_url or selected.lineage.guidance.source or '—'}"
        )
        st.write(
            f"**{t('cf_included_quarters')}:** "
            f"{', '.join(selected.manifest.included_historical_quarters)}"
        )


def render_current_forecast_page(
    data: DashboardData,
    language: str,
    *,
    project_root: Path = PROJECT_ROOT,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> None:
    """Render the isolated Current Quarter Forecast page."""

    t = lambda key: translate(language, key)
    st.header(t("cf_title"))
    st.markdown(f'<div class="section-note">{t("cf_subtitle")}</div>', unsafe_allow_html=True)
    st.warning(f"**{t('cf_research_only')}**  {t('cf_no_price_recommendation')}")
    st.markdown(
        "\n".join(
            f"- {t(key)}"
            for key in (
                "cf_historical_revenue_note",
                "cf_evidence_disclaimer",
                "cf_locking_note",
            )
        )
    )
    mode = resolve_current_forecast_mode(data.data_profile, config_path=config_path)
    st.caption(f"{t('cf_mode')}: {t(f'cf_mode_{mode.value}')}")
    if mode == CurrentForecastMode.PUBLIC_DEMO:
        st.info(t("cf_demo_read_only"))
        st.caption(t("cf_demo_no_save"))
        try:
            bundle = load_synthetic_demo_bundle(project_root=project_root)
            render_synthetic_current_forecast(bundle.current_forecast, language)
        except SyntheticDemoError:
            st.error(t("demo_bundle_error"))
        return

    storage_root = configured_locked_storage_root(
        project_root=project_root,
        config_path=config_path,
    )
    options = build_fiscal_quarter_options(data.guidance_actuals)
    first_forward = next(
        (index for index, option in enumerate(options) if not option.actual_exists),
        len(options) - 1,
    )
    consensus_enabled = st.toggle(
        t("cf_enable_consensus"), key="cf_consensus_enabled"
    )
    now_utc = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    with st.form("current_forecast_inputs", clear_on_submit=False):
        target = st.selectbox(
            t("cf_target_quarter"),
            options,
            index=first_forward,
            format_func=lambda value: value.label,
            key="cf_target_quarter_widget",
        )
        quarter_columns = st.columns(3)
        quarter_columns[0].text_input(
            t("cf_period_start"), value=target.period_start.isoformat(), disabled=True
        )
        quarter_columns[1].text_input(
            t("cf_period_end"), value=target.period_end.isoformat(), disabled=True
        )
        quarter_columns[2].text_input(
            t("cf_actual_status"),
            value=t("cf_actual_exists") if target.actual_exists else t("cf_actual_not_available"),
            disabled=True,
        )

        st.subheader(t("cf_forecast_time"))
        time_columns = st.columns(3)
        forecast_date = time_columns[0].date_input(
            t("cf_date"), value=now_utc.date(), key="cf_forecast_date"
        )
        forecast_time = time_columns[1].time_input(
            t("cf_time"), value=now_utc.time(), key="cf_forecast_time"
        )
        forecast_timezone = time_columns[2].selectbox(
            t("cf_timezone"), SUPPORTED_TIMEZONES, key="cf_forecast_timezone"
        )

        st.subheader(t("cf_guidance"))
        guidance_columns = st.columns(3)
        guidance_low = guidance_columns[0].number_input(
            t("cf_guidance_low"), min_value=0.0, value=None, format="%.6f"
        )
        guidance_high = guidance_columns[1].number_input(
            t("cf_guidance_high"), min_value=0.0, value=None, format="%.6f"
        )
        guidance_unit_label = guidance_columns[2].selectbox(
            t("cf_unit"), ("USD billions", "USD millions"), key="cf_guidance_unit"
        )
        guidance_midpoint = st.text_input(
            t("cf_published_midpoint_optional"), key="cf_guidance_midpoint"
        )
        source_columns = st.columns(2)
        guidance_source_url = source_columns[0].text_input(
            t("cf_guidance_source_url"), key="cf_guidance_source_url"
        )
        guidance_source = source_columns[1].text_input(
            t("cf_guidance_source"), key="cf_guidance_source"
        )
        guidance_precision = AvailabilityPrecision(
            st.selectbox(
                t("cf_availability_precision"),
                tuple(item.value for item in AvailabilityPrecision),
                format_func=lambda value: t(f"cf_precision_{value}"),
                key="cf_guidance_precision",
            )
        )
        guidance_time_columns = st.columns(3)
        guidance_date = guidance_time_columns[0].date_input(
            t("cf_published_date"), value=now_utc.date(), key="cf_guidance_date"
        )
        guidance_time = guidance_time_columns[1].time_input(
            t("cf_published_time"), value=time(0, 0), key="cf_guidance_time"
        )
        guidance_timezone = guidance_time_columns[2].selectbox(
            t("cf_timezone"), SUPPORTED_TIMEZONES, key="cf_guidance_timezone"
        )

        consensus_values: dict[str, Any] = {}
        if consensus_enabled:
            st.subheader(t("cf_consensus"))
            consensus_columns = st.columns(3)
            consensus_values["revenue"] = consensus_columns[0].number_input(
                t("cf_consensus_revenue"), min_value=0.0, value=None, format="%.6f"
            )
            consensus_values["unit_label"] = consensus_columns[1].selectbox(
                t("cf_unit"), ("USD billions", "USD millions"), key="cf_consensus_unit"
            )
            consensus_values["source"] = consensus_columns[2].text_input(
                t("cf_consensus_source"), key="cf_consensus_source"
            )
            consensus_values["precision"] = AvailabilityPrecision(
                st.selectbox(
                    t("cf_availability_precision"),
                    tuple(item.value for item in AvailabilityPrecision),
                    format_func=lambda value: t(f"cf_precision_{value}"),
                    key="cf_consensus_precision",
                )
            )
            consensus_time_columns = st.columns(3)
            consensus_values["date"] = consensus_time_columns[0].date_input(
                t("cf_observed_date"), value=now_utc.date(), key="cf_consensus_date"
            )
            consensus_values["time"] = consensus_time_columns[1].time_input(
                t("cf_observed_time"), value=time(0, 0), key="cf_consensus_time"
            )
            consensus_values["timezone"] = consensus_time_columns[2].selectbox(
                t("cf_timezone"), SUPPORTED_TIMEZONES, key="cf_consensus_timezone"
            )
            optional_columns = st.columns(3)
            consensus_values["eps"] = optional_columns[0].text_input(
                t("cf_consensus_eps"), key="cf_consensus_eps"
            )
            consensus_values["analyst_low"] = optional_columns[1].text_input(
                t("cf_analyst_low"), key="cf_analyst_low"
            )
            consensus_values["analyst_high"] = optional_columns[2].text_input(
                t("cf_analyst_high"), key="cf_analyst_high"
            )
        preview_submitted = st.form_submit_button(t("cf_preview_button"))

    current_input: CurrentQuarterForecastInput | None = None
    try:
        forecast_as_of_at = combine_iana_datetime(
            forecast_date, forecast_time, forecast_timezone
        )
        guidance_published_at = source_timestamp_utc(
            guidance_date,
            guidance_time,
            guidance_timezone,
            guidance_precision,
        )
        if guidance_low is not None and guidance_high is not None:
            input_values: dict[str, Any] = {
                "target_fiscal_year": target.fiscal_year,
                "target_fiscal_quarter": target.fiscal_quarter,
                "forecast_as_of_at": forecast_as_of_at,
                "guidance_low": Decimal(str(guidance_low)),
                "guidance_high": Decimal(str(guidance_high)),
                "guidance_midpoint": (
                    Decimal(guidance_midpoint) if guidance_midpoint.strip() else None
                ),
                "guidance_unit": (
                    "USD_billions"
                    if guidance_unit_label == "USD billions"
                    else "USD_millions"
                ),
                "guidance_published_at": guidance_published_at,
                "guidance_availability_precision": guidance_precision,
                "guidance_source_url": guidance_source_url or None,
                "guidance_source": guidance_source or None,
            }
            if consensus_enabled:
                consensus_precision = consensus_values["precision"]
                consensus_observed_at = source_timestamp_utc(
                    consensus_values["date"],
                    consensus_values["time"],
                    consensus_values["timezone"],
                    consensus_precision,
                )
                input_values.update(
                    {
                        "consensus_revenue": (
                            Decimal(str(consensus_values["revenue"]))
                            if consensus_values["revenue"] is not None
                            else None
                        ),
                        "consensus_unit": (
                            "USD_billions"
                            if consensus_values["unit_label"] == "USD billions"
                            else "USD_millions"
                        ),
                        "consensus_source": consensus_values["source"] or None,
                        "consensus_observed_at": consensus_observed_at,
                        "consensus_availability_precision": consensus_precision,
                        "consensus_eps": (
                            Decimal(consensus_values["eps"])
                            if consensus_values["eps"].strip()
                            else None
                        ),
                        "analyst_low": (
                            Decimal(consensus_values["analyst_low"])
                            if consensus_values["analyst_low"].strip()
                            else None
                        ),
                        "analyst_high": (
                            Decimal(consensus_values["analyst_high"])
                            if consensus_values["analyst_high"].strip()
                            else None
                        ),
                    }
                )
            current_input = CurrentQuarterForecastInput(**input_values)
    except (ValidationError, ValueError, CurrentForecastPageError):
        current_input = None

    if current_input is not None:
        normalized = current_input.normalized()
        st.caption(
            f"{t('cf_local_time')}: {forecast_date.isoformat()} {forecast_time} {forecast_timezone} · "
            f"{t('cf_forecast_as_of_utc')}: {normalized.forecast_as_of_at.isoformat()}"
        )
        st.info(
            f"{t('cf_normalized_guidance')}: "
            f"{_format_money(normalized.guidance_low)} · "
            f"{_format_money(normalized.guidance_midpoint)} · "
            f"{_format_money(normalized.guidance_high)}"
        )
        if normalized.consensus_revenue is not None:
            range_status = (
                "cf_consensus_in_range"
                if (
                    normalized.analyst_low is None
                    or normalized.consensus_revenue >= normalized.analyst_low
                )
                and (
                    normalized.analyst_high is None
                    or normalized.consensus_revenue <= normalized.analyst_high
                )
                else "cf_consensus_outside_range"
            )
            st.info(
                f"{t('cf_normalized_consensus')}: "
                f"{_format_money(normalized.consensus_revenue)} · {t(range_status)}"
            )

    if preview_submitted:
        if current_input is None:
            st.error(t("cf_input_incomplete"))
            st.session_state.pop("cf_preview", None)
        else:
            try:
                attempt = generate_forecast_preview(
                    current_input=current_input,
                    historical_quarters=data.guidance_actuals,
                    project_root=project_root,
                    config_path=config_path,
                )
                if attempt.eligible:
                    st.session_state["cf_preview"] = attempt
                    st.session_state["cf_lock_confirm"] = False
                else:
                    st.session_state.pop("cf_preview", None)
                    _render_checks(attempt, language)
                    st.error(t("cf_preview_ineligible"))
            except Exception as exc:
                st.session_state.pop("cf_preview", None)
                st.error(t(_friendly_error_key(exc)))

    preview = st.session_state.get("cf_preview")
    stale = True
    if isinstance(preview, ForecastPreview) and current_input is not None:
        try:
            stale = preview_is_stale(
                preview,
                current_input=current_input,
                historical_quarters=data.guidance_actuals,
                project_root=project_root,
                config_path=config_path,
            )
        except (OSError, ValueError):
            stale = True
        if stale:
            st.session_state["cf_lock_confirm"] = False
        _render_preview(preview, language, stale=stale)

        try:
            existing_packages = load_locked_history_strict(
                mode=mode,
                storage_root=storage_root,
                project_root=project_root,
            )
            supersedes_options = [None] + [
                package.manifest.forecast_id
                for package in existing_packages
                if package.manifest.fiscal_quarter
                == f"FY{target.fiscal_year}_{target.fiscal_quarter}"
            ]
        except (LockedForecastError, OSError):
            supersedes_options = [None]
            st.error(t("cf_integrity_failed"))
        supersedes = st.selectbox(
            t("cf_supersedes"),
            supersedes_options,
            format_func=lambda value: t("cf_none") if value is None else value[:8],
            key="cf_supersedes_select",
        )
        confirmed = st.checkbox(
            t("cf_lock_confirmation"),
            key="cf_lock_confirm",
            disabled=stale or not preview.eligible,
        )
        lock_clicked = st.button(
            t("cf_lock_button"),
            disabled=stale or not preview.eligible or not confirmed,
            type="primary",
        )
        if lock_clicked:
            try:
                completed = st.session_state.setdefault("cf_completed_locks", {})
                outcome = lock_preview_forecast(
                    preview=preview,
                    current_input=current_input,
                    historical_quarters=data.guidance_actuals,
                    mode=mode,
                    confirmed=confirmed,
                    completed_requests=completed,
                    storage_root=storage_root,
                    project_root=project_root,
                    config_path=config_path,
                    supersedes=supersedes,
                )
                st.session_state["cf_last_lock"] = outcome
            except Exception as exc:
                st.error(t(_friendly_error_key(exc)))
    elif isinstance(preview, ForecastPreview):
        st.session_state["cf_lock_confirm"] = False
        _render_preview(preview, language, stale=True)

    last_lock = st.session_state.get("cf_last_lock")
    if isinstance(last_lock, LockActionResult):
        _render_locked_result(last_lock, language)
    _render_locked_history(
        mode=mode,
        storage_root=storage_root,
        project_root=project_root,
        language=language,
    )
