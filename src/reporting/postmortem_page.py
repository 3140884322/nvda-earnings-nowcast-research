"""Streamlit Post-Earnings Review page and side-effect-safe UI orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timezone
from decimal import Decimal
from pathlib import Path, PurePosixPath
from typing import MutableMapping
from uuid import uuid4

from pydantic import ValidationError
import streamlit as st

from src.current_forecast.locked_store import (
    LockedForecastIntegrityError,
    LockedForecastPackage,
)
from src.current_forecast.postmortem import (
    PostEarningsActualInput,
    PostmortemPackage,
    PostmortemPreview,
    PostmortemValidationError,
    build_postmortem_preview,
    preview_is_stale,
)
from src.current_forecast.postmortem_store import (
    PostmortemIntegrityError,
    PostmortemPreconditionError,
    PostmortemStoreError,
    create_postmortem,
    get_postmortem,
    list_postmortems,
)
from src.current_forecast.service import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_current_forecast_config
from src.reporting.current_forecast_page import (
    CurrentForecastMode,
    combine_iana_datetime,
    configured_locked_storage_root,
    load_locked_history_strict,
    resolve_current_forecast_mode,
    source_timestamp_utc,
)
from src.reporting.dashboard_data_loader import DashboardData
from src.reporting.dashboard_i18n import translate
from src.reporting.v1_1_demo_loader import (
    SyntheticDemoError,
    SyntheticPostmortemView,
    load_synthetic_demo_bundle,
)


@dataclass(frozen=True)
class PostmortemUiPreview:
    core: PostmortemPreview
    save_request_id: str


@dataclass(frozen=True)
class PostmortemSaveResult:
    package: PostmortemPackage
    preview_matches_saved: bool
    reused_request: bool


class PostmortemPageError(ValueError):
    """Safe error suitable for localized UI handling."""


def configured_postmortem_storage_root(
    *,
    project_root: Path = PROJECT_ROOT,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> Path:
    raw = str(load_current_forecast_config(config_path)["postmortem"]["default_root"])
    relative = PurePosixPath(raw)
    if relative.is_absolute() or ".." in relative.parts:
        raise PostmortemPageError("Configured Postmortem storage path is unsafe")
    if tuple(relative.parts[:3]) != ("data", "forecasts", "postmortems"):
        raise PostmortemPageError(
            "Postmortem storage must remain under data/forecasts/postmortems"
        )
    return project_root.joinpath(*relative.parts)


def load_valid_locked_forecasts(
    *,
    mode: CurrentForecastMode,
    locked_storage_root: Path,
    project_root: Path = PROJECT_ROOT,
) -> list[LockedForecastPackage]:
    if mode != CurrentForecastMode.LOCAL_RESEARCH:
        return []
    return load_locked_history_strict(
        mode=mode,
        storage_root=locked_storage_root,
        project_root=project_root,
    )


def load_postmortem_history_strict(
    *,
    mode: CurrentForecastMode,
    postmortem_storage_root: Path,
    locked_storage_root: Path,
    project_root: Path = PROJECT_ROOT,
) -> list[PostmortemPackage]:
    if mode != CurrentForecastMode.LOCAL_RESEARCH:
        return []
    if not postmortem_storage_root.exists():
        return []
    packages: list[PostmortemPackage] = []
    for summary in list_postmortems(
        storage_root=postmortem_storage_root,
        locked_storage_root=locked_storage_root,
        project_root=project_root,
        strict=True,
    ):
        package = get_postmortem(
            summary.postmortem_id,
            storage_root=postmortem_storage_root,
            locked_storage_root=locked_storage_root,
            project_root=project_root,
            strict=True,
        )
        if not isinstance(package, PostmortemPackage):
            raise PostmortemIntegrityError(package)
        packages.append(package)
    return packages


def generate_postmortem_ui_preview(
    *,
    forecast_id: str,
    actual_input: PostEarningsActualInput,
    locked_storage_root: Path,
    project_root: Path = PROJECT_ROOT,
    config_path: Path = DEFAULT_CONFIG_PATH,
    expected_source_forecast_manifest_hash: str | None = None,
) -> PostmortemUiPreview:
    return PostmortemUiPreview(
        core=build_postmortem_preview(
            forecast_id=forecast_id,
            actual_input=actual_input,
            locked_storage_root=locked_storage_root,
            project_root=project_root,
            config_path=config_path,
            expected_source_forecast_manifest_hash=(
                expected_source_forecast_manifest_hash
            ),
        ),
        save_request_id=str(uuid4()),
    )


def _evaluation_signature(package_or_preview: PostmortemPackage | PostmortemPreview) -> bytes:
    from src.current_forecast.locked_store import canonical_json_bytes

    evaluation = (
        package_or_preview.evaluation
        if isinstance(package_or_preview, PostmortemPackage)
        else package_or_preview.evaluation
    )
    return canonical_json_bytes(evaluation)


def save_postmortem_preview(
    *,
    preview: PostmortemUiPreview,
    actual_input: PostEarningsActualInput,
    selected_forecast_id: str,
    mode: CurrentForecastMode,
    confirmed: bool,
    completed_requests: MutableMapping[str, PostmortemSaveResult],
    locked_storage_root: Path,
    postmortem_storage_root: Path,
    project_root: Path = PROJECT_ROOT,
    config_path: Path = DEFAULT_CONFIG_PATH,
    supersedes: str | None = None,
) -> PostmortemSaveResult:
    """Perform one idempotent save through the authoritative Postmortem store."""

    if mode != CurrentForecastMode.LOCAL_RESEARCH:
        raise PostmortemPageError("Public demo is read-only")
    if preview.save_request_id in completed_requests:
        prior = completed_requests[preview.save_request_id]
        return PostmortemSaveResult(
            package=prior.package,
            preview_matches_saved=prior.preview_matches_saved,
            reused_request=True,
        )
    if not confirmed:
        raise PostmortemPageError("Explicit Postmortem confirmation is required")
    if preview_is_stale(
        preview.core,
        actual_input=actual_input,
        selected_forecast_id=selected_forecast_id,
        project_root=project_root,
        config_path=config_path,
    ):
        raise PostmortemPageError("Postmortem preview is stale")
    package = create_postmortem(
        forecast_id=selected_forecast_id,
        actual_input=actual_input,
        locked_storage_root=locked_storage_root,
        storage_root=postmortem_storage_root,
        project_root=project_root,
        config_path=config_path,
        expected_source_forecast_manifest_hash=(
            preview.core.source_forecast.manifest.manifest_hash
        ),
        supersedes=supersedes,
    )
    outcome = PostmortemSaveResult(
        package=package,
        preview_matches_saved=(
            _evaluation_signature(preview.core) == _evaluation_signature(package)
        ),
        reused_request=False,
    )
    completed_requests[preview.save_request_id] = outcome
    return outcome


def safe_postmortem_display_path(package: PostmortemPackage) -> str:
    return (
        f"data/forecasts/postmortems/{package.manifest.fiscal_quarter}/"
        f"{package.manifest.forecast_id}/{package.manifest.postmortem_id}/"
    )


def _money(value: Decimal | None) -> str:
    return "—" if value is None else f"${value:.3f}B"


def _percentage(value: Decimal | None) -> str:
    return "—" if value is None else f"{value:.3f}%"


def render_synthetic_postmortem(
    demo: SyntheticPostmortemView, language: str
) -> None:
    """Render only the synthetic review model without touching private stores."""

    t = lambda key: translate(language, key)
    st.subheader(t("demo_synthetic_title"))
    st.warning(t("demo_postmortem_disclaimer"))
    st.caption(f"{t('demo_display_period')}: {t('demo_display_period_value')}")
    columns = st.columns(4)
    for column, label, value in (
        (columns[0], t("demo_synthetic_forecast"), demo.locked_forecast_revenue),
        (columns[1], t("pm_actual_revenue"), demo.actual_revenue),
        (columns[2], t("pm_absolute_error"), demo.absolute_error),
        (columns[3], t("pm_ape"), demo.absolute_percentage_error),
    ):
        display = _percentage(value) if label == t("pm_ape") else _money(value)
        column.metric(label, display)
    rows = [
        {t("pm_field"): t("pm_signed_error"), t("pm_value"): _money(demo.forecast_signed_error)},
        {t("pm_field"): t("pm_improvement_guidance"), t("pm_value"): _money(demo.forecast_improvement_vs_guidance)},
        {t("pm_field"): t("pm_improvement_consensus"), t("pm_value"): _money(demo.forecast_improvement_vs_consensus)},
        {
            t("pm_field"): t("pm_guidance_direction"),
            t("pm_value"): t(f"demo_boolean_{str(demo.guidance_direction_correct).lower()}"),
        },
        {
            t("pm_field"): t("pm_consensus_direction"),
            t("pm_value"): t(f"demo_boolean_{str(demo.consensus_direction_correct).lower()}"),
        },
        {t("pm_field"): t("pm_classification"), t("pm_value"): t(f"pm_class_{demo.result_classification.value}")},
    ]
    st.dataframe(rows, hide_index=True, width="stretch")
    st.info(t("demo_postmortem_result_notice"))


def _friendly_error_key(exc: Exception) -> str:
    text = str(exc).lower()
    if isinstance(exc, (LockedForecastIntegrityError, PostmortemIntegrityError)):
        return "pm_error_integrity"
    if "fiscal quarter" in text:
        return "pm_error_quarter"
    if "actual_revenue" in text or "actual revenue" in text:
        return "pm_error_actual"
    if "source" in text and "manifest" not in text:
        return "pm_error_source"
    if "date-only" in text or "publication" in text or "later than" in text:
        return "pm_error_time"
    if "next-quarter" in text:
        return "pm_error_next_guidance"
    if "manifest" in text:
        return "pm_error_manifest"
    if "stale" in text:
        return "pm_error_stale"
    if isinstance(exc, PermissionError):
        return "pm_error_permission"
    if isinstance(exc, OSError):
        return "pm_error_storage"
    return "pm_error_generic"


def _render_source_forecast(package: LockedForecastPackage, language: str) -> None:
    t = lambda key: translate(language, key)
    forecast = package.forecast.historical_beat.point_forecast
    rows = [
        (t("pm_forecast_id"), package.manifest.forecast_id),
        (t("pm_fiscal_quarter"), package.manifest.fiscal_quarter),
        (t("pm_integrity_status"), t("pm_integrity_valid")),
        (t("pm_locked_forecast"), _money(forecast)),
        (
            t("pm_guidance_midpoint"),
            _money(package.forecast.normalized_input.guidance_midpoint),
        ),
        (
            t("pm_consensus"),
            _money(package.forecast.normalized_input.consensus_revenue),
        ),
        (t("pm_forecast_asof"), package.manifest.forecast_as_of_at.isoformat()),
        (t("pm_forecast_manifest_hash"), package.manifest.manifest_hash),
    ]
    st.dataframe(
        [{t("pm_field"): key, t("pm_value"): value} for key, value in rows],
        hide_index=True,
        width="stretch",
    )


def _render_preview(preview: PostmortemUiPreview, language: str) -> None:
    t = lambda key: translate(language, key)
    value = preview.core.evaluation
    st.subheader(t("pm_preview_title"))
    metric_rows = [
        (t("pm_locked_forecast"), _money(value.locked_forecast_revenue)),
        (t("pm_actual_revenue"), _money(value.actual_revenue)),
        (t("pm_signed_error"), _money(value.forecast_signed_error)),
        (t("pm_absolute_error"), _money(value.absolute_error)),
        (t("pm_ape"), _percentage(value.absolute_percentage_error)),
        (
            t("pm_improvement_guidance"),
            _money(value.forecast_improvement_vs_guidance),
        ),
    ]
    columns = st.columns(3)
    for index, (label, display) in enumerate(metric_rows):
        columns[index % 3].metric(label, display)
    st.dataframe(
        [
            {t("pm_field"): t("pm_guidance_signed_error"), t("pm_value"): _money(value.guidance_midpoint_signed_error)},
            {t("pm_field"): t("pm_consensus_signed_error"), t("pm_value"): _money(value.consensus_signed_error)},
            {t("pm_field"): t("pm_improvement_consensus"), t("pm_value"): _money(value.forecast_improvement_vs_consensus)},
            {t("pm_field"): t("pm_predicted_above_guidance"), t("pm_value"): str(value.predicted_above_guidance)},
            {t("pm_field"): t("pm_actual_above_guidance"), t("pm_value"): str(value.actual_above_guidance)},
            {t("pm_field"): t("pm_guidance_direction"), t("pm_value"): str(value.guidance_direction_correct)},
            {t("pm_field"): t("pm_consensus_direction"), t("pm_value"): "—" if value.consensus_direction_correct is None else str(value.consensus_direction_correct)},
            {t("pm_field"): t("pm_classification"), t("pm_value"): t(f"pm_class_{value.result_classification.value}")},
            {t("pm_field"): t("pm_evidence_strength"), t("pm_value"): value.evidence_strength_at_forecast.value},
            {t("pm_field"): t("pm_actual_published"), t("pm_value"): value.actual_published_at.isoformat()},
            {t("pm_field"): t("pm_code_hash"), t("pm_value"): value.code_snapshot_hash.value},
        ],
        hide_index=True,
        width="stretch",
    )
    st.info(t("pm_revenue_only_disclaimer"))


def _render_saved(package: PostmortemPackage, language: str) -> None:
    t = lambda key: translate(language, key)
    st.success(t("pm_save_success"))
    rows = [
        (t("pm_postmortem_id"), package.manifest.postmortem_id),
        (t("pm_forecast_id"), package.manifest.forecast_id),
        (t("pm_created_at"), package.manifest.created_at.isoformat()),
        (t("pm_manifest_hash"), package.manifest.manifest_hash),
        (t("pm_source_manifest_hash"), package.manifest.source_forecast_manifest_hash),
        (t("pm_code_hash"), package.manifest.code_snapshot_hash),
        (t("pm_integrity_status"), t("pm_integrity_valid")),
        (t("pm_safe_path"), safe_postmortem_display_path(package)),
    ]
    st.dataframe(
        [{t("pm_field"): key, t("pm_value"): value} for key, value in rows],
        hide_index=True,
        width="stretch",
    )


def _render_history(
    packages: list[PostmortemPackage], language: str
) -> None:
    t = lambda key: translate(language, key)
    st.subheader(t("pm_history_title"))
    if not packages:
        st.info(t("pm_history_empty"))
        return
    ordered = sorted(
        packages,
        key=lambda item: (item.manifest.created_at, item.manifest.postmortem_id),
    )
    selected = st.selectbox(
        t("pm_history_select"),
        ordered,
        index=len(ordered) - 1,
        format_func=lambda item: (
            f"{item.manifest.fiscal_quarter} · "
            f"{item.manifest.postmortem_id[:8]} · "
            f"{item.manifest.result_classification.value}"
        ),
        key="pm_history_selection",
    )
    rows = [
        (t("pm_postmortem_id"), selected.manifest.postmortem_id),
        (t("pm_created_at"), selected.manifest.created_at.isoformat()),
        (t("pm_absolute_error"), _money(selected.evaluation.absolute_error)),
        (t("pm_ape"), _percentage(selected.evaluation.absolute_percentage_error)),
        (t("pm_supersedes"), selected.manifest.supersedes or "—"),
        (t("pm_superseded_by"), ", ".join(selected.superseded_by) or "—"),
        (t("pm_integrity_status"), t("pm_integrity_valid")),
    ]
    st.dataframe(
        [{t("pm_field"): key, t("pm_value"): value} for key, value in rows],
        hide_index=True,
        width="stretch",
    )


def render_postmortem_page(
    data: DashboardData,
    language: str,
    *,
    project_root: Path = PROJECT_ROOT,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> None:
    """Render Postmortem workflow without writing unless Save is explicitly clicked."""

    t = lambda key: translate(language, key)
    mode = resolve_current_forecast_mode(data.data_profile, config_path=config_path)
    st.header(t("pm_title"))
    st.caption(t("pm_subtitle"))
    st.warning(t("pm_research_disclaimer"))
    st.markdown(
        "\n".join(
            f"- {t(key)}"
            for key in ("pm_scope_1", "pm_scope_2", "pm_scope_3")
        )
    )
    if mode != CurrentForecastMode.LOCAL_RESEARCH:
        st.info(t("pm_demo_readonly"))
        try:
            bundle = load_synthetic_demo_bundle(project_root=project_root)
            render_synthetic_postmortem(bundle.postmortem, language)
        except SyntheticDemoError:
            st.error(t("demo_bundle_error"))
        return

    locked_root = configured_locked_storage_root(
        project_root=project_root, config_path=config_path
    )
    postmortem_root = configured_postmortem_storage_root(
        project_root=project_root, config_path=config_path
    )
    try:
        locked_forecasts = load_valid_locked_forecasts(
            mode=mode,
            locked_storage_root=locked_root,
            project_root=project_root,
        )
    except LockedForecastIntegrityError:
        st.error(t("pm_error_integrity"))
        return
    if not locked_forecasts:
        st.info(t("pm_no_locked_forecast"))
        _render_history([], language)
        return

    selected_forecast = st.selectbox(
        t("pm_select_forecast"),
        locked_forecasts,
        format_func=lambda item: (
            f"{item.manifest.fiscal_quarter} · {item.manifest.forecast_id[:8]} · "
            f"{item.manifest.created_at.date().isoformat()}"
        ),
        key="pm_selected_forecast",
    )
    st.subheader(t("pm_locked_summary"))
    _render_source_forecast(selected_forecast, language)

    st.subheader(t("pm_actual_input_title"))
    actual_revenue = st.number_input(
        t("pm_actual_revenue"), min_value=None, value=None, step=0.001, key="pm_actual_revenue"
    )
    actual_unit_label = st.selectbox(
        t("pm_amount_unit"),
        [t("cf_unit_billions"), t("cf_unit_millions")],
        key="pm_actual_unit",
    )
    actual_unit = (
        "USD_billions"
        if actual_unit_label == t("cf_unit_billions")
        else "USD_millions"
    )
    actual_eps_text = st.text_input(t("pm_actual_eps"), key="pm_actual_eps")
    actual_source = st.text_input(t("pm_actual_source"), key="pm_actual_source")
    actual_source_url = st.text_input(
        t("pm_actual_source_url"), key="pm_actual_source_url"
    )
    precision_label = st.selectbox(
        t("pm_availability_precision"),
        [t("cf_precision_exact"), t("cf_precision_date")],
        key="pm_precision",
    )
    from src.current_forecast.models import AvailabilityPrecision

    precision = (
        AvailabilityPrecision.EXACT_TIME
        if precision_label == t("cf_precision_exact")
        else AvailabilityPrecision.DATE_ONLY
    )
    actual_date = st.date_input(t("pm_actual_published_date"), value=date.today(), key="pm_actual_date")
    actual_time = st.time_input(t("pm_actual_published_time"), value=time(0, 0), key="pm_actual_time")
    timezone_name = st.selectbox(
        t("pm_timezone"),
        ["UTC", "America/New_York", "Asia/Taipei"],
        key="pm_timezone",
    )
    include_next_guidance = st.toggle(
        t("pm_include_next_guidance"), key="pm_include_next_guidance"
    )
    next_low = next_high = None
    next_unit = None
    next_published = None
    next_source = None
    if include_next_guidance:
        next_low = st.number_input(t("pm_next_guidance_low"), min_value=None, value=None, step=0.001, key="pm_next_low")
        next_high = st.number_input(t("pm_next_guidance_high"), min_value=None, value=None, step=0.001, key="pm_next_high")
        next_unit_label = st.selectbox(
            t("pm_next_guidance_unit"),
            [t("cf_unit_billions"), t("cf_unit_millions")],
            key="pm_next_unit",
        )
        next_unit = "USD_billions" if next_unit_label == t("cf_unit_billions") else "USD_millions"
        next_date = st.date_input(t("pm_next_guidance_date"), value=date.today(), key="pm_next_date")
        next_time = st.time_input(t("pm_next_guidance_time"), value=time(0, 0), key="pm_next_time")
        next_timezone = st.selectbox(
            t("pm_timezone"),
            ["UTC", "America/New_York", "Asia/Taipei"],
            key="pm_next_timezone",
        )
        next_published = combine_iana_datetime(next_date, next_time, next_timezone)
        next_source = st.text_input(t("pm_next_guidance_source"), key="pm_next_source")
    notes = st.text_area(t("pm_private_notes"), key="pm_notes")

    actual_input: PostEarningsActualInput | None = None
    input_error: Exception | None = None
    try:
        published_at = source_timestamp_utc(
            actual_date, actual_time, timezone_name, precision
        )
        actual_input = PostEarningsActualInput(
            fiscal_quarter=selected_forecast.manifest.fiscal_quarter,
            actual_revenue=actual_revenue,
            actual_revenue_unit=actual_unit,
            actual_eps=Decimal(actual_eps_text) if actual_eps_text.strip() else None,
            actual_published_at=published_at,
            actual_availability_precision=precision,
            actual_source=actual_source,
            actual_source_url=actual_source_url or None,
            next_quarter_guidance_low=next_low,
            next_quarter_guidance_high=next_high,
            next_quarter_guidance_unit=next_unit,
            next_quarter_guidance_published_at=next_published,
            next_quarter_guidance_source=next_source or None,
            notes=notes or None,
        )
    except (ValidationError, ValueError) as exc:
        input_error = exc

    preview_clicked = st.button(t("pm_preview_button"), key="pm_preview_button")
    if preview_clicked:
        if actual_input is None:
            st.error(t(_friendly_error_key(input_error or ValueError("invalid actual"))))
        else:
            try:
                st.session_state["pm_preview"] = generate_postmortem_ui_preview(
                    forecast_id=selected_forecast.manifest.forecast_id,
                    actual_input=actual_input,
                    locked_storage_root=locked_root,
                    project_root=project_root,
                    config_path=config_path,
                    expected_source_forecast_manifest_hash=(
                        selected_forecast.manifest.manifest_hash
                    ),
                )
                st.session_state["pm_confirmed"] = False
            except Exception as exc:
                st.error(t(_friendly_error_key(exc)))

    preview = st.session_state.get("pm_preview")
    stale = True
    if isinstance(preview, PostmortemUiPreview) and actual_input is not None:
        stale = preview_is_stale(
            preview.core,
            actual_input=actual_input,
            selected_forecast_id=selected_forecast.manifest.forecast_id,
            project_root=project_root,
            config_path=config_path,
        )
        if stale:
            st.session_state["pm_confirmed"] = False
            st.warning(t("pm_preview_stale"))
        else:
            _render_preview(preview, language)
            existing = [
                item
                for item in load_postmortem_history_strict(
                    mode=mode,
                    postmortem_storage_root=postmortem_root,
                    locked_storage_root=locked_root,
                    project_root=project_root,
                )
                if item.manifest.forecast_id == selected_forecast.manifest.forecast_id
            ]
            supersedes_options = [None, *existing]
            selected_supersedes = st.selectbox(
                t("pm_supersedes_optional"),
                supersedes_options,
                format_func=lambda item: t("pm_no_supersedes") if item is None else item.manifest.postmortem_id,
                key="pm_supersedes_selection",
            )
            confirmed = st.checkbox(
                t("pm_confirmation"), key="pm_confirmed"
            )
            if st.button(
                t("pm_save_button"),
                disabled=not confirmed,
                key="pm_save_button",
            ):
                completed = st.session_state.setdefault("pm_completed_requests", {})
                try:
                    result = save_postmortem_preview(
                        preview=preview,
                        actual_input=actual_input,
                        selected_forecast_id=selected_forecast.manifest.forecast_id,
                        mode=mode,
                        confirmed=confirmed,
                        completed_requests=completed,
                        locked_storage_root=locked_root,
                        postmortem_storage_root=postmortem_root,
                        project_root=project_root,
                        config_path=config_path,
                        supersedes=(
                            selected_supersedes.manifest.postmortem_id
                            if selected_supersedes is not None
                            else None
                        ),
                    )
                    st.session_state["pm_last_saved"] = result
                except Exception as exc:
                    st.error(t(_friendly_error_key(exc)))

    saved = st.session_state.get("pm_last_saved")
    if isinstance(saved, PostmortemSaveResult):
        _render_saved(saved.package, language)
        if not saved.preview_matches_saved:
            st.warning(t("pm_saved_differs"))
        if saved.reused_request:
            st.info(t("pm_duplicate_blocked"))
    try:
        history = load_postmortem_history_strict(
            mode=mode,
            postmortem_storage_root=postmortem_root,
            locked_storage_root=locked_root,
            project_root=project_root,
        )
        _render_history(history, language)
    except PostmortemIntegrityError:
        st.error(t("pm_error_integrity"))
