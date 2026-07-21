"""Phase 5A read-only Streamlit research dashboard."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.reporting.dashboard_charts import (
    absolute_error_chart,
    actual_vs_predicted_chart,
    cloud_growth_chart,
    historical_beat_chart,
    interval_chart,
    model_metric_chart,
    ridge_coefficient_chart,
    segment_metric_chart,
)
from src.reporting.dashboard_data_loader import (
    DashboardData,
    DashboardDataError,
    EXPECTED_POINT_MODELS,
    load_dashboard_data,
)
from src.reporting.dashboard_i18n import LANGUAGES, model_label, translate
from src.reporting.dashboard_lineage import DISPLAY_COLUMNS, features_for_model, query_lineage
from src.reporting.dashboard_metrics import (
    build_overview,
    current_forecast_status,
    format_optional_number,
    point_model_metrics,
    point_segment_metrics,
)
from src.reporting.current_forecast_page import render_current_forecast_page
from src.reporting.postmortem_page import render_postmortem_page


ROOT = Path(__file__).resolve().parent
VALIDATED_OFFLINE_TEST_COUNT = 651
MODEL_ORDER = [
    "Guidance Midpoint Baseline",
    "Historical Guidance Beat Baseline",
    "Ridge Model A",
    "Ridge Model B",
    "Ridge Model C",
]


def _configure_page() -> None:
    st.set_page_config(
        page_title="NVIDIA Earnings Nowcast Research Dashboard",
        page_icon="N",
        layout="wide",
        initial_sidebar_state="auto",
    )
    st.markdown(
        """
        <style>
        :root { --nv-green: #76B900; --ink: #202629; --muted: #667078; --line: #DDE1DD; }
        .stApp { background: #F7F8F5; color: var(--ink); overflow-x: hidden; }
        [data-testid="stSidebar"] { background: #EEF1EC; border-right: 1px solid var(--line); }
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] span { color: #2E3539 !important; }
        [data-testid="stHeader"] { background: rgba(247,248,245,0.94); }
        .block-container {
            box-sizing: border-box; width: 100%; max-width: 1440px;
            padding-top: 3.5rem; padding-bottom: 4rem; overflow-x: hidden;
        }
        h1, h2, h3 { letter-spacing: 0; color: var(--ink); }
        [data-testid="stHeading"] { width: 100%; max-width: 100%; }
        [data-testid="stHeading"] h1 {
            max-width: 100%; font-size: 2rem !important; line-height: 1.15 !important;
            margin-bottom: .3rem; white-space: normal !important; overflow-wrap: break-word;
        }
        h2 { font-size: 1.35rem; margin-top: .6rem; }
        h3 { font-size: 1rem; }
        div[data-testid="stMetric"] {
            background: #FFFFFF; border: 1px solid var(--line); border-top: 3px solid var(--nv-green);
            border-radius: 6px; padding: .85rem 1rem; min-height: 108px;
        }
        [data-testid="stMetricLabel"],
        [data-testid="stMetricLabel"] * { color: var(--muted) !important; }
        div[data-testid="stMetricValue"],
        div[data-testid="stMetricValue"] * { color: var(--ink) !important; font-size: 1.55rem; }
        [data-testid="stAlert"] { border-radius: 6px; }
        [data-testid="stAlert"] p,
        [data-testid="stAlert"] div { color: #2E3539 !important; }
        .research-kicker {
            display: block; color: #4E7500 !important; font-weight: 700;
            font-size: .78rem; line-height: 1.4; text-transform: uppercase;
        }
        .dashboard-subtitle {
            max-width: 100%; color: var(--muted); margin: 0 0 1.15rem 0;
            white-space: normal; overflow-wrap: break-word;
        }
        .disclaimer-band {
            border-left: 4px solid #D97706; background: #FFF8E8; padding: .75rem 1rem;
            box-sizing: border-box; width: 100%; max-width: 100%; margin: .8rem 0 1.4rem 0;
            color: #4B3A11; white-space: normal; overflow-wrap: break-word;
        }
        .formula-band {
            border-left: 4px solid var(--nv-green); background: #FFFFFF; padding: 1rem 1.2rem;
            margin: .7rem 0 1.1rem 0; font-size: 1.05rem;
        }
        .section-note { color: var(--muted); margin-bottom: 1rem; }
        [data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 6px; }
        @media (max-width: 740px) {
          .block-container { width: 100%; max-width: 100vw; padding: 3.25rem .8rem 3rem .8rem; }
          [data-testid="stHeading"] h1 { font-size: 1.65rem !important; line-height: 1.18 !important; }
          div[data-testid="stMetric"] { min-height: 92px; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def _load_validated_data(root: str) -> DashboardData:
    return load_dashboard_data(root)


def _plot(fig) -> None:
    chart_title = fig.layout.title.text if fig.layout.title else ""
    if chart_title:
        st.subheader(chart_title)
        fig.update_layout(title=None)
    st.plotly_chart(
        fig,
        width="stretch",
        theme=None,
        config={"displayModeBar": False, "responsive": True},
    )


def _header(language: str) -> None:
    t = lambda key: translate(language, key)
    st.markdown(f'<div class="research-kicker">{t("kicker")}</div>', unsafe_allow_html=True)
    st.title(t("page_title"))
    st.markdown(f'<div class="dashboard-subtitle">{t("page_subtitle")}</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="disclaimer-band">'
        f'<strong>{t("disclaimer_1")}</strong><br>{t("disclaimer_2")}<br>{t("disclaimer_3")}'
        "</div>",
        unsafe_allow_html=True,
    )


def _overview(data: DashboardData, language: str) -> None:
    t = lambda key: translate(language, key)
    overview = build_overview(data)
    status = current_forecast_status(data)
    st.header(t("overview_title"))
    values = [
        (t("historical_quarters"), str(overview.historical_quarters)),
        (t("oos_quarters"), str(overview.oos_quarters)),
        (t("best_point_model"), model_label(language, overview.best_point_model)),
        (t("best_oos_mae"), f"{overview.best_revenue_mae:.3f} B"),
        (t("midpoint_mae"), f"{overview.midpoint_revenue_mae:.3f} B"),
        (t("interval_conclusion"), t(overview.interval_conclusion)),
    ]
    for row_start in (0, 3):
        cols = st.columns(3)
        for column, (label, value) in zip(cols, values[row_start : row_start + 3]):
            column.metric(label, value)
    st.subheader(t("current_conclusion"))
    st.markdown(
        "\n".join(f"- {t(key)}" for key in ["conclusion_1", "conclusion_2", "conclusion_3", "conclusion_4"])
    )
    st.subheader(t("current_forecast"))
    if not status.available:
        st.warning(t(status.reason_key))
        st.caption(t("historical_only"))


def _point_forecasts(data: DashboardData, language: str) -> None:
    t = lambda key: translate(language, key)
    st.header(t("points_title"))
    st.markdown(f'<div class="section-note">{t("points_caption")}</div>', unsafe_allow_html=True)
    _plot(actual_vs_predicted_chart(data.phase4b5_predictions, language=language))
    _plot(absolute_error_chart(data.phase4b5_predictions, language=language))
    metrics = point_model_metrics(data.phase4b5_predictions)
    metric_options = ["revenue_mae", "revenue_mape", "revenue_rmse", "revenue_bias", "beat_pct_mae"]
    metric = st.segmented_control(
        t("metric"),
        metric_options,
        default="revenue_mae",
        format_func=lambda value: t(value),
    ) or "revenue_mae"
    _plot(model_metric_chart(metrics, metric=metric, language=language))
    _plot(segment_metric_chart(point_segment_metrics(data.phase4b5_predictions), language=language))
    table = metrics.copy()
    table["model_name"] = table["model_name"].map(lambda value: model_label(language, value))
    table["revenue_mape"] *= 100
    table["beat_pct_mae"] *= 100
    st.dataframe(
        table.rename(
            columns={
                "model_name": t("select_model"),
                "oos_rows": t("oos_quarters"),
                "revenue_mae": t("revenue_mae"),
                "revenue_mape": t("revenue_mape"),
                "revenue_rmse": t("revenue_rmse"),
                "revenue_bias": t("revenue_bias"),
                "beat_pct_mae": t("beat_pct_mae"),
            }
        ),
        hide_index=True,
        width="stretch",
    )


def _historical_beat(data: DashboardData, language: str) -> None:
    t = lambda key: translate(language, key)
    audit = data.historical_audit
    st.header(t("historical_title"))
    st.markdown(f'<div class="section-note">{t("historical_intro")}</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="formula-band"><strong>{t("formula_title")}</strong><br>{t("formula")}</div>',
        unsafe_allow_html=True,
    )
    st.info(t("no_leakage"))
    _plot(historical_beat_chart(audit, language=language))
    display = audit[
        [
            "target_fiscal_year",
            "target_fiscal_quarter",
            "forecast_as_of_date",
            "history_quarters_used",
            "history_quarter_list",
            "historical_beat_pct_used",
            "predicted_actual_revenue",
            "actual_guidance_beat_pct",
        ]
    ].copy()
    display.insert(
        0,
        t("fiscal_quarter"),
        "FY" + display["target_fiscal_year"].astype(int).astype(str) + " " + display["target_fiscal_quarter"],
    )
    display["historical_beat_pct_used"] = display["historical_beat_pct_used"] * 100
    display["actual_guidance_beat_pct"] = display["actual_guidance_beat_pct"] * 100
    display = display.drop(columns=["target_fiscal_year", "target_fiscal_quarter"])
    display = display.rename(
        columns={
            "forecast_as_of_date": t("forecast_as_of"),
            "history_quarters_used": t("history_count"),
            "history_quarter_list": t("history_list"),
            "historical_beat_pct_used": t("historical_mean"),
            "predicted_actual_revenue": t("predicted_revenue"),
            "actual_guidance_beat_pct": t("actual_beat"),
        }
    )
    st.subheader(t("history_table"))
    st.dataframe(display, hide_index=True, width="stretch")


def _external_signals(data: DashboardData, language: str) -> None:
    t = lambda key: translate(language, key)
    st.header(t("external_title"))
    st.markdown(f'<div class="section-note">{t("external_intro")}</div>', unsafe_allow_html=True)
    st.warning(t("aws_warning"))
    _plot(
        cloud_growth_chart(
            data.modeling_dataset,
            data.phase4b5_predictions,
            language=language,
        )
    )
    _plot(ridge_coefficient_chart(data.phase4b5_diagnostics, language=language))


def _interval_research(data: DashboardData, language: str) -> None:
    t = lambda key: translate(language, key)
    st.header(t("intervals_title"))
    st.markdown(f'<div class="section-note">{t("intervals_intro")}</div>', unsafe_allow_html=True)
    st.warning(t("interval_warning"))
    interval_models = [
        "Guidance Midpoint Baseline",
        "Historical Guidance Beat Baseline",
        "Ridge Model B",
    ]
    selected = st.selectbox(
        t("center_model"),
        interval_models,
        index=1,
        format_func=lambda value: model_label(language, value),
    )
    _plot(
        interval_chart(
            data.phase4c1_intervals,
            model_name=selected,
            nominal_coverage=0.8,
            language=language,
        )
    )
    _plot(
        interval_chart(
            data.phase4c1_intervals,
            model_name=selected,
            nominal_coverage=0.9,
            language=language,
        )
    )
    metrics = data.phase4c1_metrics[
        (data.phase4c1_metrics["segment"] == "all_10")
        & (data.phase4c1_metrics["model_name"] == selected)
    ].copy()
    metrics["coverage"] = (
        metrics["empirical_coverage_count"].astype(int).astype(str)
        + "/"
        + metrics["empirical_coverage_total"].astype(int).astype(str)
    )
    st.dataframe(
        metrics[
            [
                "nominal_coverage",
                "coverage",
                "mean_interval_width",
                "mean_interval_score",
                "small_sample_limited_folds",
                "maximum_score_selected_folds",
            ]
        ].rename(
            columns={
                "nominal_coverage": t("coverage_level"),
                "coverage": t("empirical_coverage"),
                "mean_interval_width": t("mean_width"),
                "mean_interval_score": t("interval_score"),
                "small_sample_limited_folds": t("small_sample_limited"),
                "maximum_score_selected_folds": t("max_score_folds"),
            }
        ),
        hide_index=True,
        width="stretch",
    )
    fold_rows = data.phase4c1_intervals[
        (data.phase4c1_intervals["model_name"] == selected)
        & (data.phase4c1_intervals["nominal_coverage"] == 0.9)
    ][
        [
            "test_quarter",
            "calibration_residual_count",
            "quantile_limited_by_small_sample",
            "point_predicted_revenue",
            "lower_revenue",
            "upper_revenue",
            "actual_revenue",
            "covered",
        ]
    ].copy()
    st.dataframe(fold_rows, hide_index=True, width="stretch")


def _evidence(data: DashboardData, language: str) -> None:
    t = lambda key: translate(language, key)
    st.header(t("evidence_title"))
    st.markdown(f'<div class="section-note">{t("evidence_intro")}</div>', unsafe_allow_html=True)
    quarter_options = [
        (int(row["target_fiscal_year"]), str(row["target_fiscal_quarter"]))
        for _, row in data.guidance_actuals.iterrows()
    ]
    model_options = [name for name in MODEL_ORDER if name in EXPECTED_POINT_MODELS]
    c1, c2, c3 = st.columns(3)
    with c1:
        quarter = st.selectbox(
            t("select_quarter"),
            quarter_options,
            index=len(quarter_options) - 1,
            format_func=lambda value: f"FY{value[0]} {value[1]}",
        )
    with c2:
        model = st.selectbox(
            t("select_model"),
            model_options,
            index=1,
            format_func=lambda value: model_label(language, value),
        )
    features = features_for_model(model)
    with c3:
        feature = st.selectbox(t("select_feature"), features)
    evidence = query_lineage(
        data.lineage,
        target_fiscal_year=quarter[0],
        target_fiscal_quarter=quarter[1],
        feature_name=feature,
    )
    if evidence.empty:
        st.info(t("no_evidence"))
        return
    display = evidence[[column for column in DISPLAY_COLUMNS if column in evidence.columns]].copy()
    display = display.rename(
        columns={
            "forecast_as_of_date": t("forecast_as_of"),
            "company": t("source_company"),
            "source_period": t("source_period"),
            "published_at": t("published_at"),
            "exact_source_text": t("exact_source_text"),
            "source_document": t("source_document"),
            "source_snapshot": t("source_snapshot"),
            "included": t("included"),
            "exclusion_reason": t("exclusion_reason"),
        }
    )
    st.subheader(f"{t('evidence_rows')} · {len(display)}")
    st.dataframe(display, hide_index=True, width="stretch", height=460)


def _quality(data: DashboardData, language: str) -> None:
    t = lambda key: translate(language, key)
    overview = build_overview(data)
    st.header(t("quality_title"))
    facts = pd.DataFrame(
        [
            (t("validated_range"), "FY2022 Q4 — FY2027 Q1"),
            (t("official_sources"), t("official_sources_value")),
            (t("asof_control"), t("asof_control_value")),
            (t("phase4a_reproduction"), f"{overview.reproduction_matched}/66 · {t('passed')}"),
            (t("data_profile"), t(f"profile_{data.data_profile}")),
            (t("tests"), f"{VALIDATED_OFFLINE_TEST_COUNT} · {t('passed')}"),
            (t("missing_policy"), t("missing_policy_value")),
            (t("latest_official_actual"), overview.latest_actual_available_at),
        ],
        columns=[t("data_freshness"), t("value")],
    )
    st.dataframe(facts, hide_index=True, width="stretch")
    st.subheader(t("limitations"))
    st.markdown("\n".join(f"- {t(f'limitation_{index}')}" for index in range(1, 7)))


def main() -> None:
    _configure_page()
    language = st.sidebar.segmented_control(
        "Language / 语言",
        LANGUAGES,
        default="English",
        label_visibility="collapsed",
    ) or "English"
    t = lambda key: translate(language, key)
    sections = [
        "overview",
        "current",
        "postmortem",
        "points",
        "historical",
        "external",
        "intervals",
        "evidence",
        "quality",
    ]
    nav_key = st.sidebar.radio(
        t("nav"),
        sections,
        format_func=lambda value: t(f"nav_{value}"),
    )
    st.sidebar.caption(t("disclaimer_1"))
    _header(language)
    try:
        data = _load_validated_data(str(ROOT))
    except DashboardDataError as exc:
        st.error(f"{t('load_error')}: {exc}")
        st.info(t("load_error_help"))
        st.stop()

    renderers = {
        "overview": _overview,
        "points": _point_forecasts,
        "historical": _historical_beat,
        "external": _external_signals,
        "intervals": _interval_research,
        "evidence": _evidence,
        "quality": _quality,
    }
    if nav_key == "current":
        try:
            render_current_forecast_page(data, language, project_root=ROOT)
        except Exception:
            st.error(t("cf_page_error"))
        return
    if nav_key == "postmortem":
        try:
            render_postmortem_page(data, language, project_root=ROOT)
        except Exception:
            st.error(t("pm_page_error"))
        return
    renderers[nav_key](data, language)


if __name__ == "__main__":
    main()
