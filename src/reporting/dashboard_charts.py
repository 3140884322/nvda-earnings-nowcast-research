"""Plotly charts for the read-only Phase 5A research dashboard."""

from __future__ import annotations

import json

import pandas as pd
import plotly.graph_objects as go

from src.reporting.dashboard_data_loader import primary_point_predictions
from src.reporting.dashboard_i18n import model_label, translate


MODEL_COLORS = {
    "Guidance Midpoint Baseline": "#8B9298",
    "Historical Guidance Beat Baseline": "#76B900",
    "Ridge Model A": "#2274A5",
    "Ridge Model B": "#D97706",
    "Ridge Model C": "#8B5CF6",
}
ACTUAL_COLOR = "#15191C"
GRID_COLOR = "#DDE1DD"


def _quarters(df: pd.DataFrame) -> pd.Series:
    if "test_quarter" in df:
        return df["test_quarter"].astype(str)
    return "FY" + df["target_fiscal_year"].astype(int).astype(str) + " " + df[
        "target_fiscal_quarter"
    ].astype(str)


def _layout(fig: go.Figure, *, title: str, y_title: str, height: int = 420) -> go.Figure:
    fig.update_layout(
        title={"text": title, "x": 0, "xanchor": "left", "font": {"size": 18}},
        height=height,
        margin={"l": 48, "r": 20, "t": 62, "b": 112},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, Arial, sans-serif", "color": "#242A2E", "size": 12},
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "top", "y": -0.18, "x": 0},
        xaxis={"title": "", "showgrid": False, "fixedrange": True},
        yaxis={"title": y_title, "gridcolor": GRID_COLOR, "zerolinecolor": GRID_COLOR, "fixedrange": True},
    )
    return fig


def actual_vs_predicted_chart(predictions: pd.DataFrame, *, language: str) -> go.Figure:
    primary = primary_point_predictions(predictions)
    quarters = primary["test_quarter"].drop_duplicates().tolist()
    actual = primary.drop_duplicates("test_quarter").set_index("test_quarter").loc[quarters]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=quarters,
            y=actual["actual_revenue"],
            name=translate(language, "actual_revenue"),
            mode="lines+markers",
            line={"color": ACTUAL_COLOR, "width": 3},
            marker={"size": 7},
            hovertemplate="%{x}<br>%{y:.3f} B<extra></extra>",
        )
    )
    for model_name in MODEL_COLORS:
        subset = primary[primary["model_name"] == model_name].set_index("test_quarter").loc[quarters]
        fig.add_trace(
            go.Scatter(
                x=quarters,
                y=subset["predicted_actual_revenue"],
                name=model_label(language, model_name),
                mode="lines+markers",
                line={
                    "color": MODEL_COLORS[model_name],
                    "width": 3 if model_name == "Historical Guidance Beat Baseline" else 1.8,
                },
                marker={"size": 5},
                hovertemplate="%{x}<br>%{y:.3f} B<extra></extra>",
            )
        )
    return _layout(
        fig,
        title=translate(language, "actual_vs_predicted"),
        y_title=translate(language, "usd_billions"),
        height=470,
    )


def absolute_error_chart(predictions: pd.DataFrame, *, language: str) -> go.Figure:
    primary = primary_point_predictions(predictions)
    fig = go.Figure()
    for model_name in MODEL_COLORS:
        subset = primary[primary["model_name"] == model_name]
        fig.add_trace(
            go.Bar(
                x=subset["test_quarter"],
                y=subset["revenue_absolute_error"],
                name=model_label(language, model_name),
                marker_color=MODEL_COLORS[model_name],
                hovertemplate="%{x}<br>%{y:.3f} B<extra></extra>",
            )
        )
    fig.update_layout(barmode="group")
    return _layout(
        fig,
        title=translate(language, "absolute_error"),
        y_title=translate(language, "usd_billions"),
        height=440,
    )


def model_metric_chart(metrics: pd.DataFrame, *, metric: str, language: str) -> go.Figure:
    metric_meta = {
        "revenue_mae": ("revenue_mae", "usd_billions", 1.0),
        "revenue_mape": ("revenue_mape", "percent", 100.0),
        "revenue_rmse": ("revenue_rmse", "usd_billions", 1.0),
        "revenue_bias": ("revenue_bias", "usd_billions", 1.0),
        "beat_pct_mae": ("beat_pct_mae", "percent", 100.0),
    }
    column, unit_key, scale = metric_meta[metric]
    ordered_models = list(MODEL_COLORS)
    data = metrics.set_index("model_name").loc[ordered_models]
    fig = go.Figure(
        go.Bar(
            x=[model_label(language, name) for name in ordered_models],
            y=data[column] * scale,
            marker_color=[MODEL_COLORS[name] for name in ordered_models],
            hovertemplate="%{x}<br>%{y:.3f}<extra></extra>",
        )
    )
    return _layout(
        fig,
        title=translate(language, "model_metrics"),
        y_title=translate(language, unit_key),
        height=390,
    )


def segment_metric_chart(metrics: pd.DataFrame, *, language: str) -> go.Figure:
    fig = go.Figure()
    for model_name in MODEL_COLORS:
        subset = metrics[metrics["model_name"] == model_name].set_index("segment")
        values = [
            subset.loc["early_new_4", "revenue_mae"],
            subset.loc["phase4a_original_6", "revenue_mae"],
        ]
        fig.add_trace(
            go.Bar(
                x=[translate(language, "early_four"), translate(language, "late_six")],
                y=values,
                name=model_label(language, model_name),
                marker_color=MODEL_COLORS[model_name],
                hovertemplate="%{x}<br>%{y:.3f} B<extra></extra>",
            )
        )
    fig.update_layout(barmode="group")
    return _layout(
        fig,
        title=translate(language, "segment_performance"),
        y_title=translate(language, "revenue_mae") + " · " + translate(language, "usd_billions"),
        height=400,
    )


def historical_beat_chart(audit: pd.DataFrame, *, language: str) -> go.Figure:
    x = _quarters(audit)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x,
            y=pd.to_numeric(audit["historical_beat_pct_used"]) * 100,
            name=translate(language, "historical_mean"),
            mode="lines+markers",
            line={"color": "#76B900", "width": 3},
            hovertemplate="%{x}<br>%{y:.2f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=pd.to_numeric(audit["actual_guidance_beat_pct"]) * 100,
            name=translate(language, "actual_beat"),
            mode="lines+markers",
            line={"color": "#15191C", "width": 2, "dash": "dot"},
            hovertemplate="%{x}<br>%{y:.2f}%<extra></extra>",
        )
    )
    return _layout(
        fig,
        title=translate(language, "historical_mean"),
        y_title=translate(language, "percent"),
    )


def cloud_growth_chart(
    modeling: pd.DataFrame,
    predictions: pd.DataFrame,
    *,
    language: str,
) -> go.Figure:
    x = _quarters(modeling)
    fig = go.Figure()
    series = [
        ("msft_azure_growth_reported", "azure_reported", "#2274A5"),
        ("amzn_aws_growth", "aws_yoy", "#D97706"),
    ]
    for column, label_key, color in series:
        valid = modeling[column].notna()
        fig.add_trace(
            go.Scatter(
                x=x[valid],
                y=pd.to_numeric(modeling.loc[valid, column]) * 100,
                name=translate(language, label_key),
                mode="lines+markers",
                line={"color": color, "width": 2.5},
                hovertemplate="%{x}<br>%{y:.1f}%<extra></extra>",
            )
        )
    ridge = primary_point_predictions(predictions)
    ridge = ridge[ridge["model_name"] == "Ridge Model B"]
    fig.add_trace(
        go.Scatter(
            x=ridge["test_quarter"],
            y=pd.to_numeric(ridge["predicted_guidance_beat_pct"]) * 100,
            name=translate(language, "ridge_prediction"),
            mode="lines+markers",
            line={"color": "#8B5CF6", "width": 2, "dash": "dash"},
            hovertemplate="%{x}<br>%{y:.2f}%<extra></extra>",
        )
    )
    return _layout(
        fig,
        title=translate(language, "cloud_growth"),
        y_title=translate(language, "percent"),
        height=440,
    )


def ridge_coefficient_chart(diagnostics: pd.DataFrame, *, language: str) -> go.Figure:
    alpha = pd.to_numeric(diagnostics["alpha"], errors="coerce")
    subset = diagnostics[
        (diagnostics["model_name"] == "Ridge Model B") & alpha.eq(1.0)
    ].copy()
    subset["coefficient"] = subset["coefficients"].map(
        lambda value: json.loads(value).get("amzn_aws_growth")
    )
    subset = subset[subset["coefficient"].notna()]
    fig = go.Figure(
        go.Scatter(
            x=subset["test_quarter"],
            y=subset["coefficient"],
            name=translate(language, "aws_coefficient"),
            mode="lines+markers",
            line={"color": "#D97706", "width": 3},
            hovertemplate="%{x}<br>%{y:.5f}<extra></extra>",
        )
    )
    fig.add_hline(y=0, line_color="#8B9298", line_dash="dot")
    return _layout(
        fig,
        title=translate(language, "coefficient_stability"),
        y_title=translate(language, "aws_coefficient"),
        height=390,
    )


def interval_chart(
    intervals: pd.DataFrame,
    *,
    model_name: str,
    nominal_coverage: float,
    language: str,
) -> go.Figure:
    subset = intervals[
        (intervals["model_name"] == model_name)
        & (pd.to_numeric(intervals["nominal_coverage"]) == nominal_coverage)
    ].copy()
    title_key = "interval_80" if nominal_coverage == 0.8 else "interval_90"
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=subset["test_quarter"],
            y=subset["lower_revenue"],
            name=translate(language, "lower_bound"),
            line={"color": "rgba(34,116,165,0.35)", "width": 1},
            hovertemplate="%{x}<br>%{y:.3f} B<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=subset["test_quarter"],
            y=subset["upper_revenue"],
            name=translate(language, "upper_bound"),
            fill="tonexty",
            fillcolor="rgba(34,116,165,0.14)",
            line={"color": "rgba(34,116,165,0.55)", "width": 1},
            hovertemplate="%{x}<br>%{y:.3f} B<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=subset["test_quarter"],
            y=subset["point_predicted_revenue"],
            name=translate(language, "point_prediction"),
            mode="lines+markers",
            line={"color": MODEL_COLORS[model_name], "width": 2.5},
            hovertemplate="%{x}<br>%{y:.3f} B<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=subset["test_quarter"],
            y=subset["actual_revenue"],
            name=translate(language, "actual_revenue"),
            mode="lines+markers",
            line={"color": ACTUAL_COLOR, "width": 2.5, "dash": "dot"},
            hovertemplate="%{x}<br>%{y:.3f} B<extra></extra>",
        )
    )
    return _layout(
        fig,
        title=translate(language, title_key),
        y_title=translate(language, "usd_billions"),
        height=430,
    )
