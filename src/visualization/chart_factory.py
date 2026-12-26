"""Automatic chart recommendation and builder functions using Plotly."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.analytics.predictive import ForecastResult
from src.visualization.theme import (
    ACCENT_AMBER,
    ACCENT_BLUE,
    ACCENT_CYAN,
    ACCENT_GREEN,
    ACCENT_RED,
    PALETTE,
    TEXT_MUTED,
    apply_enterprise_theme,
)


def build_bar_chart(
    df: pd.DataFrame,
    x: str,
    y: str,
    title: str = "",
    color: str | None = None,
    horizontal: bool = False,
    height: int = 380,
) -> go.Figure:
    data = df.copy()
    if horizontal:
        data = data.sort_values(y, ascending=True)
        fig = px.bar(data, x=y, y=x, orientation="h", color=color, color_discrete_sequence=PALETTE)
    else:
        fig = px.bar(data, x=x, y=y, color=color, color_discrete_sequence=PALETTE)
    if color is None:
        fig.update_traces(
            marker_color=ACCENT_BLUE,
            marker_line_color="rgba(56,189,248,0.45)",
            marker_line_width=1,
        )
    return apply_enterprise_theme(fig, title=title, height=height)


def build_donut_chart(df: pd.DataFrame, names: str, values: str, title: str = "", height: int = 360) -> go.Figure:
    fig = go.Figure(
        go.Pie(
            labels=df[names].astype(str),
            values=df[values],
            hole=0.58,
            marker=dict(colors=PALETTE, line=dict(color="#060D1F", width=2)),
            textinfo="percent+label",
            textfont=dict(size=11),
            hovertemplate="<b>%{label}</b><br>Value: %{value:,.2f}<br>Share: %{percent}<extra></extra>",
        )
    )
    return apply_enterprise_theme(fig, title=title, height=height)


def build_histogram(df: pd.DataFrame, col: str, title: str = "", height: int = 360) -> go.Figure:
    fig = px.histogram(df, x=col, nbins=30, color_discrete_sequence=[ACCENT_CYAN], marginal="box")
    fig.update_traces(marker_line_color="#060D1F", marker_line_width=0.8, selector=dict(type="histogram"))
    return apply_enterprise_theme(fig, title=title or f"Distribution of {col}", height=height)


def build_box_chart(df: pd.DataFrame, y: str, x: str | None = None, title: str = "", height: int = 360) -> go.Figure:
    fig = px.box(df, x=x, y=y, color=x, color_discrete_sequence=PALETTE)
    fig.update_layout(showlegend=False)
    return apply_enterprise_theme(fig, title=title or f"Spread of {y}", height=height)


def build_scatter_chart(
    df: pd.DataFrame,
    x: str,
    y: str,
    color: str | None = None,
    title: str = "",
    height: int = 380,
) -> go.Figure:
    sample = df.head(2000) if len(df) > 2000 else df
    fig = px.scatter(
        sample,
        x=x,
        y=y,
        color=color,
        opacity=0.78,
        color_discrete_sequence=PALETTE,
    )
    fig.update_traces(marker=dict(size=7, line=dict(width=0.5, color="#060D1F")))
    return apply_enterprise_theme(fig, title=title or f"{y} vs {x}", height=height)


def build_correlation_heatmap(corr_df: pd.DataFrame, title: str = "Correlation Matrix", height: int = 400) -> go.Figure:
    fig = go.Figure(
        go.Heatmap(
            z=corr_df.values,
            x=list(corr_df.columns),
            y=list(corr_df.index),
            zmin=-1,
            zmax=1,
            colorscale=[
                [0.0, "#EF4444"],
                [0.5, "#0D1A33"],
                [1.0, "#38BDF8"],
            ],
            text=np.round(corr_df.values, 2),
            texttemplate="%{text}",
            textfont=dict(size=10, color="#E6EEF8"),
            hovertemplate="%{x} × %{y}: <b>%{z:.3f}</b><extra></extra>",
        )
    )
    return apply_enterprise_theme(fig, title=title, height=height)


def build_missing_chart(missing_counts: pd.Series, title: str = "Missing Values by Column", height: int = 340) -> go.Figure:
    nz = missing_counts[missing_counts > 0].sort_values(ascending=True)
    if nz.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="No missing values detected — 100% complete!",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=14, color=ACCENT_GREEN),
        )
        return apply_enterprise_theme(fig, title=title, height=220)
    df = nz.reset_index()
    df.columns = ["Column", "Missing"]
    fig = px.bar(df, x="Missing", y="Column", orientation="h", color_discrete_sequence=[ACCENT_AMBER])
    return apply_enterprise_theme(fig, title=title, height=height)


def build_trend_chart(trend_df: pd.DataFrame, metric_col: str = "Value", title: str = "", height: int = 390) -> go.Figure:
    fig = go.Figure()
    y_col = "Value" if "Value" in trend_df.columns else trend_df.columns[1]
    fig.add_trace(
        go.Scatter(
            x=trend_df["Period"],
            y=trend_df[y_col],
            mode="lines+markers",
            name=f"Actual {metric_col}",
            line=dict(color=ACCENT_BLUE, width=2.8),
            marker=dict(size=6, color=ACCENT_CYAN),
            fill="tozeroy",
            fillcolor="rgba(59, 130, 246, 0.14)",
        )
    )
    if "MA_3" in trend_df.columns:
        fig.add_trace(
            go.Scatter(
                x=trend_df["Period"],
                y=trend_df["MA_3"],
                mode="lines",
                name="3-Period MA",
                line=dict(color=ACCENT_GREEN, width=2.0, dash="dot"),
            )
        )
    if "Trend_Line" in trend_df.columns:
        fig.add_trace(
            go.Scatter(
                x=trend_df["Period"],
                y=trend_df["Trend_Line"],
                mode="lines",
                name="Linear Trend",
                line=dict(color=ACCENT_AMBER, width=1.8, dash="dash"),
            )
        )
    return apply_enterprise_theme(fig, title=title or f"{metric_col} Over Time", height=height)


def build_forecast_chart(result: ForecastResult, title: str = "", height: int = 410) -> go.Figure:
    hist = result.historical
    fc = result.forecast
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=hist["Period"],
            y=hist["Actual"],
            mode="lines+markers",
            name="Historical Actual",
            line=dict(color=ACCENT_BLUE, width=2.6),
            marker=dict(size=5, color=ACCENT_BLUE),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fc["Period"],
            y=fc["Upper_95"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fc["Period"],
            y=fc["Lower_95"],
            mode="lines",
            fill="tonexty",
            fillcolor="rgba(34, 211, 238, 0.16)",
            line=dict(width=0),
            name="95% Confidence Band",
            hoverinfo="skip",
        )
    )
    # Connect last actual point smoothly to forecast start
    conn_x = pd.concat([hist["Period"].iloc[-1:], fc["Period"]])
    conn_y = pd.concat([hist["Actual"].iloc[-1:], fc["Forecast"]])
    fig.add_trace(
        go.Scatter(
            x=conn_x,
            y=conn_y,
            mode="lines+markers",
            name="Projected Forecast",
            line=dict(color=ACCENT_CYAN, width=2.8, dash="dash"),
            marker=dict(size=6, color=ACCENT_CYAN),
        )
    )
    return apply_enterprise_theme(
        fig,
        title=title or f"Forecast: {result.metric_col} ({result.frequency})",
        height=height,
    )


def build_pareto_chart(pareto_df: pd.DataFrame, title: str = "Pareto ABC Analysis", height: int = 390) -> go.Figure:
    fig = go.Figure()
    colors = [
        ACCENT_BLUE if c.startswith("A") else (ACCENT_CYAN if c.startswith("B") else TEXT_MUTED)
        for c in pareto_df["ABC_Class"]
    ]
    fig.add_trace(
        go.Bar(
            x=pareto_df["Item"],
            y=pareto_df["Revenue"],
            name="Revenue",
            marker_color=colors,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=pareto_df["Item"],
            y=pareto_df["Cumulative_%"],
            name="Cumulative %",
            yaxis="y2",
            mode="lines+markers",
            line=dict(color=ACCENT_AMBER, width=2.4),
            marker=dict(size=5),
        )
    )
    fig.update_layout(
        yaxis2=dict(
            overlaying="y",
            side="right",
            range=[0, 105],
            showgrid=False,
            ticksuffix="%",
            tickfont=dict(color=ACCENT_AMBER, size=11),
        )
    )
    return apply_enterprise_theme(fig, title=title, height=height)


def build_anomaly_chart(
    annotated_df: pd.DataFrame,
    metric_col: str,
    title: str = "Anomaly Detection Overview",
    height: int = 390,
) -> go.Figure:
    work = annotated_df.copy().reset_index(drop=True)
    work["_idx"] = np.arange(len(work))
    normal = work[~work["Is_Anomaly"]]
    anoms = work[work["Is_Anomaly"]]
    if len(normal) > 1500:
        normal = normal.sample(1500, random_state=42).sort_values("_idx")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=normal["_idx"],
            y=normal[metric_col],
            mode="markers",
            name="Normal",
            marker=dict(color="rgba(59,130,246,0.45)", size=5),
        )
    )
    if not anoms.empty:
        fig.add_trace(
            go.Scatter(
                x=anoms["_idx"],
                y=anoms[metric_col],
                mode="markers",
                name="Anomaly",
                text=anoms["Reason"],
                hovertemplate="Row %{x}<br>" + metric_col + ": <b>%{y:,.2f}</b><br>%{text}<extra></extra>",
                marker=dict(color=ACCENT_RED, size=9, symbol="diamond", line=dict(color="#FFFFFF", width=0.8)),
            )
        )
    fig.update_xaxes(title_text="Record Index")
    fig.update_yaxes(title_text=metric_col)
    return apply_enterprise_theme(fig, title=title, height=height)


def build_quality_gauge(score: float, title: str = "Data Quality Score", height: int = 260) -> go.Figure:
    bar_color = ACCENT_GREEN if score >= 85 else (ACCENT_AMBER if score >= 65 else ACCENT_RED)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number=dict(suffix="/100", font=dict(size=30, color="#E6EEF8")),
            gauge=dict(
                axis=dict(range=[0, 100], tickcolor=TEXT_MUTED),
                bar=dict(color=bar_color),
                bgcolor="#060D1F",
                borderwidth=1,
                bordercolor="rgba(148,163,184,0.22)",
                steps=[
                    dict(range=[0, 50], color="rgba(239,68,68,0.18)"),
                    dict(range=[50, 80], color="rgba(245,158,11,0.16)"),
                    dict(range=[80, 100], color="rgba(16,185,129,0.16)"),
                ],
            ),
        )
    )
    return apply_enterprise_theme(fig, title=title, height=height)


def auto_recommend_chart(
    df: pd.DataFrame,
    chart_type: str,
    x_col: str | None = None,
    y_col: str | None = None,
    color_col: str | None = None,
    title: str = "",
) -> go.Figure:
    """Build an interactive chart from user-chosen or auto-selected columns."""
    ct = chart_type.lower()
    if ct == "bar" and x_col and y_col:
        agg = df.groupby(x_col, as_index=False)[y_col].sum().sort_values(y_col, ascending=False).head(15)
        return build_bar_chart(agg, x_col, y_col, title=title or f"{y_col} by {x_col}")
    if ct == "donut" and x_col and y_col:
        agg = df.groupby(x_col, as_index=False)[y_col].sum().sort_values(y_col, ascending=False).head(8)
        return build_donut_chart(agg, x_col, y_col, title=title or f"{y_col} Share by {x_col}")
    if ct == "histogram" and y_col:
        return build_histogram(df, y_col, title=title or f"Distribution of {y_col}")
    if ct == "box" and y_col:
        return build_box_chart(df, y=y_col, x=x_col, title=title or f"Spread of {y_col}")
    if ct == "scatter" and x_col and y_col:
        return build_scatter_chart(df, x_col, y_col, color=color_col, title=title or f"{y_col} vs {x_col}")
    if ct == "line" and x_col and y_col:
        work = df[[x_col, y_col]].copy().sort_values(x_col)
        work = work.rename(columns={x_col: "Period", y_col: "Value"})
        return build_trend_chart(work, metric_col=y_col, title=title or f"{y_col} by {x_col}")
    num_df = df.select_dtypes(include="number")
    if ct == "heatmap" and num_df.shape[1] >= 2:
        return build_correlation_heatmap(num_df.corr(numeric_only=True), title=title or "Correlation Heatmap")
    # Fallback
    if y_col:
        return build_histogram(df, y_col, title=title or f"Distribution of {y_col}")
    return build_missing_chart(df.isna().sum())
