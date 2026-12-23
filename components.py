"""Reusable enterprise UI components for KPI cards, headers, insights, and charts."""

from __future__ import annotations

import html
from typing import Any

import plotly.graph_objects as go
import streamlit as st

from src.analytics.insights_engine import InsightItem


def render_hero(eyebrow: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-eyebrow">{html.escape(eyebrow)}</div>
            <h1 class="hero-title">{html.escape(title)}</h1>
            <p class="hero-subtitle">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, delta: str = "", delta_type: str = "neu", accent: str = "#3B82F6") -> None:
    cls = {"pos": "delta-pos", "neg": "delta-neg", "neu": "delta-neu"}.get(delta_type, "delta-neu")
    delta_html = f'<div class="kpi-delta {cls}">{html.escape(delta)}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top-color: {accent};">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_row(items: list[dict[str, Any]]) -> None:
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        with col:
            render_kpi_card(
                label=str(item.get("label", "")),
                value=str(item.get("value", "")),
                delta=str(item.get("delta", "")),
                delta_type=str(item.get("delta_type", "neu")),
                accent=str(item.get("accent", "#3B82F6")),
            )


def render_status_pill(text: str, dot_color: str = "green") -> str:
    dot_cls = {"green": "dot-green", "amber": "dot-amber", "blue": "dot-blue"}.get(dot_color, "dot-blue")
    return f'<span class="status-pill"><span class="status-dot {dot_cls}"></span>{html.escape(text)}</span>'


def render_insight_card(item: InsightItem) -> None:
    sev_cls = {
        "positive": "insight-positive",
        "warning": "insight-warning",
        "critical": "insight-critical",
    }.get(item.severity, "")
    action_html = (
        f'<div style="margin-top:0.32rem;font-size:0.8rem;color:#7DD3FC;"><b>Action:</b> {html.escape(item.action)}</div>'
        if item.action
        else ""
    )
    st.markdown(
        f"""
        <div class="insight-item {sev_cls}">
            <div class="insight-tag">{html.escape(item.category)} · {html.escape(item.severity.upper())}</div>
            <div class="insight-title">{html.escape(item.title)}</div>
            <div class="insight-body">{html.escape(item.detail)}</div>
            {action_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_agent_trace(trace: list[dict[str, str]]) -> None:
    for idx, step in enumerate(trace, 1):
        status = step.get("status", "completed")
        icon = "✅" if status == "completed" else ("⏭️" if status == "skipped" else "⚙️")
        st.markdown(
            f"""
            <div class="trace-step">
                <b style="color:#93C5FD;">{idx}. {icon} {html.escape(step.get('step', ''))}</b>
                <div style="color:#CBD5E1;margin-top:0.15rem;">{html.escape(step.get('detail', ''))}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_chart(fig: go.Figure, key: str | None = None) -> None:
    """Version-safe Plotly rendering across Streamlit 1.38 – 1.69+."""
    try:
        st.plotly_chart(fig, width="stretch", key=key)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, key=key)


def render_no_dataset_banner() -> None:
    st.markdown(
        """
        <div class="glass-panel" style="border-left:4px solid #F59E0B;">
            <b style="color:#FCD34D;">No active dataset loaded</b>
            <p style="color:#CBD5E1;margin:0.3rem 0 0 0;font-size:0.9rem;">
                Navigate to <b>Data Studio</b> to upload a CSV/Excel file, or load one of the built-in enterprise sample datasets in one click.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_compact_number(val: float | int | None) -> str:
    if val is None:
        return "N/A"
    v = float(val)
    if abs(v) >= 1_000_000:
        return f"{v / 1_000_000:,.2f}M"
    if abs(v) >= 1_000:
        return f"{v / 1_000:,.1f}K"
    return f"{v:,.2f}" if isinstance(val, float) else f"{int(val):,}"
