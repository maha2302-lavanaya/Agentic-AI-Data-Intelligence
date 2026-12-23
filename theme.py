"""Enterprise dark navy & blue visual theme for Plotly charts."""

from __future__ import annotations

import plotly.graph_objects as go

PALETTE = [
    "#3B82F6",  # Electric Blue
    "#06B6D4",  # Cyan
    "#6366F1",  # Indigo
    "#10B981",  # Emerald
    "#8B5CF6",  # Violet
    "#F59E0B",  # Amber
    "#EC4899",  # Rose
    "#38BDF8",  # Sky
]

BG_CARD = "#0B162C"
BG_PLOT = "rgba(11, 22, 44, 0.0)"
GRID_COLOR = "rgba(148, 163, 184, 0.14)"
TEXT_PRIMARY = "#E6EEF8"
TEXT_MUTED = "#94A3B8"
ACCENT_BLUE = "#3B82F6"
ACCENT_CYAN = "#22D3EE"
ACCENT_GREEN = "#10B981"
ACCENT_RED = "#EF4444"
ACCENT_AMBER = "#F59E0B"


def apply_enterprise_theme(fig: go.Figure, title: str = "", height: int = 380) -> go.Figure:
    """Apply consistent dark navy & blue SaaS styling to any Plotly figure."""
    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b>" if title else "",
            font=dict(size=15, color=TEXT_PRIMARY, family="Inter, Segoe UI, sans-serif"),
            x=0.02,
            y=0.95,
        ),
        paper_bgcolor=BG_CARD,
        plot_bgcolor=BG_PLOT,
        font=dict(color=TEXT_PRIMARY, size=12, family="Inter, Segoe UI, sans-serif"),
        height=height,
        margin=dict(l=48, r=24, t=58 if title else 28, b=46),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            bordercolor="rgba(148,163,184,0.18)",
            font=dict(color=TEXT_MUTED, size=11),
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        hoverlabel=dict(
            bgcolor="#0F1F3E",
            bordercolor=ACCENT_BLUE,
            font=dict(color=TEXT_PRIMARY, size=12),
        ),
        colorway=PALETTE,
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor="rgba(148,163,184,0.22)",
        tickfont=dict(color=TEXT_MUTED, size=11),
        title_font=dict(color=TEXT_MUTED, size=12),
    )
    fig.update_yaxes(
        gridcolor=GRID_COLOR,
        zerolinecolor="rgba(148,163,184,0.22)",
        tickfont=dict(color=TEXT_MUTED, size=11),
        title_font=dict(color=TEXT_MUTED, size=12),
    )
    return fig
