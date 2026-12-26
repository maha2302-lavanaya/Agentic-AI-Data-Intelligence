"""Main workspace dashboard."""

from __future__ import annotations

import streamlit as st

from src.analytics.data_understanding import understand_dataset
from src.analytics.insights_engine import generate_executive_insights
from src.analytics.profiler import profile_dataset
from src.database.repository import DataRepository
from src.ui.components import render_hero, render_insight_card, render_kpi_row
from src.ui.pages._shared import get_active_dataset


def render_dashboard_page(repo: DataRepository, user: dict[str, object]) -> None:
    render_hero("WORKSPACE OVERVIEW", "Executive Dashboard", "A live view of your data workspace and analysis activity.")
    stats = repo.get_user_stats(int(user["id"]))
    render_kpi_row(
        [
            {"label": "Datasets", "value": f"{stats['datasets']:,}", "accent": "#3B82F6"},
            {"label": "Analyses", "value": f"{stats['analyses']:,}", "accent": "#22D3EE"},
            {"label": "SQL Queries", "value": f"{stats['queries']:,}", "accent": "#818CF8"},
            {"label": "Reports", "value": f"{stats['reports']:,}", "accent": "#10B981"},
        ]
    )

    df, name = get_active_dataset()
    if df is None:
        st.info("Upload a CSV or Excel file in **Data Studio** to see dataset-specific metrics.")
    else:
        profile = profile_dataset(df)
        schema = understand_dataset(df)
        st.subheader(name)
        render_kpi_row(
            [
                {"label": "Rows", "value": f"{profile.rows:,}"},
                {"label": "Columns", "value": f"{profile.columns:,}"},
                {"label": "Quality", "value": f"{profile.quality_score:.1f}/100"},
                {"label": "Domain", "value": schema.domain},
            ]
        )
        st.caption(schema.summary_text)
        with st.expander("Executive insights", expanded=True):
            for insight in generate_executive_insights(df, profile, schema).insights:
                render_insight_card(insight)

    datasets = repo.list_datasets(int(user["id"]), limit=10)
    if datasets:
        st.subheader("Recently registered datasets")
        st.dataframe(
            [
                {
                    "Name": item.name,
                    "Rows": item.row_count,
                    "Columns": item.column_count,
                    "Quality": item.quality_score,
                    "Added": item.created_at,
                }
                for item in datasets
            ],
            hide_index=True,
            use_container_width=True,
        )
