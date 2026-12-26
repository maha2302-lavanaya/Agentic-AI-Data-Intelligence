"""Automatic business-intelligence charts for the active dataset."""

from __future__ import annotations

import streamlit as st

from src.analytics.data_understanding import understand_dataset
from src.analytics.sales_analytics import run_sales_analytics
from src.database.repository import DataRepository
from src.ui.components import render_chart, render_hero, render_kpi_row
from src.ui.pages._shared import require_active_dataset
from src.visualization.dashboard_builder import build_auto_bi_figures


def render_bi_dashboard_page(repo: DataRepository, user: dict[str, object]) -> None:
    del repo, user
    render_hero("BUSINESS INTELLIGENCE", "BI & Sales Dashboard", "Explore automatically generated charts and business KPIs.")
    df, _ = require_active_dataset()
    if df is None:
        return
    schema = understand_dataset(df)
    metric = schema.primary_metric_col
    if metric is None:
        st.info("No numeric business metric was detected. Upload a dataset with numeric columns to build the dashboard.")
        return

    result = run_sales_analytics(
        df,
        metric_col=metric,
        date_col=schema.primary_date_col,
        profit_col=schema.profit_col,
        qty_col=schema.quantity_col,
        category_col=schema.category_col,
        region_col=schema.region_col,
        product_col=schema.product_col,
    )
    kpis = result.kpis
    render_kpi_row(
        [
            {"label": f"Total {metric}", "value": f"{kpis['total_revenue']:,.2f}"},
            {"label": "Average per record", "value": f"{kpis['avg_order_value']:,.2f}"},
            {"label": "Transactions", "value": f"{kpis['transactions']:,}"},
            {
                "label": "Month-over-month",
                "value": f"{kpis['mom_growth_pct']:.1f}%" if kpis["mom_growth_pct"] is not None else "N/A",
            },
        ]
    )
    figures = build_auto_bi_figures(df, schema)
    for i in range(0, len(figures), 2):
        cols = st.columns(2)
        for col, (title, figure) in zip(cols, figures[i : i + 2]):
            with col:
                st.subheader(title)
                render_chart(figure)
    for note in result.notes:
        st.info(note)
