"""Dynamic BI dashboard generator driven by semantic dataset understanding."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from src.analytics.data_understanding import SemanticSchema, understand_dataset
from src.analytics.sales_analytics import run_sales_analytics
from src.visualization.chart_factory import (
    build_bar_chart,
    build_correlation_heatmap,
    build_donut_chart,
    build_histogram,
    build_pareto_chart,
    build_trend_chart,
)


def build_auto_bi_figures(
    df: pd.DataFrame,
    schema: SemanticSchema | None = None,
) -> list[tuple[str, go.Figure]]:
    """Produce a curated suite of executive BI charts adapted to whatever dataset is loaded."""
    sem = schema or understand_dataset(df)
    figs: list[tuple[str, go.Figure]] = []

    if sem.primary_metric_col and sem.primary_metric_col in df.columns:
        sales = run_sales_analytics(
            df,
            metric_col=sem.primary_metric_col,
            date_col=sem.primary_date_col,
            profit_col=sem.profit_col,
            qty_col=sem.quantity_col,
            category_col=sem.category_col,
            region_col=sem.region_col,
            product_col=sem.product_col,
        )
        if not sales.monthly_trend.empty and len(sales.monthly_trend) >= 2:
            tdf = sales.monthly_trend.rename(columns={"Revenue": "Value", "Rolling_3M": "MA_3"})
            figs.append(
                (
                    f"Monthly {sem.primary_metric_col} Trend",
                    build_trend_chart(tdf, sem.primary_metric_col, title=f"Monthly {sem.primary_metric_col} Trajectory"),
                )
            )
        if not sales.by_region.empty:
            figs.append(
                (
                    f"{sem.primary_metric_col} by {sem.region_col}",
                    build_bar_chart(
                        sales.by_region,
                        "Region",
                        "Revenue",
                        title=f"{sem.primary_metric_col} by {sem.region_col}",
                        horizontal=True,
                    ),
                )
            )
        if not sales.by_category.empty:
            figs.append(
                (
                    f"{sem.primary_metric_col} Share by {sem.category_col}",
                    build_donut_chart(
                        sales.by_category.head(8),
                        "Category",
                        "Revenue",
                        title=f"{sem.primary_metric_col} Mix by {sem.category_col}",
                    ),
                )
            )
        if not sales.pareto_abc.empty and len(sales.pareto_abc) >= 3:
            figs.append(
                (
                    "Pareto ABC Concentration",
                    build_pareto_chart(sales.pareto_abc.head(15), title="Pareto ABC Value Concentration"),
                )
            )

    # Always supplement with distribution/correlation if fewer than 4 charts
    if len(figs) < 4 and sem.primary_metric_col:
        figs.append(
            (
                f"Distribution of {sem.primary_metric_col}",
                build_histogram(df, sem.primary_metric_col, title=f"Distribution of {sem.primary_metric_col}"),
            )
        )
    num_df = df.select_dtypes(include="number")
    if len(figs) < 4 and num_df.shape[1] >= 2:
        figs.append(
            (
                "Correlation Heatmap",
                build_correlation_heatmap(num_df.corr(numeric_only=True), title="Numeric Feature Correlations"),
            )
        )
    return figs
