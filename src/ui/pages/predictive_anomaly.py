"""Anomaly detection and time-series forecasting workspace."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.analytics.anomaly_detection import detect_anomalies
from src.analytics.data_understanding import understand_dataset
from src.analytics.predictive import forecast_time_series
from src.database.repository import DataRepository
from src.ui.components import render_chart, render_hero, render_kpi_row
from src.ui.pages._shared import require_active_dataset
from src.visualization.chart_factory import build_anomaly_chart, build_forecast_chart


def render_predictive_anomaly_page(repo: DataRepository, user: dict[str, object]) -> None:
    del repo, user
    render_hero("RISK & FORECASTING", "Predictive Analytics", "Find unusual records and project future metric values.")
    df, _ = require_active_dataset()
    if df is None:
        return

    anomaly_tab, forecast_tab = st.tabs(["Anomaly detection", "Forecast"])
    with anomaly_tab:
        numeric_cols = [
            col
            for col in df.select_dtypes(include="number").columns
            if not str(col).lower().endswith("_id") and str(col).lower() != "id"
        ]
        if not numeric_cols:
            st.info("No numeric columns are available for anomaly detection.")
        else:
            selected = st.multiselect("Numeric features", numeric_cols, default=numeric_cols[: min(3, len(numeric_cols))])
            method = st.selectbox("Detection method", ["ensemble", "iqr", "zscore", "isolation_forest"])
            if st.button("Detect anomalies", disabled=not selected, type="primary"):
                try:
                    result = detect_anomalies(df, columns=selected, method=method)
                except ValueError as exc:
                    st.warning(str(exc))
                else:
                    render_kpi_row(
                        [
                            {"label": "Flagged rows", "value": f"{result.anomaly_count:,}"},
                            {"label": "Anomaly rate", "value": f"{result.anomaly_pct:.2f}%"},
                        ]
                    )
                    st.info(result.summary)
                    render_chart(build_anomaly_chart(result.annotated_df, selected[0]))
                    st.dataframe(result.anomalies_df.head(200), hide_index=True, use_container_width=True)

    with forecast_tab:
        schema = understand_dataset(df)
        date_cols = [
            col for col in df.columns
            if pd.api.types.is_datetime64_any_dtype(df[col]) or col == schema.primary_date_col
        ]
        metrics = list(df.select_dtypes(include="number").columns)
        if not date_cols or not metrics:
            st.info("Forecasting needs a date column and a numeric metric.")
        else:
            date_col = st.selectbox("Date column", date_cols)
            metric_col = st.selectbox("Metric to forecast", metrics, index=metrics.index(schema.primary_metric_col) if schema.primary_metric_col in metrics else 0)
            horizon = st.slider("Periods to forecast", min_value=2, max_value=24, value=6)
            if st.button("Generate forecast", type="primary"):
                try:
                    result = forecast_time_series(df, date_col, metric_col, horizon=horizon)
                except ValueError as exc:
                    st.warning(str(exc))
                else:
                    st.markdown(result.summary)
                    render_kpi_row(
                        [
                            {"label": "Forecast total", "value": f"{result.metrics['total_forecast']:,.2f}"},
                            {"label": "Expected change", "value": f"{result.metrics['expected_change_pct']:+.1f}%"},
                            {"label": "Model R²", "value": f"{result.metrics['r2']:.2f}"},
                        ]
                    )
                    render_chart(build_forecast_chart(result))
