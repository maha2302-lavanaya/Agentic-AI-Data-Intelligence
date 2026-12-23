"""Tests for sales analytics, RFM customer intelligence, trend, ML, anomaly, and insights."""

from __future__ import annotations

import pandas as pd

from src.analytics.anomaly_detection import detect_anomalies
from src.analytics.customer_intelligence import run_customer_intelligence
from src.analytics.insights_engine import generate_executive_insights
from src.analytics.predictive import forecast_time_series, run_automl
from src.analytics.sales_analytics import run_sales_analytics
from src.analytics.trend_analysis import analyze_business_trend


def test_sales_analytics(sales_df: pd.DataFrame):
    res = run_sales_analytics(
        sales_df,
        metric_col="Revenue",
        date_col="Order_Date",
        profit_col="Profit",
        qty_col="Quantity",
        category_col="Category",
        region_col="Region",
        product_col="Product",
    )
    assert res.kpis["total_revenue"] > 0
    assert res.kpis["profit_margin_pct"] is not None
    assert not res.monthly_trend.empty
    assert not res.pareto_abc.empty
    assert not res.by_region.empty


def test_customer_intelligence(customer_df: pd.DataFrame):
    res = run_customer_intelligence(
        customer_df,
        customer_col="Customer_ID",
        metric_col="Total_Revenue",
        date_col="Signup_Date",
        churn_col="Churn",
    )
    assert res.kpis["unique_customers"] == len(customer_df)
    assert not res.segment_summary.empty
    assert res.kpis["observed_churn_pct"] is not None


def test_forecast_and_automl(sales_df: pd.DataFrame, customer_df: pd.DataFrame):
    fc = forecast_time_series(sales_df, "Order_Date", "Revenue", horizon=6, freq="M")
    assert len(fc.forecast) == 6
    assert "r2" in fc.metrics

    reg = run_automl(sales_df.head(300), target_col="Profit", feature_cols=["Quantity", "Unit_Price", "Discount", "Region"])
    assert reg.task_type == "regression"
    assert len(reg.model_comparison) == 3

    clf = run_automl(
        customer_df.head(300),
        target_col="Churn",
        feature_cols=["Tenure_Months", "Recency_Days", "Support_Tickets", "Satisfaction_Score"],
    )
    assert clf.task_type == "classification"
    assert len(clf.model_comparison) == 3


def test_anomaly_trend_and_insights(sales_df: pd.DataFrame):
    anom = detect_anomalies(sales_df, method="ensemble")
    assert anom.anomaly_count > 0
    assert not anom.anomalies_df.empty

    trend = analyze_business_trend(sales_df, "Order_Date", "Revenue", freq="M")
    assert trend.direction in {"Upward", "Downward", "Stable"}
    assert not trend.trend_df.empty

    ins = generate_executive_insights(sales_df)
    assert len(ins.insights) >= 3
    assert len(ins.recommendations) >= 1
