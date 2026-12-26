"""Registry of safe, parameterized analytical tools invoked by the Agentic AI workflow.

Security guarantee: NO unrestricted eval(), exec(), shell commands, or mutating SQL.
Every tool performs deterministic, type-checked Pandas/Scikit-learn analytics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import pandas as pd

from src.analytics.anomaly_detection import detect_anomalies
from src.analytics.customer_intelligence import run_customer_intelligence
from src.analytics.data_understanding import SemanticSchema, understand_dataset
from src.analytics.insights_engine import generate_executive_insights
from src.analytics.predictive import forecast_time_series
from src.analytics.profiler import profile_dataset
from src.analytics.sales_analytics import run_sales_analytics
from src.analytics.trend_analysis import analyze_business_trend


@dataclass
class ToolOutput:
    tool_name: str
    ok: bool
    summary: str
    data: dict[str, Any] = field(default_factory=dict)
    table: pd.DataFrame | None = None
    chart_spec: dict[str, Any] | None = None


ToolFn = Callable[[pd.DataFrame, SemanticSchema, dict[str, Any]], ToolOutput]


def tool_profile_overview(df: pd.DataFrame, schema: SemanticSchema, params: dict[str, Any]) -> ToolOutput:
    prof = profile_dataset(df)
    top_corr_txt = ""
    if prof.top_correlations:
        tc = prof.top_correlations[0]
        top_corr_txt = f" Strongest correlation: `{tc['feature_a']}` vs `{tc['feature_b']}` (r={tc['correlation']:+.2f})."
    return ToolOutput(
        tool_name="profile_overview",
        ok=True,
        summary=(
            f"Dataset has **{prof.rows:,} rows × {prof.columns} columns**, quality score **{prof.quality_score}/100 ({prof.quality_grade})**, "
            f"missing cells **{prof.missing_cells:,} ({prof.missing_pct:.1f}%)**, duplicates **{prof.duplicate_rows:,}**.{top_corr_txt}"
        ),
        data={
            "rows": prof.rows,
            "columns": prof.columns,
            "quality_score": prof.quality_score,
            "missing_pct": prof.missing_pct,
            "duplicate_rows": prof.duplicate_rows,
            "top_correlations": prof.top_correlations[:5],
        },
        table=prof.numeric_stats if not prof.numeric_stats.empty else prof.column_summary,
        chart_spec=(
            {"kind": "heatmap", "title": "Numeric Feature Correlation Matrix"}
            if len(prof.numeric_cols) >= 2
            else {"kind": "missing_bar", "title": "Missing Values by Column"}
        ),
    )


def tool_metric_summary(df: pd.DataFrame, schema: SemanticSchema, params: dict[str, Any]) -> ToolOutput:
    metric = params.get("metric") or schema.primary_metric_col
    if not metric or metric not in df.columns:
        return ToolOutput("metric_summary", False, "No suitable numeric metric column found.")
    s = pd.to_numeric(df[metric], errors="coerce").dropna()
    if s.empty:
        return ToolOutput("metric_summary", False, f"Column `{metric}` has no numeric values.")
    stats = {
        "metric": metric,
        "count": int(len(s)),
        "sum": round(float(s.sum()), 2),
        "mean": round(float(s.mean()), 2),
        "median": round(float(s.median()), 2),
        "std": round(float(s.std(ddof=1)) if len(s) > 1 else 0.0, 2),
        "min": round(float(s.min()), 2),
        "max": round(float(s.max()), 2),
    }
    table = pd.DataFrame([{"Metric": k.title(), "Value": v} for k, v in stats.items() if k != "metric"])
    return ToolOutput(
        tool_name="metric_summary",
        ok=True,
        summary=(
            f"`{metric}` totals **{stats['sum']:,.2f}** across {stats['count']:,} records "
            f"(mean **{stats['mean']:,.2f}**, median **{stats['median']:,.2f}**, range {stats['min']:,.2f}–{stats['max']:,.2f})."
        ),
        data=stats,
        table=table,
        chart_spec={"kind": "histogram", "col": metric, "title": f"Distribution of {metric}"},
    )


def tool_group_comparison(df: pd.DataFrame, schema: SemanticSchema, params: dict[str, Any]) -> ToolOutput:
    metric = params.get("metric") or schema.primary_metric_col
    dim = params.get("dimension") or schema.region_col or schema.category_col or schema.product_col
    if not dim:
        cat_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_datetime64_any_dtype(df[c])]
        dim = cat_cols[0] if cat_cols else None
    if not dim or dim not in df.columns or not metric or metric not in df.columns:
        return ToolOutput("group_comparison", False, "Need both a categorical dimension and a numeric metric.")

    top_n = int(params.get("top_n", 10))
    ascending = bool(params.get("ascending", False))
    agg = str(params.get("agg", "sum")).lower()
    if agg not in {"sum", "mean", "count", "median"}:
        agg = "sum"

    work = df[[dim, metric]].copy()
    work[dim] = work[dim].astype(str)
    work[metric] = pd.to_numeric(work[metric], errors="coerce").fillna(0.0)
    grouped = work.groupby(dim, as_index=False)[metric].agg(agg)
    total = float(grouped[metric].sum()) if agg == "sum" else 0.0
    grouped = grouped.sort_values(metric, ascending=ascending).head(top_n).reset_index(drop=True)
    grouped[metric] = grouped[metric].round(2)
    if total > 0:
        grouped["Share_%"] = (grouped[metric] / total * 100.0).round(2)

    leader = grouped.iloc[0]
    order_word = "lowest" if ascending else "highest"
    share_txt = f" ({leader['Share_%']:.1f}% share)" if "Share_%" in grouped.columns else ""
    return ToolOutput(
        tool_name="group_comparison",
        ok=True,
        summary=(
            f"Top {len(grouped)} `{dim}` by {agg} of `{metric}`: **{leader[dim]}** ranks {order_word} "
            f"at **{leader[metric]:,.2f}**{share_txt}."
        ),
        data={"dimension": dim, "metric": metric, "agg": agg, "leader": str(leader[dim]), "leader_value": float(leader[metric])},
        table=grouped,
        chart_spec={
            "kind": "bar",
            "x": dim,
            "y": metric,
            "title": f"{agg.title()} of {metric} by {dim} (Top {len(grouped)})",
        },
    )


def tool_sales_breakdown(df: pd.DataFrame, schema: SemanticSchema, params: dict[str, Any]) -> ToolOutput:
    if not schema.primary_metric_col:
        return ToolOutput("sales_breakdown", False, "No numeric revenue/sales metric detected.")
    res = run_sales_analytics(
        df,
        metric_col=schema.primary_metric_col,
        date_col=schema.primary_date_col,
        profit_col=schema.profit_col,
        qty_col=schema.quantity_col,
        category_col=schema.category_col,
        region_col=schema.region_col,
        product_col=schema.product_col,
    )
    tbl = res.by_region if not res.by_region.empty else (res.by_category if not res.by_category.empty else res.top_products)
    chart = (
        {"kind": "line", "x": "Period", "y": "Revenue", "title": "Monthly Revenue Trend", "frame": "monthly"}
        if not res.monthly_trend.empty
        else (
            {"kind": "bar", "x": tbl.columns[0], "y": "Revenue", "title": f"Revenue by {tbl.columns[0]}"}
            if not tbl.empty
            else None
        )
    )
    summary = (
        f"Total **{schema.primary_metric_col}: {res.kpis['total_revenue']:,.2f}** "
        f"(AOV {res.kpis['avg_order_value']:,.2f}, {res.kpis['transactions']:,} txns)."
        + (f" Margin: **{res.kpis['profit_margin_pct']:.1f}%**." if res.kpis["profit_margin_pct"] is not None else "")
        + (" " + " ".join(res.notes[:2]) if res.notes else "")
    )
    return ToolOutput(
        tool_name="sales_breakdown",
        ok=True,
        summary=summary,
        data={"kpis": res.kpis, "monthly_df": res.monthly_trend},
        table=tbl if not tbl.empty else None,
        chart_spec=chart,
    )


def tool_trend_analysis(df: pd.DataFrame, schema: SemanticSchema, params: dict[str, Any]) -> ToolOutput:
    date_col = params.get("date_col") or schema.primary_date_col
    metric = params.get("metric") or schema.primary_metric_col
    if not date_col or not metric:
        return ToolOutput("trend_analysis", False, "Trend analysis requires both a date column and a numeric metric.")
    try:
        res = analyze_business_trend(df, date_col, metric, freq="M")
        return ToolOutput(
            tool_name="trend_analysis",
            ok=True,
            summary=res.summary,
            data={"metrics": res.metrics, "trend_df": res.trend_df, "changepoints": res.changepoints},
            table=res.trend_df.tail(18),
            chart_spec={"kind": "trend", "metric": metric, "title": f"{metric} Trend & 3-Period Moving Average"},
        )
    except Exception as exc:
        return ToolOutput("trend_analysis", False, f"Could not run trend analysis: {exc}")


def tool_forecast_future(df: pd.DataFrame, schema: SemanticSchema, params: dict[str, Any]) -> ToolOutput:
    date_col = params.get("date_col") or schema.primary_date_col
    metric = params.get("metric") or schema.primary_metric_col
    horizon = int(params.get("horizon", 6))
    if not date_col or not metric:
        return ToolOutput("forecast_future", False, "Forecasting requires a date column and a numeric metric.")
    try:
        res = forecast_time_series(df, date_col, metric, horizon=horizon, freq="M")
        return ToolOutput(
            tool_name="forecast_future",
            ok=True,
            summary=res.summary,
            data={"forecast_result": res, "metrics": res.metrics},
            table=res.forecast,
            chart_spec={"kind": "forecast", "metric": metric, "title": f"{horizon}-Month Forecast: {metric}"},
        )
    except Exception as exc:
        return ToolOutput("forecast_future", False, f"Could not generate forecast: {exc}")


def tool_detect_anomalies(df: pd.DataFrame, schema: SemanticSchema, params: dict[str, Any]) -> ToolOutput:
    metric = params.get("metric")
    cols = [metric] if (metric and metric in df.columns) else None
    try:
        res = detect_anomalies(df, columns=cols, method="ensemble")
        return ToolOutput(
            tool_name="detect_anomalies",
            ok=True,
            summary=res.summary,
            data={"severity": res.severity_breakdown, "annotated_df": res.annotated_df, "metric": metric or schema.primary_metric_col},
            table=res.anomalies_df.head(20) if not res.anomalies_df.empty else None,
            chart_spec={
                "kind": "anomaly",
                "metric": metric or (res.columns_analyzed[0] if res.columns_analyzed else None),
                "title": "Anomaly Detection Scatter",
            },
        )
    except Exception as exc:
        return ToolOutput("detect_anomalies", False, f"Anomaly detection error: {exc}")


def tool_customer_rfm(df: pd.DataFrame, schema: SemanticSchema, params: dict[str, Any]) -> ToolOutput:
    if not schema.customer_col:
        return ToolOutput("customer_rfm", False, "No customer identifier column detected in this dataset.")
    res = run_customer_intelligence(
        df,
        customer_col=schema.customer_col,
        metric_col=schema.primary_metric_col,
        date_col=schema.primary_date_col,
        churn_col=schema.churn_col,
    )
    return ToolOutput(
        tool_name="customer_rfm",
        ok=True,
        summary=" ".join(res.notes) + f" Top segment: **{res.kpis['top_segment']}**; Avg est. CLV: **{res.kpis['avg_clv']:,.2f}**.",
        data={"kpis": res.kpis, "rfm_table": res.rfm_table},
        table=res.segment_summary,
        chart_spec={"kind": "bar", "x": "Segment", "y": "Total_Revenue", "title": "Revenue by Customer RFM Segment"},
    )


def tool_executive_insights(df: pd.DataFrame, schema: SemanticSchema, params: dict[str, Any]) -> ToolOutput:
    report = generate_executive_insights(df, schema=schema)
    return ToolOutput(
        tool_name="executive_insights",
        ok=True,
        summary=report.to_markdown(),
        data={"recommendations": report.recommendations, "key_metrics": report.key_metrics},
        table=None,
        chart_spec=None,
    )


TOOL_REGISTRY: dict[str, ToolFn] = {
    "profile_overview": tool_profile_overview,
    "metric_summary": tool_metric_summary,
    "group_comparison": tool_group_comparison,
    "sales_breakdown": tool_sales_breakdown,
    "trend_analysis": tool_trend_analysis,
    "forecast_future": tool_forecast_future,
    "detect_anomalies": tool_detect_anomalies,
    "customer_rfm": tool_customer_rfm,
    "executive_insights": tool_executive_insights,
}

TOOL_DESCRIPTIONS: dict[str, str] = {
    "profile_overview": "Profiles schema, quality score, missing values, duplicates, and correlations.",
    "metric_summary": "Calculates descriptive statistics (sum, mean, median, std, min, max) for a KPI column.",
    "group_comparison": "Ranks and compares a numeric metric across a categorical dimension (top/bottom N).",
    "sales_breakdown": "Runs sales KPI, margin, region/category, and Pareto ABC analytics.",
    "trend_analysis": "Computes trend slope, moving average, volatility, and changepoints over time.",
    "forecast_future": "Generates future time-series forecasts with 95% confidence bands.",
    "detect_anomalies": "Detects statistical/ML anomalies using Isolation Forest, IQR, and Z-score ensemble.",
    "customer_rfm": "Segments customers via RFM scoring, CLV estimates, and churn risk.",
    "executive_insights": "Produces executive findings and prioritized business recommendations.",
}
