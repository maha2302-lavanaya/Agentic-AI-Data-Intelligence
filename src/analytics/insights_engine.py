"""Automated executive insights & prioritized decision recommendations engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.analytics.anomaly_detection import detect_anomalies
from src.analytics.data_understanding import SemanticSchema, understand_dataset
from src.analytics.profiler import DatasetProfile, profile_dataset
from src.analytics.sales_analytics import run_sales_analytics
from src.analytics.trend_analysis import analyze_business_trend


@dataclass
class InsightItem:
    category: str  # Performance | Trend | Risk | Opportunity | Data Quality | Recommendation
    severity: str  # info | positive | warning | critical
    title: str
    detail: str
    action: str = ""


@dataclass
class ExecutiveInsightsReport:
    headline: str
    insights: list[InsightItem] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    key_metrics: dict[str, Any] = field(default_factory=dict)

    def to_markdown(self) -> str:
        lines = [f"### {self.headline}", ""]
        for item in self.insights:
            lines.append(f"- **[{item.category}] {item.title}**: {item.detail}")
            if item.action:
                lines.append(f"  - *Recommended action:* {item.action}")
        if self.recommendations:
            lines.extend(["", "#### Prioritized Recommendations"])
            for i, rec in enumerate(self.recommendations, 1):
                lines.append(f"{i}. {rec}")
        return "\n".join(lines)


def generate_executive_insights(
    df: pd.DataFrame,
    profile: DatasetProfile | None = None,
    schema: SemanticSchema | None = None,
) -> ExecutiveInsightsReport:
    """Produce grounded, quantitative insights & strategic recommendations."""
    prof = profile or profile_dataset(df)
    sem = schema or understand_dataset(df)

    insights: list[InsightItem] = []
    recommendations: list[str] = []
    key_metrics: dict[str, Any] = {
        "rows": prof.rows,
        "columns": prof.columns,
        "quality_score": prof.quality_score,
        "domain": sem.domain,
    }

    # 1. Data quality insights
    if prof.quality_score >= 90:
        insights.append(
            InsightItem(
                category="Data Quality",
                severity="positive",
                title=f"High data reliability ({prof.quality_score}/100)",
                detail=f"Missing rate is {prof.missing_pct:.1f}% with {prof.duplicate_rows:,} duplicates.",
            )
        )
    else:
        insights.append(
            InsightItem(
                category="Data Quality",
                severity="warning",
                title=f"Data quality requires attention ({prof.quality_score}/100)",
                detail=(
                    f"Detected {prof.missing_cells:,} missing cells ({prof.missing_pct:.1f}%) and "
                    f"{prof.duplicate_rows:,} duplicate rows."
                ),
                action="Run Automated Data Cleaning before training predictive models or presenting KPIs.",
            )
        )
        recommendations.append(
            f"Execute Automated Data Cleaning to resolve {prof.missing_cells:,} missing cells and {prof.duplicate_rows:,} duplicate rows."
        )

    # 2. Primary metric & sales performance insights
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
        key_metrics.update(sales.kpis)
        rev = sales.kpis["total_revenue"]
        insights.append(
            InsightItem(
                category="Performance",
                severity="info",
                title=f"Total {sem.primary_metric_col}: {rev:,.2f}",
                detail=(
                    f"Average per record is {sales.kpis['avg_order_value']:,.2f} across "
                    f"{sales.kpis['transactions']:,} transactions."
                    + (
                        f" Blended profit margin: {sales.kpis['profit_margin_pct']:.1f}%."
                        if sales.kpis["profit_margin_pct"] is not None
                        else ""
                    )
                ),
            )
        )
        if not sales.by_region.empty:
            top_r = sales.by_region.iloc[0]
            low_r = sales.by_region.iloc[-1]
            insights.append(
                InsightItem(
                    category="Opportunity",
                    severity="positive",
                    title=f"Top region `{top_r['Region']}` drives {top_r['Share_%']:.1f}% share",
                    detail=(
                        f"Generated {top_r['Revenue']:,.2f} vs. trailing region `{low_r['Region']}` "
                        f"at {low_r['Revenue']:,.2f} ({low_r['Share_%']:.1f}% share)."
                    ),
                    action=f"Replicate top-performing playbooks from {top_r['Region']} in {low_r['Region']}.",
                )
            )
            recommendations.append(
                f"Prioritize expansion and retention budget in `{top_r['Region']}` while auditing conversion bottlenecks in `{low_r['Region']}`."
            )
        if not sales.pareto_abc.empty:
            a_items = sales.pareto_abc[sales.pareto_abc["ABC_Class"] == "A (Core)"]
            insights.append(
                InsightItem(
                    category="Opportunity",
                    severity="info",
                    title=f"Revenue concentration: {len(a_items)} Class-A item(s) drive ~80% of value",
                    detail=f"Protect supply, pricing, and customer satisfaction for top-tier core items.",
                    action="Ensure buffer capacity and proactive SLA monitoring for Class-A items.",
                )
            )

    # 3. Correlation driver insight
    if prof.top_correlations:
        tc = prof.top_correlations[0]
        if abs(tc["correlation"]) >= 0.4:
            insights.append(
                InsightItem(
                    category="Driver",
                    severity="info",
                    title=f"{tc['strength']} link: `{tc['feature_a']}` ↔ `{tc['feature_b']}`",
                    detail=f"Pearson correlation r = {tc['correlation']:+.3f}.",
                    action="Consider modeling this relationship in Predictive Analytics (AutoML).",
                )
            )

    # 4. Trend analysis insight
    if sem.primary_date_col and sem.primary_metric_col:
        try:
            trend = analyze_business_trend(df, sem.primary_date_col, sem.primary_metric_col, freq="M")
            key_metrics["trend_direction"] = trend.direction
            key_metrics["trend_growth_pct"] = trend.total_growth_pct
            sev = "positive" if trend.direction == "Upward" else ("warning" if trend.direction == "Downward" else "info")
            insights.append(
                InsightItem(
                    category="Trend",
                    severity=sev,
                    title=f"{trend.direction} trajectory ({trend.total_growth_pct:+.1f}% overall)",
                    detail=f"Slope: {trend.slope_per_period:+,.2f}/month; volatility CV={trend.volatility_cv_pct:.1f}%.",
                    action=(
                        "Prepare capacity & inventory plans to sustain growth."
                        if trend.direction == "Upward"
                        else "Investigate root causes behind stagnation or decline immediately."
                    ),
                )
            )
            if trend.changepoints:
                insights.append(
                    InsightItem(
                        category="Risk",
                        severity="warning",
                        title=f"{len(trend.changepoints)} abrupt shift(s) detected in timeline",
                        detail=f"Notable inflection(s): {', '.join(trend.changepoints[:3])}.",
                    )
                )
        except Exception:
            pass

    # 5. Anomaly risk insight
    if prof.numeric_cols and len(df) >= 15:
        try:
            anom = detect_anomalies(df, method="ensemble")
            key_metrics["anomaly_count"] = anom.anomaly_count
            if anom.anomaly_count > 0:
                crit = anom.severity_breakdown.get("Critical", 0)
                insights.append(
                    InsightItem(
                        category="Risk",
                        severity="critical" if crit > 0 else "warning",
                        title=f"{anom.anomaly_count:,} anomalous record(s) flagged ({anom.anomaly_pct:.1f}%)",
                        detail=(
                            f"Severity split — Critical: {crit}, High: {anom.severity_breakdown.get('High', 0)}, "
                            f"Medium: {anom.severity_breakdown.get('Medium', 0)}."
                        ),
                        action="Audit Critical anomalies for billing errors, fraud, stockouts, or exceptional bulk wins.",
                    )
                )
                recommendations.append(
                    f"Investigate the {anom.anomaly_count:,} flagged anomalies (especially {crit} Critical cases) in the Anomaly Detection module."
                )
        except Exception:
            pass

    if not recommendations:
        recommendations.append("Use the Agentic AI Assistant to run targeted segment, trend, and forecasting deep-dives.")
        recommendations.append("Schedule recurring PDF/Excel executive briefings for key stakeholders.")

    headline = f"Executive Intelligence Brief — {sem.domain} ({prof.rows:,} records)"
    return ExecutiveInsightsReport(
        headline=headline,
        insights=insights,
        recommendations=recommendations[:5],
        key_metrics=key_metrics,
    )
