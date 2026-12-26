"""Sales & revenue analytics: KPIs, growth rates, Pareto ABC, top performers, seasonality."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class SalesAnalysisResult:
    kpis: dict[str, Any]
    monthly_trend: pd.DataFrame
    by_category: pd.DataFrame
    by_region: pd.DataFrame
    top_products: pd.DataFrame
    pareto_abc: pd.DataFrame
    weekday_pattern: pd.DataFrame
    notes: list[str] = field(default_factory=list)


def run_sales_analytics(
    df: pd.DataFrame,
    metric_col: str,
    date_col: str | None = None,
    profit_col: str | None = None,
    qty_col: str | None = None,
    category_col: str | None = None,
    region_col: str | None = None,
    product_col: str | None = None,
) -> SalesAnalysisResult:
    work = df.copy()
    work[metric_col] = pd.to_numeric(work[metric_col], errors="coerce").fillna(0.0)

    total_revenue = float(work[metric_col].sum())
    avg_order = float(work[metric_col].mean()) if len(work) else 0.0
    median_order = float(work[metric_col].median()) if len(work) else 0.0
    tx_count = int(len(work))

    total_profit = None
    profit_margin = None
    if profit_col and profit_col in work.columns:
        work[profit_col] = pd.to_numeric(work[profit_col], errors="coerce").fillna(0.0)
        total_profit = float(work[profit_col].sum())
        profit_margin = (total_profit / total_revenue * 100.0) if total_revenue else 0.0

    total_units = None
    if qty_col and qty_col in work.columns:
        work[qty_col] = pd.to_numeric(work[qty_col], errors="coerce").fillna(0.0)
        total_units = float(work[qty_col].sum())

    # Time series monthly aggregation & MoM growth
    monthly = pd.DataFrame()
    weekday_pattern = pd.DataFrame()
    mom_growth = None
    notes: list[str] = []

    if date_col and date_col in work.columns:
        dts = pd.to_datetime(work[date_col], errors="coerce")
        valid = work.loc[dts.notna()].copy()
        valid["_dt"] = dts.loc[dts.notna()]
        if not valid.empty:
            valid["_month"] = valid["_dt"].dt.to_period("M").dt.to_timestamp()
            agg_dict: dict[str, str] = {metric_col: "sum"}
            if profit_col and profit_col in valid.columns:
                agg_dict[profit_col] = "sum"
            if qty_col and qty_col in valid.columns:
                agg_dict[qty_col] = "sum"
            monthly = valid.groupby("_month", as_index=False).agg(agg_dict).sort_values("_month")
            monthly = monthly.rename(columns={"_month": "Period", metric_col: "Revenue"})
            if profit_col and profit_col in monthly.columns:
                monthly = monthly.rename(columns={profit_col: "Profit"})
            monthly["MoM_Growth_%"] = monthly["Revenue"].pct_change().mul(100.0).round(2)
            monthly["Rolling_3M"] = monthly["Revenue"].rolling(3, min_periods=1).mean().round(2)
            if len(monthly) >= 2 and pd.notna(monthly["MoM_Growth_%"].iloc[-1]):
                mom_growth = float(monthly["MoM_Growth_%"].iloc[-1])

            valid["_weekday"] = valid["_dt"].dt.day_name()
            order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            wd = valid.groupby("_weekday", as_index=False)[metric_col].sum()
            wd["_ord"] = wd["_weekday"].map({d: i for i, d in enumerate(order)})
            weekday_pattern = wd.sort_values("_ord").drop(columns=["_ord"]).rename(
                columns={"_weekday": "Weekday", metric_col: "Revenue"}
            )

    def _grouped(col: str | None, label: str, top_n: int = 12) -> pd.DataFrame:
        if not col or col not in work.columns:
            return pd.DataFrame()
        agg_cols = {metric_col: "sum"}
        if profit_col and profit_col in work.columns:
            agg_cols[profit_col] = "sum"
        g = work.groupby(col, dropna=False, as_index=False).agg(agg_cols)
        g[col] = g[col].astype(str)
        g = g.sort_values(metric_col, ascending=False).head(top_n).reset_index(drop=True)
        g["Share_%"] = (g[metric_col] / max(total_revenue, 1e-9) * 100.0).round(2)
        rename_map = {col: label, metric_col: "Revenue"}
        if profit_col and profit_col in g.columns:
            rename_map[profit_col] = "Profit"
        return g.rename(columns=rename_map)

    by_category = _grouped(category_col, "Category")
    by_region = _grouped(region_col, "Region")
    top_products = _grouped(product_col, "Product", top_n=15)

    # Pareto ABC classification on product (or category fallback)
    pareto_col = product_col if (product_col and product_col in work.columns) else category_col
    pareto_df = pd.DataFrame()
    if pareto_col and pareto_col in work.columns:
        p = work.groupby(pareto_col, as_index=False)[metric_col].sum().sort_values(metric_col, ascending=False)
        p[pareto_col] = p[pareto_col].astype(str)
        p["Share_%"] = p[metric_col] / max(p[metric_col].sum(), 1e-9) * 100.0
        p["Cumulative_%"] = p["Share_%"].cumsum().round(2)
        p["ABC_Class"] = np.where(
            p["Cumulative_%"] <= 80.0, "A (Core)", np.where(p["Cumulative_%"] <= 95.0, "B (Growth)", "C (Long Tail)")
        )
        pareto_df = p.rename(columns={pareto_col: "Item", metric_col: "Revenue"}).head(25).reset_index(drop=True)
        a_count = int((p["ABC_Class"] == "A (Core)").sum())
        notes.append(f"Pareto ABC: {a_count} top item(s) drive ~80% of total {metric_col}.")

    if not by_region.empty:
        notes.append(
            f"Leading region: {by_region.iloc[0]['Region']} ({by_region.iloc[0]['Share_%']:.1f}% share)."
        )
    if not by_category.empty:
        notes.append(
            f"Leading category: {by_category.iloc[0]['Category']} ({by_category.iloc[0]['Share_%']:.1f}% share)."
        )
    if mom_growth is not None:
        direction = "grew" if mom_growth >= 0 else "declined"
        notes.append(f"Latest month {direction} {abs(mom_growth):.1f}% MoM.")

    kpis = {
        "total_revenue": round(total_revenue, 2),
        "avg_order_value": round(avg_order, 2),
        "median_order_value": round(median_order, 2),
        "transactions": tx_count,
        "total_profit": round(total_profit, 2) if total_profit is not None else None,
        "profit_margin_pct": round(profit_margin, 2) if profit_margin is not None else None,
        "total_units": round(total_units, 2) if total_units is not None else None,
        "mom_growth_pct": round(mom_growth, 2) if mom_growth is not None else None,
    }

    return SalesAnalysisResult(
        kpis=kpis,
        monthly_trend=monthly,
        by_category=by_category,
        by_region=by_region,
        top_products=top_products,
        pareto_abc=pareto_df,
        weekday_pattern=weekday_pattern,
        notes=notes,
    )
