"""Customer intelligence: RFM segmentation, CLV estimation, and churn risk scoring."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class CustomerIntelligenceResult:
    kpis: dict[str, Any]
    rfm_table: pd.DataFrame
    segment_summary: pd.DataFrame
    churn_summary: pd.DataFrame
    notes: list[str] = field(default_factory=list)


def _safe_qcut_score(series: pd.Series, q: int = 5, reverse: bool = False) -> pd.Series:
    """Rank-based quantile scoring resilient to ties and small datasets."""
    if series.nunique(dropna=True) <= 1:
        return pd.Series(3, index=series.index, dtype=int)
    ranks = series.rank(method="first")
    try:
        bins = pd.qcut(ranks, q=min(q, int(series.nunique())), duplicates="drop")
        codes = bins.cat.codes + 1
        max_code = max(int(codes.max()), 1)
        if reverse:
            codes = (max_code + 1) - codes
        # Scale to 1..5
        scaled = np.ceil(codes / max_code * 5).clip(1, 5).astype(int)
        return pd.Series(scaled, index=series.index, dtype=int)
    except Exception:
        return pd.Series(3, index=series.index, dtype=int)


def _assign_segment(row: pd.Series) -> str:
    r, f, m = int(row["R_Score"]), int(row["F_Score"]), int(row["M_Score"])
    if r >= 4 and f >= 4 and m >= 4:
        return "Champions"
    if r >= 3 and f >= 3:
        return "Loyal Customers"
    if r >= 4 and f <= 2:
        return "New / Promising"
    if r <= 2 and f >= 3:
        return "At Risk"
    if r == 1 and f <= 2:
        return "Lost / Dormant"
    return "Need Attention"


def run_customer_intelligence(
    df: pd.DataFrame,
    customer_col: str,
    metric_col: str | None = None,
    date_col: str | None = None,
    churn_col: str | None = None,
) -> CustomerIntelligenceResult:
    work = df.copy()
    work[customer_col] = work[customer_col].astype(str)

    if metric_col and metric_col in work.columns:
        work["_val"] = pd.to_numeric(work[metric_col], errors="coerce").fillna(0.0)
    else:
        work["_val"] = 1.0

    has_dates = False
    if date_col and date_col in work.columns:
        parsed = pd.to_datetime(work[date_col], errors="coerce")
        if parsed.notna().sum() > 0:
            work["_dt"] = parsed
            has_dates = True

    if has_dates:
        ref_date = work["_dt"].max() + pd.Timedelta(days=1)
        rfm = work.groupby(customer_col, as_index=False).agg(
            Last_Purchase=("_dt", "max"),
            Frequency=("_val", "count"),
            Monetary=("_val", "sum"),
        )
        rfm["Recency_Days"] = (ref_date - rfm["Last_Purchase"]).dt.days.fillna(0).astype(int)
    else:
        rfm = work.groupby(customer_col, as_index=False).agg(
            Frequency=("_val", "count"),
            Monetary=("_val", "sum"),
        )
        # If dataset has a tenure or recency-like numeric column, use it
        rec_candidates = [c for c in work.columns if "recency" in c.lower() or "days_since" in c.lower()]
        if rec_candidates:
            rc = rec_candidates[0]
            rec_map = work.groupby(customer_col)[rc].apply(lambda s: pd.to_numeric(s, errors="coerce").min())
            rfm["Recency_Days"] = rfm[customer_col].map(rec_map).fillna(30).astype(int)
        else:
            rfm["Recency_Days"] = 30

    rfm["Monetary"] = rfm["Monetary"].round(2)
    rfm["Avg_Spend"] = (rfm["Monetary"] / rfm["Frequency"].clip(lower=1)).round(2)

    rfm["R_Score"] = _safe_qcut_score(rfm["Recency_Days"], reverse=True)
    rfm["F_Score"] = _safe_qcut_score(rfm["Frequency"], reverse=False)
    rfm["M_Score"] = _safe_qcut_score(rfm["Monetary"], reverse=False)
    rfm["RFM_Score"] = rfm["R_Score"] + rfm["F_Score"] + rfm["M_Score"]
    rfm["Segment"] = rfm.apply(_assign_segment, axis=1)

    # Heuristic 12-month CLV estimate & churn risk probability
    rfm["Est_CLV"] = (rfm["Avg_Spend"] * np.maximum(rfm["Frequency"], 1) * (1.0 + 0.12 * (rfm["R_Score"] - 1))).round(2)
    base_risk = (6 - rfm["R_Score"]) / 5.0 * 0.6 + (6 - rfm["F_Score"]) / 5.0 * 0.4
    rfm["Churn_Risk_%"] = (base_risk * 100.0).round(1)

    churn_summary = pd.DataFrame()
    observed_churn_rate = None
    if churn_col and churn_col in work.columns:
        churn_raw = work[churn_col].astype(str).str.strip().str.lower()
        churn_vals = churn_raw.value_counts(dropna=False).reset_index()
        churn_vals.columns = ["Status", "Count"]
        churn_vals["Share_%"] = (churn_vals["Count"] / max(len(work), 1) * 100.0).round(2)
        churn_summary = churn_vals
        pos_mask = churn_raw.isin({"1", "yes", "true", "churned", "cancelled", "canceled", "inactive", "left"})
        if pos_mask.any():
            observed_churn_rate = round(float(pos_mask.mean() * 100.0), 2)

    seg_summary = (
        rfm.groupby("Segment", as_index=False)
        .agg(
            Customers=(customer_col, "count"),
            Total_Revenue=("Monetary", "sum"),
            Avg_CLV=("Est_CLV", "mean"),
            Avg_Churn_Risk=("Churn_Risk_%", "mean"),
            Avg_Recency_Days=("Recency_Days", "mean"),
        )
        .sort_values("Total_Revenue", ascending=False)
        .reset_index(drop=True)
    )
    seg_summary["Customer_Share_%"] = (seg_summary["Customers"] / max(len(rfm), 1) * 100.0).round(1)
    seg_summary["Revenue_Share_%"] = (
        seg_summary["Total_Revenue"] / max(float(rfm["Monetary"].sum()), 1e-9) * 100.0
    ).round(1)
    for col in ("Total_Revenue", "Avg_CLV", "Avg_Churn_Risk", "Avg_Recency_Days"):
        seg_summary[col] = seg_summary[col].round(2)

    unique_customers = int(len(rfm))
    repeat_rate = round(float((rfm["Frequency"] > 1).mean() * 100.0), 1)
    at_risk_count = int(rfm["Segment"].isin(["At Risk", "Lost / Dormant"]).sum())

    notes = [
        f"Segmented {unique_customers:,} unique customers into {len(seg_summary)} RFM cohorts.",
        f"{at_risk_count:,} customer(s) ({at_risk_count/max(unique_customers,1)*100:.1f}%) are At Risk or Lost/Dormant.",
    ]
    if observed_churn_rate is not None:
        notes.append(f"Observed churn rate from `{churn_col}`: {observed_churn_rate:.1f}%.")

    kpis = {
        "unique_customers": unique_customers,
        "repeat_customer_pct": repeat_rate,
        "avg_clv": round(float(rfm["Est_CLV"].mean()), 2),
        "total_revenue": round(float(rfm["Monetary"].sum()), 2),
        "at_risk_customers": at_risk_count,
        "observed_churn_pct": observed_churn_rate,
        "top_segment": str(seg_summary.iloc[0]["Segment"]) if not seg_summary.empty else "N/A",
    }

    rfm_display = rfm.sort_values("Monetary", ascending=False).reset_index(drop=True)
    return CustomerIntelligenceResult(
        kpis=kpis,
        rfm_table=rfm_display,
        segment_summary=seg_summary,
        churn_summary=churn_summary,
        notes=notes,
    )
