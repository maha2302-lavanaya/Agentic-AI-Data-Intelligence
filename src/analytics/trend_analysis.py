"""Business trend analysis: slopes, velocity, moving averages, and changepoints."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class TrendResult:
    date_col: str
    metric_col: str
    direction: str
    slope_per_period: float
    total_growth_pct: float
    cagr_equiv_pct: float
    volatility_cv_pct: float
    trend_df: pd.DataFrame
    peak_period: str
    trough_period: str
    changepoints: list[str] = field(default_factory=list)
    summary: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)


def analyze_business_trend(
    df: pd.DataFrame,
    date_col: str,
    metric_col: str,
    freq: str = "M",
) -> TrendResult:
    work = df[[date_col, metric_col]].copy()
    work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
    work[metric_col] = pd.to_numeric(work[metric_col], errors="coerce")
    work = work.dropna().sort_values(date_col)
    if len(work) < 4:
        raise ValueError("Need at least 4 valid dated records for trend analysis.")

    freq_alias = "ME" if freq.upper().startswith("M") else ("W" if freq.upper().startswith("W") else "D")
    try:
        agg = work.set_index(date_col)[metric_col].resample(freq_alias).sum().reset_index()
    except Exception:
        agg = work.set_index(date_col)[metric_col].resample("M" if freq.upper().startswith("M") else "D").sum().reset_index()
    agg.columns = ["Period", "Value"]
    agg = agg.sort_values("Period").reset_index(drop=True)

    y = agg["Value"].to_numpy(dtype=float)
    x = np.arange(len(y), dtype=float)
    slope, intercept = np.polyfit(x, y, 1) if len(y) >= 2 else (0.0, float(y[0]))

    agg["Trend_Line"] = np.round(slope * x + intercept, 2)
    agg["MA_3"] = agg["Value"].rolling(3, min_periods=1).mean().round(2)
    agg["Pct_Change"] = agg["Value"].pct_change().mul(100.0).round(2)

    mean_y = float(np.mean(y))
    std_y = float(np.std(y))
    cv_pct = (std_y / max(abs(mean_y), 1e-9)) * 100.0

    rel_slope = slope / max(abs(mean_y), 1e-9)
    if rel_slope > 0.015:
        direction = "Upward"
    elif rel_slope < -0.015:
        direction = "Downward"
    else:
        direction = "Stable"

    first_val = float(y[0]) if abs(y[0]) > 1e-9 else float(np.mean(y[: min(2, len(y))]))
    last_val = float(y[-1])
    total_growth_pct = ((last_val - first_val) / max(abs(first_val), 1e-9)) * 100.0

    periods_per_year = 12 if freq.upper().startswith("M") else (52 if freq.upper().startswith("W") else 365)
    years = max((len(y) - 1) / periods_per_year, 1 / 12)
    if first_val > 0 and last_val > 0:
        cagr_equiv = ((last_val / first_val) ** (1.0 / years) - 1.0) * 100.0
    else:
        cagr_equiv = 0.0

    # Detect sharp step changepoints (>1.8x std in period-over-period delta)
    deltas = np.diff(y)
    changepoints: list[str] = []
    if len(deltas) >= 3:
        d_std = np.std(deltas)
        d_mean = np.mean(deltas)
        if d_std > 1e-9:
            for i, d in enumerate(deltas):
                if abs(d - d_mean) > 1.8 * d_std:
                    dt_str = agg["Period"].iloc[i + 1].strftime("%Y-%m-%d")
                    tag = "Spike" if d > d_mean else "Drop"
                    changepoints.append(f"{dt_str} ({tag}: {d:+,.0f})")

    peak_idx = int(np.argmax(y))
    trough_idx = int(np.argmin(y))
    peak_period = f"{agg['Period'].iloc[peak_idx].strftime('%Y-%m-%d')} ({y[peak_idx]:,.2f})"
    trough_period = f"{agg['Period'].iloc[trough_idx].strftime('%Y-%m-%d')} ({y[trough_idx]:,.2f})"

    summary = (
        f"`{metric_col}` exhibits a **{direction}** trend ({slope:+,.2f} per {freq.upper()} period, "
        f"{total_growth_pct:+.1f}% overall change). Volatility (CV): {cv_pct:.1f}%. "
        f"Peak: {peak_period}; Trough: {trough_period}."
    )

    return TrendResult(
        date_col=date_col,
        metric_col=metric_col,
        direction=direction,
        slope_per_period=round(float(slope), 2),
        total_growth_pct=round(float(total_growth_pct), 2),
        cagr_equiv_pct=round(float(cagr_equiv), 2),
        volatility_cv_pct=round(float(cv_pct), 2),
        trend_df=agg,
        peak_period=peak_period,
        trough_period=trough_period,
        changepoints=changepoints[:6],
        summary=summary,
        metrics={
            "direction": direction,
            "slope": round(float(slope), 2),
            "total_growth_pct": round(float(total_growth_pct), 2),
            "volatility_cv_pct": round(float(cv_pct), 2),
            "mean": round(mean_y, 2),
            "peak": peak_period,
            "trough": trough_period,
        },
    )
