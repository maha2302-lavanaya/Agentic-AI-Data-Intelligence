"""Multi-method anomaly detection: Isolation Forest, IQR fences, and Z-score."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


@dataclass
class AnomalyResult:
    method: str
    columns_analyzed: list[str]
    total_rows: int
    anomaly_count: int
    anomaly_pct: float
    annotated_df: pd.DataFrame
    anomalies_df: pd.DataFrame
    summary: str
    severity_breakdown: dict[str, int]


def detect_anomalies(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    method: str = "ensemble",  # isolation_forest | iqr | zscore | ensemble
    contamination: float = 0.05,
    z_threshold: float = 3.0,
) -> AnomalyResult:
    """Detect statistical and multivariate anomalies with human-readable explanations."""
    if columns:
        num_cols = [c for c in columns if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    else:
        num_cols = [
            c
            for c in df.columns
            if pd.api.types.is_numeric_dtype(df[c])
            and not pd.api.types.is_bool_dtype(df[c])
            and not str(c).lower().endswith("_id")
            and str(c).lower() != "id"
        ]

    if not num_cols:
        raise ValueError("No numeric columns available for anomaly detection.")

    work = df.copy().reset_index(drop=True)
    X_raw = work[num_cols].astype(float)
    X_filled = X_raw.copy()
    for c in num_cols:
        med = X_filled[c].median()
        X_filled[c] = X_filled[c].fillna(0.0 if pd.isna(med) else med)

    n = len(work)
    z_scores = pd.DataFrame(index=work.index)
    for c in num_cols:
        std = X_filled[c].std(ddof=0)
        mean = X_filled[c].mean()
        z_scores[c] = (X_filled[c] - mean) / std if std > 1e-9 else 0.0

    # Flags
    iqr_flag = pd.Series(False, index=work.index)
    for c in num_cols:
        q1, q3 = X_filled[c].quantile(0.25), X_filled[c].quantile(0.75)
        iqr = q3 - q1
        if iqr > 0:
            iqr_flag |= (X_filled[c] < q1 - 1.5 * iqr) | (X_filled[c] > q3 + 1.5 * iqr)

    z_flag = z_scores.abs().max(axis=1) >= z_threshold

    if_flag = pd.Series(False, index=work.index)
    if_score = pd.Series(0.0, index=work.index)
    if method in {"isolation_forest", "ensemble"} and n >= 15:
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X_filled)
        iso = IsolationForest(
            contamination=min(max(contamination, 0.01), 0.25),
            random_state=42,
            n_estimators=120,
        )
        preds = iso.fit_predict(Xs)
        if_flag = pd.Series(preds == -1, index=work.index)
        raw_scores = -iso.decision_function(Xs)
        if_score = pd.Series(raw_scores, index=work.index)

    if method == "isolation_forest":
        is_anomaly = if_flag
    elif method == "iqr":
        is_anomaly = iqr_flag
    elif method == "zscore":
        is_anomaly = z_flag
    else:
        # Ensemble: flag if Isolation Forest AND (IQR or Z-score), or extreme Z-score
        votes = if_flag.astype(int) + iqr_flag.astype(int) + z_flag.astype(int)
        is_anomaly = (votes >= 2) | (z_scores.abs().max(axis=1) >= 3.5)

    max_z = z_scores.abs().max(axis=1)
    severity = np.where(
        ~is_anomaly,
        "Normal",
        np.where(max_z >= 4.0, "Critical", np.where(max_z >= 2.8, "High", "Medium")),
    )

    # Reason explanation per row
    reasons: list[str] = []
    for idx in work.index:
        if not is_anomaly.iat[idx]:
            reasons.append("Within expected range")
            continue
        row_z = z_scores.iloc[idx].abs()
        top_col = row_z.idxmax()
        val = z_scores.loc[idx, top_col]
        direction = "above" if val > 0 else "below"
        reasons.append(f"`{top_col}` is {abs(val):.1f}σ {direction} mean")

    work["Is_Anomaly"] = is_anomaly
    work["Anomaly_Score"] = np.round(np.maximum(if_score, max_z / 5.0), 3)
    work["Severity"] = severity
    work["Reason"] = reasons

    anomalies_df = (
        work.loc[work["Is_Anomaly"]]
        .sort_values("Anomaly_Score", ascending=False)
        .reset_index(drop=True)
    )
    anomaly_count = int(is_anomaly.sum())
    anomaly_pct = round(anomaly_count / max(n, 1) * 100.0, 2)

    sev_counts: dict[str, int] = {
        "Critical": int((work["Severity"] == "Critical").sum()),
        "High": int((work["Severity"] == "High").sum()),
        "Medium": int((work["Severity"] == "Medium").sum()),
    }

    summary = (
        f"Analyzed {n:,} record(s) across {len(num_cols)} numeric feature(s) using **{method}**. "
        f"Detected **{anomaly_count:,} anomaly/outlier record(s)** ({anomaly_pct:.2f}%): "
        f"{sev_counts['Critical']} Critical, {sev_counts['High']} High, {sev_counts['Medium']} Medium."
    )

    return AnomalyResult(
        method=method,
        columns_analyzed=num_cols,
        total_rows=n,
        anomaly_count=anomaly_count,
        anomaly_pct=anomaly_pct,
        annotated_df=work,
        anomalies_df=anomalies_df,
        summary=summary,
        severity_breakdown=sev_counts,
    )
