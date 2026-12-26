"""Comprehensive dataset profiling engine with data quality scoring."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class DatasetProfile:
    rows: int
    columns: int
    memory_mb: float
    missing_cells: int
    missing_pct: float
    duplicate_rows: int
    duplicate_pct: float
    numeric_cols: list[str]
    categorical_cols: list[str]
    datetime_cols: list[str]
    boolean_cols: list[str]
    constant_cols: list[str]
    high_cardinality_cols: list[str]
    quality_score: float
    quality_grade: str
    column_summary: pd.DataFrame
    numeric_stats: pd.DataFrame
    correlation_matrix: pd.DataFrame
    top_correlations: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _grade(score: float) -> str:
    if score >= 90:
        return "A (Enterprise Ready)"
    if score >= 80:
        return "B (Good)"
    if score >= 65:
        return "C (Needs Review)"
    if score >= 50:
        return "D (Poor Quality)"
    return "F (Critical Issues)"


def profile_dataset(df: pd.DataFrame) -> DatasetProfile:
    rows, cols = df.shape
    total_cells = max(rows * cols, 1)
    missing_cells = int(df.isna().sum().sum())
    missing_pct = round(missing_cells / total_cells * 100, 2)
    duplicate_rows = int(df.duplicated().sum()) if rows > 0 else 0
    duplicate_pct = round(duplicate_rows / max(rows, 1) * 100, 2)
    memory_mb = round(float(df.memory_usage(deep=True).sum()) / (1024 * 1024), 3)

    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    datetime_cols: list[str] = []
    boolean_cols: list[str] = []
    constant_cols: list[str] = []
    high_cardinality_cols: list[str] = []
    warnings: list[str] = []

    col_rows: list[dict[str, Any]] = []
    outlier_penalty = 0.0

    for col in df.columns:
        s = df[col]
        nulls = int(s.isna().sum())
        null_pct = round(nulls / max(rows, 1) * 100, 2)
        nunique = int(s.nunique(dropna=True))

        if pd.api.types.is_bool_dtype(s):
            kind = "boolean"
            boolean_cols.append(col)
        elif pd.api.types.is_datetime64_any_dtype(s):
            kind = "datetime"
            datetime_cols.append(col)
        elif pd.api.types.is_numeric_dtype(s):
            kind = "numeric"
            numeric_cols.append(col)
        else:
            kind = "categorical"
            categorical_cols.append(col)

        if nunique <= 1 and rows > 1:
            constant_cols.append(col)
        if kind == "categorical" and nunique > max(50, int(rows * 0.5)) and rows > 20:
            high_cardinality_cols.append(col)

        sample_vals = s.dropna().head(3).astype(str).tolist()
        outlier_cnt = 0
        if kind == "numeric" and s.dropna().shape[0] >= 10:
            clean = s.dropna().astype(float)
            q1, q3 = clean.quantile(0.25), clean.quantile(0.75)
            iqr = q3 - q1
            if iqr > 0:
                outlier_cnt = int(((clean < q1 - 1.5 * iqr) | (clean > q3 + 1.5 * iqr)).sum())
                outlier_penalty += min(outlier_cnt / max(rows, 1) * 10, 2.0)

        col_rows.append(
            {
                "Column": col,
                "Type": kind,
                "Dtype": str(s.dtype),
                "Non-Null": rows - nulls,
                "Missing": nulls,
                "Missing %": null_pct,
                "Unique": nunique,
                "Outliers (IQR)": outlier_cnt,
                "Sample Values": ", ".join(v[:24] for v in sample_vals),
            }
        )

    column_summary = pd.DataFrame(col_rows)

    # Numeric statistics table
    if numeric_cols:
        num_df = df[numeric_cols].astype(float)
        stats_rows: list[dict[str, Any]] = []
        for col in numeric_cols:
            ser = num_df[col].dropna()
            if len(ser) == 0:
                continue
            stats_rows.append(
                {
                    "Column": col,
                    "Mean": round(float(ser.mean()), 3),
                    "Std": round(float(ser.std(ddof=1)) if len(ser) > 1 else 0.0, 3),
                    "Min": round(float(ser.min()), 3),
                    "Q25": round(float(ser.quantile(0.25)), 3),
                    "Median": round(float(ser.median()), 3),
                    "Q75": round(float(ser.quantile(0.75)), 3),
                    "Max": round(float(ser.max()), 3),
                    "Skewness": round(float(ser.skew()) if len(ser) > 2 else 0.0, 3),
                }
            )
        numeric_stats = pd.DataFrame(stats_rows)
    else:
        numeric_stats = pd.DataFrame()

    # Correlations
    top_correlations: list[dict[str, Any]] = []
    if len(numeric_cols) >= 2:
        corr = df[numeric_cols].astype(float).corr(numeric_only=True).round(3)
        pairs: list[tuple[str, str, float]] = []
        cols_list = list(corr.columns)
        for i in range(len(cols_list)):
            for j in range(i + 1, len(cols_list)):
                val = corr.iloc[i, j]
                if pd.notna(val):
                    pairs.append((cols_list[i], cols_list[j], float(val)))
        pairs.sort(key=lambda t: abs(t[2]), reverse=True)
        for a, b, r in pairs[:8]:
            strength = "Strong" if abs(r) >= 0.7 else ("Moderate" if abs(r) >= 0.4 else "Weak")
            direction = "Positive" if r >= 0 else "Negative"
            top_correlations.append(
                {"feature_a": a, "feature_b": b, "correlation": round(r, 3), "strength": f"{strength} {direction}"}
            )
    else:
        corr = pd.DataFrame()

    # Quality score computation (0-100)
    score = 100.0
    score -= min(missing_pct * 1.4, 40.0)
    score -= min(duplicate_pct * 1.2, 25.0)
    score -= min(len(constant_cols) * 4.0, 12.0)
    score -= min(outlier_penalty, 15.0)
    quality_score = round(max(0.0, min(100.0, score)), 1)

    if missing_pct > 5:
        warnings.append(f"High missing value ratio ({missing_pct:.1f}%). Run Automated Cleaning.")
    if duplicate_rows > 0:
        warnings.append(f"Detected {duplicate_rows:,} duplicate rows ({duplicate_pct:.1f}%).")
    if constant_cols:
        warnings.append(f"Constant/low-variance columns detected: {', '.join(constant_cols[:4])}.")
    if high_cardinality_cols:
        warnings.append(f"High-cardinality text columns (likely IDs): {', '.join(high_cardinality_cols[:4])}.")

    return DatasetProfile(
        rows=rows,
        columns=cols,
        memory_mb=memory_mb,
        missing_cells=missing_cells,
        missing_pct=missing_pct,
        duplicate_rows=duplicate_rows,
        duplicate_pct=duplicate_pct,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        datetime_cols=datetime_cols,
        boolean_cols=boolean_cols,
        constant_cols=constant_cols,
        high_cardinality_cols=high_cardinality_cols,
        quality_score=quality_score,
        quality_grade=_grade(quality_score),
        column_summary=column_summary,
        numeric_stats=numeric_stats,
        correlation_matrix=corr,
        top_correlations=top_correlations,
        warnings=warnings,
    )
