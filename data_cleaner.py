"""Automated data cleaning engine with configurable rules and audit trail."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.analytics.data_loader import is_text_series


@dataclass
class CleaningOptions:
    drop_duplicates: bool = True
    strip_whitespace: bool = True
    standardize_column_names: bool = False
    drop_empty_columns_threshold: float = 0.90
    numeric_impute_strategy: str = "median"  # median | mean | zero | drop
    categorical_impute_strategy: str = "mode"  # mode | unknown | drop
    parse_numeric_strings: bool = True
    parse_dates: bool = True
    cap_outliers_iqr: bool = False
    iqr_factor: float = 1.5
    normalize_case: str = "none"  # none | title | lower


@dataclass
class CleaningResult:
    cleaned_df: pd.DataFrame
    rows_before: int
    rows_after: int
    cols_before: int
    cols_after: int
    duplicates_removed: int
    missing_before: int
    missing_after: int
    cells_imputed: int
    outliers_capped: int
    columns_dropped: list[str] = field(default_factory=list)
    type_conversions: list[str] = field(default_factory=list)
    actions: list[str] = field(default_factory=list)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "rows_before": self.rows_before,
            "rows_after": self.rows_after,
            "cols_before": self.cols_before,
            "cols_after": self.cols_after,
            "duplicates_removed": self.duplicates_removed,
            "missing_before": self.missing_before,
            "missing_after": self.missing_after,
            "cells_imputed": self.cells_imputed,
            "outliers_capped": self.outliers_capped,
            "columns_dropped": self.columns_dropped,
            "type_conversions": self.type_conversions,
            "actions": self.actions,
        }


CURRENCY_PATTERN = re.compile(r"^\s*[\$€£₹]?\s*-?\d{1,3}(?:,\d{3})*(?:\.\d+)?\s*%?\s*$")
MISSING_TOKENS = {"", "na", "n/a", "null", "none", "nan", "missing", "-", "--", "?"}


def clean_dataset(df: pd.DataFrame, options: CleaningOptions | None = None) -> CleaningResult:
    """Run a deterministic, auditable automated data cleaning pipeline."""
    opts = options or CleaningOptions()
    work = df.copy()

    rows_before, cols_before = work.shape
    missing_before = int(work.isna().sum().sum())
    actions: list[str] = []
    type_conversions: list[str] = []
    columns_dropped: list[str] = []
    duplicates_removed = 0
    outliers_capped = 0

    # 1. Standardize column names if requested
    if opts.standardize_column_names:
        renamed: dict[str, str] = {}
        seen: set[str] = set()
        for col in work.columns:
            c = re.sub(r"[^a-zA-Z0-9]+", "_", str(col).strip().lower()).strip("_") or "column"
            cand = c
            idx = 1
            while cand in seen:
                cand = f"{c}_{idx}"
                idx += 1
            seen.add(cand)
            renamed[col] = cand
        work = work.rename(columns=renamed)
        actions.append("Standardized column names to snake_case.")

    # 2. Trim whitespace & convert sentinel missing strings to NaN
    if opts.strip_whitespace:
        for col in work.columns:
            if is_text_series(work[col]) and not isinstance(work[col].dtype, pd.CategoricalDtype):
                cleaned_col = work[col].map(lambda x: x.strip() if isinstance(x, str) else x)
                cleaned_col = cleaned_col.map(
                    lambda x: np.nan if (isinstance(x, str) and x.lower() in MISSING_TOKENS) else x
                )
                work[col] = cleaned_col
        actions.append("Trimmed whitespace and normalized sentinel missing tokens (NA/null/none/'-').")

    # 3. Parse currency/comma-formatted numeric strings
    if opts.parse_numeric_strings:
        for col in work.columns:
            if is_text_series(work[col]) and not isinstance(work[col].dtype, pd.CategoricalDtype):
                non_null = work[col].dropna()
                if len(non_null) < 3:
                    continue
                sample = non_null.astype(str).head(100)
                match_ratio = sample.map(lambda s: bool(CURRENCY_PATTERN.match(s))).mean()
                if match_ratio >= 0.85:
                    stripped = (
                        work[col]
                        .astype("string")
                        .str.replace(r"[\$€£₹,%\s]", "", regex=True)
                    )
                    work[col] = pd.to_numeric(stripped, errors="coerce")
                    type_conversions.append(f"{col}: text → numeric")
                    actions.append(f"Parsed formatted numeric column '{col}'.")

    # 4. Parse date-like columns
    if opts.parse_dates:
        for col in work.columns:
            if is_text_series(work[col]) and not isinstance(work[col].dtype, pd.CategoricalDtype):
                col_lower = str(col).lower()
                if any(tok in col_lower for tok in ("date", "time", "created", "updated", "timestamp", "dob")):
                    parsed = pd.to_datetime(work[col], errors="coerce", format="mixed")
                    non_null_orig = int(work[col].notna().sum())
                    if non_null_orig > 0 and parsed.notna().sum() / non_null_orig >= 0.70:
                        work[col] = parsed
                        type_conversions.append(f"{col}: text → datetime")
                        actions.append(f"Parsed datetime column '{col}'.")

    # 5. Drop mostly empty columns
    empty_ratio = work.isna().mean()
    high_missing = [
        str(col) for col, ratio in empty_ratio.items() if ratio >= opts.drop_empty_columns_threshold
    ]
    if high_missing:
        work = work.drop(columns=high_missing)
        columns_dropped.extend(high_missing)
        actions.append(
            f"Dropped {len(high_missing)} column(s) with ≥{opts.drop_empty_columns_threshold*100:.0f}% missing values."
        )

    # 6. Remove exact duplicate rows
    if opts.drop_duplicates:
        before_dedup = len(work)
        work = work.drop_duplicates().reset_index(drop=True)
        duplicates_removed = before_dedup - len(work)
        if duplicates_removed:
            actions.append(f"Removed {duplicates_removed:,} exact duplicate row(s).")

    # 7. Normalize text casing (optional)
    if opts.normalize_case in {"title", "lower"}:
        for col in work.columns:
            if is_text_series(work[col]) and not isinstance(work[col].dtype, pd.CategoricalDtype):
                if opts.normalize_case == "title":
                    work[col] = work[col].map(lambda x: x.title() if isinstance(x, str) else x)
                else:
                    work[col] = work[col].map(lambda x: x.lower() if isinstance(x, str) else x)
        actions.append(f"Applied {opts.normalize_case} casing to text columns.")

    # 8. Impute missing values
    cells_imputed = 0
    drop_rows_cols: list[str] = []
    for col in work.columns:
        null_count = int(work[col].isna().sum())
        if null_count == 0:
            continue
        if pd.api.types.is_numeric_dtype(work[col]) and not pd.api.types.is_bool_dtype(work[col]):
            if opts.numeric_impute_strategy == "median":
                fill_val = work[col].median()
                if pd.notna(fill_val):
                    work[col] = work[col].fillna(fill_val)
                    cells_imputed += null_count
            elif opts.numeric_impute_strategy == "mean":
                fill_val = work[col].mean()
                if pd.notna(fill_val):
                    work[col] = work[col].fillna(fill_val)
                    cells_imputed += null_count
            elif opts.numeric_impute_strategy == "zero":
                work[col] = work[col].fillna(0)
                cells_imputed += null_count
            elif opts.numeric_impute_strategy == "drop":
                drop_rows_cols.append(col)
        elif pd.api.types.is_datetime64_any_dtype(work[col]):
            # Do not fabricate dates; keep NaT or drop when explicitly requested
            continue
        else:
            if opts.categorical_impute_strategy == "mode":
                modes = work[col].mode(dropna=True)
                fill_val = modes.iloc[0] if len(modes) > 0 else "Unknown"
                work[col] = work[col].fillna(fill_val)
                cells_imputed += null_count
            elif opts.categorical_impute_strategy == "unknown":
                work[col] = work[col].fillna("Unknown")
                cells_imputed += null_count
            elif opts.categorical_impute_strategy == "drop":
                drop_rows_cols.append(col)

    if drop_rows_cols:
        before_drop = len(work)
        work = work.dropna(subset=drop_rows_cols).reset_index(drop=True)
        actions.append(f"Dropped {before_drop - len(work):,} row(s) with missing values.")
    if cells_imputed:
        actions.append(
            f"Imputed {cells_imputed:,} missing cell(s) "
            f"(numeric={opts.numeric_impute_strategy}, categorical={opts.categorical_impute_strategy})."
        )

    # 9. Cap extreme outliers using IQR Winsorization (optional)
    if opts.cap_outliers_iqr:
        for col in work.select_dtypes(include=[np.number]).columns:
            series = work[col].dropna()
            if len(series) < 10 or series.nunique() <= 5:
                continue
            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1
            if iqr <= 0:
                continue
            lower = q1 - opts.iqr_factor * iqr
            upper = q3 + opts.iqr_factor * iqr
            mask_low = work[col] < lower
            mask_high = work[col] > upper
            cnt = int(mask_low.sum() + mask_high.sum())
            if cnt > 0:
                # Cast to float before assigning fractional bounds on integer columns
                if pd.api.types.is_integer_dtype(work[col]):
                    work[col] = work[col].astype(float)
                work.loc[mask_low, col] = lower
                work.loc[mask_high, col] = upper
                outliers_capped += cnt
        if outliers_capped:
            actions.append(f"Capped {outliers_capped:,} extreme outlier value(s) via IQR ({opts.iqr_factor}x).")

    missing_after = int(work.isna().sum().sum())
    rows_after, cols_after = work.shape
    if not actions:
        actions.append("Dataset already clean — no modifications required.")

    return CleaningResult(
        cleaned_df=work,
        rows_before=rows_before,
        rows_after=rows_after,
        cols_before=cols_before,
        cols_after=cols_after,
        duplicates_removed=duplicates_removed,
        missing_before=missing_before,
        missing_after=missing_after,
        cells_imputed=cells_imputed,
        outliers_capped=outliers_capped,
        columns_dropped=columns_dropped,
        type_conversions=type_conversions,
        actions=actions,
    )
