"""Tests for data loading, cleaning, profiling, and semantic understanding."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.analytics.data_cleaner import CleaningOptions, clean_dataset
from src.analytics.data_loader import load_dataset_from_path
from src.analytics.data_understanding import understand_dataset
from src.analytics.profiler import profile_dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_load_csv_and_excel():
    csv_ds = load_dataset_from_path(PROJECT_ROOT / "data" / "enterprise_sales_data.csv")
    assert len(csv_ds.df) == 1200

    xlsx_ds = load_dataset_from_path(PROJECT_ROOT / "data" / "quarterly_financials.xlsx")
    assert xlsx_ds.available_sheets and len(xlsx_ds.available_sheets) == 2
    assert len(xlsx_ds.df) > 0


def test_automated_cleaning_fixes_messy_data(messy_df: pd.DataFrame):
    prof_before = profile_dataset(messy_df)
    res = clean_dataset(
        messy_df,
        CleaningOptions(
            drop_duplicates=True,
            strip_whitespace=True,
            parse_numeric_strings=True,
            parse_dates=True,
            cap_outliers_iqr=True,
        ),
    )
    assert res.duplicates_removed > 0
    assert res.missing_after < res.missing_before
    assert "Legacy_Notes" in res.columns_dropped
    assert pd.api.types.is_numeric_dtype(res.cleaned_df["Revenue"])

    prof_after = profile_dataset(res.cleaned_df)
    assert prof_after.quality_score > prof_before.quality_score


def test_profiling_and_understanding(sales_df: pd.DataFrame):
    ds = load_dataset_from_path(PROJECT_ROOT / "data" / "enterprise_sales_data.csv")
    prof = profile_dataset(ds.df)
    assert prof.rows == 1200
    assert 0 <= prof.quality_score <= 100
    assert not prof.correlation_matrix.empty

    sem = understand_dataset(ds.df)
    assert sem.domain == "Sales & Revenue Analytics"
    assert sem.primary_metric_col == "Revenue"
    assert sem.primary_date_col == "Order_Date"
    assert sem.region_col == "Region"
    assert len(sem.recommended_questions) >= 3
