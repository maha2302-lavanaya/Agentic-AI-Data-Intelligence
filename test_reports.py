"""Tests for PDF and multi-sheet Excel report exporters."""

from __future__ import annotations

import io

import openpyxl
import pandas as pd

from src.reports.excel_report import generate_excel_report
from src.reports.pdf_report import generate_pdf_report


def test_pdf_report_generation(sales_df: pd.DataFrame):
    pdf_bytes = generate_pdf_report(
        sales_df.head(250),
        dataset_name="Enterprise Sales Q1-Q4",
        author_name="Test Analyst",
        cleaning_summary={"rows_before": 260, "rows_after": 250, "duplicates_removed": 10, "cells_imputed": 5, "outliers_capped": 2},
    )
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 5000


def test_excel_report_generation(sales_df: pd.DataFrame):
    xlsx_bytes = generate_excel_report(
        sales_df.head(150),
        dataset_name="Enterprise Sales",
        author_name="Test Analyst",
    )
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes))
    assert "Executive Summary" in wb.sheetnames
    assert "AI Insights" in wb.sheetnames
    assert "Column Profile" in wb.sheetnames
    assert "Dataset Data" in wb.sheetnames
