"""Multi-sheet styled Excel workbook report generator using openpyxl."""

from __future__ import annotations

import io
from datetime import datetime
from typing import Any

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from src.analytics.anomaly_detection import detect_anomalies
from src.analytics.data_understanding import SemanticSchema, understand_dataset
from src.analytics.insights_engine import ExecutiveInsightsReport, generate_executive_insights
from src.analytics.profiler import DatasetProfile, profile_dataset

HEADER_FILL = PatternFill(start_color="0D1A33", end_color="0D1A33", fill_type="solid")
ACCENT_FILL = PatternFill(start_color="1D4ED8", end_color="1D4ED8", fill_type="solid")
ALT_FILL = PatternFill(start_color="F1F5F9", end_color="F1F5F9", fill_type="solid")
HEADER_FONT = Font(color="FFFFFF", bold=True, size=10, name="Calibri")
TITLE_FONT = Font(color="0F172A", bold=True, size=15, name="Calibri")
BODY_FONT = Font(color="1E293B", size=10, name="Calibri")


def _write_dataframe_sheet(ws, df: pd.DataFrame, max_rows: int = 5000) -> None:
    sub = df.head(max_rows)
    if sub.empty:
        ws.append(["No records available"])
        return
    cols = [str(c) for c in sub.columns]
    ws.append(cols)
    for col_idx in range(1, len(cols) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center")

    for r_idx, row in enumerate(sub.itertuples(index=False, name=None), start=2):
        clean_row = [None if pd.isna(v) else (str(v) if isinstance(v, pd.Timestamp) else v) for v in row]
        ws.append(clean_row)
        if r_idx % 2 == 0:
            for c_idx in range(1, len(cols) + 1):
                ws.cell(row=r_idx, column=c_idx).fill = ALT_FILL

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(cols))}{len(sub) + 1}"

    # Auto-fit column widths (capped for readability)
    for col_idx, col_name in enumerate(cols, start=1):
        sample_len = max(
            len(col_name),
            int(sub.iloc[:80, col_idx - 1].astype(str).str.len().max()) if len(sub) > 0 else 8,
        )
        ws.column_dimensions[get_column_letter(col_idx)].width = min(max(sample_len + 3, 12), 42)


def generate_excel_report(
    df: pd.DataFrame,
    dataset_name: str,
    author_name: str = "AI Analyst",
    profile: DatasetProfile | None = None,
    schema: SemanticSchema | None = None,
    insights: ExecutiveInsightsReport | None = None,
    cleaning_summary: dict[str, Any] | None = None,
) -> bytes:
    """Create a formatted multi-sheet Excel executive workbook and return raw bytes."""
    prof = profile or profile_dataset(df)
    sem = schema or understand_dataset(df)
    rep = insights or generate_executive_insights(df, profile=prof, schema=sem)

    wb = Workbook()

    # Sheet 1: Executive Summary
    ws_exec = wb.active
    ws_exec.title = "Executive Summary"
    ws_exec["A1"] = f"Agentic AI Data Intelligence Report — {dataset_name}"
    ws_exec["A1"].font = TITLE_FONT
    ws_exec["A2"] = f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}  |  Analyst: {author_name}"
    ws_exec["A2"].font = Font(color="64748B", italic=True, size=10)

    ws_exec.append([])
    ws_exec.append(["KPI / Attribute", "Value"])
    for c_idx in (1, 2):
        cell = ws_exec.cell(row=4, column=c_idx)
        cell.fill = ACCENT_FILL
        cell.font = HEADER_FONT

    kpi_rows = [
        ("Dataset Name", dataset_name),
        ("Detected Business Domain", sem.domain),
        ("Domain Confidence", f"{sem.domain_confidence * 100:.0f}%"),
        ("Total Rows", prof.rows),
        ("Total Columns", prof.columns),
        ("Memory Usage (MB)", prof.memory_mb),
        ("Missing Cells", prof.missing_cells),
        ("Missing %", f"{prof.missing_pct:.2f}%"),
        ("Duplicate Rows", prof.duplicate_rows),
        ("Quality Score", f"{prof.quality_score}/100"),
        ("Quality Grade", prof.quality_grade),
        ("Primary Metric Column", sem.primary_metric_col or "N/A"),
        ("Primary Date Column", sem.primary_date_col or "N/A"),
    ]
    if cleaning_summary:
        kpi_rows.extend(
            [
                ("Cleaning — Rows Before/After", f"{cleaning_summary.get('rows_before')} -> {cleaning_summary.get('rows_after')}"),
                ("Cleaning — Duplicates Removed", cleaning_summary.get("duplicates_removed", 0)),
                ("Cleaning — Cells Imputed", cleaning_summary.get("cells_imputed", 0)),
            ]
        )
    for k, v in kpi_rows:
        ws_exec.append([k, v])

    ws_exec.append([])
    ws_exec.append(["Prioritized Business Recommendations"])
    rec_hdr = ws_exec.max_row
    ws_exec.cell(row=rec_hdr, column=1).fill = HEADER_FILL
    ws_exec.cell(row=rec_hdr, column=1).font = HEADER_FONT
    for i, r in enumerate(rep.recommendations, 1):
        ws_exec.append([f"{i}. {r}"])

    ws_exec.column_dimensions["A"].width = 48
    ws_exec.column_dimensions["B"].width = 38

    # Sheet 2: AI Insights
    ws_ins = wb.create_sheet("AI Insights")
    ins_df = pd.DataFrame(
        [
            {
                "Category": item.category,
                "Severity": item.severity.upper(),
                "Title": item.title,
                "Detail": item.detail,
                "Recommended Action": item.action,
            }
            for item in rep.insights
        ]
    )
    _write_dataframe_sheet(ws_ins, ins_df)

    # Sheet 3: Column Profile
    ws_prof = wb.create_sheet("Column Profile")
    _write_dataframe_sheet(ws_prof, prof.column_summary)

    # Sheet 4: Numeric Statistics
    if not prof.numeric_stats.empty:
        ws_num = wb.create_sheet("Numeric Stats")
        _write_dataframe_sheet(ws_num, prof.numeric_stats)

    # Sheet 5: Correlations
    if not prof.correlation_matrix.empty:
        ws_corr = wb.create_sheet("Correlations")
        corr_out = prof.correlation_matrix.reset_index().rename(columns={"index": "Feature"})
        _write_dataframe_sheet(ws_corr, corr_out)

    # Sheet 6: Anomalies
    if prof.numeric_cols and len(df) >= 15:
        try:
            anom = detect_anomalies(df, method="ensemble")
            ws_anom = wb.create_sheet("Anomalies")
            _write_dataframe_sheet(ws_anom, anom.anomalies_df.head(500))
        except Exception:
            pass

    # Sheet 7: Data Preview (up to 5,000 rows)
    ws_data = wb.create_sheet("Dataset Data")
    _write_dataframe_sheet(ws_data, df, max_rows=5000)

    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()
