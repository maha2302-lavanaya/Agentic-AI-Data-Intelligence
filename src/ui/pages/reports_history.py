"""Executive report downloads and saved analysis history."""

from __future__ import annotations

import streamlit as st

from src.analytics.data_understanding import understand_dataset
from src.analytics.insights_engine import generate_executive_insights
from src.analytics.profiler import profile_dataset
from src.database.repository import DataRepository
from src.reports.excel_report import generate_excel_report
from src.reports.pdf_report import generate_pdf_report
from src.ui.components import render_hero
from src.ui.pages._shared import get_active_dataset


def render_reports_history_page(repo: DataRepository, user: dict[str, object]) -> None:
    render_hero("REPORTING & AUDIT", "Reports & History", "Download executive reports and review recent analysis activity.")
    df, dataset_name = get_active_dataset()
    if df is not None:
        profile = profile_dataset(df)
        schema = understand_dataset(df)
        insights = generate_executive_insights(df, profile, schema)
        pdf_tab, excel_tab = st.tabs(["PDF report", "Excel report"])
        with pdf_tab:
            if st.button("Prepare PDF report"):
                payload = generate_pdf_report(df, dataset_name, str(user["full_name"]), profile, schema, insights)
                filename = f"{dataset_name.replace(' ', '_')}_report.pdf"
                st.session_state["generated_report"] = (filename, payload, "pdf")
                repo.log_report(int(user["id"]), dataset_name, "pdf", filename, len(payload))
            report = st.session_state.get("generated_report")
            if report and report[2] == "pdf":
                st.download_button("Download PDF", report[1], file_name=report[0], mime="application/pdf")
        with excel_tab:
            if st.button("Prepare Excel report"):
                payload = generate_excel_report(df, dataset_name, str(user["full_name"]), profile, schema, insights)
                filename = f"{dataset_name.replace(' ', '_')}_report.xlsx"
                st.session_state["generated_report"] = (filename, payload, "excel")
                repo.log_report(int(user["id"]), dataset_name, "excel", filename, len(payload))
            report = st.session_state.get("generated_report")
            if report and report[2] == "excel":
                st.download_button(
                    "Download Excel workbook",
                    report[1],
                    file_name=report[0],
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
    else:
        st.info("Load a dataset in Data Studio to generate a report.")

    analyses = repo.list_analysis_history(int(user["id"]), limit=50)
    sql_logs = repo.list_sql_logs(int(user["id"]), limit=50)
    reports = repo.list_reports(int(user["id"]), limit=50)
    history_tab, query_tab, reports_tab = st.tabs(["Analyses", "SQL audit", "Generated reports"])
    with history_tab:
        st.dataframe(
            [
                {"When": row.created_at, "Dataset": row.dataset_name, "Type": row.analysis_type, "Question": row.question, "Status": row.status}
                for row in analyses
            ],
            hide_index=True,
            use_container_width=True,
        )
    with query_tab:
        st.dataframe(
            [
                {
                    "When": row.created_at,
                    "Dataset": row.dataset_name,
                    "Question": row.natural_language_query,
                    "Valid": row.is_valid,
                    "Rows": row.rows_returned,
                }
                for row in sql_logs
            ],
            hide_index=True,
            use_container_width=True,
        )
    with reports_tab:
        st.dataframe(
            [
                {
                    "When": row.created_at,
                    "Dataset": row.dataset_name,
                    "Format": row.report_format.upper(),
                    "Filename": row.filename,
                    "Size (KB)": round(row.file_size_bytes / 1024, 1),
                }
                for row in reports
            ],
            hide_index=True,
            use_container_width=True,
        )
