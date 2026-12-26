"""Dataset upload, profiling, cleaning, and SQL registration."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.analytics.data_cleaner import CleaningOptions, clean_dataset
from src.analytics.data_loader import load_dataset_from_bytes
from src.analytics.data_understanding import understand_dataset
from src.analytics.profiler import profile_dataset
from src.database.repository import DataRepository
from src.ui.components import render_hero, render_kpi_row
from src.ui.pages._shared import get_active_dataset


def render_data_studio_page(repo: DataRepository, user: dict[str, object]) -> None:
    render_hero("DATA PREPARATION", "Data Studio", "Upload, profile, clean, and optionally register a dataset for safe SQL analysis.")
    upload = st.file_uploader("Upload a CSV or Excel workbook", type=["csv", "xlsx", "xls"])
    if upload is not None and st.button("Load dataset", type="primary"):
        try:
            loaded = load_dataset_from_bytes(upload.getvalue(), upload.name)
        except (ValueError, OSError) as exc:
            st.error(f"Could not load this file: {exc}")
        else:
            st.session_state["active_df"] = loaded.df
            st.session_state["active_dataset_name"] = loaded.name
            st.session_state["active_dataset_filename"] = loaded.filename
            st.session_state.pop("cleaning_summary", None)
            st.success(f"Loaded {loaded.name}: {len(loaded.df):,} rows × {len(loaded.df.columns)} columns.")

    df, name = get_active_dataset()
    if df is None:
        return

    profile = profile_dataset(df)
    schema = understand_dataset(df)
    st.subheader(name)
    render_kpi_row(
        [
            {"label": "Rows", "value": f"{profile.rows:,}"},
            {"label": "Columns", "value": f"{profile.columns:,}"},
            {"label": "Quality score", "value": f"{profile.quality_score:.1f}/100"},
            {"label": "Missing cells", "value": f"{profile.missing_cells:,}"},
        ]
    )
    st.caption(schema.summary_text)

    clean_outliers = st.checkbox("Cap numeric outliers using IQR", value=False)
    if st.button("Clean active dataset"):
        result = clean_dataset(df, CleaningOptions(cap_outliers_iqr=clean_outliers))
        st.session_state["active_df"] = result.cleaned_df
        st.session_state["cleaning_summary"] = result.to_summary_dict()
        st.success(
            f"Cleaning complete: {result.rows_before - result.rows_after:,} duplicate rows removed; "
            f"{result.cells_imputed:,} cells imputed."
        )
        st.rerun()

    with st.expander("Column profile", expanded=False):
        st.dataframe(profile.column_summary, hide_index=True, use_container_width=True)
        if not profile.numeric_stats.empty:
            st.dataframe(profile.numeric_stats, hide_index=True, use_container_width=True)
    st.dataframe(df.head(500), hide_index=True, use_container_width=True)

    with st.expander("Register for NL-to-SQL", expanded=False):
        st.caption("This stores the uploaded data in the configured application database.")
        if st.button("Register dataset in database"):
            user_id = int(user["id"])
            table_name = repo.sync_dataframe_to_sql(df, name)
            repo.register_dataset(
                user_id=user_id,
                name=name,
                original_filename=str(st.session_state.get("active_dataset_filename", Path(name).name)),
                sql_table_name=table_name,
                domain_type=schema.domain,
                row_count=profile.rows,
                column_count=profile.columns,
                quality_score=profile.quality_score,
                is_cleaned=bool(st.session_state.get("cleaning_summary")),
                schema_info=schema.to_dict(),
                cleaning_summary=st.session_state.get("cleaning_summary", {}),
            )
            st.success(f"Registered as `{table_name}` for read-only SQL queries.")
