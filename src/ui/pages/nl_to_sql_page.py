"""Read-only natural-language and custom SQL workspace."""

from __future__ import annotations

import streamlit as st

from src.ai_agent.nl_to_sql import NLToSQLEngine
from src.database.repository import DataRepository
from src.ui.components import render_hero


def render_nl_to_sql_page(repo: DataRepository, user: dict[str, object]) -> None:
    render_hero("SAFE QUERYING", "Natural Language to SQL", "Generate and run validated read-only queries against registered datasets.")
    tables = repo.list_analytical_tables()
    if not tables:
        st.info("Register a dataset in Data Studio before querying it here.")
        return

    table = st.selectbox("Dataset table", options=list(tables))
    engine = NLToSQLEngine(repo)
    question = st.text_input("Ask a data question", placeholder="Which categories have the highest sales?")
    if st.button("Generate and run query", type="primary", disabled=not question.strip()):
        result = engine.generate_and_execute(question.strip(), target_table=table)
        st.code(result.generated_sql or "-- No query generated", language="sql")
        if result.validation.is_valid:
            st.success(result.explanation or "Query passed read-only validation.")
        else:
            st.error(result.validation.reason)
        if result.error:
            st.error(result.error)
        if not result.df.empty:
            st.dataframe(result.df, hide_index=True, use_container_width=True)
        repo.log_sql_query(
            user_id=int(user["id"]),
            dataset_name=table,
            natural_language_query=question.strip(),
            generated_sql=result.generated_sql,
            is_valid=result.validation.is_valid,
            validation_message=result.validation.reason or "OK",
            rows_returned=len(result.df),
            execution_ms=result.execution_ms,
        )
        repo.log_analysis(
            user_id=int(user["id"]),
            dataset_name=table,
            analysis_type="NL-to-SQL",
            question=question.strip(),
            summary=result.explanation,
            status="completed" if result.validation.is_valid and not result.error else "failed",
            execution_ms=result.execution_ms,
        )

    with st.expander("Advanced: run a read-only SELECT"):
        raw_sql = st.text_area("SQL query", placeholder=f"SELECT * FROM {table} LIMIT 100")
        if st.button("Validate and run SQL", disabled=not raw_sql.strip()):
            result = engine.execute_custom_sql(raw_sql)
            st.code(result.generated_sql, language="sql")
            if result.validation.is_valid:
                st.success("Query passed read-only validation.")
                st.dataframe(result.df, hide_index=True, use_container_width=True)
            else:
                st.error(result.validation.reason)
            if result.error:
                st.error(result.error)
