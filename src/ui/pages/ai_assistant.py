"""Natural-language analytics assistant."""

from __future__ import annotations

import streamlit as st

from src.ai_agent.workflow import DataIntelligenceAgent
from src.analytics.data_understanding import understand_dataset
from src.database.repository import DataRepository
from src.ui.components import render_agent_trace, render_chart, render_hero
from src.ui.pages._shared import require_active_dataset


def render_ai_assistant_page(repo: DataRepository, user: dict[str, object]) -> None:
    render_hero("GROUNDED ANALYSIS", "AI Data Assistant", "Ask questions about the active dataset and inspect the analysis steps.")
    df, name = require_active_dataset()
    if df is None:
        return

    questions = understand_dataset(df).recommended_questions
    prompt = st.text_input(
        "What would you like to know?",
        placeholder=questions[0] if questions else "Summarize this dataset",
    )
    if questions:
        with st.expander("Suggested questions"):
            for question in questions:
                if st.button(question, key=f"agent-suggestion-{question}"):
                    st.session_state["agent_question"] = question
                    st.rerun()
    prompt = str(st.session_state.get("agent_question", prompt)).strip()
    if st.button("Analyze", type="primary", disabled=not prompt):
        with st.spinner("Analyzing the active dataset..."):
            result = DataIntelligenceAgent().run(prompt, df, dataset_name=name)
        st.session_state.pop("agent_question", None)
        st.markdown(result.answer_markdown)
        if result.recommendations:
            st.subheader("Recommendations")
            for item in result.recommendations:
                st.markdown(f"- {item}")
        for title, figure in result.figures:
            st.subheader(title)
            render_chart(figure)
        for title, table in result.tables:
            st.subheader(title)
            st.dataframe(table, hide_index=True, use_container_width=True)
        with st.expander("Analysis trace"):
            render_agent_trace(result.trace)
        repo.log_analysis(
            user_id=int(user["id"]),
            dataset_name=name,
            analysis_type="AI Agent",
            question=prompt,
            summary=result.answer_markdown,
            tools_used=result.tools_used,
            metrics={"provider": result.provider_label},
            execution_ms=result.execution_ms,
        )
