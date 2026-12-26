"""Tests for NL-to-SQL engine and LangGraph Agentic AI workflow."""

from __future__ import annotations

import pandas as pd

from src.ai_agent.llm_client import LLMClient
from src.ai_agent.nl_to_sql import NLToSQLEngine
from src.ai_agent.workflow import DataIntelligenceAgent
from src.config import Settings
from src.database.repository import DataRepository


def _offline_llm() -> LLMClient:
    return LLMClient(cfg=Settings(llm_provider="none", openai_api_key=""))


def test_nl_to_sql_end_to_end(repo: DataRepository, sales_df: pd.DataFrame):
    tbl = repo.sync_dataframe_to_sql(sales_df.head(200), "sales_demo")
    engine = NLToSQLEngine(repo=repo, llm=_offline_llm())

    r1 = engine.generate_and_execute("How many total records are in this table?", target_table=tbl)
    assert r1.validation.is_valid and not r1.error
    assert int(r1.df.iloc[0, 0]) == 200

    r2 = engine.generate_and_execute("Show top 5 region by total revenue", target_table=tbl)
    assert r2.validation.is_valid and not r2.error
    assert 1 <= len(r2.df) <= 5

    r3 = engine.execute_custom_sql(f"DROP TABLE {tbl}")
    assert not r3.validation.is_valid


def test_langgraph_agent_workflow(sales_df: pd.DataFrame):
    agent = DataIntelligenceAgent(llm=_offline_llm())
    res = agent.run(
        "Which region has the highest revenue, show trend and detect anomalies?",
        sales_df,
        dataset_name="Enterprise Sales",
    )
    assert len(res.tools_used) >= 2
    assert len(res.trace) >= 4
    assert res.answer_markdown
    assert len(res.recommendations) >= 1
    assert len(res.figures) >= 1
