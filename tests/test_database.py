"""Database ORM and repository CRUD tests."""

from __future__ import annotations

import pandas as pd

from src.auth.service import AuthService
from src.database.repository import DataRepository


def test_repository_lifecycle(repo: DataRepository, auth_service: AuthService, sales_df: pd.DataFrame):
    user = auth_service.ensure_demo_user()
    tbl = repo.sync_dataframe_to_sql(sales_df.head(50), "Sales Test 2026")
    assert tbl == "ds_sales_test_2026"

    tables = repo.list_analytical_tables()
    assert tbl in tables
    assert "users" not in tables  # internal table must be hidden

    rec = repo.register_dataset(
        user_id=user.id,
        name="Sales Test",
        original_filename="sales.csv",
        sql_table_name=tbl,
        domain_type="Sales & Revenue Analytics",
        row_count=50,
        column_count=len(sales_df.columns),
        quality_score=95.0,
        is_cleaned=True,
    )
    assert rec.id > 0
    assert len(repo.list_datasets(user.id)) == 1

    hist = repo.log_analysis(
        user_id=user.id,
        dataset_name="Sales Test",
        analysis_type="agentic_ai",
        question="Top region?",
        summary="North America leads.",
        tools_used=["group_comparison"],
        execution_ms=42,
    )
    assert len(repo.list_analysis_history(user.id)) == 1
    assert repo.delete_analysis_entry(user.id, hist.id) is True
    assert len(repo.list_analysis_history(user.id)) == 0

    repo.log_sql_query(user.id, tbl, "count rows", f"SELECT COUNT(*) FROM {tbl}", True, "OK", 1, 5)
    repo.log_report(user.id, "Sales Test", "pdf", "report.pdf", 12345)
    stats = repo.get_user_stats(user.id)
    assert stats["datasets"] == 1
    assert stats["queries"] == 1
    assert stats["reports"] == 1
