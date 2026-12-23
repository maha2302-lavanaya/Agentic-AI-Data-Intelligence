"""Security tests ensuring NL-to-SQL blocks SQL injection, DDL/DML, and internal tables."""

from __future__ import annotations

import pytest

from src.ai_agent.sql_validator import validate_sql_query


@pytest.mark.parametrize(
    "bad_sql",
    [
        "DROP TABLE users;",
        "DELETE FROM ds_sales WHERE 1=1",
        "UPDATE ds_sales SET revenue = 0",
        "INSERT INTO ds_sales VALUES (1, 2)",
        "SELECT * FROM ds_sales; DROP TABLE users;",
        "SELECT * FROM ds_sales -- bypass comment",
        "SELECT * FROM /* comment */ ds_sales",
        "SELECT * FROM users",
        "SELECT * FROM query_audit_logs",
        "SELECT * FROM sqlite_master",
        "SELECT * FROM information_schema.tables",
        "PRAGMA table_info(users)",
        "SELECT * FROM ds_sales INTO OUTFILE '/tmp/x'",
        "SELECT * FROM unauthorized_table",
        "",
    ],
)
def test_blocks_unsafe_sql(bad_sql: str):
    res = validate_sql_query(bad_sql, allowed_tables={"ds_sales"}, max_rows=100)
    assert res.is_valid is False, f"Expected BLOCKED for: {bad_sql}"


def test_allows_safe_select_and_enforces_limit():
    res = validate_sql_query("SELECT region, SUM(revenue) AS rev FROM ds_sales GROUP BY region ORDER BY rev DESC", {"ds_sales"}, max_rows=50)
    assert res.is_valid is True
    assert "LIMIT 50" in res.sanitized_sql.upper()

    capped = validate_sql_query("SELECT * FROM ds_sales LIMIT 99999", {"ds_sales"}, max_rows=200)
    assert capped.is_valid is True
    assert "LIMIT 200" in capped.sanitized_sql.upper()

    cte = validate_sql_query(
        "WITH monthly AS (SELECT region, revenue FROM ds_sales) SELECT region, SUM(revenue) FROM monthly GROUP BY region",
        {"ds_sales"},
        max_rows=100,
    )
    assert cte.is_valid is True
