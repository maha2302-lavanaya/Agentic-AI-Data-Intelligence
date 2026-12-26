"""Strict read-only SQL security validator preventing injection, DDL/DML, and exfiltration."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import sqlparse
from sqlparse.sql import Identifier, IdentifierList
from sqlparse.tokens import Keyword

from src.database.repository import INTERNAL_TABLES

FORBIDDEN_KEYWORDS = re.compile(
    r"\b("
    r"INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE|REPLACE|MERGE|"
    r"GRANT|REVOKE|EXEC|EXECUTE|CALL|PRAGMA|ATTACH|DETACH|VACUUM|"
    r"LOAD_FILE|INTO\s+OUTFILE|INTO\s+DUMPFILE|BENCHMARK|SLEEP|"
    r"INFORMATION_SCHEMA|MYSQL|PG_CATALOG|SQLITE_MASTER|SQLITE_SCHEMA|"
    r"SYS|PERFORMANCE_SCHEMA|HANDLER|PREPARE|DEALLOCATE|SET|SHOW|EXPLAIN|DESCRIBE"
    r")\b",
    re.IGNORECASE,
)

COMMENT_PATTERN = re.compile(r"(--|/\*|\*/|#)")
UNION_INTO_PATTERN = re.compile(r"\bINTO\b", re.IGNORECASE)
HEX_EXFIL_PATTERN = re.compile(r"0x[0-9a-fA-F]{8,}")


@dataclass
class SQLValidationResult:
    is_valid: bool
    sanitized_sql: str
    reason: str
    referenced_tables: list[str] = field(default_factory=list)
    limit_applied: bool = False


def _strip_markdown_fences(raw_sql: str) -> str:
    text = (raw_sql or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:sql)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _extract_tables(sql: str) -> list[str]:
    """Extract table names referenced after FROM or JOIN clauses (excluding CTE names)."""
    tables: list[str] = []
    # Find CTE aliases defined in WITH name AS (...)
    cte_names = {
        m.group(1).lower().strip('`"[]')
        for m in re.finditer(r"(?:\bWITH\b|,)\s*([`\"\[]?[A-Za-z_][A-Za-z0-9_]*[`\"\]]?)\s+AS\s*\(", sql, re.IGNORECASE)
    }

    pattern = re.compile(
        r"\b(?:FROM|JOIN)\s+([`\"\[]?[A-Za-z_][A-Za-z0-9_.]*[`\"\]]?)",
        re.IGNORECASE,
    )
    for match in pattern.finditer(sql):
        raw_name = match.group(1).strip('`"[]').lower()
        # Handle schema.table
        short = raw_name.split(".")[-1]
        if short not in cte_names and short not in {"select", "unnest"}:
            tables.append(short)
    return list(dict.fromkeys(tables))


def _ensure_row_limit(sql: str, max_rows: int) -> tuple[str, bool]:
    # Strip trailing semicolon before checking/appending LIMIT
    cleaned = sql.rstrip().rstrip(";").strip()
    limit_match = re.search(r"\bLIMIT\s+(\d+)\b", cleaned, re.IGNORECASE)
    if limit_match:
        requested = int(limit_match.group(1))
        if requested > max_rows:
            cleaned = re.sub(r"\bLIMIT\s+\d+\b", f"LIMIT {max_rows}", cleaned, flags=re.IGNORECASE)
            return cleaned, True
        return cleaned, False
    return f"{cleaned} LIMIT {max_rows}", True


def validate_sql_query(
    raw_sql: str,
    allowed_tables: set[str] | list[str] | None = None,
    max_rows: int = 500,
) -> SQLValidationResult:
    """Validate that SQL is a single read-only SELECT/WITH statement against allowed tables."""
    sql = _strip_markdown_fences(raw_sql)
    if not sql:
        return SQLValidationResult(False, "", "SQL query is empty.")

    # Reject comments (common SQLi obfuscation vector)
    if COMMENT_PATTERN.search(sql):
        return SQLValidationResult(False, "", "SQL comments (--, /* */, #) are blocked for security.")

    # Reject stacked / multi-statement queries
    # Allow at most one trailing semicolon
    stripped_trailing = sql.rstrip()
    if stripped_trailing.endswith(";"):
        stripped_trailing = stripped_trailing[:-1].strip()
    if ";" in stripped_trailing:
        return SQLValidationResult(False, "", "Multiple SQL statements are not permitted.")

    parsed = sqlparse.parse(stripped_trailing)
    if len(parsed) != 1:
        return SQLValidationResult(False, "", "Exactly one SQL statement is allowed.")

    stmt = parsed[0]
    stmt_type = stmt.get_type().upper()
    if stmt_type not in {"SELECT", "UNKNOWN"}:
        return SQLValidationResult(False, "", f"Blocked statement type '{stmt_type}'. Only SELECT queries are allowed.")

    first_token = stripped_trailing.lstrip().split(None, 1)[0].upper() if stripped_trailing.split() else ""
    if first_token not in {"SELECT", "WITH"}:
        return SQLValidationResult(False, "", "Query must start with SELECT or WITH (CTE).")

    # Scan string-literal-stripped version for forbidden keywords so values like 'updated' aren't falsely flagged
    no_strings = re.sub(r"'(?:''|[^'])*'", "''", stripped_trailing)
    no_strings = re.sub(r'"(?:""|[^"])*"', '""', no_strings)

    forbidden_hit = FORBIDDEN_KEYWORDS.search(no_strings)
    if forbidden_hit:
        return SQLValidationResult(
            False,
            "",
            f"Blocked disallowed keyword '{forbidden_hit.group(1).upper()}'. Only read-only analytics SQL is permitted.",
        )

    if UNION_INTO_PATTERN.search(no_strings):
        return SQLValidationResult(False, "", "SELECT INTO is disallowed for security.")

    if HEX_EXFIL_PATTERN.search(no_strings):
        return SQLValidationResult(False, "", "Suspicious hex literal blocked.")

    # Check table allowlist and block internal system tables
    tables = _extract_tables(no_strings)
    for tbl in tables:
        if tbl in INTERNAL_TABLES:
            return SQLValidationResult(
                False,
                "",
                f"Access to internal application table '{tbl}' is strictly forbidden.",
                referenced_tables=tables,
            )

    if allowed_tables is not None:
        allowed_lower = {t.lower() for t in allowed_tables}
        for tbl in tables:
            if tbl not in allowed_lower:
                return SQLValidationResult(
                    False,
                    "",
                    f"Table '{tbl}' is not in the permitted analytical schema allowlist.",
                    referenced_tables=tables,
                )

    safe_sql, limit_added = _ensure_row_limit(stripped_trailing, max_rows=max_rows)
    msg = f"Validated read-only query (LIMIT {max_rows} enforced)." if limit_added else "Validated read-only query."
    return SQLValidationResult(
        is_valid=True,
        sanitized_sql=safe_sql,
        reason=msg,
        referenced_tables=tables,
        limit_applied=limit_added,
    )
