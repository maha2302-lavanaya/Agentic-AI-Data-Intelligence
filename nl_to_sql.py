"""Schema-grounded Natural Language to SQL engine with strict read-only execution."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import pandas as pd

from src.ai_agent.llm_client import LLMClient
from src.ai_agent.sql_validator import SQLValidationResult, validate_sql_query
from src.config import settings
from src.database.repository import DataRepository


@dataclass
class NLToSQLResult:
    question: str
    generated_sql: str
    validation: SQLValidationResult
    df: pd.DataFrame
    explanation: str
    used_llm: bool
    execution_ms: int
    error: str = ""
    suggestions: list[str] = field(default_factory=list)


def _format_schema_context(tables: dict[str, list[dict[str, str]]]) -> str:
    lines: list[str] = []
    for tname, cols in tables.items():
        col_str = ", ".join(f"{c['name']} ({c['type']})" for c in cols)
        lines.append(f"Table `{tname}`: {col_str}")
    return "\n".join(lines)


def _find_matching_col(question_lower: str, cols: list[dict[str, str]], prefer_numeric: bool = False) -> str | None:
    numeric_types = ("int", "float", "double", "real", "decimal", "numeric", "bigint")
    candidates = cols
    if prefer_numeric:
        num_cands = [c for c in cols if any(t in c["type"].lower() for t in numeric_types)]
        if num_cands:
            candidates = num_cands

    # Exact or token overlap match
    best_name: str | None = None
    best_score = 0
    for c in candidates:
        name = c["name"]
        nl = name.lower()
        score = 0
        if nl in question_lower:
            score += 10
        tokens = [t for t in re.split(r"[_\W]+", nl) if len(t) >= 3]
        for tok in tokens:
            if tok in question_lower:
                score += 4
        if score > best_score:
            best_score = score
            best_name = name
    return best_name


def _heuristic_nl_to_sql(
    question: str,
    target_table: str,
    cols: list[dict[str, str]],
    dialect: str = "sqlite",
) -> tuple[str, str]:
    """Deterministic schema-grounded SQL synthesizer when no external LLM is configured."""
    q = question.lower().strip()
    numeric_types = ("int", "float", "double", "real", "decimal", "numeric", "bigint")
    num_cols = [c["name"] for c in cols if any(t in c["type"].lower() for t in numeric_types)]
    cat_cols = [
        c["name"]
        for c in cols
        if c["name"] not in num_cols and not any(k in c["name"].lower() for k in ("date", "time", "id"))
    ]
    date_cols = [c["name"] for c in cols if any(k in c["name"].lower() for k in ("date", "time", "created"))]

    metric = _find_matching_col(q, cols, prefer_numeric=True)
    if metric is None:
        # Prefer revenue/sales/amount/profit
        for kw in ("revenue", "sales", "amount", "profit", "total", "price", "spend", "value", "score"):
            match = next((n for n in num_cols if kw in n.lower()), None)
            if match:
                metric = match
                break
    if metric is None and num_cols:
        metric = num_cols[0]

    # Pick dimension column
    dim = None
    for c in cols:
        cn = c["name"]
        if cn == metric:
            continue
        if cn.lower() in q or any(tok in q for tok in cn.lower().split("_") if len(tok) >= 3):
            if cn not in num_cols or "by " in q:
                dim = cn
                break
    if dim is None:
        for kw in ("region", "category", "segment", "product", "city", "country", "status", "channel"):
            match = next((n for n in cat_cols if kw in n.lower()), None)
            if match:
                dim = match
                break
    if dim is None and cat_cols:
        dim = cat_cols[0]

    # Determine LIMIT
    lim_match = re.search(r"\b(?:top|bottom|first|limit)\s+(\d{1,3})\b", q)
    limit = min(int(lim_match.group(1)), 100) if lim_match else 15

    # Count rows intent
    if re.search(r"\b(how many|count|total rows|number of records|total records)\b", q) and not any(
        w in q for w in ("by ", "per ", "each ", "top ")
    ):
        return (
            f"SELECT COUNT(*) AS total_records FROM {target_table}",
            f"Counts total records in `{target_table}`.",
        )

    # Monthly trend intent
    if date_cols and any(w in q for w in ("month", "monthly", "over time", "trend")) and metric:
        dc = date_cols[0]
        if dialect == "mysql":
            period_expr = f"DATE_FORMAT({dc}, '%Y-%m')"
        else:
            period_expr = f"SUBSTR(CAST({dc} AS TEXT), 1, 7)"
        agg = "AVG" if any(w in q for w in ("avg", "average", "mean")) else "SUM"
        return (
            f"SELECT {period_expr} AS period, COUNT(*) AS records, ROUND({agg}({metric}), 2) AS total_{metric} "
            f"FROM {target_table} WHERE {dc} IS NOT NULL GROUP BY period ORDER BY period ASC LIMIT 60",
            f"Aggregates {agg.lower()} `{metric}` by month using `{dc}`.",
        )

    # Aggregation keywords
    agg = "SUM"
    if any(w in q for w in ("average", "avg", "mean")):
        agg = "AVG"
    elif any(w in q for w in ("maximum", "max", "highest value")):
        agg = "MAX"
    elif any(w in q for w in ("minimum", "min", "lowest value")):
        agg = "MIN"
    elif any(w in q for w in ("how many", "count", "number of")) and "by " in q:
        agg = "COUNT"

    # Group by / ranking intent
    if dim and metric and any(
        w in q for w in ("by ", "per ", "each ", "top ", "bottom ", "highest", "lowest", "best", "worst", "compare", "breakdown", "rank", "group")
    ):
        order = "ASC" if any(w in q for w in ("bottom", "lowest", "worst", "least")) else "DESC"
        if agg == "COUNT":
            return (
                f"SELECT {dim}, COUNT(*) AS record_count FROM {target_table} "
                f"GROUP BY {dim} ORDER BY record_count {order} LIMIT {limit}",
                f"Ranks `{dim}` by record count ({order}).",
            )
        return (
            f"SELECT {dim}, COUNT(*) AS records, ROUND({agg}({metric}), 2) AS {agg.lower()}_{metric} "
            f"FROM {target_table} GROUP BY {dim} ORDER BY {agg.lower()}_{metric} {order} LIMIT {limit}",
            f"Computes {agg} of `{metric}` grouped by `{dim}`, ordered {order}.",
        )

    # Overall summary stats intent
    if metric and any(w in q for w in ("total", "sum", "average", "avg", "mean", "summary", "overall")):
        return (
            f"SELECT COUNT(*) AS records, ROUND(SUM({metric}), 2) AS total_{metric}, "
            f"ROUND(AVG({metric}), 2) AS avg_{metric}, ROUND(MIN({metric}), 2) AS min_{metric}, "
            f"ROUND(MAX({metric}), 2) AS max_{metric} FROM {target_table}",
            f"Computes overall KPI statistics for `{metric}`.",
        )

    # Default safe preview query
    return (
        f"SELECT * FROM {target_table} LIMIT {limit}",
        f"Returns a safe preview of the first {limit} rows from `{target_table}`.",
    )


class NLToSQLEngine:
    """Translates natural language into validated, read-only SQL and executes safely."""

    def __init__(self, repo: DataRepository | None = None, llm: LLMClient | None = None) -> None:
        self.repo = repo or DataRepository()
        self.llm = llm or LLMClient()

    def build_suggestions(self, table_name: str, cols: list[dict[str, str]]) -> list[str]:
        names = [c["name"] for c in cols]
        num = next((n for n in names if any(k in n.lower() for k in ("revenue", "sales", "amount", "profit", "spend"))), None)
        cat = next((n for n in names if any(k in n.lower() for k in ("region", "category", "segment", "product", "status"))), None)
        dt = next((n for n in names if any(k in n.lower() for k in ("date", "time", "created"))), None)

        sug: list[str] = [f"How many total records are in {table_name}?"]
        if num and cat:
            sug.append(f"Show top 10 {cat} by total {num}")
            sug.append(f"Compare average {num} by {cat}")
        if num and dt:
            sug.append(f"Show monthly {num} trend over time")
        if num:
            sug.append(f"What is the overall total, average, min, and max of {num}?")
        return sug[:5]

    def generate_and_execute(
        self,
        question: str,
        target_table: str | None = None,
        execute: bool = True,
    ) -> NLToSQLResult:
        t0 = time.perf_counter()
        tables = self.repo.list_analytical_tables()
        if not tables:
            empty_val = SQLValidationResult(False, "", "No analytical tables synced to the database yet.")
            return NLToSQLResult(
                question=question,
                generated_sql="",
                validation=empty_val,
                df=pd.DataFrame(),
                explanation="Upload or load a dataset in Data Studio first to query it with SQL.",
                used_llm=False,
                execution_ms=0,
                error=empty_val.reason,
            )

        chosen_table = target_table if (target_table and target_table in tables) else next(iter(tables))
        cols = tables[chosen_table]
        dialect = self.repo.db.state.backend
        suggestions = self.build_suggestions(chosen_table, cols)

        generated_sql = ""
        explanation = ""
        used_llm = False

        if self.llm.is_configured:
            schema_txt = _format_schema_context({chosen_table: cols})
            sys_prompt = (
                f"You are a secure senior SQL engineer writing {dialect.upper()} queries. "
                "Generate EXACTLY ONE read-only SELECT statement using ONLY the provided schema. "
                "Never use DDL, DML, comments, semicolons, PRAGMA, or system tables. "
                "Return ONLY raw SQL with no markdown fences or explanation."
            )
            user_prompt = f"Schema:\n{schema_txt}\n\nQuestion: {question}\nSQL:"
            llm_resp = self.llm.complete(sys_prompt, user_prompt, temperature=0.0, max_tokens=300)
            if llm_resp.used_external_llm and llm_resp.text:
                generated_sql = llm_resp.text.strip()
                explanation = f"Generated by {llm_resp.provider} ({llm_resp.model}) grounded on `{chosen_table}` schema."
                used_llm = True

        if not generated_sql:
            generated_sql, explanation = _heuristic_nl_to_sql(question, chosen_table, cols, dialect=dialect)

        validation = validate_sql_query(
            generated_sql,
            allowed_tables=set(tables.keys()),
            max_rows=settings.max_sql_rows,
        )

        result_df = pd.DataFrame()
        err = ""
        if execute and validation.is_valid:
            try:
                result_df = self.repo.run_safe_select(validation.sanitized_sql)
            except Exception as exc:
                err = f"SQL execution error: {exc}"
        elif not validation.is_valid:
            err = validation.reason

        elapsed = int((time.perf_counter() - t0) * 1000)
        return NLToSQLResult(
            question=question,
            generated_sql=validation.sanitized_sql or generated_sql,
            validation=validation,
            df=result_df,
            explanation=explanation,
            used_llm=used_llm,
            execution_ms=elapsed,
            error=err,
            suggestions=suggestions,
        )

    def execute_custom_sql(self, raw_sql: str) -> NLToSQLResult:
        """Validate and run user-edited SQL safely against analytical tables only."""
        t0 = time.perf_counter()
        tables = self.repo.list_analytical_tables()
        validation = validate_sql_query(
            raw_sql,
            allowed_tables=set(tables.keys()),
            max_rows=settings.max_sql_rows,
        )
        df = pd.DataFrame()
        err = ""
        if validation.is_valid:
            try:
                df = self.repo.run_safe_select(validation.sanitized_sql)
            except Exception as exc:
                err = f"SQL execution error: {exc}"
        else:
            err = validation.reason
        elapsed = int((time.perf_counter() - t0) * 1000)
        return NLToSQLResult(
            question="(Custom SQL query)",
            generated_sql=validation.sanitized_sql or raw_sql,
            validation=validation,
            df=df,
            explanation="Executed after strict read-only AST & table-allowlist validation.",
            used_llm=False,
            execution_ms=elapsed,
            error=err,
        )
