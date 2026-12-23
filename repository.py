"""Repository helpers for CRUD operations, history logging, and safe SQL table storage."""

from __future__ import annotations

import json
import re
from typing import Any

import pandas as pd
from sqlalchemy import desc, inspect, select, text

from src.database.connection import DatabaseManager, db_manager as default_db
from src.database.models import (
    AnalysisHistory,
    DatasetRecord,
    QueryAuditLog,
    ReportLog,
    User,
)

# Tables that belong to the application internals and must NEVER be exposed to NL-to-SQL
INTERNAL_TABLES = frozenset(
    {
        "users",
        "datasets",
        "analysis_history",
        "query_audit_logs",
        "report_logs",
        "sqlite_sequence",
    }
)


def sanitize_table_name(name: str, prefix: str = "ds_") -> str:
    """Convert an arbitrary dataset name into a safe lowercase SQL identifier."""
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", name.strip().lower()).strip("_")
    cleaned = re.sub(r"_+", "_", cleaned)
    if not cleaned:
        cleaned = "dataset"
    if cleaned[0].isdigit():
        cleaned = f"t_{cleaned}"
    full = f"{prefix}{cleaned}" if not cleaned.startswith(prefix) else cleaned
    return full[:60]


class DataRepository:
    """High-level data access layer wrapping SQLAlchemy ORM sessions."""

    def __init__(self, manager: DatabaseManager | None = None) -> None:
        self.db = manager or default_db

    # ---------- Users ----------
    def get_user_by_email(self, email: str) -> User | None:
        with self.db.session() as session:
            return session.execute(
                select(User).where(User.email == email.strip().lower())
            ).scalar_one_or_none()

    def get_user_by_id(self, user_id: int) -> User | None:
        with self.db.session() as session:
            return session.get(User, user_id)

    def create_user(
        self,
        full_name: str,
        email: str,
        password_hash: str,
        role: str = "analyst",
        organization: str = "Enterprise Analytics",
    ) -> User:
        with self.db.session() as session:
            user = User(
                full_name=full_name.strip(),
                email=email.strip().lower(),
                password_hash=password_hash,
                role=role,
                organization=organization.strip() or "Enterprise Analytics",
            )
            session.add(user)
            session.flush()
            session.refresh(user)
            return user

    def update_last_login(self, user_id: int) -> None:
        from src.database.models import utcnow

        with self.db.session() as session:
            user = session.get(User, user_id)
            if user:
                user.last_login_at = utcnow()

    def update_user_profile(self, user_id: int, full_name: str, organization: str) -> User | None:
        with self.db.session() as session:
            user = session.get(User, user_id)
            if user:
                user.full_name = full_name.strip()
                user.organization = organization.strip() or user.organization
                session.flush()
                session.refresh(user)
            return user

    # ---------- Datasets ----------
    def register_dataset(
        self,
        user_id: int,
        name: str,
        original_filename: str,
        sql_table_name: str,
        domain_type: str,
        row_count: int,
        column_count: int,
        quality_score: float,
        is_cleaned: bool,
        file_path: str = "",
        schema_info: dict[str, Any] | None = None,
        cleaning_summary: dict[str, Any] | None = None,
    ) -> DatasetRecord:
        with self.db.session() as session:
            existing = session.execute(
                select(DatasetRecord).where(
                    DatasetRecord.user_id == user_id,
                    DatasetRecord.sql_table_name == sql_table_name,
                )
            ).scalar_one_or_none()

            if existing:
                existing.name = name
                existing.original_filename = original_filename
                existing.domain_type = domain_type
                existing.row_count = int(row_count)
                existing.column_count = int(column_count)
                existing.quality_score = float(quality_score)
                existing.is_cleaned = bool(is_cleaned)
                existing.file_path = file_path
                existing.schema_json = json.dumps(schema_info or {}, default=str)
                existing.cleaning_summary_json = json.dumps(cleaning_summary or {}, default=str)
                session.flush()
                session.refresh(existing)
                return existing

            rec = DatasetRecord(
                user_id=user_id,
                name=name,
                original_filename=original_filename,
                sql_table_name=sql_table_name,
                domain_type=domain_type,
                row_count=int(row_count),
                column_count=int(column_count),
                quality_score=float(quality_score),
                is_cleaned=bool(is_cleaned),
                file_path=file_path,
                schema_json=json.dumps(schema_info or {}, default=str),
                cleaning_summary_json=json.dumps(cleaning_summary or {}, default=str),
            )
            session.add(rec)
            session.flush()
            session.refresh(rec)
            return rec

    def list_datasets(self, user_id: int, limit: int = 50) -> list[DatasetRecord]:
        with self.db.session() as session:
            return list(
                session.execute(
                    select(DatasetRecord)
                    .where(DatasetRecord.user_id == user_id)
                    .order_by(desc(DatasetRecord.created_at))
                    .limit(limit)
                )
                .scalars()
                .all()
            )

    def sync_dataframe_to_sql(self, df: pd.DataFrame, table_name: str) -> str:
        """Persist a DataFrame into a sanitized analytical table for NL-to-SQL."""
        safe_table = sanitize_table_name(table_name)
        export_df = df.copy()

        # Normalize column names to safe SQL identifiers
        used: set[str] = set()
        new_cols: list[str] = []
        for idx, col in enumerate(export_df.columns):
            c = re.sub(r"[^a-zA-Z0-9_]+", "_", str(col).strip().lower()).strip("_")
            if not c:
                c = f"col_{idx}"
            if c[0].isdigit():
                c = f"c_{c}"
            candidate = c
            n = 1
            while candidate in used:
                candidate = f"{c}_{n}"
                n += 1
            used.add(candidate)
            new_cols.append(candidate)
        export_df.columns = new_cols

        # Convert timezone-aware datetimes to naive strings/timestamps for cross-DB portability
        for col in export_df.columns:
            if pd.api.types.is_datetime64_any_dtype(export_df[col]):
                export_df[col] = pd.to_datetime(export_df[col], errors="coerce").dt.strftime("%Y-%m-%d %H:%M:%S")
                export_df[col] = export_df[col].where(export_df[col].notna(), None)

        export_df.to_sql(safe_table, con=self.db.engine, if_exists="replace", index=False)
        return safe_table

    def list_analytical_tables(self) -> dict[str, list[dict[str, str]]]:
        """Inspect non-internal database tables and their column schemas for NL-to-SQL."""
        insp = inspect(self.db.engine)
        tables: dict[str, list[dict[str, str]]] = {}
        for tname in sorted(insp.get_table_names()):
            if tname.lower() in INTERNAL_TABLES:
                continue
            cols = insp.get_columns(tname)
            tables[tname] = [{"name": c["name"], "type": str(c["type"])} for c in cols]
        return tables

    def run_safe_select(self, sql: str) -> pd.DataFrame:
        """Execute an already-validated read-only SELECT query."""
        with self.db.engine.connect() as conn:
            return pd.read_sql_query(text(sql), conn)

    # ---------- Analysis History ----------
    def log_analysis(
        self,
        user_id: int,
        dataset_name: str,
        analysis_type: str,
        question: str,
        summary: str,
        tools_used: list[str] | None = None,
        metrics: dict[str, Any] | None = None,
        status: str = "completed",
        execution_ms: int = 0,
    ) -> AnalysisHistory:
        with self.db.session() as session:
            entry = AnalysisHistory(
                user_id=user_id,
                dataset_name=dataset_name[:160],
                analysis_type=analysis_type[:64],
                question=question,
                summary=summary,
                tools_used_json=json.dumps(tools_used or []),
                metrics_json=json.dumps(metrics or {}, default=str),
                status=status,
                execution_ms=int(execution_ms),
            )
            session.add(entry)
            session.flush()
            session.refresh(entry)
            return entry

    def list_analysis_history(
        self,
        user_id: int,
        analysis_type: str | None = None,
        limit: int = 100,
    ) -> list[AnalysisHistory]:
        with self.db.session() as session:
            stmt = select(AnalysisHistory).where(AnalysisHistory.user_id == user_id)
            if analysis_type and analysis_type != "All":
                stmt = stmt.where(AnalysisHistory.analysis_type == analysis_type)
            stmt = stmt.order_by(desc(AnalysisHistory.created_at)).limit(limit)
            return list(session.execute(stmt).scalars().all())

    def delete_analysis_entry(self, user_id: int, entry_id: int) -> bool:
        with self.db.session() as session:
            item = session.get(AnalysisHistory, entry_id)
            if item and item.user_id == user_id:
                session.delete(item)
                return True
            return False

    # ---------- Query Audit ----------
    def log_sql_query(
        self,
        user_id: int,
        dataset_name: str,
        natural_language_query: str,
        generated_sql: str,
        is_valid: bool,
        validation_message: str,
        rows_returned: int = 0,
        execution_ms: int = 0,
    ) -> QueryAuditLog:
        with self.db.session() as session:
            entry = QueryAuditLog(
                user_id=user_id,
                dataset_name=dataset_name[:160],
                natural_language_query=natural_language_query,
                generated_sql=generated_sql,
                is_valid=bool(is_valid),
                validation_message=validation_message[:500],
                rows_returned=int(rows_returned),
                execution_ms=int(execution_ms),
            )
            session.add(entry)
            session.flush()
            session.refresh(entry)
            return entry

    def list_sql_logs(self, user_id: int, limit: int = 100) -> list[QueryAuditLog]:
        with self.db.session() as session:
            return list(
                session.execute(
                    select(QueryAuditLog)
                    .where(QueryAuditLog.user_id == user_id)
                    .order_by(desc(QueryAuditLog.created_at))
                    .limit(limit)
                )
                .scalars()
                .all()
            )

    # ---------- Reports ----------
    def log_report(
        self,
        user_id: int,
        dataset_name: str,
        report_format: str,
        filename: str,
        file_size_bytes: int,
    ) -> ReportLog:
        with self.db.session() as session:
            entry = ReportLog(
                user_id=user_id,
                dataset_name=dataset_name[:160],
                report_format=report_format[:16],
                filename=filename[:255],
                file_size_bytes=int(file_size_bytes),
            )
            session.add(entry)
            session.flush()
            session.refresh(entry)
            return entry

    def list_reports(self, user_id: int, limit: int = 50) -> list[ReportLog]:
        with self.db.session() as session:
            return list(
                session.execute(
                    select(ReportLog)
                    .where(ReportLog.user_id == user_id)
                    .order_by(desc(ReportLog.created_at))
                    .limit(limit)
                )
                .scalars()
                .all()
            )

    # ---------- Dashboard Stats ----------
    def get_user_stats(self, user_id: int) -> dict[str, int]:
        with self.db.session() as session:
            ds_count = len(
                session.execute(select(DatasetRecord.id).where(DatasetRecord.user_id == user_id)).all()
            )
            an_count = len(
                session.execute(select(AnalysisHistory.id).where(AnalysisHistory.user_id == user_id)).all()
            )
            q_count = len(
                session.execute(select(QueryAuditLog.id).where(QueryAuditLog.user_id == user_id)).all()
            )
            r_count = len(
                session.execute(select(ReportLog.id).where(ReportLog.user_id == user_id)).all()
            )
            return {
                "datasets": ds_count,
                "analyses": an_count,
                "queries": q_count,
                "reports": r_count,
            }
