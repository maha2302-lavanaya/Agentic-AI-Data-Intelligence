"""SQLAlchemy connection manager with MySQL primary support and safe SQLite fallback."""

from __future__ import annotations

import logging
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from src.config import Settings, settings as default_settings
from src.database.models import Base

logger = logging.getLogger(__name__)


@dataclass
class DatabaseState:
    engine: Engine
    session_factory: sessionmaker[Session]
    backend: str  # "mysql" | "sqlite"
    url_display: str
    fallback_reason: str = ""


class DatabaseManager:
    """Thread-safe SQLAlchemy engine & session lifecycle manager."""

    def __init__(self, cfg: Settings | None = None) -> None:
        self.cfg = cfg or default_settings
        self._lock = threading.Lock()
        self._state: DatabaseState | None = None

    def _build_mysql_engine(self) -> Engine:
        return create_engine(
            self.cfg.mysql_url,
            pool_pre_ping=True,
            pool_recycle=1800,
            pool_size=5,
            max_overflow=10,
            connect_args={"connect_timeout": 3},
            future=True,
        )

    def _build_sqlite_engine(self, custom_url: str | None = None) -> Engine:
        if custom_url:
            url = custom_url
        else:
            self.cfg.resolved_sqlite_path.parent.mkdir(parents=True, exist_ok=True)
            url = self.cfg.sqlite_url
        return create_engine(
            url,
            connect_args={"check_same_thread": False},
            future=True,
        )

    def initialize(self, override_url: str | None = None) -> DatabaseState:
        with self._lock:
            if self._state is not None and override_url is None:
                return self._state

            if override_url:
                engine = create_engine(
                    override_url,
                    connect_args={"check_same_thread": False} if override_url.startswith("sqlite") else {},
                    future=True,
                )
                Base.metadata.create_all(engine)
                backend = "sqlite" if override_url.startswith("sqlite") else "mysql"
                self._state = DatabaseState(
                    engine=engine,
                    session_factory=sessionmaker(bind=engine, autoflush=False, expire_on_commit=False),
                    backend=backend,
                    url_display=override_url,
                )
                return self._state

            mode = self.cfg.db_engine
            fallback_reason = ""

            if mode in {"mysql", "auto"}:
                try:
                    engine = self._build_mysql_engine()
                    with engine.connect() as conn:
                        conn.execute(text("SELECT 1"))
                    Base.metadata.create_all(engine)
                    self._state = DatabaseState(
                        engine=engine,
                        session_factory=sessionmaker(bind=engine, autoflush=False, expire_on_commit=False),
                        backend="mysql",
                        url_display=f"mysql://{self.cfg.mysql_host}:{self.cfg.mysql_port}/{self.cfg.mysql_database}",
                    )
                    logger.info("Connected to MySQL database %s", self.cfg.mysql_database)
                    return self._state
                except Exception as exc:
                    if mode == "mysql":
                        raise RuntimeError(
                            f"Could not connect to MySQL at {self.cfg.mysql_host}:{self.cfg.mysql_port}. "
                            f"Check .env credentials or switch DB_ENGINE=auto/sqlite. Error: {exc}"
                        ) from exc
                    fallback_reason = f"MySQL unavailable ({type(exc).__name__}); using local SQLite store."
                    logger.warning(fallback_reason)

            engine = self._build_sqlite_engine()
            Base.metadata.create_all(engine)
            self._state = DatabaseState(
                engine=engine,
                session_factory=sessionmaker(bind=engine, autoflush=False, expire_on_commit=False),
                backend="sqlite",
                url_display=str(self.cfg.resolved_sqlite_path),
                fallback_reason=fallback_reason,
            )
            return self._state

    @property
    def state(self) -> DatabaseState:
        if self._state is None:
            return self.initialize()
        return self._state

    @property
    def engine(self) -> Engine:
        return self.state.engine

    @contextmanager
    def session(self) -> Iterator[Session]:
        s = self.state.session_factory()
        try:
            yield s
            s.commit()
        except Exception:
            s.rollback()
            raise
        finally:
            s.close()

    def test_connection(self) -> tuple[bool, str]:
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True, f"Connected ({self.state.backend.upper()}: {self.state.url_display})"
        except Exception as exc:
            return False, f"Connection error: {exc}"

    def dispose(self) -> None:
        with self._lock:
            if self._state is not None:
                self._state.engine.dispose()
                self._state = None


db_manager = DatabaseManager()
