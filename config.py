"""Centralized application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote_plus

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env", override=False)


def _to_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _to_int(value: str | None, default: int) -> int:
    if value is None or not str(value).strip():
        return default
    try:
        return int(value)
    except ValueError:
        return default


@dataclass
class Settings:
    """Typed runtime configuration."""

    app_name: str = field(default_factory=lambda: os.getenv("APP_NAME", "Agentic AI Data Intelligence"))
    app_env: str = field(default_factory=lambda: os.getenv("APP_ENV", "development"))
    app_secret_key: str = field(
        default_factory=lambda: os.getenv("APP_SECRET_KEY", "dev-only-change-in-production-secret-key")
    )
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    # Database
    db_engine: str = field(default_factory=lambda: os.getenv("DB_ENGINE", "auto").strip().lower())
    mysql_host: str = field(default_factory=lambda: os.getenv("MYSQL_HOST", "127.0.0.1"))
    mysql_port: int = field(default_factory=lambda: _to_int(os.getenv("MYSQL_PORT"), 3306))
    mysql_user: str = field(default_factory=lambda: os.getenv("MYSQL_USER", "root"))
    mysql_password: str = field(default_factory=lambda: os.getenv("MYSQL_PASSWORD", ""))
    mysql_database: str = field(default_factory=lambda: os.getenv("MYSQL_DATABASE", "agentic_data_intelligence"))
    sqlite_path: str = field(default_factory=lambda: os.getenv("SQLITE_PATH", "storage/agentic_intelligence.db"))

    # LLM settings
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "openai").strip().lower())
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", "").strip())
    openai_model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip())
    openai_base_url: str = field(default_factory=lambda: os.getenv("OPENAI_BASE_URL", "").strip())
    ollama_base_url: str = field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1").strip())
    ollama_model: str = field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "llama3.1").strip())

    # Security & limits
    max_upload_size_mb: int = field(default_factory=lambda: _to_int(os.getenv("MAX_UPLOAD_SIZE_MB"), 50))
    max_sql_rows: int = field(default_factory=lambda: _to_int(os.getenv("MAX_SQL_ROWS"), 500))
    max_agent_steps: int = field(default_factory=lambda: _to_int(os.getenv("MAX_AGENT_STEPS"), 6))
    session_timeout_minutes: int = field(default_factory=lambda: _to_int(os.getenv("SESSION_TIMEOUT_MINUTES"), 120))
    allow_demo_login: bool = field(default_factory=lambda: _to_bool(os.getenv("ALLOW_DEMO_LOGIN"), True))

    base_dir: Path = field(default_factory=lambda: BASE_DIR)
    data_dir: Path = field(default_factory=lambda: BASE_DIR / "data")
    storage_dir: Path = field(default_factory=lambda: BASE_DIR / "storage")
    uploads_dir: Path = field(default_factory=lambda: BASE_DIR / "storage" / "uploads")
    reports_dir: Path = field(default_factory=lambda: BASE_DIR / "storage" / "reports")

    def ensure_directories(self) -> None:
        for path in (self.storage_dir, self.uploads_dir, self.reports_dir):
            path.mkdir(parents=True, exist_ok=True)

    @property
    def mysql_url(self) -> str:
        user = quote_plus(self.mysql_user)
        password = quote_plus(self.mysql_password)
        return (
            f"mysql+pymysql://{user}:{password}@{self.mysql_host}:{self.mysql_port}"
            f"/{self.mysql_database}?charset=utf8mb4"
        )

    @property
    def resolved_sqlite_path(self) -> Path:
        p = Path(self.sqlite_path)
        return p if p.is_absolute() else (self.base_dir / p)

    @property
    def sqlite_url(self) -> str:
        return f"sqlite:///{self.resolved_sqlite_path.as_posix()}"

    @property
    def has_external_llm(self) -> bool:
        if self.llm_provider == "none":
            return False
        if self.llm_provider == "ollama":
            return bool(self.ollama_base_url)
        return bool(self.openai_api_key)

    def safe_summary(self) -> dict[str, object]:
        """Non-sensitive configuration snapshot for UI display."""
        return {
            "app_name": self.app_name,
            "app_env": self.app_env,
            "db_engine_mode": self.db_engine,
            "mysql_host": self.mysql_host,
            "mysql_port": self.mysql_port,
            "mysql_database": self.mysql_database,
            "llm_provider": self.llm_provider,
            "llm_model": self.ollama_model if self.llm_provider == "ollama" else self.openai_model,
            "external_llm_configured": self.has_external_llm,
            "max_upload_size_mb": self.max_upload_size_mb,
            "max_sql_rows": self.max_sql_rows,
            "max_agent_steps": self.max_agent_steps,
        }


settings = Settings()
settings.ensure_directories()
