"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.auth.service import AuthService
from src.database.connection import DatabaseManager
from src.database.repository import DataRepository

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture()
def temp_db(tmp_path: Path) -> DatabaseManager:
    db_file = tmp_path / "test_agentic.db"
    mgr = DatabaseManager()
    mgr.initialize(override_url=f"sqlite:///{db_file.as_posix()}")
    yield mgr
    mgr.dispose()


@pytest.fixture()
def repo(temp_db: DatabaseManager) -> DataRepository:
    return DataRepository(temp_db)


@pytest.fixture()
def auth_service(repo: DataRepository) -> AuthService:
    return AuthService(repo)


@pytest.fixture()
def sales_df() -> pd.DataFrame:
    return pd.read_csv(PROJECT_ROOT / "data" / "enterprise_sales_data.csv")


@pytest.fixture()
def customer_df() -> pd.DataFrame:
    return pd.read_csv(PROJECT_ROOT / "data" / "customer_intelligence.csv")


@pytest.fixture()
def messy_df() -> pd.DataFrame:
    return pd.read_csv(PROJECT_ROOT / "data" / "messy_retail_sample.csv")
