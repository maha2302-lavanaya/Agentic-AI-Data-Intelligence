"""Syntax compilation and Streamlit AppTest startup smoke checks."""

from __future__ import annotations

import py_compile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_all_python_files_compile():
    py_files = [
        p
        for p in PROJECT_ROOT.rglob("*.py")
        if "__pycache__" not in p.parts and ".venv" not in p.parts
    ]
    assert len(py_files) >= 25
    for f in py_files:
        py_compile.compile(str(f), doraise=True)


def test_streamlit_app_boots_cleanly():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20)
    at.run()
    assert len(at.exception) == 0, f"AppTest exceptions: {at.exception}"
