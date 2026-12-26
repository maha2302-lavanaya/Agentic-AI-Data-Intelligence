"""Shared helpers for pages that operate on the active session dataset."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.ui.components import render_no_dataset_banner


def get_active_dataset() -> tuple[pd.DataFrame | None, str]:
    """Return the active DataFrame and its display name, if one is loaded."""
    df = st.session_state.get("active_df")
    name = st.session_state.get("active_dataset_name", "Active Dataset")
    if isinstance(df, pd.DataFrame) and not df.empty:
        return df, str(name)
    return None, str(name)


def require_active_dataset() -> tuple[pd.DataFrame | None, str]:
    """Show the standard prompt when a page requires a dataset."""
    df, name = get_active_dataset()
    if df is None:
        render_no_dataset_banner()
    return df, name
