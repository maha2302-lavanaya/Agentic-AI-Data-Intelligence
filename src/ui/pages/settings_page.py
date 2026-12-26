"""Account profile and runtime configuration settings."""

from __future__ import annotations

import streamlit as st

from src.auth.service import AuthService
from src.config import settings
from src.database.repository import DataRepository
from src.ui.components import render_hero


def render_settings_page(
    repo: DataRepository,
    auth: AuthService,
    user: dict[str, object],
) -> None:
    render_hero("ACCOUNT & SYSTEM", "Settings", "Manage your profile and review non-sensitive runtime configuration.")
    with st.form("profile_settings"):
        full_name = st.text_input("Full name", value=str(user.get("full_name", "")))
        organization = st.text_input("Organization", value=str(user.get("organization", "")))
        submitted = st.form_submit_button("Save profile", type="primary")
    if submitted:
        result = auth.update_profile(int(user["id"]), full_name, organization)
        if result.ok and result.user:
            st.session_state["user"] = result.user
            st.success(result.message)
            st.rerun()
        else:
            st.error(result.message)

    st.subheader("Workspace")
    st.json(settings.safe_summary())
    datasets = repo.list_datasets(int(user["id"]), limit=50)
    st.caption(f"{len(datasets):,} dataset(s) registered to this account.")
