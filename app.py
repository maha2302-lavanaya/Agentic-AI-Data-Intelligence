"""Main Streamlit entrypoint for Agentic AI Data Intelligence & Decision Support System."""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="Agentic AI Data Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

from src.auth.service import AuthService  # noqa: E402
from src.config import settings  # noqa: E402
from src.database.connection import db_manager  # noqa: E402
from src.database.repository import DataRepository  # noqa: E402
from src.ui.auth_page import render_auth_page  # noqa: E402
from src.ui.pages.ai_assistant import render_ai_assistant_page  # noqa: E402
from src.ui.pages.bi_dashboard import render_bi_dashboard_page  # noqa: E402
from src.ui.pages.dashboard import render_dashboard_page  # noqa: E402
from src.ui.pages.data_studio import render_data_studio_page  # noqa: E402
from src.ui.pages.nl_to_sql_page import render_nl_to_sql_page  # noqa: E402
from src.ui.pages.predictive_anomaly import render_predictive_anomaly_page  # noqa: E402
from src.ui.pages.reports_history import render_reports_history_page  # noqa: E402
from src.ui.pages.settings_page import render_settings_page  # noqa: E402
from src.ui.styles import inject_theme  # noqa: E402


@st.cache_resource
def bootstrap_services() -> tuple[DataRepository, AuthService]:
    """Initialize DB engine once per server lifecycle and seed the demo account."""
    settings.ensure_directories()
    db_manager.initialize()
    repo = DataRepository(db_manager)
    auth = AuthService(repo)
    if settings.allow_demo_login:
        auth.ensure_demo_user()
    return repo, auth


NAV_ITEMS = [
    ("Dashboard", "🏠 Dashboard"),
    ("Data Studio", "📂 Data Studio"),
    ("AI Agent", "🤖 AI Agent"),
    ("NL-to-SQL", "🗄️ NL-to-SQL"),
    ("BI & Sales", "📊 BI & Sales"),
    ("Predictive & Anomaly", "🔮 Predictive & Anomaly"),
    ("Reports & History", "📄 Reports & History"),
    ("Settings", "⚙️ Settings"),
]


def main() -> None:
    inject_theme()
    repo, auth = bootstrap_services()

    user = st.session_state.get("user")
    if not user:
        render_auth_page(auth)
        return

    # Support programmatic navigation buttons from pages
    nav_keys = [k for k, _ in NAV_ITEMS]
    nav_labels = {k: lbl for k, lbl in NAV_ITEMS}
    if "nav_target" in st.session_state and st.session_state["nav_target"] in nav_keys:
        st.session_state["sidebar_nav"] = st.session_state.pop("nav_target")
    if "sidebar_nav" not in st.session_state:
        st.session_state["sidebar_nav"] = "Dashboard"

    with st.sidebar:
        st.markdown(
            """
            <div class="brand-box">
                <div class="brand-name">🧠 Agentic AI DSS</div>
                <div class="brand-sub">Autonomous Data Intelligence</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        choice = st.radio(
            "Navigation",
            options=nav_keys,
            format_func=lambda k: nav_labels[k],
            key="sidebar_nav",
        )

        st.markdown("---")
        ds_name = st.session_state.get("active_dataset_name")
        active_df = st.session_state.get("active_df")
        if ds_name and active_df is not None:
            st.markdown(
                f"<div style='font-size:0.78rem;color:#93C5FD;font-weight:700;'>ACTIVE DATASET</div>"
                f"<div style='font-size:0.88rem;color:#F1F5F9;font-weight:600;margin-top:0.1rem;'>{ds_name}</div>"
                f"<div style='font-size:0.75rem;color:#94A3B8;'>{len(active_df):,} rows × {len(active_df.columns)} cols</div>",
                unsafe_allow_html=True,
            )
        else:
            st.caption("No dataset loaded yet.")

        st.markdown("---")
        st.markdown(
            f"<div style='font-size:0.84rem;color:#F1F5F9;font-weight:600;'>{user['full_name']}</div>"
            f"<div style='font-size:0.75rem;color:#94A3B8;'>{user['email']}</div>"
            f"<div style='font-size:0.72rem;color:#38BDF8;text-transform:uppercase;margin-top:0.15rem;'>{user['role']} · {repo.db.state.backend.upper()}</div>",
            unsafe_allow_html=True,
        )
        if st.button("Sign Out", width="stretch"):
            for key in ("user", "session_token", "agent_chat", "last_sql_result", "ready_pdf", "ready_xlsx"):
                st.session_state.pop(key, None)
            st.rerun()

    # Route selected page
    if choice == "Dashboard":
        render_dashboard_page(repo, user)
    elif choice == "Data Studio":
        render_data_studio_page(repo, user)
    elif choice == "AI Agent":
        render_ai_assistant_page(repo, user)
    elif choice == "NL-to-SQL":
        render_nl_to_sql_page(repo, user)
    elif choice == "BI & Sales":
        render_bi_dashboard_page(repo, user)
    elif choice == "Predictive & Anomaly":
        render_predictive_anomaly_page(repo, user)
    elif choice == "Reports & History":
        render_reports_history_page(repo, user)
    elif choice == "Settings":
        render_settings_page(repo, auth, user)


if __name__ == "__main__":
    main()
