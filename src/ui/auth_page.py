"""Professional Login & Registration page for the enterprise SaaS platform."""

from __future__ import annotations

import streamlit as st

from src.auth.service import DEMO_EMAIL, DEMO_PASSWORD, AuthService
from src.config import settings


def render_auth_page(auth_service: AuthService) -> bool:
    """Render split-screen Login & Registration UI. Returns True if user just authenticated."""
    st.markdown("<div style='height:2.2rem;'></div>", unsafe_allow_html=True)
    left, spacer, right = st.columns([1.15, 0.08, 1.0])

    with left:
        st.markdown(
            """
            <div class="auth-brand-panel">
                <div class="auth-badge">Enterprise AI Platform</div>
                <h1 style="font-size:2.15rem;font-weight:800;color:#F8FAFC;line-height:1.18;margin:0 0 0.7rem 0;">
                    Agentic AI Data Intelligence<br/>
                    <span style="color:#38BDF8;">& Decision Support System</span>
                </h1>
                <p style="color:#94A3B8;font-size:0.96rem;line-height:1.55;margin-bottom:1.6rem;">
                    Upload business datasets, automate cleaning and profiling, interrogate data via a
                    LangGraph multi-tool AI agent, convert natural language into secure read-only SQL,
                    forecast revenue, detect anomalies, and export executive PDF &amp; Excel briefings.
                </p>
                <div class="auth-feature">
                    <span style="color:#38BDF8;font-size:1.1rem;">◆</span>
                    <div><b style="color:#EAF1FA;">LangGraph Agentic Orchestration</b><br/>Safe tool selection, transparent reasoning traces &amp; grounded insights.</div>
                </div>
                <div class="auth-feature">
                    <span style="color:#22D3EE;font-size:1.1rem;">◆</span>
                    <div><b style="color:#EAF1FA;">Secure Read-Only NL-to-SQL</b><br/>AST validation, DDL/DML blocking, table allowlists &amp; row caps.</div>
                </div>
                <div class="auth-feature">
                    <span style="color:#10B981;font-size:1.1rem;">◆</span>
                    <div><b style="color:#EAF1FA;">Predictive ML &amp; Anomaly Detection</b><br/>Time-series forecasting, AutoML benchmarking &amp; Isolation Forest alerts.</div>
                </div>
                <div class="auth-feature">
                    <span style="color:#818CF8;font-size:1.1rem;">◆</span>
                    <div><b style="color:#EAF1FA;">Executive PDF &amp; Excel Reporting</b><br/>One-click board-ready multi-page briefings with embedded charts.</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:
        st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
        login_tab, reg_tab = st.tabs(["🔐 Sign In", "✨ Create Account"])

        with login_tab:
            st.markdown("#### Welcome back")
            st.caption("Sign in to access your AI analytics workspace.")
            with st.form("login_form", clear_on_submit=False):
                email = st.text_input("Work Email", placeholder="you@company.com")
                password = st.text_input("Password", type="password", placeholder="Enter your password")
                submitted = st.form_submit_button("Sign In to Workspace", type="primary", width="stretch")

            if submitted:
                res = auth_service.login(email, password)
                if res.ok and res.user:
                    st.session_state["user"] = res.user
                    st.session_state["session_token"] = res.session_token
                    st.success(res.message)
                    st.rerun()
                else:
                    st.error(res.message)

            if settings.allow_demo_login:
                st.markdown("---")
                st.caption("Evaluating the project? Use the pre-seeded enterprise demo workspace:")
                st.code(f"Email: {DEMO_EMAIL}\nPassword: {DEMO_PASSWORD}", language="text")
                if st.button("🚀 Launch Demo Account", width="stretch"):
                    auth_service.ensure_demo_user()
                    res = auth_service.login(DEMO_EMAIL, DEMO_PASSWORD)
                    if res.ok and res.user:
                        st.session_state["user"] = res.user
                        st.session_state["session_token"] = res.session_token
                        st.rerun()

        with reg_tab:
            st.markdown("#### Create your account")
            st.caption("Password requires 8+ chars with uppercase, lowercase, and a number.")
            with st.form("register_form", clear_on_submit=False):
                full_name = st.text_input("Full Name", placeholder="Priya Sharma")
                org = st.text_input("Organization / College", placeholder="Apex Analytics")
                reg_email = st.text_input("Email Address", placeholder="priya@company.com")
                reg_pw = st.text_input("Password", type="password", placeholder="Create a strong password")
                reg_pw2 = st.text_input("Confirm Password", type="password", placeholder="Repeat password")
                reg_btn = st.form_submit_button("Create Account", type="primary", width="stretch")

            if reg_btn:
                res = auth_service.register(full_name, reg_email, reg_pw, reg_pw2, organization=org)
                if res.ok and res.user:
                    st.session_state["user"] = res.user
                    st.session_state["session_token"] = res.session_token
                    st.success(res.message)
                    st.rerun()
                else:
                    st.error(res.message)

    return bool(st.session_state.get("user"))
