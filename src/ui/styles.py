"""Premium dark navy & blue enterprise SaaS CSS theme and subtle animations."""

from __future__ import annotations

import streamlit as st

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --bg-base: #060D1F;
    --bg-surface: #0B162C;
    --bg-card: rgba(13, 26, 51, 0.88);
    --bg-card-hover: rgba(19, 36, 70, 0.95);
    --border-subtle: rgba(56, 189, 248, 0.16);
    --border-strong: rgba(59, 130, 246, 0.42);
    --accent-blue: #3B82F6;
    --accent-cyan: #22D3EE;
    --accent-indigo: #6366F1;
    --accent-green: #10B981;
    --accent-amber: #F59E0B;
    --accent-red: #EF4444;
    --text-primary: #EAF1FA;
    --text-muted: #94A3B8;
}

html, body, [class*="css"] {
    font-family: 'Inter', 'Segoe UI', system-ui, sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse 80% 50% at 15% -5%, rgba(37, 99, 235, 0.18), transparent 60%),
        radial-gradient(ellipse 60% 45% at 90% 5%, rgba(6, 182, 212, 0.12), transparent 60%),
        linear-gradient(180deg, #050B1A 0%, #071024 55%, #060D1F 100%);
    color: var(--text-primary);
}

/* Smooth fade-in animation */
@keyframes fadeSlideUp {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes pulseDot {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.55; transform: scale(0.9); }
}

/* Hide default chrome */
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] {
    background: rgba(6, 13, 31, 0.72);
    backdrop-filter: blur(10px);
}

/* Sidebar styling */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #081229 0%, #050C1D 100%);
    border-right: 1px solid var(--border-subtle);
}
section[data-testid="stSidebar"] .stRadio > label {
    display: none;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label {
    padding: 0.58rem 0.85rem;
    border-radius: 10px;
    margin-bottom: 0.25rem;
    border: 1px solid transparent;
    transition: all 0.2s ease;
    color: #CBD5E1;
    font-weight: 500;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: rgba(59, 130, 246, 0.12);
    border-color: rgba(59, 130, 246, 0.28);
    color: #FFFFFF;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"],
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(90deg, rgba(37, 99, 235, 0.30) 0%, rgba(6, 182, 212, 0.14) 100%);
    border-color: rgba(56, 189, 248, 0.48);
    color: #FFFFFF;
    font-weight: 600;
}

/* Hero Banner */
.hero-card {
    background: linear-gradient(135deg, rgba(15, 31, 62, 0.96) 0%, rgba(11, 22, 44, 0.92) 60%, rgba(23, 37, 84, 0.90) 100%);
    border: 1px solid var(--border-subtle);
    border-left: 4px solid var(--accent-blue);
    border-radius: 16px;
    padding: 1.35rem 1.65rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 12px 32px rgba(2, 6, 23, 0.45);
    animation: fadeSlideUp 0.45s ease;
}
.hero-eyebrow {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--accent-cyan);
    margin-bottom: 0.3rem;
}
.hero-title {
    font-size: 1.65rem;
    font-weight: 800;
    color: #F8FAFC;
    line-height: 1.2;
    margin: 0;
}
.hero-subtitle {
    font-size: 0.93rem;
    color: var(--text-muted);
    margin-top: 0.35rem;
    margin-bottom: 0;
}

/* KPI Cards */
.kpi-card {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-top: 2px solid var(--accent-blue);
    border-radius: 14px;
    padding: 1.05rem 1.2rem;
    transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
    box-shadow: 0 8px 24px rgba(2, 6, 23, 0.35);
    animation: fadeSlideUp 0.45s ease;
    height: 100%;
}
.kpi-card:hover {
    transform: translateY(-3px);
    border-color: var(--border-strong);
    background: var(--bg-card-hover);
    box-shadow: 0 14px 30px rgba(29, 78, 216, 0.22);
}
.kpi-label {
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-muted);
    margin-bottom: 0.35rem;
}
.kpi-value {
    font-size: 1.65rem;
    font-weight: 800;
    color: #F8FAFC;
    line-height: 1.15;
}
.kpi-delta {
    display: inline-block;
    margin-top: 0.4rem;
    font-size: 0.76rem;
    font-weight: 600;
    padding: 0.14rem 0.5rem;
    border-radius: 999px;
}
.delta-pos { background: rgba(16, 185, 129, 0.16); color: #34D399; }
.delta-neg { background: rgba(239, 68, 68, 0.16); color: #F87171; }
.delta-neu { background: rgba(56, 189, 248, 0.15); color: #7DD3FC; }

/* Glass Panels & Section Cards */
.glass-panel {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 1.15rem 1.3rem;
    margin-bottom: 1rem;
    animation: fadeSlideUp 0.4s ease;
}

/* Status Pill */
.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.24rem 0.65rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    border: 1px solid rgba(56, 189, 248, 0.3);
    background: rgba(14, 30, 62, 0.85);
    color: #BAE6FD;
    margin-right: 0.35rem;
}
.status-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    display: inline-block;
    animation: pulseDot 2s infinite;
}
.dot-green { background: #10B981; }
.dot-amber { background: #F59E0B; }
.dot-blue { background: #38BDF8; }

/* Insight Cards */
.insight-item {
    background: rgba(11, 22, 44, 0.92);
    border: 1px solid var(--border-subtle);
    border-left: 3px solid var(--accent-blue);
    border-radius: 10px;
    padding: 0.8rem 1rem;
    margin-bottom: 0.6rem;
}
.insight-positive { border-left-color: #10B981; }
.insight-warning { border-left-color: #F59E0B; }
.insight-critical { border-left-color: #EF4444; }
.insight-tag {
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #7DD3FC;
}
.insight-title {
    font-size: 0.95rem;
    font-weight: 700;
    color: #F1F5F9;
    margin: 0.15rem 0;
}
.insight-body {
    font-size: 0.84rem;
    color: #CBD5E1;
    line-height: 1.45;
}

/* Agent trace step */
.trace-step {
    background: rgba(10, 20, 42, 0.9);
    border: 1px solid rgba(59, 130, 246, 0.22);
    border-radius: 8px;
    padding: 0.5rem 0.75rem;
    margin-bottom: 0.38rem;
    font-size: 0.82rem;
}

/* Brand block in sidebar */
.brand-box {
    padding: 0.85rem 0.75rem;
    border-radius: 12px;
    background: linear-gradient(135deg, rgba(29, 78, 216, 0.26), rgba(6, 182, 212, 0.12));
    border: 1px solid rgba(56, 189, 248, 0.30);
    margin-bottom: 0.9rem;
}
.brand-name {
    font-size: 1.02rem;
    font-weight: 800;
    color: #F8FAFC;
    letter-spacing: -0.01em;
}
.brand-sub {
    font-size: 0.72rem;
    color: #93C5FD;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-top: 0.15rem;
}

/* Buttons */
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {
    background: linear-gradient(90deg, #2563EB 0%, #0EA5E9 100%);
    border: none;
    color: #FFFFFF;
    font-weight: 600;
    border-radius: 10px;
    padding: 0.5rem 1.1rem;
    box-shadow: 0 6px 18px rgba(37, 99, 235, 0.35);
    transition: all 0.2s ease;
}
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover {
    transform: translateY(-1px);
    box-shadow: 0 10px 24px rgba(14, 165, 233, 0.42);
}

/* Auth container */
.auth-brand-panel {
    background: linear-gradient(145deg, #0D2047 0%, #08142E 55%, #0B1B3B 100%);
    border: 1px solid rgba(56, 189, 248, 0.28);
    border-radius: 20px;
    padding: 2.3rem 2.1rem;
    box-shadow: 0 20px 50px rgba(2, 6, 23, 0.6);
    animation: fadeSlideUp 0.5s ease;
}
.auth-feature {
    display: flex;
    align-items: flex-start;
    gap: 0.7rem;
    margin-bottom: 0.85rem;
    color: #CBD5E1;
    font-size: 0.88rem;
}
.auth-badge {
    display: inline-block;
    background: rgba(56, 189, 248, 0.16);
    border: 1px solid rgba(56, 189, 248, 0.4);
    color: #7DD3FC;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 0.9rem;
}
</style>
"""


def inject_theme() -> None:
    """Inject the enterprise dark navy & blue SaaS CSS into Streamlit."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
