import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import time
import logging

from database import db_manager
from security import auth
from model.train import initial_train
from controller.main_controller import (
    process_transaction,
    manual_retrain,
    get_system_stats,
    get_drift_detector,
)
from simulation.node_simulator import NodeSimulator
from utils.preprocessing import generate_synthetic_transaction

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ── Bootstrap ──────────────────────────────────────────────────────────────────
def _bootstrap() -> None:
    db_manager.init_db()
    auth.create_default_user()
    active = db_manager.get_active_model()
    if not active:
        with st.spinner("Running initial model training..."):
            initial_train()


# ── CSS ────────────────────────────────────────────────────────────────────────
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stApp {
    background-color: #0D1117 !important;
    color: #F0F6FC !important;
    font-family: 'Inter', sans-serif !important;
}

/* Hide Streamlit branding */
#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display: none; }
.viewerBadge_container__1QSob { display: none; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #0B0F14 !important;
    border-right: 1px solid #21262D;
    min-width: 240px !important;
}
section[data-testid="stSidebar"] .css-1d391kg {
    padding-top: 2rem;
}

/* Cards */
.metric-card {
    background: #161B22;
    border: 1px solid #21262D;
    border-radius: 12px;
    padding: 20px 24px;
    min-height: 110px;
    transition: border-color 0.2s ease;
}
.metric-card:hover { border-color: #1F6FEB; }
.metric-label {
    font-size: 12px;
    font-weight: 500;
    color: #8B949E;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 8px;
}
.metric-value {
    font-size: 28px;
    font-weight: 700;
    color: #F0F6FC;
    line-height: 1;
}
.metric-sub {
    font-size: 12px;
    margin-top: 6px;
    color: #8B949E;
}
.metric-value-red  { color: #EF4444; }
.metric-value-green{ color: #22C55E; }
.metric-value-blue { color: #1F6FEB; }

/* Status dots */
.status-row {
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 14px;
    font-weight: 500;
    color: #F0F6FC;
}
.dot {
    width: 10px; height: 10px;
    border-radius: 50%;
    display: inline-block;
    flex-shrink: 0;
}
.dot-green  { background: #22C55E; }
.dot-red    { background: #EF4444; animation: pulse-red 1.2s infinite; }
.dot-yellow { background: #FACC15; animation: pulse-yellow 1.2s infinite; }
@keyframes pulse-red    { 0%,100%{box-shadow:0 0 0 0 rgba(239,68,68,0.5)}  50%{box-shadow:0 0 0 6px rgba(239,68,68,0);} }
@keyframes pulse-yellow { 0%,100%{box-shadow:0 0 0 0 rgba(250,204,21,0.5)} 50%{box-shadow:0 0 0 6px rgba(250,204,21,0);} }

/* Section headings */
.section-title {
    font-size: 20px;
    font-weight: 600;
    color: #F0F6FC;
    margin: 24px 0 12px 0;
    padding-bottom: 8px;
    border-bottom: 1px solid #21262D;
}

/* Logo */
.logo-block {
    padding: 24px 16px 16px 16px;
}
.logo-text {
    font-size: 22px;
    font-weight: 700;
    letter-spacing: 4px;
    color: #F0F6FC;
}
.logo-sub {
    font-size: 11px;
    color: #6E7681;
    margin-top: 4px;
    letter-spacing: 0.05em;
}

/* Buttons */
.stButton > button {
    background-color: #1F6FEB !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 10px 16px !important;
    font-weight: 600 !important;
    font-family: 'Inter', sans-serif !important;
    transition: filter 0.2s ease !important;
}
.stButton > button:hover {
    filter: brightness(1.15) !important;
}

/* Danger button override */
.danger-btn .stButton > button {
    background-color: #161B22 !important;
    border: 1px solid #30363D !important;
    color: #EF4444 !important;
}

/* Dataframe */
.stDataFrame table {
    background: #161B22 !important;
    color: #F0F6FC !important;
}

/* Auth form */
.auth-card {
    max-width: 400px;
    margin: 80px auto;
    background: #161B22;
    border: 1px solid #21262D;
    border-radius: 12px;
    padding: 40px;
}
.auth-title {
    font-size: 28px;
    font-weight: 700;
    letter-spacing: 4px;
    text-align: center;
    margin-bottom: 4px;
}
.auth-sub {
    text-align: center;
    font-size: 13px;
    color: #6E7681;
    margin-bottom: 28px;
}
</style>
"""

# ── Plot helpers ───────────────────────────────────────────────────────────────
PLOT_LAYOUT = dict(
    paper_bgcolor="#161B22",
    plot_bgcolor="#0D1117",
    font=dict(family="Inter", color="#8B949E", size=12),
    margin=dict(l=16, r=16, t=32, b=16),
    xaxis=dict(gridcolor="#21262D", linecolor="#21262D", showgrid=True),
    yaxis=dict(gridcolor="#21262D", linecolor="#21262D", showgrid=True),
)


def _fraud_probability_chart(transactions: list[dict]) -> go.Figure:
    recent = transactions[-100:] if len(transactions) > 100 else transactions
    x = list(range(len(recent)))
    probs = [t.get("probability", 0) for t in recent]
    colors = ["#EF4444" if p >= 0.5 else "#1F6FEB" for p in probs]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x, y=probs,
            mode="lines+markers",
            line=dict(color="#1F6FEB", width=1.5),
            marker=dict(color=colors, size=4),
            name="Fraud Probability",
        )
    )
    fig.add_hline(y=0.5, line_dash="dash", line_color="#EF4444",
                  annotation_text="Threshold 0.5", annotation_font_color="#EF4444")
    fig.update_layout(
        title="Fraud Probability — Last 100 Transactions",
        title_font=dict(size=14, color="#F0F6FC", weight="bold"),
        showlegend=False, **PLOT_LAYOUT
    )
    return fig


def _accuracy_chart(transactions: list[dict]) -> go.Figure:
    if len(transactions) < 10:
        fig = go.Figure()
        fig.update_layout(title="Accuracy Monitor (insufficient data)", **PLOT_LAYOUT)
        return fig

    window = 20
    accs = []
    for i in range(window, len(transactions) + 1):
        chunk = transactions[i - window: i]
        correct = sum(1 for t in chunk if t.get("prediction") == t.get("is_fraud"))
        accs.append(correct / window * 100)

    x = list(range(len(accs)))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x, y=accs,
            mode="lines",
            line=dict(color="#22C55E", width=1.5),
            fill="tozeroy",
            fillcolor="rgba(34,197,94,0.06)",
            name="Accuracy %",
        )
    )
    fig.add_hline(y=85, line_dash="dash", line_color="#FACC15",
                  annotation_text="85% threshold", annotation_font_color="#FACC15")
    fig.update_layout(
        title="Rolling Accuracy Monitor (window=20)",
        title_font=dict(size=14, color="#F0F6FC", weight="bold"),
        yaxis=dict(range=[0, 105], **PLOT_LAYOUT["yaxis"]),
        showlegend=False, **PLOT_LAYOUT
    )
    return fig


def _distribution_chart(transactions: list[dict]) -> go.Figure:
    fraud = sum(1 for t in transactions if t.get("is_fraud") == 1)
    legit = len(transactions) - fraud
    fig = go.Figure(go.Bar(
        x=["Legitimate", "Fraudulent"],
        y=[legit, fraud],
        marker_color=["#1F6FEB", "#EF4444"],
        width=0.4,
    ))
    fig.update_layout(
        title="Transaction Distribution",
        title_font=dict(size=14, color="#F0F6FC", weight="bold"),
        showlegend=False, **PLOT_LAYOUT
    )
    return fig


# ── Auth page ─────────────────────────────────────────────────────────────────
def _auth_page() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown("""
    <div class="auth-card">
        <div class="auth-title">LEGIT</div>
        <div class="auth-sub">Adaptive Fraud Intelligence</div>
    </div>
    """, unsafe_allow_html=True)

    with st.form("login_form", clear_on_submit=False):
        username = st.text_input("Username", placeholder="admin")
        password = st.text_input("Password", type="password", placeholder="••••••••")
        submitted = st.form_submit_button("Sign In")

    if submitted:
        token = auth.authenticate(username, password)
        if token:
            st.session_state["token"] = token
            st.session_state["username"] = username
            st.rerun()
        else:
            st.error("Invalid credentials.")


# ── Sidebar ───────────────────────────────────────────────────────────────────
def _sidebar(simulator: NodeSimulator) -> str:
    with st.sidebar:
        st.markdown("""
        <div class="logo-block">
            <div class="logo-text">LEGIT</div>
            <div class="logo-sub">Adaptive Fraud Intelligence</div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("<hr style='border-color:#21262D; margin:0 0 16px 0'/>", unsafe_allow_html=True)

        page = st.radio(
            "Navigation",
            ["Dashboard", "Transactions", "Model Versions", "Drift Events", "Settings"],
            label_visibility="collapsed",
        )
        st.markdown("<hr style='border-color:#21262D; margin:16px 0'/>", unsafe_allow_html=True)

        # Simulation controls
        st.markdown('<div class="metric-label">SIMULATION</div>', unsafe_allow_html=True)
        if not simulator.is_running():
            if st.button("Start Simulation"):
                simulator.start()
                st.toast("Simulation started.", icon=None)
        else:
            st.markdown('<div class="status-row"><span class="dot dot-green"></span>Nodes active</div>', unsafe_allow_html=True)
            if st.button("Stop Simulation"):
                simulator.stop()
                st.toast("Simulation stopped.", icon=None)

        st.markdown("<hr style='border-color:#21262D; margin:16px 0'/>", unsafe_allow_html=True)
        st.markdown(
            f'<div class="metric-label">SIGNED IN AS</div>'
            f'<div style="font-size:13px;color:#F0F6FC">{st.session_state.get("username","")}</div>',
            unsafe_allow_html=True
        )
        if st.button("Sign Out"):
            st.session_state.clear()
            st.rerun()

    return page


# ── Dashboard page ─────────────────────────────────────────────────────────────
def _page_dashboard(stats: dict, transactions: list[dict]) -> None:
    st.markdown('<div class="section-title">System Overview</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Total Transactions</div>
            <div class="metric-value">{stats['total_transactions']:,}</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        rate = stats['fraud_rate']
        cls = "metric-value-red" if rate > 5 else "metric-value-green"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Fraud Rate</div>
            <div class="metric-value {cls}">{rate:.1f}%</div>
            <div class="metric-sub">{stats['fraud_count']} flagged</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        acc = stats['current_accuracy']
        a_cls = "metric-value-green" if acc >= 85 else "metric-value-red"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Rolling Accuracy</div>
            <div class="metric-value {a_cls}">{acc:.1f}%</div>
            <div class="metric-sub">Model: {stats['active_model']} ({stats['active_model_accuracy']:.1f}%)</div>
        </div>""", unsafe_allow_html=True)
    with c4:
        drift = stats['drift_detected']
        dot_class = "dot-red" if drift else "dot-green"
        drift_label = "DRIFT DETECTED" if drift else "HEALTHY"
        drift_color = "#EF4444" if drift else "#22C55E"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">System Status</div>
            <div class="status-row" style="margin-top:12px; font-size:18px; font-weight:700; color:{drift_color}">
                <span class="dot {dot_class}"></span>{drift_label}
            </div>
            <div class="metric-sub">{stats.get('drift_reason','') or 'No anomalies detected'}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br/>", unsafe_allow_html=True)

    # Charts row 1
    col_l, col_r = st.columns([2, 1])
    with col_l:
        if transactions:
            st.plotly_chart(_fraud_probability_chart(transactions), use_container_width=True)
        else:
            st.info("No transactions yet. Start simulation to generate data.")
    with col_r:
        if transactions:
            st.plotly_chart(_distribution_chart(transactions), use_container_width=True)

    # Chart row 2
    if transactions:
        st.plotly_chart(_accuracy_chart(transactions), use_container_width=True)

    # Retrain controls
    st.markdown('<div class="section-title">Model Controls</div>', unsafe_allow_html=True)
    col_btn, col_status = st.columns([1, 3])
    with col_btn:
        if st.button("Trigger Manual Retrain"):
            with st.spinner("Retraining model..."):
                result = manual_retrain()
            if result["success"]:
                st.success(
                    f"Retrain complete. {result['old_accuracy']:.3f} → {result['new_accuracy']:.3f}. "
                    f"Version: {result['version']}"
                )
            else:
                st.warning(f"Retrain skipped: {result.get('reason','')}")


# ── Transactions page ─────────────────────────────────────────────────────────
def _page_transactions(transactions: list[dict]) -> None:
    st.markdown('<div class="section-title">Transaction Log</div>', unsafe_allow_html=True)
    if not transactions:
        st.info("No transactions recorded yet.")
        return

    df = pd.DataFrame(transactions)
    cols = ["id", "timestamp", "node_id", "amount", "probability", "prediction", "is_fraud"]
    df = df[[c for c in cols if c in df.columns]]
    df["amount"] = df["amount"].apply(lambda x: f"${x:,.2f}")
    df["probability"] = df["probability"].apply(lambda x: f"{x:.4f}")
    df["prediction"] = df["prediction"].apply(lambda x: "FRAUD" if x else "Legitimate")

    st.dataframe(df, use_container_width=True, height=500)
    st.caption(f"{len(df)} total transactions")


# ── Model versions page ───────────────────────────────────────────────────────
def _page_models() -> None:
    st.markdown('<div class="section-title">Model Version Registry</div>', unsafe_allow_html=True)
    from model import version_manager
    versions = version_manager.list_versions()

    if not versions:
        st.info("No model versions registered.")
        return

    for v in versions:
        active_badge = (
            '<span style="background:#1F6FEB;color:white;border-radius:4px;'
            'padding:2px 8px;font-size:11px;font-weight:600;margin-left:8px">ACTIVE</span>'
            if v["is_active"] else ""
        )
        acc_color = "#22C55E" if v["accuracy"] >= 0.85 else "#EF4444"
        st.markdown(f"""
        <div class="metric-card" style="margin-bottom:12px">
            <div style="display:flex;align-items:center;justify-content:space-between">
                <span style="font-size:16px;font-weight:600">{v['version_name']}{active_badge}</span>
                <span style="color:{acc_color};font-weight:700;font-size:18px">{v['accuracy']*100:.2f}%</span>
            </div>
            <div class="metric-sub" style="margin-top:8px">Created: {v['created_at']} &nbsp;|&nbsp; Path: {v['model_path']}</div>
        </div>""", unsafe_allow_html=True)

        if not v["is_active"]:
            if st.button(f"Rollback to {v['version_name']}", key=f"rb_{v['id']}"):
                success = version_manager.rollback_to_version(v["id"])
                from model.predict import invalidate_model_cache
                invalidate_model_cache()
                if success:
                    st.success(f"Rolled back to {v['version_name']}.")
                    st.rerun()
                else:
                    st.error("Rollback failed.")


# ── Drift events page ─────────────────────────────────────────────────────────
def _page_drift() -> None:
    st.markdown('<div class="section-title">Drift Event Log</div>', unsafe_allow_html=True)
    events = db_manager.get_drift_events(limit=50)
    if not events:
        st.markdown(
            '<div class="status-row"><span class="dot dot-green"></span>'
            'No drift events recorded.</div>',
            unsafe_allow_html=True
        )
        return

    df = pd.DataFrame(events)
    st.dataframe(df[["id", "detected_at", "reason", "current_accuracy", "action_taken"]],
                 use_container_width=True)


# ── Settings page ─────────────────────────────────────────────────────────────
def _page_settings() -> None:
    st.markdown('<div class="section-title">System Configuration</div>', unsafe_allow_html=True)
    import config as cfg

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Current Configuration</div>
        <div style="margin-top:12px">
        <table style="width:100%;border-collapse:collapse;font-size:13px">
            <tr><td style="color:#8B949E;padding:6px 0">Fraud Threshold</td><td style="color:#F0F6FC">{cfg.FRAUD_THRESHOLD}</td></tr>
            <tr><td style="color:#8B949E;padding:6px 0">Drift Accuracy Threshold</td><td style="color:#22C55E">{cfg.DRIFT_ACCURACY_THRESHOLD * 100:.0f}%</td></tr>
            <tr><td style="color:#8B949E;padding:6px 0">Retrain Window</td><td style="color:#F0F6FC">{cfg.RETRAIN_WINDOW_SIZE} transactions</td></tr>
            <tr><td style="color:#8B949E;padding:6px 0">ADWIN Delta</td><td style="color:#F0F6FC">{cfg.ADWIN_DELTA}</td></tr>
            <tr><td style="color:#8B949E;padding:6px 0">Rolling Window Size</td><td style="color:#F0F6FC">{cfg.ROLLING_WINDOW_SIZE}</td></tr>
            <tr><td style="color:#8B949E;padding:6px 0">Simulation Nodes</td><td style="color:#1F6FEB">{', '.join(cfg.NODE_IDS)}</td></tr>
            <tr><td style="color:#8B949E;padding:6px 0">Database</td><td style="color:#F0F6FC">{cfg.DB_PATH}</td></tr>
        </table>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ── Main ───────────────────────────────────────────────────────────────────────
def main() -> None:
    st.set_page_config(
        page_title="LEGIT — Fraud Intelligence",
        page_icon=None,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    _bootstrap()

    if "simulator" not in st.session_state:
        st.session_state["simulator"] = NodeSimulator()
    simulator: NodeSimulator = st.session_state["simulator"]

    if "token" not in st.session_state:
        _auth_page()
        return

    try:
        auth.verify_token(st.session_state["token"])
    except ValueError:
        st.session_state.clear()
        st.rerun()

    # Drain simulation queue & process transactions each refresh
    if simulator.is_running():
        batch = simulator.drain(max_items=30)
        for tx in batch:
            try:
                process_transaction(tx)
            except Exception as exc:
                logger.error("Transaction processing error: %s", exc)

    # Load current data
    transactions = db_manager.get_all_transactions()
    stats = get_system_stats()

    page = _sidebar(simulator)

    if page == "Dashboard":
        _page_dashboard(stats, transactions)
    elif page == "Transactions":
        _page_transactions(transactions)
    elif page == "Model Versions":
        _page_models()
    elif page == "Drift Events":
        _page_drift()
    elif page == "Settings":
        _page_settings()

    # Auto-refresh every 3 seconds while simulation is running
    if simulator.is_running():
        time.sleep(0.5)
        st.rerun()


if __name__ == "__main__":
    main()
