import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import time
from datetime import datetime
from config.settings import Config
from src.fusion.combiner import FusionLayer

# ─── Page Config ────────────────────────────────────────────
st.set_page_config(
    page_title = "HFT Market Monitor",
    page_icon  = "📈",
    layout     = "wide",
    initial_sidebar_state = "expanded"
)

# ─── Custom CSS ─────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .metric-card {
        background: #1e2130;
        border-radius: 10px;
        padding: 15px;
        border-left: 4px solid #00d4ff;
    }
    .alert-card {
        background: #2d1b1b;
        border-radius: 10px;
        padding: 15px;
        border-left: 4px solid #ff4444;
    }
    .safe-card {
        background: #1b2d1b;
        border-radius: 10px;
        padding: 15px;
        border-left: 4px solid #00ff88;
    }
    .title-text {
        font-size: 2rem;
        font-weight: bold;
        color: #00d4ff;
    }
</style>
""", unsafe_allow_html=True)


# ─── Load Data & Models ─────────────────────────────────────
@st.cache_resource
def load_fusion():
    """Models ek baar load karo — cache karo"""
    data_path = f"{Config.DATA_DIR}features_LOB_BTCUSDT.csv"
    df        = pd.read_csv(data_path, parse_dates=["timestamp"])
    df        = df[df["price_direction"] != -1].reset_index(drop=True)
    fusion    = FusionLayer()
    fusion.load_models(df)
    return fusion, df

@st.cache_data
def load_results():
    """Fusion results load karo"""
    path = f"{Config.DATA_DIR}fusion_results.csv"
    df   = pd.read_csv(path, parse_dates=["timestamp"])
    return df


# ─── Sidebar ────────────────────────────────────────────────
def render_sidebar():
    st.sidebar.markdown("## ⚙️ Controls")
    st.sidebar.markdown("---")

    lookback = st.sidebar.slider(
        "Lookback Window (rows)",
        min_value = 100,
        max_value = 2000,
        value     = 500,
        step      = 100
    )

    manip_thresh = st.sidebar.slider(
        "Manipulation Threshold",
        min_value = 0.1,
        max_value = 0.9,
        value     = 0.5,
        step      = 0.05
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 Model Info")
    st.sidebar.info(
        "**LSTM Detector**\n\n"
        "Detects spoofing & layering\n\n"
        "**DeepLOB Predictor**\n\n"
        "Predicts price direction\n\n"
        "**Fusion Layer**\n\n"
        "Combines both signals"
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🔗 Data Source")
    st.sidebar.success("Binance BTC/USDT\nReal-time LOB Data")

    return lookback, manip_thresh


# ─── Header ─────────────────────────────────────────────────
def render_header():
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown(
            '<p class="title-text">📈 HFT Crypto Market Monitor</p>',
            unsafe_allow_html=True
        )
        st.caption("Real-time Manipulation Detection & Price Prediction — BTC/USDT")
    with col2:
        st.markdown(f"**Last Updated:** {datetime.now().strftime('%H:%M:%S')}")
        st.markdown(f"**Symbol:** `BTCUSDT`")
    st.markdown("---")


# ─── KPI Metrics ────────────────────────────────────────────
def render_kpis(results_df, lookback):
    df = results_df.tail(lookback)

    total       = len(df)
    manip_count = df["manipulation_flag"].sum()
    manip_pct   = manip_count / total * 100
    reliable    = df["reliable"].sum()
    up_signals  = (df["price_direction"] == "Up").sum()
    current_price = df["mid_price"].iloc[-1] if "mid_price" in df.columns else "N/A"
    price_change  = df["mid_price"].iloc[-1] - df["mid_price"].iloc[0] \
                    if "mid_price" in df.columns else 0

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric(
            "💰 BTC Mid Price",
            f"${current_price:,.2f}",
            f"{price_change:+.2f}"
        )
    with col2:
        st.metric(
            "🚨 Manipulation Alerts",
            f"{manip_count}",
            f"{manip_pct:.1f}% of signals",
            delta_color="inverse"
        )
    with col3:
        st.metric(
            "✅ Reliable Predictions",
            f"{reliable}",
            f"{reliable/total*100:.1f}%"
        )
    with col4:
        st.metric(
            "📈 Up Signals",
            f"{up_signals}",
            f"{up_signals/total*100:.1f}%"
        )
    with col5:
        st.metric(
            "📉 Down Signals",
            f"{total - up_signals}",
            f"{(total-up_signals)/total*100:.1f}%"
        )


# ─── Price Chart ────────────────────────────────────────────
def render_price_chart(results_df, lookback):
    df = results_df.tail(lookback).copy()

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        row_heights=[0.7, 0.3],
        subplot_titles=["BTC Mid Price + Manipulation Alerts",
                        "Manipulation Probability"]
    )

    # Price line
    fig.add_trace(go.Scatter(
        x    = df["timestamp"],
        y    = df["mid_price"],
        mode = "lines",
        name = "Mid Price",
        line = dict(color="#00d4ff", width=1.5)
    ), row=1, col=1)

    # Manipulation alert points
    manip_df = df[df["manipulation_flag"] == 1]
    fig.add_trace(go.Scatter(
        x      = manip_df["timestamp"],
        y      = manip_df["mid_price"],
        mode   = "markers",
        name   = "🚨 Manipulation",
        marker = dict(color="#ff4444", size=6, symbol="x")
    ), row=1, col=1)

    # Up/Down markers
    up_df   = df[(df["price_direction"] == "Up")   & (df["reliable"] == True)]
    down_df = df[(df["price_direction"] == "Down") & (df["reliable"] == True)]

    fig.add_trace(go.Scatter(
        x      = up_df["timestamp"],
        y      = up_df["mid_price"],
        mode   = "markers",
        name   = "📈 Up Signal",
        marker = dict(color="#00ff88", size=5,
                      symbol="triangle-up")
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x      = down_df["timestamp"],
        y      = down_df["mid_price"],
        mode   = "markers",
        name   = "📉 Down Signal",
        marker = dict(color="#ffaa00", size=5,
                      symbol="triangle-down")
    ), row=1, col=1)

    # Manipulation probability bar
    fig.add_trace(go.Bar(
        x     = df["timestamp"],
        y     = df["manipulation_prob"],
        name  = "Manip Prob",
        marker_color = df["manipulation_prob"].apply(
            lambda x: "#ff4444" if x > 0.5 else "#444466"
        )
    ), row=2, col=1)

    fig.add_hline(y=0.5, line_dash="dash",
                  line_color="yellow", row=2, col=1)

    fig.update_layout(
        height          = 550,
        paper_bgcolor   = "#0e1117",
        plot_bgcolor    = "#0e1117",
        font_color      = "#ffffff",
        legend          = dict(orientation="h", y=1.05),
        margin          = dict(l=0, r=0, t=30, b=0)
    )
    fig.update_xaxes(gridcolor="#1e2130")
    fig.update_yaxes(gridcolor="#1e2130")

    st.plotly_chart(fig, use_container_width=True)


# ─── Manipulation Heatmap ────────────────────────────────────
def render_manipulation_chart(results_df, lookback):
    df = results_df.tail(lookback).copy()

    col1, col2 = st.columns(2)

    with col1:
        # Pie chart
        manip_count  = df["manipulation_flag"].sum()
        normal_count = len(df) - manip_count

        fig = go.Figure(go.Pie(
            labels = ["Normal", "Manipulation"],
            values = [normal_count, manip_count],
            hole   = 0.4,
            marker = dict(colors=["#00ff88", "#ff4444"])
        ))
        fig.update_layout(
            title         = "Signal Distribution",
            height        = 300,
            paper_bgcolor = "#0e1117",
            font_color    = "#ffffff",
            margin        = dict(l=0, r=0, t=40, b=0)
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Price direction pie
        up_count   = (df["price_direction"] == "Up").sum()
        down_count = (df["price_direction"] == "Down").sum()

        fig = go.Figure(go.Pie(
            labels = ["Up", "Down"],
            values = [up_count, down_count],
            hole   = 0.4,
            marker = dict(colors=["#00ff88", "#ff4444"])
        ))
        fig.update_layout(
            title         = "Price Direction Distribution",
            height        = 300,
            paper_bgcolor = "#0e1117",
            font_color    = "#ffffff",
            margin        = dict(l=0, r=0, t=40, b=0)
        )
        st.plotly_chart(fig, use_container_width=True)


# ─── Recent Alerts Table ─────────────────────────────────────
def render_alerts_table(results_df):
    st.markdown("### 🚨 Recent Manipulation Alerts")

    alerts = results_df[results_df["manipulation_flag"] == 1] \
                 .tail(10) \
                 .sort_values("timestamp", ascending=False)

    if len(alerts) == 0:
        st.success("✅ No manipulation detected recently!")
        return

    # Color code
    def color_signal(val):
        if "MANIPULATION" in str(val):
            return "background-color: #2d1b1b; color: #ff4444"
        return "background-color: #1b2d1b; color: #00ff88"

    display_cols = ["timestamp", "mid_price",
                    "manipulation_prob", "price_direction", "signal"]
    styled = alerts[display_cols].style.applymap(
        color_signal, subset=["signal"]
    )
    st.dataframe(styled, use_container_width=True)


# ─── Live Prediction ────────────────────────────────────────
def render_live_prediction(fusion, df,manip_thresh):
    st.markdown("### 🔴 Live Prediction")

    window = df.tail(60)
    result = fusion.predict(window)

    if result:
        col1, col2 = st.columns(2)

        with col1:
            if result["manipulation_flag"] == 1:
                st.error(f"🚨 MANIPULATION DETECTED!\n\n"
                         f"Probability: {result['manipulation_prob']:.2%}")
            else:
                st.success(f"✅ Market Normal\n\n"
                           f"Manipulation Prob: {result['manipulation_prob']:.2%}")

        with col2:
            if result["reliable"]:
                if result["price_direction"] == "Up":
                    st.success(f"📈 Price Direction: UP\n\n"
                               f"Confidence: {result['price_prob']:.2%}")
                else:
                    st.warning(f"📉 Price Direction: DOWN\n\n"
                               f"Confidence: {result['price_prob']:.2%}")
            else:
                st.error("⚠️ Prediction Unreliable\n\n"
                         "Manipulation detected — signal not trustworthy!")


# ─── Main App ───────────────────────────────────────────────
def main():
    with st.spinner("Loading models..."):
        fusion, df = load_fusion()
        results_df = load_results()

    # Sidebar pehle - threshold milega
    lookback, manip_thresh = render_sidebar()

    # Threshold apply karo results pe
    results_df["manipulation_flag"] = (
        results_df["manipulation_prob"] > manip_thresh
    ).astype(int)
    results_df["reliable"] = results_df["manipulation_flag"] == 0
    results_df["signal"] = results_df.apply(
        lambda r: "⚠️  MANIPULATION DETECTED — Prediction Unreliable"
        if r["manipulation_flag"] == 1
        else f"✅ {r['price_direction']} — Reliable Prediction",
        axis=1
    )

    # Render
    render_header()
    render_kpis(results_df, lookback)
    st.markdown("---")
    render_price_chart(results_df, lookback)
    st.markdown("---")

    col1, col2 = st.columns([2, 1])
    with col1:
        render_manipulation_chart(results_df, lookback)
    with col2:
        render_live_prediction(fusion, df, manip_thresh)

    st.markdown("---")
    render_alerts_table(results_df)

    st.markdown("---")
    if st.button("🔄 Refresh Data"):
        st.cache_data.clear()
        st.rerun()

if __name__ == "__main__":
    main()