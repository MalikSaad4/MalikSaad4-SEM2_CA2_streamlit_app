"""
Stock Forecasting Dashboard - Cloud Version
Reads data from local JSON files for Streamlit Cloud deployment
"""

import json
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

st.set_page_config(
    page_title="Stock Forecast Dashboard",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    .main {padding-top: 1rem; padding-bottom: 1rem;}
    .block-container {padding-top: 1rem; max-width: 95%;}
    [data-testid="metric-container"] {
        background-color: #fafafa;
        border-left: 3px solid #2196F3;
        border-radius: 4px;
        padding: 10px;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    with open("data/processed_data.json") as f:
        processed = pd.DataFrame(json.load(f))
    with open("data/forecasts.json") as f:
        forecasts = pd.DataFrame(json.load(f))
    try:
        with open("data/streamed_news.json") as f:
            streamed = pd.DataFrame(json.load(f))
    except Exception:
        streamed = pd.DataFrame()
    processed["date"] = pd.to_datetime(processed["date"])
    return processed, forecasts, streamed

processed_df, forecasts_df, streamed_df = load_data()

st.title("Stock Price Forecasting Dashboard")
st.caption("ARIMA and LSTM forecasts for 5 companies using price history and Twitter sentiment")

ctrl1, ctrl2, _ = st.columns([2, 2, 6])
with ctrl1:
    ticker = st.selectbox(
        "Company",
        ["NVDA", "NFLX", "PFE", "DIS", "BA"],
        format_func=lambda x: {
            "NVDA": "NVDA - Nvidia",
            "NFLX": "NFLX - Netflix",
            "PFE":  "PFE - Pfizer",
            "DIS":  "DIS - Disney",
            "BA":   "BA - Boeing"
        }[x]
    )
with ctrl2:
    model_choice = st.radio("Show Forecasts From", ["ARIMA", "LSTM", "Both"], horizontal=True)

comp = processed_df[processed_df["ticker"] == ticker].sort_values("date")
comp_fc = forecasts_df[forecasts_df["ticker"] == ticker]

current = float(comp["close"].iloc[-1])

k1, k2, k3, k4 = st.columns(4)
k1.metric("Current Price", f"${current:.2f}")

for horizon, col in [(1, k2), (3, k3), (5, k4)]:
    h = comp_fc[comp_fc["horizon"] == horizon]
    if len(h) > 0:
        a = float(h["arima"].iloc[-1])
        l = float(h["lstm"].iloc[-1])
        if model_choice == "ARIMA":
            value = a
        elif model_choice == "LSTM":
            value = l
        else:
            value = (a + l) / 2
        delta = (value - current) / current * 100
        col.metric(f"{horizon}-Day Forecast", f"${value:.2f}", f"{delta:+.2f}%")

fig_main = go.Figure()
fig_main.add_trace(go.Scatter(
    x=comp["date"], y=comp["close"],
    name="Historical Close",
    line=dict(color="black", width=1.5),
    hovertemplate="%{x|%b %d}<br>$%{y:.2f}<extra></extra>"
))

h1 = comp_fc[comp_fc["horizon"] == 1].sort_values("step")
if len(h1) > 0:
    fc_dates = comp["date"].iloc[-len(h1):].values
    if model_choice in ("ARIMA", "Both"):
        fig_main.add_trace(go.Scatter(
            x=fc_dates, y=h1["arima"].values,
            name="ARIMA Forecast",
            line=dict(color="#2196F3", width=2, dash="dot")
        ))
    if model_choice in ("LSTM", "Both"):
        fig_main.add_trace(go.Scatter(
            x=fc_dates, y=h1["lstm"].values,
            name="LSTM Forecast",
            line=dict(color="#4CAF50", width=2, dash="dot")
        ))

fig_main.update_layout(
    title=f"{ticker} - Price History and 1-Day Ahead Forecasts",
    yaxis_title="Close Price ($)",
    height=380, template="plotly_white",
    hovermode="x unified",
    margin=dict(l=40, r=20, t=50, b=20),
    legend=dict(orientation="h", y=1.02, x=1, xanchor="right")
)
st.plotly_chart(fig_main, use_container_width=True)

c1, c2 = st.columns(2)

with c1:
    sent_smooth = comp["avg_sentiment"].rolling(7).mean()
    fig_s = go.Figure()
    fig_s.add_trace(go.Scatter(
        x=comp["date"], y=sent_smooth,
        fill="tozeroy",
        line=dict(color="#FF6B35", width=1.5),
        fillcolor="rgba(255,107,53,0.15)"
    ))
    fig_s.add_hline(y=0, line_dash="dot", line_color="gray", opacity=0.6)
    fig_s.update_layout(
        title="Tweet Sentiment (7-day average)",
        yaxis_title="Sentiment Score",
        height=280, template="plotly_white",
        showlegend=False,
        margin=dict(l=40, r=20, t=40, b=20)
    )
    st.plotly_chart(fig_s, use_container_width=True)

with c2:
    fig_v = go.Figure()
    fig_v.add_trace(go.Bar(
        x=comp["date"], y=comp["tweet_count"],
        marker_color="#7B1FA2"
    ))
    fig_v.update_layout(
        title="Daily Tweet Volume",
        yaxis_title="Number of Tweets",
        height=280, template="plotly_white",
        showlegend=False,
        margin=dict(l=40, r=20, t=40, b=20)
    )
    st.plotly_chart(fig_v, use_container_width=True)

st.markdown(f"**Forecast Model Performance for {ticker}**")
metrics_data = []
for h in [1, 3, 5]:
    h_data = comp_fc[comp_fc["horizon"] == h]
    if len(h_data) > 0:
        a  = h_data["actual"].values
        ap = h_data["arima"].values
        lp = h_data["lstm"].values
        ar = np.sqrt(np.mean((a - ap) ** 2))
        lr = np.sqrt(np.mean((a - lp) ** 2))
        am = np.mean(np.abs((a - ap) / a)) * 100
        lm = np.mean(np.abs((a - lp) / a)) * 100
        metrics_data.append({
            "Horizon": f"{h} day",
            "ARIMA RMSE": f"${ar:.2f}",
            "ARIMA MAPE": f"{am:.2f}%",
            "LSTM RMSE":  f"${lr:.2f}",
            "LSTM MAPE":  f"{lm:.2f}%",
            "Better Model": "ARIMA" if ar < lr else "LSTM"
        })
st.dataframe(pd.DataFrame(metrics_data), use_container_width=True, hide_index=True)

if len(streamed_df) > 0:
    st.markdown("**Live News Sentiment (Kafka stream snapshot)**")
    summary = streamed_df.groupby("ticker").agg(
        Articles=("sentiment_score", "count"),
        Avg_Sentiment=("sentiment_score", "mean")
    ).round(3).reset_index()

    s1, s2 = st.columns([1, 2])
    with s1:
        st.dataframe(summary, use_container_width=True, hide_index=True)
    with s2:
        fig_st = go.Figure()
        colors = ["#4CAF50" if v > 0 else "#F44336" for v in summary["Avg_Sentiment"]]
        fig_st.add_trace(go.Bar(
            x=summary["ticker"], y=summary["Avg_Sentiment"],
            marker_color=colors
        ))
        fig_st.add_hline(y=0, line_color="black", line_width=0.5)
        fig_st.update_layout(
            title="Average News Sentiment per Company",
            height=240, template="plotly_white",
            showlegend=False,
            margin=dict(l=40, r=20, t=40, b=30)
        )
        st.plotly_chart(fig_st, use_container_width=True)

st.divider()
st.caption(
    "Design follows Tufte principles: high data-ink ratio, no chartjunk, "
    "small multiples for comparison, meaningful colour use."
)
