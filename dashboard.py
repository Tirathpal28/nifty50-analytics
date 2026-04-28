"""
dashboard.py
============
Main Streamlit dashboard for the Nifty 50 Predictive Analytics System.

Run with:
    streamlit run dashboard.py

Features:
  • Live Nifty 50 price + daily change
  • Current trading signal (BUY / SELL) + RSI sentiment
  • Price + 50/200 DMA trend chart with crossover events
  • Yearly returns bar chart
  • Monthly returns heatmap
  • Seasonality analysis
  • RSI chart
  • Rolling volatility chart
  • Backtesting: DMA strategy vs buy-and-hold
  • Options analytics (OI, IV smile, max pain, PCR, bid-ask spreads)
  • NLP-based composite sentiment signal
  • Data export to CSV / Excel
"""

import streamlit as st
import pandas as pd
import time

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title = "Nifty 50 Analytics Dashboard",
    page_icon  = "📈",
    layout     = "wide",
    initial_sidebar_state = "expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
    background-color: #0F1117;
    color: #E2E8F0;
}

/* Metric cards */
div[data-testid="metric-container"] {
    background    : #1A1D2E;
    border        : 1px solid rgba(0,212,170,0.20);
    border-radius : 12px;
    padding       : 18px 22px;
    transition    : border-color .2s;
}
div[data-testid="metric-container"]:hover {
    border-color  : rgba(0,212,170,0.55);
}
div[data-testid="metric-container"] label {
    color         : #8892A4 !important;
    font-family   : 'IBM Plex Mono', monospace;
    font-size     : 0.72rem;
    letter-spacing: .08em;
    text-transform: uppercase;
}
div[data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-family : 'IBM Plex Mono', monospace;
    font-size   : 1.6rem;
    font-weight : 600;
    color       : #FFFFFF;
}
div[data-testid="metric-container"] [data-testid="stMetricDelta"] svg { display:none; }

/* Signal badge */
.signal-buy  { background:#00D4AA22; color:#00D4AA; border:1px solid #00D4AA55; border-radius:8px; padding:4px 14px; font-family:'IBM Plex Mono',monospace; font-weight:600; font-size:1.1rem; }
.signal-sell { background:#FF4C6A22; color:#FF4C6A; border:1px solid #FF4C6A55; border-radius:8px; padding:4px 14px; font-family:'IBM Plex Mono',monospace; font-weight:600; font-size:1.1rem; }

/* Section headers */
.section-title {
    font-family   : 'IBM Plex Mono', monospace;
    font-size     : 0.78rem;
    letter-spacing: .14em;
    text-transform: uppercase;
    color         : #8892A4;
    margin-bottom : 0.5rem;
    border-bottom : 1px solid #1A1D2E;
    padding-bottom: .4rem;
}

/* Sidebar */
section[data-testid="stSidebar"] { background:#12141F; }
section[data-testid="stSidebar"] .element-container { color:#E2E8F0; }

/* Tabs */
button[data-baseweb="tab"] {
    font-family : 'IBM Plex Mono', monospace !important;
    font-size   : 0.78rem !important;
    letter-spacing:.08em !important;
    text-transform: uppercase !important;
}

/* Dataframe */
.stDataFrame { border-radius: 8px; overflow: hidden; }

/* Remove default Streamlit padding */
.block-container { padding-top: 2rem; }
</style>
""", unsafe_allow_html=True)

# ── Imports ───────────────────────────────────────────────────────────────────
from data_fetch import fetch_nifty_data, get_latest_price
from indicators import enrich_data, rsi_signal_label
from analytics  import (
    chart_price_dma, chart_yearly_returns, chart_monthly_heatmap,
    chart_seasonality, chart_rsi, chart_volatility,
)
from backtest import run_backtest, chart_equity_curves, chart_drawdown
from options_data import (
    AngelOneClient, generate_demo_options_chain, get_pcr, get_max_pain,
)
from options_analytics import (
    chart_open_interest, chart_iv_smile, chart_bid_ask_spread,
    chart_oi_change, chart_max_pain, chart_pcr_gauge, compute_options_summary,
)
from nlp_signals import run_sentiment_pipeline


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")

    force_refresh = st.button("🔄 Refresh Data", use_container_width=True)

    st.markdown("---")
    st.markdown("### 🔍 Chart Options")
    last_n_days = st.slider("Price chart window (days)", 90, 2000, 500, step=30)

    st.markdown("---")
    st.markdown("### 🧠 NLP Sentiment")
    run_nlp = st.checkbox("Fetch live news sentiment", value=False,
                          help="Downloads recent Nifty headlines and runs VADER sentiment scoring (takes ~5–10s)")

    st.markdown("---")
    st.markdown("### 💡 About")
    st.markdown("""
**Nifty 50 Analytics Dashboard**

An end-to-end quant + options analytics system built with:
- `yfinance` — equity data ingestion
- `Angel One SmartAPI / NSE` — options chain
- `vaderSentiment` — NLP sentiment
- `pandas` / `numpy` — feature engineering
- `plotly` — interactive charts
- `streamlit` — dashboard UI

**Signals**
- 🟢 **BUY** — Golden Cross (50 DMA > 200 DMA)
- 🔴 **SELL** — Death Cross (50 DMA < 200 DMA)
- RSI < 30 → Oversold | RSI > 70 → Overbought
- PCR > 1.2 → Bearish (fear) | PCR < 0.8 → Bullish (greed)
    """)

    st.markdown("---")
    st.caption("Data: Yahoo Finance (^NSEI) + NSE Options Chain")


# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data(ttl=21600, show_spinner=False)   # cache for 6 hours
def load_data(force: bool = False):
    raw = fetch_nifty_data(force_refresh=force)
    df  = enrich_data(raw)
    return df


@st.cache_data(ttl=300, show_spinner=False)   # 5-minute cache for options
def load_options_data():
    """Fetch options chain (Angel One -> NSE -> synthetic demo fallback)."""
    try:
        client = AngelOneClient()
        client.login()
        opt_df = client.get_option_chain()
        if opt_df is None or opt_df.empty:
            opt_df = generate_demo_options_chain()
    except Exception as e:
        print(f"[dashboard] Options fetch failed: {e}. Using demo data.")
        opt_df = generate_demo_options_chain()
    return opt_df


with st.spinner("Loading Nifty 50 data …"):
    df = load_data(force=force_refresh)

latest = get_latest_price(df)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='margin-bottom:1.2rem;'>
  <span style='font-family:"IBM Plex Mono",monospace; font-size:1.55rem; font-weight:600; color:#FFFFFF;'>
    📈 Nifty 50 Analytics Dashboard
  </span>
  <span style='font-family:"IBM Plex Mono",monospace; font-size:0.8rem; color:#8892A4; margin-left:12px;'>
    Powered by Yahoo Finance · Real-time indicators · Options + NLP
  </span>
</div>
""", unsafe_allow_html=True)


# ── KPI row ───────────────────────────────────────────────────────────────────
current_signal = df.iloc[-1]["Signal"]
current_rsi    = round(float(df.iloc[-1]["RSI"]), 1)
rsi_label      = rsi_signal_label(current_rsi)

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.metric("Nifty 50 Close", f"₹{latest['close']:,.2f}", f"{latest['change_pct']:+.2f}%")
with col2:
    st.metric("Daily Change", f"₹{latest['change']:+,.2f}", f"As of {latest['date']}")
with col3:
    st.metric("Signal", current_signal, "Golden Cross" if current_signal == "BUY" else "Death Cross")
with col4:
    st.metric("RSI (14)", current_rsi, rsi_label)
with col5:
    ma50  = round(float(df.iloc[-1]["MA50"]),  2)
    ma200 = round(float(df.iloc[-1]["MA200"]), 2)
    st.metric("50 DMA / 200 DMA", f"₹{ma50:,.0f}", f"200: ₹{ma200:,.0f}")

st.markdown("<br>", unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "📊  Overview",
    "📅  Returns",
    "⚡  Indicators",
    "💼  Backtest",
    "🎯  Options",
    "🧠  NLP Signals",
    "📁  Data",
])


# ════════════════════════════════════════════════════════════════════════════
# TAB 1 – OVERVIEW
# ════════════════════════════════════════════════════════════════════════════
with tab1:
    st.plotly_chart(chart_price_dma(df, last_n_days=last_n_days),
                    use_container_width=True, config={"displaylogo": False})

    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(chart_volatility(df), use_container_width=True,
                        config={"displaylogo": False})
    with col_b:
        st.plotly_chart(chart_rsi(df), use_container_width=True,
                        config={"displaylogo": False})


# ════════════════════════════════════════════════════════════════════════════
# TAB 2 – RETURNS
# ════════════════════════════════════════════════════════════════════════════
with tab2:
    col_r1, col_r2 = st.columns([1, 1])
    with col_r1:
        st.plotly_chart(chart_yearly_returns(df), use_container_width=True,
                        config={"displaylogo": False})
    with col_r2:
        st.plotly_chart(chart_seasonality(df), use_container_width=True,
                        config={"displaylogo": False})

    st.plotly_chart(chart_monthly_heatmap(df), use_container_width=True,
                    config={"displaylogo": False})


# ════════════════════════════════════════════════════════════════════════════
# TAB 3 – INDICATORS
# ════════════════════════════════════════════════════════════════════════════
with tab3:
    st.plotly_chart(chart_rsi(df, last_n_days=last_n_days), use_container_width=True,
                    config={"displaylogo": False})

    st.markdown('<p class="section-title">Recent Signals Summary</p>', unsafe_allow_html=True)
    crossover_df = df[df["CrossoverEvent"] == True][["Close", "MA50", "MA200", "Signal", "RSI"]].tail(15)
    crossover_df.index = crossover_df.index.strftime("%d %b %Y")
    crossover_df.columns = ["Close (₹)", "50 DMA (₹)", "200 DMA (₹)", "Signal", "RSI"]
    st.dataframe(crossover_df.style.applymap(
        lambda v: "color: #00D4AA;" if v == "BUY" else ("color: #FF4C6A;" if v == "SELL" else ""),
        subset=["Signal"]
    ), use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 4 – BACKTEST
# ════════════════════════════════════════════════════════════════════════════
with tab4:
    with st.spinner("Running backtest …"):
        bt_result = run_backtest(df)
    m = bt_result["metrics"]

    st.markdown("### 📋 Strategy Summary")
    bc1, bc2, bc3, bc4 = st.columns(4)
    with bc1:
        st.metric("Strategy Final Value",
                  f"₹{m['strategy_final']:,.0f}",
                  f"CAGR: {m['strategy_cagr']:+.1f}%")
    with bc2:
        st.metric("Buy & Hold Final Value",
                  f"₹{m['bnh_final']:,.0f}",
                  f"CAGR: {m['bnh_cagr']:+.1f}%")
    with bc3:
        st.metric("Max Drawdown (Strategy)",
                  f"{m['strategy_max_dd']:.1f}%",
                  f"B&H: {m['bnh_max_dd']:.1f}%")
    with bc4:
        st.metric("Total Trades",
                  m["total_trades"],
                  f"Win rate: {m['win_rate']}%")

    st.plotly_chart(chart_equity_curves(bt_result), use_container_width=True,
                    config={"displaylogo": False})
    st.plotly_chart(chart_drawdown(bt_result), use_container_width=True,
                    config={"displaylogo": False})

    if not bt_result["trades_df"].empty:
        st.markdown("### 🗒️ Trade Log")
        tdf = bt_result["trades_df"].copy()
        for col in ["EntryDate", "ExitDate"]:
            if col in tdf.columns:
                tdf[col] = pd.to_datetime(tdf[col]).dt.strftime("%d %b %Y")
        st.dataframe(tdf, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 5 – OPTIONS
# ════════════════════════════════════════════════════════════════════════════
with tab5:
    with st.spinner("Loading options chain …"):
        opt_df = load_options_data()

    summary  = compute_options_summary(opt_df)
    pcr      = get_pcr(opt_df)
    max_pain = get_max_pain(opt_df)

    oc1, oc2, oc3, oc4 = st.columns(4)
    with oc1:
        st.metric("Spot Price", f"₹{summary['spot']:,.2f}")
    with oc2:
        st.metric("Avg IV", f"{summary['avg_iv']:.2f}%",
                  f"CE: {summary['ce_iv']:.1f}% | PE: {summary['pe_iv']:.1f}%")
    with oc3:
        st.metric("Put-Call Ratio (PCR)", f"{pcr:.3f}",
                  "Bullish" if pcr < 0.8 else ("Bearish" if pcr > 1.2 else "Neutral"))
    with oc4:
        st.metric("Max Pain Strike", f"₹{max_pain:,.0f}")

    st.markdown("<br>", unsafe_allow_html=True)

    col_o1, col_o2 = st.columns([1, 1])
    with col_o1:
        st.plotly_chart(chart_open_interest(opt_df), use_container_width=True,
                        config={"displaylogo": False})
    with col_o2:
        st.plotly_chart(chart_iv_smile(opt_df), use_container_width=True,
                        config={"displaylogo": False})

    col_o3, col_o4 = st.columns([2, 1])
    with col_o3:
        st.plotly_chart(chart_max_pain(opt_df, max_pain), use_container_width=True,
                        config={"displaylogo": False})
    with col_o4:
        st.plotly_chart(chart_pcr_gauge(pcr), use_container_width=True,
                        config={"displaylogo": False})

    st.plotly_chart(chart_oi_change(opt_df), use_container_width=True,
                    config={"displaylogo": False})

    st.plotly_chart(chart_bid_ask_spread(opt_df), use_container_width=True,
                    config={"displaylogo": False})

    with st.expander("🔍 Raw Options Chain Data"):
        st.dataframe(opt_df, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 6 – NLP SENTIMENT
# ════════════════════════════════════════════════════════════════════════════
with tab6:
    st.markdown("### 🧠 Composite Sentiment Signal")
    st.caption("Combines DMA technical signal (40%) + RSI/PCR/IV (35%) + News NLP (25%)")

    if not run_nlp:
        st.info("Enable **'Fetch live news sentiment'** in the sidebar to run the full NLP pipeline. "
                "Without it, only technical sentiment is shown.")

    # Always compute technical sentiment (free)
    avg_iv = compute_options_summary(load_options_data())["avg_iv"] if True else 14.5
    pcr_val = get_pcr(load_options_data())

    if run_nlp:
        with st.spinner("Fetching news headlines and running NLP sentiment …"):
            try:
                signal = run_sentiment_pipeline(
                    rsi        = current_rsi,
                    pcr        = pcr_val,
                    avg_iv     = avg_iv,
                    dma_signal = current_signal,
                )
            except Exception as e:
                st.error(f"NLP pipeline failed: {e}")
                signal = None
    else:
        from nlp_signals import compute_technical_sentiment, generate_composite_signal
        tech_only = compute_technical_sentiment(current_rsi, pcr_val, avg_iv)
        empty_news = {
            "sentiment_score": 0.0, "label": "NEUTRAL", "confidence": 0.0,
            "headline_count": 0, "scored_headlines": [],
        }
        signal = generate_composite_signal(empty_news, tech_only, current_signal)
        signal["news_details"] = empty_news
        signal["tech_details"] = tech_only

    if signal:
        s1, s2, s3 = st.columns(3)
        with s1:
            st.metric("Composite Signal", f"{signal['emoji']} {signal['signal']}",
                      f"Score: {signal['composite_score']}")
        with s2:
            st.metric("Confidence", f"{signal['confidence']}%")
        with s3:
            st.metric("Generated", signal["timestamp"])

        st.markdown("---")
        st.markdown("### 🔬 Component Breakdown")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("DMA Score", signal["components"]["dma_score"], current_signal)
        with c2:
            st.metric("Technical Score", signal["components"]["tech_score"],
                      signal["tech_details"]["label"])
        with c3:
            st.metric("News Score", signal["components"]["news_score"],
                      signal["news_details"]["label"])

        st.markdown("### 📌 Technical Indicator Signals")
        t1, t2, t3 = st.columns(3)
        with t1:
            st.markdown(f"**RSI:** {signal['tech_details']['rsi_signal']}")
        with t2:
            st.markdown(f"**PCR:** {signal['tech_details']['pcr_signal']}")
        with t3:
            st.markdown(f"**IV:** {signal['tech_details']['iv_signal']}")

        if run_nlp and signal["news_details"]["scored_headlines"]:
            st.markdown("### 📰 Recent Headlines (scored)")
            news_df = pd.DataFrame(signal["news_details"]["scored_headlines"])
            news_df = news_df[["label", "compound", "text"]]
            news_df.columns = ["Sentiment", "Score", "Headline"]
            st.dataframe(
                news_df.style.applymap(
                    lambda v: "color: #00D4AA;" if v == "POSITIVE"
                              else ("color: #FF4C6A;" if v == "NEGATIVE" else "color: #8892A4;"),
                    subset=["Sentiment"],
                ),
                use_container_width=True,
            )


# ════════════════════════════════════════════════════════════════════════════
# TAB 7 – DATA / EXPORT
# ════════════════════════════════════════════════════════════════════════════
with tab7:
    st.markdown("### 📂 Raw Data Preview")
    preview_cols = ["Open", "High", "Low", "Close", "Volume",
                    "DailyReturn", "MA50", "MA200", "RSI", "Signal"]
    preview_df = df[preview_cols].tail(100).copy()
    preview_df.index = preview_df.index.strftime("%d %b %Y")
    st.dataframe(preview_df.round(2), use_container_width=True)

    st.markdown("### ⬇️ Export Data")
    ec1, ec2 = st.columns(2)

    with ec1:
        csv = df[preview_cols].to_csv().encode("utf-8")
        st.download_button(
            label     = "Download CSV",
            data      = csv,
            file_name = "nifty50_data.csv",
            mime      = "text/csv",
            use_container_width = True,
        )

    with ec2:
        import io
        excel_buf = io.BytesIO()
        with pd.ExcelWriter(excel_buf, engine="xlsxwriter") as writer:
            df[preview_cols].to_excel(writer, sheet_name="Nifty50 Data")
            if not bt_result["trades_df"].empty:
                bt_result["trades_df"].to_excel(writer, sheet_name="Trade Log", index=False)
        st.download_button(
            label     = "Download Excel",
            data      = excel_buf.getvalue(),
            file_name = "nifty50_analysis.xlsx",
            mime      = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width = True,
        )

    st.caption(f"Showing last 100 rows of {len(df):,} total rows | Data source: Yahoo Finance (^NSEI)")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:#8892A4; font-family:IBM Plex Mono,monospace; font-size:0.72rem;'>"
    "Nifty 50 Analytics Dashboard · Built with Streamlit + Plotly · "
    "Data: Yahoo Finance + NSE · For educational purposes only"
    "</div>",
    unsafe_allow_html=True,
)
