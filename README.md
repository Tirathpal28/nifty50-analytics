# 📈 Nifty 50 Predictive Analytics & Options Intelligence Dashboard

An end-to-end quantitative analytics system for the **Nifty 50** index — combining historical price analytics, technical indicators, options-chain analysis, NLP-based news sentiment, and a full backtesting engine, served through an interactive **Streamlit** dashboard.

> Built as a portfolio / interview-ready project demonstrating data ingestion, feature engineering, signal generation, options analytics, NLP, backtesting, and dashboard design — all in pure Python.

---

## 🎯 Problem Statement

Options trading data (CE/PE bid-ask spreads, open interest, IV) and equity market data is overwhelming and noisy. Traders struggle to combine **technical signals**, **options positioning**, and **market sentiment** into a single, decisive view.

## 💡 Solution

A modular Python application that:

1. **Streams real-time data** from Yahoo Finance (equity OHLCV) and NSE / Angel One SmartAPI (options chain).
2. **Computes technical indicators** — 50/200-day moving averages, RSI(14), daily returns, volatility, golden/death cross signals.
3. **Analyses the options chain** — open interest distribution, IV smile, max pain, PCR, OI buildup, bid-ask spreads.
4. **Applies NLP sentiment analysis** to recent financial news headlines using VADER (with a finance-tuned lexicon).
5. **Generates a composite BULLISH / BEARISH / NEUTRAL signal** weighted across DMA + Technicals + News.
6. **Backtests** the 50/200 DMA crossover strategy vs a buy-and-hold baseline (CAGR, max drawdown, win rate).
7. **Exports** all data to CSV / Excel and presents everything in a polished dark-themed dashboard.

---

## 🧰 Tech Stack

| Layer | Tools |
|------|-------|
| Data ingestion | `yfinance`, `requests`, `feedparser`, Angel One SmartAPI / NSE public API |
| Feature engineering | `pandas`, `numpy` |
| NLP / sentiment | `vaderSentiment` (with a custom finance lexicon boost) |
| Visualization | `plotly` (graph_objects + express) |
| Dashboard / UI | `streamlit` |
| Export | `xlsxwriter`, `openpyxl` |

---

## 📁 Project Structure

```
nifty50-analytics/
├── data_fetch.py          # Yahoo Finance OHLCV ingestion + caching
├── indicators.py          # RSI, DMA, signals, calendar columns
├── analytics.py           # Plotly charts: returns, heatmap, seasonality, RSI, vol
├── backtest.py            # 50/200 DMA strategy backtester vs buy-and-hold
├── options_data.py        # NSE / Angel One options chain fetcher + cache
├── options_analytics.py   # Options charts: OI, IV smile, max pain, PCR, spreads
├── nlp_signals.py         # VADER-based news sentiment + composite signal engine
├── dashboard.py           # Streamlit UI (entry point)
├── requirements.txt
├── .gitignore
└── README.md
```

Each module is **self-contained** and can be run standalone for quick smoke-testing:

```bash
python data_fetch.py        # Fetch + print latest Nifty data
python indicators.py        # Print enriched DataFrame
python backtest.py          # Run backtest and print metrics
python options_data.py      # Print synthetic options chain + PCR + max pain
python nlp_signals.py       # Run full sentiment pipeline
```

---

## 🚀 Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/nifty50-analytics.git
cd nifty50-analytics
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate          # Linux / macOS
venv\Scripts\activate             # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the dashboard

```bash
streamlit run dashboard.py
```

Open your browser at **http://localhost:8501** — that's it.

---

## 🖥️ Dashboard Features

The dashboard is organised into seven tabs:

| Tab | What's inside |
|-----|---------------|
| 📊 **Overview** | Price + 50/200 DMA chart with crossover markers, rolling volatility, RSI |
| 📅 **Returns** | Yearly returns, seasonality, monthly returns heatmap (Year × Month) |
| ⚡ **Indicators** | Detailed RSI chart + recent crossover events table |
| 💼 **Backtest** | DMA strategy vs Buy & Hold — equity curves, drawdowns, trade log, CAGR, win rate |
| 🎯 **Options** | OI distribution, IV smile, max pain, PCR gauge, OI buildup, bid-ask spreads |
| 🧠 **NLP Signals** | Composite BULLISH/BEARISH/NEUTRAL signal blending DMA + Technicals + News |
| 📁 **Data** | Raw data preview + CSV / Excel export |

KPI strip at the top always shows live: **Spot Price · Daily Change · Signal · RSI · 50/200 DMA**.

---

## 🔌 Optional: Angel One SmartAPI Integration

By default, options data is fetched from the **NSE public option-chain endpoint** (no credentials required). To use **Angel One SmartAPI** instead, set these environment variables before launching:

```bash
export ANGEL_API_KEY="your_api_key"
export ANGEL_CLIENT_ID="your_client_id"
export ANGEL_PASSWORD="your_password"
```

The `AngelOneClient` in `options_data.py` will automatically authenticate and switch from demo mode to live Angel One feeds. If the call fails for any reason, the code gracefully falls back to NSE → cached data → synthetic demo data.

---

## 📊 Strategy Details

**50/200 DMA Crossover (Golden Cross / Death Cross)**

- **BUY** when `MA50 > MA200` → enter long position with full capital
- **SELL** when `MA50 < MA200` → exit position to cash
- Starts with ₹1,00,000 capital
- No leverage, no margin, no transaction costs (kept simple for clarity)

**Composite NLP Signal weighting (default):**
- DMA technical signal: **40%**
- Technical indicators (RSI + PCR + IV): **35%**
- News sentiment (VADER): **25%**

The signal threshold:
- composite ≥ +0.25 → 🟢 **BULLISH**
- composite ≤ −0.25 → 🔴 **BEARISH**
- otherwise → ⚪ **NEUTRAL**

---

## 🧪 Architectural Highlights

- **Modular design** — every concern (fetch, enrich, chart, backtest, NLP) lives in its own file.
- **Caching everywhere** — equity data cached for 6h, options for 5min, dashboard load cached by Streamlit.
- **Graceful degradation** — Angel One → NSE → cache → synthetic demo data, so the app *always* runs.
- **Custom dark theme** — IBM Plex Mono / Sans, hand-tuned color palette, consistent across all charts.
- **No heavy ML deps** — VADER is rule-based + lexicon-tuned for finance, so the app runs on a laptop with no GPU.

---

## 📦 Future Enhancements

- Swap VADER for **FinBERT** for higher-accuracy sentiment scoring
- Add **intraday Angel One websocket stream** for tick-level updates
- Persist signals to a database (SQLite / Postgres) for historical sentiment tracking
- Add **portfolio rebalancing** strategies (vol-targeting, equal-weight baskets)
- Containerise with **Docker** + deploy to Streamlit Cloud / Render

---

## ⚠️ Disclaimer

This project is for **educational and portfolio purposes only**. It is not investment advice. Markets are risky; always do your own research before trading.

---

## 📝 License

MIT License — feel free to use, modify, and learn from this code.
