"""
backtest.py
===========
Implements a simple backtesting engine for the 50/200 DMA crossover strategy.

Strategy rules:
  - BUY  (go long) when 50 DMA crosses above 200 DMA (Golden Cross)
  - SELL (exit)    when 50 DMA crosses below 200 DMA (Death Cross)

Compares strategy performance against a passive buy-and-hold approach.

Metrics computed:
  - Final portfolio value
  - CAGR (Compound Annual Growth Rate)
  - Maximum Drawdown
  - Total trades
  - Win rate
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

INITIAL_CAPITAL = 100_000   # ₹ 1 lakh starting capital

COLORS = {
    "bg"      : "#0F1117",
    "card"    : "#1A1D2E",
    "strategy": "#00D4AA",
    "bnh"     : "#87CEEB",
    "sell"    : "#FF4C6A",
    "grid"    : "rgba(255,255,255,0.06)",
    "text"    : "#E2E8F0",
    "neutral" : "#8892A4",
}


# ── Core backtester ───────────────────────────────────────────────────────────

def run_backtest(df: pd.DataFrame) -> dict:
    """
    Execute the DMA crossover strategy on enriched data.

    Parameters
    ----------
    df : pd.DataFrame  Enriched DataFrame (output of indicators.enrich_data)

    Returns
    -------
    dict with keys:
        results_df        – row-level trade log
        strategy_equity   – pd.Series of portfolio value (strategy)
        bnh_equity        – pd.Series of portfolio value (buy-and-hold)
        metrics           – dict of summary stats
    """
    df = df.copy().dropna(subset=["MA50", "MA200", "Close"])

    # ── Portfolio simulation ───────────────────────────────────────────────────
    cash         = float(INITIAL_CAPITAL)
    shares       = 0.0
    in_position  = False
    trades       = []
    equity_curve = []

    for date, row in df.iterrows():
        signal = row["Signal"]
        price  = float(row["Close"])

        # Enter long
        if signal == "BUY" and not in_position:
            shares      = cash / price
            entry_price = price
            entry_date  = date
            cash        = 0.0
            in_position = True
            trades.append({"EntryDate": date, "EntryPrice": price, "Type": "BUY"})

        # Exit long
        elif signal == "SELL" and in_position:
            cash        = shares * price
            pnl         = cash - INITIAL_CAPITAL if len(trades) == 1 else cash - trades[-1]["EntryPrice"] * shares
            in_position = False
            shares      = 0.0
            trades[-1].update({
                "ExitDate"  : date,
                "ExitPrice" : price,
                "PnL"       : round(cash - trades[-1]["EntryPrice"] * (cash / price), 2),
            })

        portfolio_val = (shares * price) + cash
        equity_curve.append({"Date": date, "PortfolioValue": portfolio_val})

    # Close any open position at last price
    if in_position:
        final_price = float(df.iloc[-1]["Close"])
        cash        = shares * final_price
        trades[-1].update({
            "ExitDate"  : df.index[-1],
            "ExitPrice" : final_price,
            "PnL"       : round(cash - trades[-1]["EntryPrice"] * shares, 2),
        })

    # ── Build equity series ────────────────────────────────────────────────────
    eq_df             = pd.DataFrame(equity_curve).set_index("Date")
    strategy_equity   = eq_df["PortfolioValue"]

    # Buy-and-hold
    bnh_shares = INITIAL_CAPITAL / float(df.iloc[0]["Close"])
    bnh_equity = df["Close"] * bnh_shares

    # ── Metrics ────────────────────────────────────────────────────────────────
    years = (df.index[-1] - df.index[0]).days / 365.25

    def cagr(start_val, end_val, n_years):
        if n_years <= 0 or start_val <= 0:
            return 0.0
        return ((end_val / start_val) ** (1 / n_years) - 1) * 100

    def max_drawdown(equity: pd.Series) -> float:
        peak = equity.cummax()
        dd   = (equity - peak) / peak
        return float(dd.min()) * 100   # negative %

    strategy_final = float(strategy_equity.iloc[-1])
    bnh_final      = float(bnh_equity.iloc[-1])

    # Win rate from completed trades
    completed_trades = [t for t in trades if "ExitPrice" in t]
    winning_trades   = [t for t in completed_trades if t.get("PnL", 0) > 0]
    win_rate = (len(winning_trades) / len(completed_trades) * 100) if completed_trades else 0.0

    metrics = {
        "strategy_final"      : round(strategy_final, 2),
        "bnh_final"           : round(bnh_final, 2),
        "strategy_cagr"       : round(cagr(INITIAL_CAPITAL, strategy_final, years), 2),
        "bnh_cagr"            : round(cagr(INITIAL_CAPITAL, bnh_final, years), 2),
        "strategy_max_dd"     : round(max_drawdown(strategy_equity), 2),
        "bnh_max_dd"          : round(max_drawdown(bnh_equity), 2),
        "total_trades"        : len(completed_trades),
        "win_rate"            : round(win_rate, 1),
        "initial_capital"     : INITIAL_CAPITAL,
        "years_tested"        : round(years, 1),
    }

    trades_df = pd.DataFrame(completed_trades) if completed_trades else pd.DataFrame()

    return {
        "strategy_equity" : strategy_equity,
        "bnh_equity"      : bnh_equity,
        "trades_df"       : trades_df,
        "metrics"         : metrics,
    }


# ── Chart helpers ─────────────────────────────────────────────────────────────

PLOTLY_LAYOUT = dict(
    paper_bgcolor = COLORS["bg"],
    plot_bgcolor  = COLORS["card"],
    font          = dict(family="IBM Plex Mono, monospace", color=COLORS["text"], size=12),
    xaxis         = dict(gridcolor=COLORS["grid"], zerolinecolor=COLORS["grid"]),
    yaxis         = dict(gridcolor=COLORS["grid"], zerolinecolor=COLORS["grid"]),
    margin        = dict(l=50, r=20, t=50, b=40),
)


def chart_equity_curves(result: dict) -> go.Figure:
    """Plot strategy vs buy-and-hold equity curves."""
    strat = result["strategy_equity"]
    bnh   = result["bnh_equity"]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x    = strat.index, y = strat,
        name = "DMA Strategy",
        line = dict(color=COLORS["strategy"], width=2),
        hovertemplate = "%{x|%d %b %Y}<br>₹%{y:,.0f}<extra>Strategy</extra>",
    ))
    fig.add_trace(go.Scatter(
        x    = bnh.index, y = bnh,
        name = "Buy & Hold",
        line = dict(color=COLORS["bnh"], width=2, dash="dash"),
        hovertemplate = "%{x|%d %b %Y}<br>₹%{y:,.0f}<extra>Buy & Hold</extra>",
    ))

    fig.add_hline(y=INITIAL_CAPITAL, line_color=COLORS["neutral"],
                  line_dash="dot", line_width=1,
                  annotation_text="Initial Capital",
                  annotation_position="left",
                  annotation_font_color=COLORS["neutral"])

    fig.update_layout(
        **PLOTLY_LAYOUT,
        title      = dict(text="💼 Strategy vs Buy & Hold Equity Curve", font=dict(size=16)),
        yaxis_tickprefix = "₹",
        legend     = dict(orientation="h", yanchor="bottom", y=1.02),
        hovermode  = "x unified",
    )
    return fig


def chart_drawdown(result: dict) -> go.Figure:
    """Plot drawdown curves for both strategies."""
    def drawdown_series(equity: pd.Series) -> pd.Series:
        peak = equity.cummax()
        return ((equity - peak) / peak) * 100

    strat_dd = drawdown_series(result["strategy_equity"])
    bnh_dd   = drawdown_series(result["bnh_equity"])

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x    = strat_dd.index, y = strat_dd,
        name = "DMA Strategy DD",
        fill = "tozeroy", fillcolor = "rgba(0,212,170,0.10)",
        line = dict(color=COLORS["strategy"], width=1.5),
    ))
    fig.add_trace(go.Scatter(
        x    = bnh_dd.index, y = bnh_dd,
        name = "Buy & Hold DD",
        fill = "tozeroy", fillcolor = "rgba(135,206,235,0.08)",
        line = dict(color=COLORS["bnh"], width=1.5, dash="dash"),
    ))

    fig.update_layout(
        **PLOTLY_LAYOUT,
        title          = dict(text="📉 Drawdown Comparison", font=dict(size=16)),
        yaxis_ticksuffix = "%",
        legend         = dict(orientation="h", yanchor="bottom", y=1.02),
        hovermode      = "x unified",
    )
    return fig


if __name__ == "__main__":
    from data_fetch  import fetch_nifty_data
    from indicators  import enrich_data

    df     = enrich_data(fetch_nifty_data())
    result = run_backtest(df)

    m = result["metrics"]
    print("=" * 50)
    print("BACKTEST RESULTS")
    print("=" * 50)
    for k, v in m.items():
        print(f"  {k:<25}: {v}")
