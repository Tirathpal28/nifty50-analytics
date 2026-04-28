"""
analytics.py
============
Generates all analytical insights and Plotly chart figures used by the dashboard:
  1. Yearly Returns Bar Chart
  2. Monthly Returns Heatmap
  3. Seasonality Bar Chart
  4. Price + DMA Trend Chart
  5. RSI Chart
  6. Volatility (30-day rolling std) Chart
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ── Color palette ─────────────────────────────────────────────────────────────
COLORS = {
    "bg"        : "#0F1117",
    "card"      : "#1A1D2E",
    "accent"    : "#00D4AA",
    "buy"       : "#00D4AA",
    "sell"      : "#FF4C6A",
    "neutral"   : "#8892A4",
    "price"     : "#FFFFFF",
    "ma50"      : "#FFB347",
    "ma200"     : "#87CEEB",
    "grid"      : "rgba(255,255,255,0.06)",
    "text"      : "#E2E8F0",
}

PLOTLY_LAYOUT = dict(
    paper_bgcolor = COLORS["bg"],
    plot_bgcolor  = COLORS["card"],
    font          = dict(family="IBM Plex Mono, monospace", color=COLORS["text"], size=12),
    xaxis         = dict(gridcolor=COLORS["grid"], zerolinecolor=COLORS["grid"]),
    yaxis         = dict(gridcolor=COLORS["grid"], zerolinecolor=COLORS["grid"]),
    margin        = dict(l=50, r=20, t=50, b=40),
)


# ── 1. Yearly Returns ─────────────────────────────────────────────────────────

def compute_yearly_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate annual return (%) for each calendar year."""
    yearly = (
        df.groupby("Year")["Close"]
        .agg(["first", "last"])
        .assign(AnnualReturn=lambda x: ((x["last"] - x["first"]) / x["first"]) * 100)
        .reset_index()
    )
    return yearly


def chart_yearly_returns(df: pd.DataFrame) -> go.Figure:
    yearly = compute_yearly_returns(df)
    colors = [COLORS["buy"] if r >= 0 else COLORS["sell"] for r in yearly["AnnualReturn"]]

    fig = go.Figure(go.Bar(
        x         = yearly["Year"].astype(str),
        y         = yearly["AnnualReturn"],
        marker    = dict(color=colors, line=dict(width=0)),
        text      = [f"{r:+.1f}%" for r in yearly["AnnualReturn"]],
        textposition = "outside",
        hovertemplate = "<b>%{x}</b><br>Return: %{y:.2f}%<extra></extra>",
    ))

    fig.add_hline(y=0, line_color=COLORS["neutral"], line_width=1, line_dash="dot")
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title = dict(text="📅 Yearly Returns (%)", font=dict(size=16)),
        yaxis_ticksuffix = "%",
        showlegend = False,
    )
    return fig


# ── 2. Monthly Returns Heatmap ────────────────────────────────────────────────

MONTH_ORDER = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

def compute_monthly_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Build a Year × Month pivot table of average monthly returns."""
    monthly_avg = (
        df.groupby(["Year", "MonthName"])["DailyReturn"]
        .sum()
        .reset_index()
        .rename(columns={"DailyReturn": "MonthlyReturn"})
    )
    pivot = monthly_avg.pivot(index="Year", columns="MonthName", values="MonthlyReturn")
    pivot = pivot.reindex(columns=MONTH_ORDER)
    return pivot


def chart_monthly_heatmap(df: pd.DataFrame) -> go.Figure:
    pivot = compute_monthly_returns(df)

    fig = go.Figure(go.Heatmap(
        z             = pivot.values,
        x             = pivot.columns.tolist(),
        y             = pivot.index.astype(str).tolist(),
        colorscale    = [[0, COLORS["sell"]], [0.5, COLORS["bg"]], [1, COLORS["buy"]]],
        zmid          = 0,
        text          = [[f"{v:.1f}%" if not np.isnan(v) else "" for v in row]
                         for row in pivot.values],
        texttemplate  = "%{text}",
        hovertemplate = "<b>%{y} – %{x}</b><br>Return: %{z:.2f}%<extra></extra>",
        showscale     = True,
        colorbar      = dict(
            ticksuffix = "%",
            outlinecolor = "rgba(0,0,0,0)",
            bgcolor    = COLORS["bg"],
        ),
    ))

    fig.update_layout(
        **PLOTLY_LAYOUT,
        title  = dict(text="🗓️ Monthly Returns Heatmap (Year × Month)", font=dict(size=16)),
        xaxis  = dict(side="top"),
        height = 520,
    )
    return fig


# ── 3. Seasonality ────────────────────────────────────────────────────────────

def compute_seasonality(df: pd.DataFrame) -> pd.DataFrame:
    """Average total monthly return by calendar month across all years."""
    monthly = (
        df.groupby(["Year", "MonthName", "MonthNum"])["DailyReturn"]
        .sum()
        .reset_index()
    )
    season = (
        monthly.groupby(["MonthNum", "MonthName"])["DailyReturn"]
        .mean()
        .reset_index()
        .sort_values("MonthNum")
        .rename(columns={"DailyReturn": "AvgReturn"})
    )
    return season


def chart_seasonality(df: pd.DataFrame) -> go.Figure:
    season = compute_seasonality(df)
    colors = [COLORS["buy"] if r >= 0 else COLORS["sell"] for r in season["AvgReturn"]]

    fig = go.Figure(go.Bar(
        x             = season["MonthName"],
        y             = season["AvgReturn"],
        marker        = dict(color=colors),
        text          = [f"{r:+.2f}%" for r in season["AvgReturn"]],
        textposition  = "outside",
        hovertemplate = "<b>%{x}</b><br>Avg Return: %{y:.2f}%<extra></extra>",
    ))

    fig.add_hline(y=0, line_color=COLORS["neutral"], line_width=1, line_dash="dot")
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title          = dict(text="🌿 Seasonality – Avg Monthly Return", font=dict(size=16)),
        yaxis_ticksuffix = "%",
        showlegend     = False,
    )
    return fig


# ── 4. Price + DMA Trend Chart ────────────────────────────────────────────────

def chart_price_dma(df: pd.DataFrame, last_n_days: int = 500) -> go.Figure:
    """
    Plot Close price with 50 DMA and 200 DMA.
    Highlights Golden Cross (BUY) and Death Cross (SELL) events.
    """
    view = df.tail(last_n_days).copy()
    crossovers = view[view["CrossoverEvent"] == True]

    fig = go.Figure()

    # Candlestick (optional – full OHLC)
    fig.add_trace(go.Scatter(
        x    = view.index, y = view["Close"],
        name = "Close", line = dict(color=COLORS["price"], width=1.5),
        hovertemplate = "%{x|%d %b %Y}<br>Close: ₹%{y:,.2f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x    = view.index, y = view["MA50"],
        name = "50 DMA", line = dict(color=COLORS["ma50"], width=1.5, dash="dot"),
        hovertemplate = "50 DMA: ₹%{y:,.2f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x    = view.index, y = view["MA200"],
        name = "200 DMA", line = dict(color=COLORS["ma200"], width=1.5, dash="dash"),
        hovertemplate = "200 DMA: ₹%{y:,.2f}<extra></extra>",
    ))

    # Crossover markers
    buy_cross  = crossovers[crossovers["Signal"] == "BUY"]
    sell_cross = crossovers[crossovers["Signal"] == "SELL"]

    if not buy_cross.empty:
        fig.add_trace(go.Scatter(
            x    = buy_cross.index, y = buy_cross["Close"],
            mode = "markers", name = "Golden Cross ▲",
            marker = dict(symbol="triangle-up", size=14, color=COLORS["buy"]),
            hovertemplate = "Golden Cross<br>%{x|%d %b %Y}<extra></extra>",
        ))
    if not sell_cross.empty:
        fig.add_trace(go.Scatter(
            x    = sell_cross.index, y = sell_cross["Close"],
            mode = "markers", name = "Death Cross ▼",
            marker = dict(symbol="triangle-down", size=14, color=COLORS["sell"]),
            hovertemplate = "Death Cross<br>%{x|%d %b %Y}<extra></extra>",
        ))

    fig.update_layout(
        **PLOTLY_LAYOUT,
        title      = dict(text="📈 Price Trend & Moving Averages", font=dict(size=16)),
        yaxis_tickprefix = "₹",
        legend     = dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hovermode  = "x unified",
    )
    return fig


# ── 5. RSI Chart ──────────────────────────────────────────────────────────────

def chart_rsi(df: pd.DataFrame, last_n_days: int = 365) -> go.Figure:
    view = df.tail(last_n_days)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x    = view.index, y = view["RSI"],
        name = "RSI (14)", line = dict(color=COLORS["accent"], width=2),
        hovertemplate = "%{x|%d %b %Y}<br>RSI: %{y:.1f}<extra></extra>",
    ))

    # Reference lines
    for level, label, color in [(70, "Overbought", COLORS["sell"]),
                                 (30, "Oversold",   COLORS["buy"])]:
        fig.add_hline(y=level, line_color=color, line_width=1, line_dash="dot",
                      annotation_text=label, annotation_position="left",
                      annotation_font_color=color)

    fig.add_hrect(y0=30, y1=70, fillcolor="rgba(255,255,255,0.03)", line_width=0)
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title      = dict(text="📊 RSI – Relative Strength Index (14)", font=dict(size=16)),
        yaxis      = dict(range=[0, 100], ticksuffix="", gridcolor=COLORS["grid"]),
        showlegend = False,
    )
    return fig


# ── 6. Rolling Volatility ─────────────────────────────────────────────────────

def chart_volatility(df: pd.DataFrame, window: int = 30) -> go.Figure:
    vol = df["DailyReturn"].rolling(window).std() * np.sqrt(252)   # annualised

    fig = go.Figure(go.Scatter(
        x    = df.index, y = vol,
        name = f"{window}-day Rolling Volatility",
        fill = "tozeroy", fillcolor = "rgba(0,212,170,0.10)",
        line = dict(color=COLORS["accent"], width=1.5),
        hovertemplate = "%{x|%d %b %Y}<br>Volatility: %{y:.1f}%<extra></extra>",
    ))

    fig.update_layout(
        **PLOTLY_LAYOUT,
        title          = dict(text=f"⚡ {window}-Day Rolling Volatility (Annualised)", font=dict(size=16)),
        yaxis_ticksuffix = "%",
        showlegend     = False,
    )
    return fig


if __name__ == "__main__":
    from data_fetch import fetch_nifty_data
    from indicators import enrich_data

    raw     = fetch_nifty_data()
    df      = enrich_data(raw)

    print("Yearly returns:")
    print(compute_yearly_returns(df))

    print("\nSeasonality:")
    print(compute_seasonality(df))
