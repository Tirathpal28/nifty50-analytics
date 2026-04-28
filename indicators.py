"""
indicators.py
=============
Computes all technical indicators used in the dashboard:
  - Daily returns
  - 50-day & 200-day Moving Averages (DMA)
  - RSI (Relative Strength Index) – 14-period
  - Golden/Death Cross trading signals
  - Calendar helpers (Year, Month)
"""

import pandas as pd
import numpy as np


# ── RSI ───────────────────────────────────────────────────────────────────────

def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """
    Compute the Relative Strength Index (RSI) for a price series.

    RSI oscillates between 0–100:
      • RSI > 70  → Overbought (potential SELL signal)
      • RSI < 30  → Oversold   (potential BUY  signal)

    Parameters
    ----------
    series : pd.Series   Price series (typically Close prices)
    period : int         Look-back window (default 14 days)

    Returns
    -------
    pd.Series  RSI values, same index as input
    """
    delta = series.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    # Exponential weighted mean for smoothing (Wilder's method)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()

    rs  = avg_gain / avg_loss.replace(0, np.nan)  # avoid division by zero
    rsi = 100 - (100 / (1 + rs))
    return rsi.rename("RSI")


# ── Moving Averages & Signals ─────────────────────────────────────────────────

def compute_moving_averages(df: pd.DataFrame) -> pd.DataFrame:
    """Add 50-DMA and 200-DMA columns to the DataFrame."""
    df = df.copy()
    df["MA50"]  = df["Close"].rolling(window=50,  min_periods=1).mean()
    df["MA200"] = df["Close"].rolling(window=200, min_periods=1).mean()
    return df


def compute_signals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate BUY / SELL signals based on Golden Cross / Death Cross:
      BUY  → 50 DMA crosses above 200 DMA  (Golden Cross)
      SELL → 50 DMA crosses below 200 DMA  (Death Cross)

    Adds two columns:
      Signal        : "BUY" or "SELL" for every row
      CrossoverEvent: True only on the day the crossover occurs
    """
    df = df.copy()
    df["Signal"] = np.where(df["MA50"] > df["MA200"], "BUY", "SELL")

    # Detect crossover events (day the signal flips)
    prev_signal  = df["Signal"].shift(1)
    df["CrossoverEvent"] = (df["Signal"] != prev_signal) & prev_signal.notna()
    return df


# ── Calendar helpers ──────────────────────────────────────────────────────────

def add_calendar_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add Year, Month (number), and MonthName (e.g. 'Jan') columns."""
    df = df.copy()
    df["Year"]      = df.index.year
    df["MonthNum"]  = df.index.month
    df["MonthName"] = df.index.strftime("%b")   # 'Jan', 'Feb', …
    return df


# ── Daily Returns ─────────────────────────────────────────────────────────────

def compute_daily_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Add a DailyReturn (%) column."""
    df = df.copy()
    df["DailyReturn"] = df["Close"].pct_change() * 100
    return df


# ── Master pipeline ───────────────────────────────────────────────────────────

def enrich_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run the full enrichment pipeline on a raw OHLCV DataFrame.
    Returns a DataFrame with all computed columns added.
    """
    df = compute_daily_returns(df)
    df = compute_moving_averages(df)
    df = compute_signals(df)
    df = add_calendar_columns(df)
    df["RSI"] = compute_rsi(df["Close"])
    return df


def rsi_signal_label(rsi_value: float) -> str:
    """Return a human-readable RSI signal label."""
    if pd.isna(rsi_value):
        return "N/A"
    if rsi_value >= 70:
        return "Overbought 🔴"
    elif rsi_value <= 30:
        return "Oversold 🟢"
    else:
        return "Neutral ⚪"


if __name__ == "__main__":
    # Quick smoke-test
    from data_fetch import fetch_nifty_data
    raw = fetch_nifty_data()
    enriched = enrich_data(raw)
    print(enriched[["Close", "MA50", "MA200", "Signal", "RSI", "DailyReturn"]].tail(10))
