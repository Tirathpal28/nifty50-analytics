"""
data_fetch.py
=============
Handles fetching and caching of Nifty 50 historical OHLCV data
from Yahoo Finance (yfinance). Data is cached locally to avoid
repeated API calls on every run.
"""

import os
import time
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta

# ── Config ────────────────────────────────────────────────────────────────────
TICKER          = "^NSEI"           # Yahoo Finance symbol for Nifty 50
CACHE_FILE      = "nifty50_cache.csv"
CACHE_EXPIRY_H  = 6                 # Refresh cache if older than 6 hours
YEARS_BACK      = 7                 # Fetch 7 years of historical data


def _cache_is_fresh() -> bool:
    """Return True if the cache file exists and was written < CACHE_EXPIRY_H hours ago."""
    if not os.path.exists(CACHE_FILE):
        return False
    age_seconds = time.time() - os.path.getmtime(CACHE_FILE)
    return age_seconds < CACHE_EXPIRY_H * 3600


def fetch_nifty_data(force_refresh: bool = False) -> pd.DataFrame:
    """
    Fetch Nifty 50 OHLCV data.

    Parameters
    ----------
    force_refresh : bool
        If True, bypass the cache and re-download from Yahoo Finance.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: Open, High, Low, Close, Volume
        Index: DatetimeIndex (UTC-naive, daily frequency)
    """
    # ── Use cache if available and fresh ──────────────────────────────────────
    if not force_refresh and _cache_is_fresh():
        print("[data_fetch] Loading from cache …")
        df = pd.read_csv(CACHE_FILE, index_col=0, parse_dates=True)
        return df

    # ── Download from Yahoo Finance ───────────────────────────────────────────
    start_date = (datetime.today() - timedelta(days=365 * YEARS_BACK)).strftime("%Y-%m-%d")
    end_date   = datetime.today().strftime("%Y-%m-%d")

    print(f"[data_fetch] Downloading Nifty 50 data from {start_date} to {end_date} …")
    try:
        raw = yf.download(TICKER, start=start_date, end=end_date, progress=False, auto_adjust=True)
    except Exception as e:
        raise ConnectionError(f"[data_fetch] Yahoo Finance download failed: {e}")

    if raw.empty:
        raise ValueError("[data_fetch] Downloaded DataFrame is empty. Check ticker or network.")

    # ── Clean up ──────────────────────────────────────────────────────────────
    # yfinance returns MultiIndex columns when auto_adjust=True in some versions
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.droplevel(1)

    df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.index = pd.to_datetime(df.index)
    df.index.name = "Date"
    df.dropna(inplace=True)

    # ── Persist to cache ──────────────────────────────────────────────────────
    df.to_csv(CACHE_FILE)
    print(f"[data_fetch] Saved {len(df)} rows to cache ({CACHE_FILE})")

    return df


def get_latest_price(df: pd.DataFrame) -> dict:
    """Return a dict with the most recent date, close, and daily change."""
    latest = df.iloc[-1]
    prev   = df.iloc[-2]
    change    = latest["Close"] - prev["Close"]
    change_pct = (change / prev["Close"]) * 100
    return {
        "date"       : df.index[-1].strftime("%d %b %Y"),
        "close"      : round(float(latest["Close"]), 2),
        "change"     : round(float(change), 2),
        "change_pct" : round(float(change_pct), 2),
    }


if __name__ == "__main__":
    data = fetch_nifty_data()
    print(data.tail())
    print("\nLatest:", get_latest_price(data))
