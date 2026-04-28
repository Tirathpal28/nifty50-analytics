"""
options_data.py
===============
Handles fetching and processing of Nifty 50 Options chain data.

In production: connects to Angel One SmartAPI for real-time options data.
For demo/portfolio purposes: fetches live options data from NSE India
(public endpoint) with Angel One API integration scaffolding.

Angel One SmartAPI docs: https://smartapi.angelbroking.com/docs
"""

import os
import time
import json
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional

# ── Config ─────────────────────────────────────────────────────────────────────
ANGEL_API_KEY    = os.getenv("ANGEL_API_KEY", "DEMO_MODE")
ANGEL_CLIENT_ID  = os.getenv("ANGEL_CLIENT_ID", "")
ANGEL_PASSWORD   = os.getenv("ANGEL_PASSWORD", "")

NSE_OPTIONS_URL  = "https://www.nseindia.com/api/option-chain-indices?symbol=NIFTY"
NSE_HEADERS      = {
    "User-Agent"      : "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept"          : "application/json",
    "Accept-Language" : "en-US,en;q=0.9",
    "Referer"         : "https://www.nseindia.com/option-chain",
}

CACHE_FILE_OPTIONS = "options_cache.json"
CACHE_EXPIRY_MIN   = 5   # Options data refreshes every 5 min during market hours


# ── Cache helpers ──────────────────────────────────────────────────────────────

def _cache_fresh(cache_file: str, expiry_minutes: int) -> bool:
    if not os.path.exists(cache_file):
        return False
    age = time.time() - os.path.getmtime(cache_file)
    return age < expiry_minutes * 60


def _save_cache(data: dict, cache_file: str):
    with open(cache_file, "w") as f:
        json.dump(data, f)


def _load_cache(cache_file: str) -> dict:
    with open(cache_file, "r") as f:
        return json.load(f)


# ── Angel One API (SmartAPI) ───────────────────────────────────────────────────

class AngelOneClient:
    """
    Wrapper around Angel One SmartAPI for options data.
    Falls back to NSE public API if credentials are not set.
    """

    BASE_URL = "https://apiconnect.angelbroking.com"

    def __init__(self):
        self.api_key   = ANGEL_API_KEY
        self.client_id = ANGEL_CLIENT_ID
        self.password  = ANGEL_PASSWORD
        self.token     = None
        self.is_demo   = (self.api_key == "DEMO_MODE")

    def login(self) -> bool:
        """Authenticate and obtain JWT token from Angel One."""
        if self.is_demo:
            print("[AngelOne] Running in DEMO mode — using NSE public data")
            return True
        try:
            url     = f"{self.BASE_URL}/rest/auth/angelbroking/user/v1/loginByPassword"
            payload = {
                "clientcode": self.client_id,
                "password"  : self.password,
                "totp"      : ""   # Pass TOTP string here if 2FA is enabled
            }
            headers = {
                "Content-Type": "application/json",
                "Accept"      : "application/json",
                "X-UserType"  : "USER",
                "X-SourceID"  : "WEB",
                "X-ClientLocalIP" : "192.168.1.1",
                "X-ClientPublicIP": "106.193.147.98",
                "X-MACAddress": "fe80::216e:6507:4b90:3719",
                "X-PrivateKey": self.api_key,
            }
            resp = requests.post(url, json=payload, headers=headers, timeout=10)
            resp.raise_for_status()
            data = resp.json()
            if data.get("status"):
                self.token = data["data"]["jwtToken"]
                print("[AngelOne] Login successful")
                return True
            else:
                print(f"[AngelOne] Login failed: {data.get('message')}")
                return False
        except Exception as e:
            print(f"[AngelOne] Login error: {e}")
            return False

    def get_option_chain(self, symbol: str = "NIFTY", expiry: str = None) -> Optional[pd.DataFrame]:
        """
        Fetch live options chain. Uses NSE public API in demo mode.
        In production with valid credentials, would call Angel One's
        /rest/secure/angelbroking/marketData/v1/optionChain endpoint.
        """
        if self.is_demo:
            return fetch_nse_options_chain()

        # Production Angel One call
        if not self.token:
            self.login()
        try:
            url     = f"{self.BASE_URL}/rest/secure/angelbroking/marketData/v1/optionChain"
            headers = {
                "Authorization": f"Bearer {self.token}",
                "Content-Type" : "application/json",
                "X-PrivateKey" : self.api_key,
            }
            payload = {
                "name"       : symbol,
                "expirydate" : expiry or get_nearest_expiry()
            }
            resp = requests.post(url, json=payload, headers=headers, timeout=10)
            resp.raise_for_status()
            raw  = resp.json()["data"]
            return parse_angel_options(raw)
        except Exception as e:
            print(f"[AngelOne] Options fetch error: {e}. Falling back to NSE.")
            return fetch_nse_options_chain()


# ── NSE Public API (fallback / demo) ──────────────────────────────────────────

def fetch_nse_options_chain(force_refresh: bool = False) -> Optional[pd.DataFrame]:
    """
    Fetch Nifty options chain from NSE India public API.
    Returns parsed DataFrame with CE/PE side-by-side.
    """
    # Try cache first
    if not force_refresh and _cache_fresh(CACHE_FILE_OPTIONS, CACHE_EXPIRY_MIN):
        print("[options_data] Loading options from cache …")
        raw = _load_cache(CACHE_FILE_OPTIONS)
        return parse_nse_options(raw)

    print("[options_data] Fetching live options chain from NSE …")
    session = requests.Session()

    try:
        # NSE requires a session cookie — warm it up first
        session.get("https://www.nseindia.com", headers=NSE_HEADERS, timeout=10)
        time.sleep(1)
        resp = session.get(NSE_OPTIONS_URL, headers=NSE_HEADERS, timeout=15)
        resp.raise_for_status()
        raw = resp.json()
        _save_cache(raw, CACHE_FILE_OPTIONS)
        return parse_nse_options(raw)
    except Exception as e:
        print(f"[options_data] NSE fetch failed: {e}")
        if os.path.exists(CACHE_FILE_OPTIONS):
            print("[options_data] Using stale cache as fallback …")
            raw = _load_cache(CACHE_FILE_OPTIONS)
            return parse_nse_options(raw)
        print("[options_data] No cache available — generating synthetic demo data")
        return generate_demo_options_chain()


def parse_nse_options(raw: dict) -> pd.DataFrame:
    """Parse NSE option chain API response into a clean DataFrame."""
    try:
        records   = raw["records"]["data"]
        spot      = float(raw["records"]["underlyingValue"])
        rows      = []

        for item in records:
            strike = item.get("strikePrice", 0)
            expiry = item.get("expiryDate", "")

            ce = item.get("CE", {})
            pe = item.get("PE", {})

            row = {
                "Strike"          : strike,
                "Expiry"          : expiry,
                "SpotPrice"       : spot,
                # CE columns
                "CE_LTP"          : ce.get("lastPrice", 0),
                "CE_Bid"          : ce.get("bidprice", 0),
                "CE_Ask"          : ce.get("askPrice", 0),
                "CE_OI"           : ce.get("openInterest", 0),
                "CE_OI_Change"    : ce.get("changeinOpenInterest", 0),
                "CE_Volume"       : ce.get("totalTradedVolume", 0),
                "CE_IV"           : ce.get("impliedVolatility", 0),
                "CE_Delta"        : ce.get("delta", np.nan),
                # PE columns
                "PE_LTP"          : pe.get("lastPrice", 0),
                "PE_Bid"          : pe.get("bidprice", 0),
                "PE_Ask"          : pe.get("askPrice", 0),
                "PE_OI"           : pe.get("openInterest", 0),
                "PE_OI_Change"    : pe.get("changeinOpenInterest", 0),
                "PE_Volume"       : pe.get("totalTradedVolume", 0),
                "PE_IV"           : pe.get("impliedVolatility", 0),
                "PE_Delta"        : pe.get("delta", np.nan),
            }
            rows.append(row)

        df = pd.DataFrame(rows)
        df = df[df["Strike"] > 0].copy()
        df["Moneyness"] = df["Strike"].apply(lambda s: _moneyness_label(s, spot))
        return df

    except Exception as e:
        print(f"[options_data] Parse error: {e}")
        return generate_demo_options_chain()


def parse_angel_options(raw: list) -> pd.DataFrame:
    """Parse Angel One option chain response format."""
    rows = []
    for item in raw:
        rows.append({
            "Strike"       : item.get("strikePrice"),
            "Expiry"       : item.get("expiry"),
            "CE_LTP"       : item.get("ceLtp"),
            "CE_Bid"       : item.get("ceBidPrice"),
            "CE_Ask"       : item.get("ceAskPrice"),
            "CE_OI"        : item.get("ceOI"),
            "CE_OI_Change" : item.get("ceChangeInOI"),
            "CE_IV"        : item.get("ceIV"),
            "PE_LTP"       : item.get("peLtp"),
            "PE_Bid"       : item.get("peBidPrice"),
            "PE_Ask"       : item.get("peAskPrice"),
            "PE_OI"        : item.get("peOI"),
            "PE_OI_Change" : item.get("peChangeInOI"),
            "PE_IV"        : item.get("peIV"),
        })
    return pd.DataFrame(rows)


# ── Synthetic demo data (when all APIs are unavailable) ───────────────────────

def generate_demo_options_chain(spot: float = 22500.0) -> pd.DataFrame:
    """
    Generate a realistic synthetic options chain around the given spot price.
    Uses Black-Scholes approximations for IVs and premiums.
    """
    np.random.seed(42)
    strikes = np.arange(
        round(spot / 100) * 100 - 2000,
        round(spot / 100) * 100 + 2100,
        100
    )
    rows = []
    base_iv = 14.5  # typical Nifty IV %

    for k in strikes:
        moneyness = (k - spot) / spot
        iv_skew   = base_iv + abs(moneyness) * 80   # smile effect

        ce_premium = max(spot - k, 0) + np.random.uniform(20, 150) * np.exp(-abs(moneyness) * 5)
        pe_premium = max(k - spot, 0) + np.random.uniform(20, 150) * np.exp(-abs(moneyness) * 5)

        rows.append({
            "Strike"       : float(k),
            "Expiry"       : get_nearest_expiry(),
            "SpotPrice"    : spot,
            "CE_LTP"       : round(ce_premium, 2),
            "CE_Bid"       : round(ce_premium * 0.98, 2),
            "CE_Ask"       : round(ce_premium * 1.02, 2),
            "CE_OI"        : int(np.random.randint(500, 50000)),
            "CE_OI_Change" : int(np.random.randint(-5000, 10000)),
            "CE_Volume"    : int(np.random.randint(100, 20000)),
            "CE_IV"        : round(iv_skew + np.random.uniform(-1, 1), 2),
            "PE_LTP"       : round(pe_premium, 2),
            "PE_Bid"       : round(pe_premium * 0.98, 2),
            "PE_Ask"       : round(pe_premium * 1.02, 2),
            "PE_OI"        : int(np.random.randint(500, 50000)),
            "PE_OI_Change" : int(np.random.randint(-5000, 10000)),
            "PE_Volume"    : int(np.random.randint(100, 20000)),
            "PE_IV"        : round(iv_skew + np.random.uniform(-1, 1), 2),
            "Moneyness"    : _moneyness_label(k, spot),
        })

    return pd.DataFrame(rows)


# ── Helper functions ───────────────────────────────────────────────────────────

def _moneyness_label(strike: float, spot: float) -> str:
    diff_pct = (strike - spot) / spot * 100
    if abs(diff_pct) <= 1.0:
        return "ATM"
    elif diff_pct < 0:
        return "ITM" if diff_pct > -5 else "Deep ITM"
    else:
        return "OTM" if diff_pct < 5 else "Deep OTM"


def get_nearest_expiry() -> str:
    """Return the nearest Thursday expiry date string."""
    today = datetime.today()
    days_ahead = (3 - today.weekday()) % 7   # 3 = Thursday
    if days_ahead == 0 and today.hour >= 15:  # past market close on Thursday
        days_ahead = 7
    expiry = today + timedelta(days=days_ahead)
    return expiry.strftime("%d-%b-%Y").upper()


def get_pcr(df: pd.DataFrame) -> float:
    """Put-Call Ratio by Open Interest."""
    total_pe_oi = df["PE_OI"].sum()
    total_ce_oi = df["CE_OI"].sum()
    if total_ce_oi == 0:
        return 1.0
    return round(total_pe_oi / total_ce_oi, 3)


def get_max_pain(df: pd.DataFrame) -> float:
    """
    Max Pain: strike price where option buyers suffer maximum loss.
    Computed as the strike with minimum total payout to option holders.
    """
    spot_prices = df["Strike"].values
    min_pain    = np.inf
    max_pain_strike = spot_prices[len(spot_prices) // 2]

    for test_price in spot_prices:
        ce_pain = ((test_price - df["Strike"]).clip(lower=0) * df["CE_OI"]).sum()
        pe_pain = ((df["Strike"] - test_price).clip(lower=0) * df["PE_OI"]).sum()
        total   = ce_pain + pe_pain
        if total < min_pain:
            min_pain        = total
            max_pain_strike = test_price

    return float(max_pain_strike)


if __name__ == "__main__":
    client = AngelOneClient()
    client.login()
    df = client.get_option_chain()
    print(df.head(10))
    print(f"\nPCR: {get_pcr(df)}")
    print(f"Max Pain: {get_max_pain(df)}")
