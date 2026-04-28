"""
nlp_signals.py
==============
NLP-based sentiment analysis module for options trading signals.

Approach:
  1. Fetches recent Nifty-related news headlines (from free RSS / NewsAPI)
  2. Applies VADER sentiment analysis (rule-based, no model download needed)
  3. Combines news sentiment with technical indicators (RSI, PCR, IV)
  4. Outputs a composite BULLISH / BEARISH / NEUTRAL signal with confidence score

Why VADER?
  - No GPU or heavy model required
  - Specifically tuned for short, punchy financial headlines
  - Runs entirely offline after pip install
  - Production upgrade path: swap in FinBERT for higher accuracy

Dependencies:
  pip install vaderSentiment feedparser requests
"""

import re
import time
import feedparser
import requests
import numpy as np
import pandas as pd
from datetime import datetime
from typing import List, Dict, Optional

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER_AVAILABLE = True
except ImportError:
    VADER_AVAILABLE = False
    print("[nlp_signals] vaderSentiment not installed. Using fallback keyword scorer.")


# ── Config ─────────────────────────────────────────────────────────────────────
NEWS_FEEDS = [
    "https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms",
    "https://www.moneycontrol.com/rss/business.xml",
    "https://feeds.feedburner.com/ndtvprofit-latest",
]

FINANCIAL_KEYWORDS = {
    "bullish"  : ["rally", "surge", "jump", "gain", "rise", "bullish", "breakout",
                  "buy", "outperform", "upgrade", "positive", "record high", "strong"],
    "bearish"  : ["crash", "fall", "drop", "decline", "bearish", "sell", "downgrade",
                  "weak", "loss", "recession", "fear", "volatility", "correction", "slump"],
    "neutral"  : ["flat", "unchanged", "sideways", "consolidate", "mixed", "range"],
}


# ── Headline fetcher ───────────────────────────────────────────────────────────

def fetch_headlines(max_per_feed: int = 10) -> List[Dict]:
    """
    Fetch recent financial news headlines from RSS feeds.
    Returns list of dicts: {title, source, published}
    """
    headlines = []
    for feed_url in NEWS_FEEDS:
        try:
            feed = feedparser.parse(feed_url)
            for entry in feed.entries[:max_per_feed]:
                headlines.append({
                    "title"     : entry.get("title", ""),
                    "source"    : feed.feed.get("title", feed_url),
                    "published" : entry.get("published", ""),
                    "link"      : entry.get("link", ""),
                })
        except Exception as e:
            print(f"[nlp_signals] Feed fetch error ({feed_url}): {e}")

    print(f"[nlp_signals] Fetched {len(headlines)} headlines")
    return headlines


def filter_nifty_headlines(headlines: List[Dict]) -> List[Dict]:
    """Keep only headlines relevant to Nifty / Indian markets."""
    keywords = ["nifty", "sensex", "nse", "bse", "market", "india", "stock",
                "trading", "index", "bulls", "bears", "economy"]
    filtered = []
    for h in headlines:
        title_lower = h["title"].lower()
        if any(kw in title_lower for kw in keywords):
            filtered.append(h)
    return filtered if filtered else headlines   # fallback: use all if none match


# ── Sentiment scoring ──────────────────────────────────────────────────────────

class SentimentScorer:
    """
    Scores text sentiment using VADER (primary) or keyword fallback.

    VADER compound score: -1 (most negative) to +1 (most positive)
    Threshold: > 0.05 = positive, < -0.05 = negative, else neutral
    """

    def __init__(self):
        if VADER_AVAILABLE:
            self.analyzer = SentimentIntensityAnalyzer()
            # Finance-specific lexicon boost
            self._boost_finance_lexicon()
        else:
            self.analyzer = None

    def _boost_finance_lexicon(self):
        """Add finance-specific words to VADER lexicon."""
        finance_lexicon = {
            "rally"    :  2.5, "surge"    :  2.8, "breakout" :  2.0,
            "bullish"  :  2.5, "bearish"  : -2.5, "crash"    : -3.0,
            "recession": -2.8, "slump"    : -2.0, "correction": -1.5,
            "outperform":  2.0, "downgrade": -2.0, "upgrade"  :  2.0,
        }
        if self.analyzer:
            self.analyzer.lexicon.update(finance_lexicon)

    def score(self, text: str) -> Dict:
        """Return sentiment scores for a piece of text."""
        if self.analyzer:
            scores = self.analyzer.polarity_scores(text)
            compound = scores["compound"]
        else:
            compound = self._keyword_score(text)
            scores   = {"compound": compound, "pos": 0, "neg": 0, "neu": 0}

        label = "POSITIVE" if compound > 0.05 else ("NEGATIVE" if compound < -0.05 else "NEUTRAL")
        return {
            "text"    : text[:80] + "…" if len(text) > 80 else text,
            "compound": round(compound, 4),
            "label"   : label,
            "scores"  : scores,
        }

    def _keyword_score(self, text: str) -> float:
        """Simple keyword-based fallback scorer."""
        text_lower = text.lower()
        score = 0.0
        for word in FINANCIAL_KEYWORDS["bullish"]:
            score += text_lower.count(word) * 0.3
        for word in FINANCIAL_KEYWORDS["bearish"]:
            score -= text_lower.count(word) * 0.3
        return max(-1.0, min(1.0, score))


# ── Composite signal engine ────────────────────────────────────────────────────

def compute_news_sentiment(headlines: List[Dict]) -> Dict:
    """
    Score all headlines and aggregate into a single market sentiment reading.
    Returns: {sentiment_score, label, confidence, headline_count, scored_headlines}
    """
    scorer    = SentimentScorer()
    scored    = [scorer.score(h["title"]) for h in headlines]
    compounds = [s["compound"] for s in scored]

    avg_compound = float(np.mean(compounds)) if compounds else 0.0
    std_compound = float(np.std(compounds))  if compounds else 0.0

    # Confidence: higher when headlines agree (low std) and signal is strong
    signal_strength = abs(avg_compound)
    agreement       = max(0, 1 - std_compound)
    confidence      = round(min(100, (signal_strength * 100 * 0.6 + agreement * 40)), 1)

    label = "BULLISH" if avg_compound > 0.05 else ("BEARISH" if avg_compound < -0.05 else "NEUTRAL")

    return {
        "sentiment_score"  : round(avg_compound, 4),
        "label"            : label,
        "confidence"       : confidence,
        "headline_count"   : len(headlines),
        "scored_headlines" : scored[:10],   # top 10 for display
    }


def compute_technical_sentiment(rsi: float, pcr: float, iv: float) -> Dict:
    """
    Derive market sentiment from technical indicators.

    RSI  > 70 → Overbought (bearish bias)
    RSI  < 30 → Oversold   (bullish bias)
    PCR  > 1.2 → Bearish (too many puts = fear)
    PCR  < 0.8 → Bullish (call buying = confidence)
    IV   > 20  → High fear (bearish)
    IV   < 12  → Complacency (can be bearish top signal)
    """
    scores = []

    # RSI signal
    if rsi >= 70:
        scores.append(-0.6)
    elif rsi <= 30:
        scores.append(0.7)
    elif rsi >= 60:
        scores.append(0.2)
    elif rsi <= 40:
        scores.append(-0.2)
    else:
        scores.append(0.1)

    # PCR signal
    if pcr > 1.2:
        scores.append(-0.5)
    elif pcr < 0.7:
        scores.append(0.5)
    else:
        scores.append(0.1)

    # IV signal
    if iv > 20:
        scores.append(-0.4)
    elif iv < 12:
        scores.append(0.3)
    else:
        scores.append(0.1)

    composite = float(np.mean(scores))
    label     = "BULLISH" if composite > 0.1 else ("BEARISH" if composite < -0.1 else "NEUTRAL")

    return {
        "score"      : round(composite, 4),
        "label"      : label,
        "rsi_signal" : "Overbought 🔴" if rsi >= 70 else ("Oversold 🟢" if rsi <= 30 else "Neutral ⚪"),
        "pcr_signal" : "Bearish (Fear)" if pcr > 1.2 else ("Bullish (Greed)" if pcr < 0.7 else "Neutral"),
        "iv_signal"  : "High (Fear)" if iv > 20 else ("Low (Calm)" if iv < 12 else "Normal"),
    }


def generate_composite_signal(
    news_sentiment : Dict,
    tech_sentiment : Dict,
    dma_signal     : str,   # "BUY" or "SELL" from indicators.py
    weights        : Dict = None,
) -> Dict:
    """
    Combine news NLP sentiment + technical indicators + DMA signal
    into a single BULLISH / BEARISH / NEUTRAL recommendation.

    Weights (default):
      DMA signal    : 40%
      Technical     : 35%
      News sentiment: 25%
    """
    if weights is None:
        weights = {"dma": 0.40, "technical": 0.35, "news": 0.25}

    dma_score   = 0.8 if dma_signal == "BUY" else -0.8
    tech_score  = tech_sentiment["score"]
    news_score  = news_sentiment["sentiment_score"]

    composite   = (
        dma_score  * weights["dma"] +
        tech_score * weights["technical"] +
        news_score * weights["news"]
    )

    if composite >= 0.25:
        signal, emoji = "BULLISH",  "🟢"
    elif composite <= -0.25:
        signal, emoji = "BEARISH",  "🔴"
    else:
        signal, emoji = "NEUTRAL",  "⚪"

    confidence = round(min(95, abs(composite) * 100 + 30), 1)

    return {
        "signal"          : signal,
        "emoji"           : emoji,
        "composite_score" : round(composite, 4),
        "confidence"      : confidence,
        "components"      : {
            "dma_score"  : round(dma_score, 4),
            "tech_score" : round(tech_score, 4),
            "news_score" : round(news_score, 4),
        },
        "timestamp"       : datetime.now().strftime("%d %b %Y %H:%M"),
    }


# ── Top-level convenience function ────────────────────────────────────────────

def run_sentiment_pipeline(
    rsi        : float,
    pcr        : float,
    avg_iv     : float,
    dma_signal : str,
) -> Dict:
    """
    Full sentiment pipeline:
      1. Fetch & score news headlines
      2. Score technical indicators
      3. Generate composite signal

    Returns the full signal dict.
    """
    headlines     = fetch_headlines()
    nifty_news    = filter_nifty_headlines(headlines)
    news_sent     = compute_news_sentiment(nifty_news)
    tech_sent     = compute_technical_sentiment(rsi, pcr, avg_iv)
    composite     = generate_composite_signal(news_sent, tech_sent, dma_signal)

    # Attach sub-components for dashboard display
    composite["news_details"] = news_sent
    composite["tech_details"] = tech_sent
    return composite


if __name__ == "__main__":
    result = run_sentiment_pipeline(
        rsi        = 58.2,
        pcr        = 0.95,
        avg_iv     = 14.5,
        dma_signal = "BUY",
    )
    print("\n=== COMPOSITE SIGNAL ===")
    print(f"  Signal    : {result['emoji']} {result['signal']}")
    print(f"  Score     : {result['composite_score']}")
    print(f"  Confidence: {result['confidence']}%")
    print(f"  Timestamp : {result['timestamp']}")
    print("\n=== NEWS SENTIMENT ===")
    for h in result["news_details"]["scored_headlines"][:5]:
        print(f"  [{h['label']:8}] {h['text']}")
