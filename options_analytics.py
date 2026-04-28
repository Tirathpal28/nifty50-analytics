"""
options_analytics.py
====================
Generates all options-specific analytics and Plotly charts:
  1. Options Chain Table (CE/PE side-by-side)
  2. Open Interest Bar Chart (CE vs PE by strike)
  3. IV Smile / Skew Chart
  4. PCR Trend (Put-Call Ratio over time)
  5. Max Pain Level visualization
  6. Bid-Ask Spread heatmap
  7. OI Change (buildup) chart

All charts follow the same dark-theme color palette.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots


# ── Color Palette ──────────────────────────────────────────────────────────────
COLORS = {
    "bg"        : "#0A0E1A",
    "card"      : "#111827",
    "ce"        : "#00D4AA",   # calls = green/teal
    "pe"        : "#FF4C6A",   # puts  = red/pink
    "atm"       : "#FFB347",   # at-the-money = amber
    "neutral"   : "#8892A4",
    "text"      : "#E2E8F0",
    "grid"      : "rgba(255,255,255,0.05)",
    "maxpain"   : "#A78BFA",
}

BASE_LAYOUT = dict(
    paper_bgcolor = COLORS["bg"],
    plot_bgcolor  = COLORS["card"],
    font          = dict(family="IBM Plex Mono, monospace", color=COLORS["text"], size=11),
    xaxis         = dict(gridcolor=COLORS["grid"], zerolinecolor=COLORS["grid"]),
    yaxis         = dict(gridcolor=COLORS["grid"], zerolinecolor=COLORS["grid"]),
    margin        = dict(l=55, r=20, t=55, b=45),
)


# ── 1. Open Interest Chart ─────────────────────────────────────────────────────

def chart_open_interest(df: pd.DataFrame, n_strikes: int = 20) -> go.Figure:
    """
    Horizontal bar chart showing CE vs PE open interest by strike.
    Clearly shows where the market is positioned.
    """
    spot    = df["SpotPrice"].iloc[0] if "SpotPrice" in df.columns else df["Strike"].median()
    # Focus on strikes closest to spot
    df_sorted = df.reindex(df["Strike"].sub(spot).abs().sort_values().index)
    view      = df_sorted.head(n_strikes).sort_values("Strike")

    fig = go.Figure()

    fig.add_trace(go.Bar(
        name             = "CE Open Interest",
        x                = view["CE_OI"] / 1000,
        y                = view["Strike"].astype(str),
        orientation      = "h",
        marker_color     = COLORS["ce"],
        opacity          = 0.85,
        hovertemplate    = "Strike: %{y}<br>CE OI: %{x:.1f}K<extra></extra>",
    ))

    fig.add_trace(go.Bar(
        name             = "PE Open Interest",
        x                = -(view["PE_OI"] / 1000),
        y                = view["Strike"].astype(str),
        orientation      = "h",
        marker_color     = COLORS["pe"],
        opacity          = 0.85,
        hovertemplate    = "Strike: %{y}<br>PE OI: %{customdata:.1f}K<extra></extra>",
        customdata       = view["PE_OI"] / 1000,
    ))

    # ATM marker
    atm_strike = str(int(round(spot / 50) * 50))
    fig.add_shape(
        type="line", x0=0, x1=0,
        y0=0, y1=1, yref="paper",
        line=dict(color=COLORS["atm"], width=1.5, dash="dot"),
    )

    fig.update_layout(
        **BASE_LAYOUT,
        title      = dict(text="📊 Open Interest — CE vs PE by Strike", font=dict(size=15)),
        barmode    = "overlay",
        xaxis_title= "Open Interest (thousands)",
        yaxis_title= "Strike Price",
        legend     = dict(orientation="h", y=1.08),
        hovermode  = "y unified",
        height     = 540,
    )
    return fig


# ── 2. IV Smile / Skew Chart ───────────────────────────────────────────────────

def chart_iv_smile(df: pd.DataFrame) -> go.Figure:
    """
    Plots Implied Volatility across strikes for CE and PE.
    The resulting 'smile' shows where the market expects large moves.
    """
    spot    = df["SpotPrice"].iloc[0] if "SpotPrice" in df.columns else df["Strike"].median()
    df_view = df[(df["CE_IV"] > 0) | (df["PE_IV"] > 0)].copy()
    df_view = df_view.sort_values("Strike")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x             = df_view["Strike"], y = df_view["CE_IV"],
        name          = "CE Implied Volatility",
        mode          = "lines+markers",
        line          = dict(color=COLORS["ce"], width=2),
        marker        = dict(size=5),
        hovertemplate = "Strike: ₹%{x:,.0f}<br>CE IV: %{y:.2f}%<extra></extra>",
    ))

    fig.add_trace(go.Scatter(
        x             = df_view["Strike"], y = df_view["PE_IV"],
        name          = "PE Implied Volatility",
        mode          = "lines+markers",
        line          = dict(color=COLORS["pe"], width=2),
        marker        = dict(size=5),
        hovertemplate = "Strike: ₹%{x:,.0f}<br>PE IV: %{y:.2f}%<extra></extra>",
    ))

    # Spot price marker
    fig.add_vline(
        x=spot, line_color=COLORS["atm"], line_width=1.5, line_dash="dot",
        annotation_text=f"Spot ₹{spot:,.0f}", annotation_position="top right",
        annotation_font_color=COLORS["atm"],
    )

    fig.update_layout(
        **BASE_LAYOUT,
        title      = dict(text="📉 IV Smile — Implied Volatility Skew", font=dict(size=15)),
        xaxis_title= "Strike Price (₹)",
        yaxis_title= "Implied Volatility (%)",
        yaxis_ticksuffix = "%",
        legend     = dict(orientation="h", y=1.08),
        hovermode  = "x unified",
    )
    return fig


# ── 3. Bid-Ask Spread Chart ────────────────────────────────────────────────────

def chart_bid_ask_spread(df: pd.DataFrame) -> go.Figure:
    """
    Shows CE and PE bid-ask spreads by strike.
    Wide spreads = low liquidity / high uncertainty.
    """
    df = df.copy()
    df["CE_Spread"] = (df["CE_Ask"] - df["CE_Bid"]).clip(lower=0)
    df["PE_Spread"] = (df["PE_Ask"] - df["PE_Bid"]).clip(lower=0)

    # Filter to liquid strikes only (non-zero bid)
    liquid = df[(df["CE_Bid"] > 0) | (df["PE_Bid"] > 0)].sort_values("Strike")

    fig = make_subplots(rows=2, cols=1,
                        shared_xaxes=True,
                        subplot_titles=["CE Bid-Ask Spread", "PE Bid-Ask Spread"],
                        vertical_spacing=0.12)

    fig.add_trace(go.Bar(
        x             = liquid["Strike"].astype(str),
        y             = liquid["CE_Spread"],
        name          = "CE Spread",
        marker_color  = COLORS["ce"],
        opacity       = 0.8,
        hovertemplate = "Strike: %{x}<br>CE Spread: ₹%{y:.2f}<extra></extra>",
    ), row=1, col=1)

    fig.add_trace(go.Bar(
        x             = liquid["Strike"].astype(str),
        y             = liquid["PE_Spread"],
        name          = "PE Spread",
        marker_color  = COLORS["pe"],
        opacity       = 0.8,
        hovertemplate = "Strike: %{x}<br>PE Spread: ₹%{y:.2f}<extra></extra>",
    ), row=2, col=1)

    fig.update_layout(
        **BASE_LAYOUT,
        title      = dict(text="📐 CE/PE Bid-Ask Spread by Strike", font=dict(size=15)),
        showlegend = False,
        height     = 460,
        xaxis2_title = "Strike Price (₹)",
    )
    for axis in ["yaxis", "yaxis2"]:
        fig.update_layout(**{axis: dict(
            gridcolor     = COLORS["grid"],
            tickprefix    = "₹",
            zerolinecolor = COLORS["grid"],
        )})
    return fig


# ── 4. OI Change (Buildup Analysis) ───────────────────────────────────────────

def chart_oi_change(df: pd.DataFrame, n_strikes: int = 16) -> go.Figure:
    """
    Shows change in OI for the nearest strikes.
    Positive change = new positions being built (Long Buildup or Short Buildup).
    """
    spot    = df["SpotPrice"].iloc[0] if "SpotPrice" in df.columns else df["Strike"].median()
    near    = df.reindex(df["Strike"].sub(spot).abs().sort_values().index).head(n_strikes)
    near    = near.sort_values("Strike")

    fig = go.Figure()

    # CE OI Change
    ce_colors = [COLORS["ce"] if v >= 0 else COLORS["pe"] for v in near["CE_OI_Change"]]
    fig.add_trace(go.Bar(
        x             = near["Strike"].astype(str),
        y             = near["CE_OI_Change"] / 1000,
        name          = "CE OI Change",
        marker_color  = ce_colors,
        opacity       = 0.85,
        hovertemplate = "Strike: %{x}<br>CE ΔOI: %{y:.1f}K<extra></extra>",
    ))

    # PE OI Change (negative axis for visual separation)
    pe_colors = [COLORS["pe"] if v >= 0 else COLORS["ce"] for v in near["PE_OI_Change"]]
    fig.add_trace(go.Bar(
        x             = near["Strike"].astype(str),
        y             = -(near["PE_OI_Change"] / 1000),
        name          = "PE OI Change",
        marker_color  = pe_colors,
        opacity       = 0.85,
        customdata    = near["PE_OI_Change"] / 1000,
        hovertemplate = "Strike: %{x}<br>PE ΔOI: %{customdata:.1f}K<extra></extra>",
    ))

    fig.add_hline(y=0, line_color=COLORS["neutral"], line_width=1)

    fig.update_layout(
        **BASE_LAYOUT,
        title      = dict(text="📈 OI Change — Buildup Analysis", font=dict(size=15)),
        barmode    = "overlay",
        xaxis_title= "Strike Price (₹)",
        yaxis_title= "OI Change (thousands)",
        legend     = dict(orientation="h", y=1.08),
        height     = 420,
    )
    return fig


# ── 5. Max Pain Visualization ──────────────────────────────────────────────────

def chart_max_pain(df: pd.DataFrame, max_pain_strike: float) -> go.Figure:
    """
    Shows total payout (pain) to option buyers at each expiry price.
    Max pain = minimum point = where market makers want expiry.
    """
    strikes    = df["Strike"].values
    pain_vals  = []

    for test in strikes:
        ce_pain = ((test - df["Strike"]).clip(lower=0) * df["CE_OI"]).sum()
        pe_pain = ((df["Strike"] - test).clip(lower=0) * df["PE_OI"]).sum()
        pain_vals.append((ce_pain + pe_pain) / 1e7)   # scale to Crores

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x             = strikes,
        y             = pain_vals,
        mode          = "lines",
        fill          = "tozeroy",
        fillcolor     = "rgba(167,139,250,0.12)",
        line          = dict(color=COLORS["maxpain"], width=2),
        hovertemplate = "Strike: ₹%{x:,.0f}<br>Pain: ₹%{y:.2f}Cr<extra></extra>",
        name          = "Total Option Pain",
    ))

    fig.add_vline(
        x             = max_pain_strike,
        line_color    = COLORS["atm"],
        line_width    = 2,
        line_dash     = "dash",
        annotation_text     = f"Max Pain ₹{max_pain_strike:,.0f}",
        annotation_position = "top right",
        annotation_font     = dict(color=COLORS["atm"], size=12),
    )

    spot = df["SpotPrice"].iloc[0] if "SpotPrice" in df.columns else strikes[len(strikes)//2]
    fig.add_vline(
        x             = spot,
        line_color    = COLORS["ce"],
        line_width    = 1.5,
        line_dash     = "dot",
        annotation_text     = f"Spot ₹{spot:,.0f}",
        annotation_position = "top left",
        annotation_font     = dict(color=COLORS["ce"], size=11),
    )

    fig.update_layout(
        **BASE_LAYOUT,
        title      = dict(text="🎯 Max Pain Analysis", font=dict(size=15)),
        xaxis_title= "Expiry Price (₹)",
        yaxis_title= "Total Buyer Pain (₹ Crores)",
        showlegend = False,
    )
    return fig


# ── 6. PCR Gauge ───────────────────────────────────────────────────────────────

def chart_pcr_gauge(pcr: float) -> go.Figure:
    """Gauge chart showing Put-Call Ratio with market sentiment zones."""
    color = COLORS["ce"] if pcr < 0.8 else (COLORS["pe"] if pcr > 1.2 else COLORS["atm"])

    fig = go.Figure(go.Indicator(
        mode  = "gauge+number+delta",
        value = pcr,
        title = dict(text="Put-Call Ratio (PCR)", font=dict(size=14, color=COLORS["text"])),
        delta = dict(reference=1.0, valueformat=".3f"),
        number= dict(font=dict(color=color, size=48, family="IBM Plex Mono")),
        gauge = dict(
            axis  = dict(range=[0, 2.0], tickcolor=COLORS["text"],
                         tickfont=dict(color=COLORS["text"])),
            bar   = dict(color=color, thickness=0.25),
            steps = [
                dict(range=[0.0, 0.7], color="rgba(0,212,170,0.15)"),
                dict(range=[0.7, 1.2], color="rgba(255,179,71,0.10)"),
                dict(range=[1.2, 2.0], color="rgba(255,76,106,0.15)"),
            ],
            threshold=dict(
                line  = dict(color=COLORS["neutral"], width=2),
                value = 1.0,
            ),
        ),
    ))

    fig.update_layout(
        paper_bgcolor = COLORS["bg"],
        font          = dict(color=COLORS["text"], family="IBM Plex Mono"),
        margin        = dict(l=30, r=30, t=60, b=10),
        height        = 260,
        annotations   = [
            dict(text="🟢 Bullish", x=0.15, y=0.15, showarrow=False,
                 font=dict(size=10, color=COLORS["ce"]), xref="paper", yref="paper"),
            dict(text="⚪ Neutral", x=0.50, y=0.05, showarrow=False,
                 font=dict(size=10, color=COLORS["atm"]), xref="paper", yref="paper"),
            dict(text="🔴 Bearish", x=0.85, y=0.15, showarrow=False,
                 font=dict(size=10, color=COLORS["pe"]), xref="paper", yref="paper"),
        ],
    )
    return fig


# ── Options chain summary stats ────────────────────────────────────────────────

def compute_options_summary(df: pd.DataFrame) -> dict:
    """Return key options metrics for display in KPI cards."""
    spot = df["SpotPrice"].iloc[0] if "SpotPrice" in df.columns else df["Strike"].median()

    atm_mask = df["Strike"].sub(spot).abs() < 200
    atm_df   = df[atm_mask]

    avg_ce_iv   = float(df[df["CE_IV"] > 0]["CE_IV"].mean()) if (df["CE_IV"] > 0).any() else 0.0
    avg_pe_iv   = float(df[df["PE_IV"] > 0]["PE_IV"].mean()) if (df["PE_IV"] > 0).any() else 0.0
    avg_iv      = (avg_ce_iv + avg_pe_iv) / 2

    ce_total_oi = int(df["CE_OI"].sum())
    pe_total_oi = int(df["PE_OI"].sum())

    atm_ce_bid_ask = (float(atm_df["CE_Ask"].mean()) - float(atm_df["CE_Bid"].mean())) if not atm_df.empty else 0.0
    atm_pe_bid_ask = (float(atm_df["PE_Ask"].mean()) - float(atm_df["PE_Bid"].mean())) if not atm_df.empty else 0.0

    return {
        "spot"           : round(spot, 2),
        "avg_iv"         : round(avg_iv, 2),
        "ce_iv"          : round(avg_ce_iv, 2),
        "pe_iv"          : round(avg_pe_iv, 2),
        "ce_total_oi"    : ce_total_oi,
        "pe_total_oi"    : pe_total_oi,
        "atm_ce_spread"  : round(atm_ce_bid_ask, 2),
        "atm_pe_spread"  : round(atm_pe_bid_ask, 2),
    }


if __name__ == "__main__":
    from options_data import generate_demo_options_chain, get_pcr, get_max_pain
    df  = generate_demo_options_chain(spot=22500)
    pcr = get_pcr(df)
    mp  = get_max_pain(df)
    print(f"PCR: {pcr}  |  Max Pain: {mp}")
    print(compute_options_summary(df))
