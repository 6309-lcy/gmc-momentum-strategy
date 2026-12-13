"""Market regime detection using only past data (no look-ahead).

Trend *does* affect the state: high vol + negative trend is risk-off;
high vol + non-negative trend is a distinct high-vol trending state;
low vol + positive trend is risk-on; low vol + non-positive trend maps to mid.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


REGIME_LABELS = {
    0: "low_vol_risk_on",
    1: "mid_vol",
    2: "high_vol_trending",
    3: "high_vol_risk_off",
}


def rolling_market_features(returns: pd.DataFrame, window: int = 63) -> pd.DataFrame:
    """Equal-weight universe as market proxy."""
    mkt = returns.mean(axis=1)
    vol = mkt.rolling(window).std() * np.sqrt(252)
    trend = mkt.rolling(window).mean() * 252
    drawdown = (1 + mkt).cumprod()
    dd = drawdown / drawdown.cummax() - 1
    feat = pd.DataFrame({"mkt_vol": vol, "mkt_trend": trend, "mkt_dd": dd})
    return feat.dropna()


def classify_regimes(features: pd.DataFrame) -> pd.Series:
    """
    Causal regimes from expanding vol percentile **and** sign of trend.

    Uses expanding percentile of vol up to t (past only). Trend is the
    trailing 63-day annualised mean already in `features` (past only).
    """
    vol = features["mkt_vol"]
    trend = features["mkt_trend"]
    pct = vol.expanding(min_periods=63).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False
    )
    regime = pd.Series(1, index=features.index, dtype=int)  # mid default
    high = pct >= 0.67
    low = pct <= 0.33
    # High vol: trend decides risk-off vs trending
    regime[high & (trend < 0)] = 3
    regime[high & (trend >= 0)] = 2
    # Low vol: positive trend → risk-on; otherwise mid (weak/negative trend)
    regime[low & (trend > 0)] = 0
    regime[low & (trend <= 0)] = 1
    # Mid vol band stays 1
    regime.name = "regime"
    return regime


def regime_policy(regime_id: int) -> dict:
    """
    Gross / net multipliers and hedge fraction by regime.

    `gross_scale` multiplies the unscaled book's gross.
    `net_scale` multiplies the unscaled book's net (implemented in hedge.stocks_only_derisk).
    `hedge_beta_fraction` is the fraction of estimated portfolio beta to offset with an
    index overlay (outside the stocks-only book).
    """
    rid = int(regime_id)
    if rid == 0:
        return {
            "gross_scale": 1.0,
            "net_scale": 1.0,
            "hedge_beta_fraction": 0.0,
            "label": REGIME_LABELS[0],
            "action": "Full risk: no overlay hedge; keep target gross/net",
        }
    if rid == 2:
        return {
            "gross_scale": 0.85,
            "net_scale": 0.70,
            "hedge_beta_fraction": 0.25,
            "label": REGIME_LABELS[2],
            "action": (
                "High-vol but trending: cut gross to 85%, net to 70% of unscaled; "
                "optional overlay hedge 25% of beta"
            ),
        }
    if rid == 3:
        return {
            "gross_scale": 0.70,
            "net_scale": 0.50,
            "hedge_beta_fraction": 0.50,
            "label": REGIME_LABELS[3],
            "action": (
                "Risk-off: cut gross to 70%, net to 50% of unscaled; "
                "overlay hedge 50% of estimated beta"
            ),
        }
    # mid (1) and any unknown → mild de-risk
    return {
        "gross_scale": 0.85,
        "net_scale": 0.75,
        "hedge_beta_fraction": 0.25,
        "label": REGIME_LABELS.get(rid, REGIME_LABELS[1]),
        "action": "Mid regime: mild de-risk; optional 25% beta hedge",
    }


def scale_book_for_regime(weights: pd.Series, regime_id: int) -> pd.Series:
    """Convenience: stocks-only derisk using regime policy (imported lazily)."""
    from .hedge import stocks_only_derisk

    pol = regime_policy(int(regime_id))
    return stocks_only_derisk(weights, pol["gross_scale"], pol["net_scale"])
