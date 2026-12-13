"""Regime-conditional hedging overlay and stocks-only de-risking alternative.

ASSUMPTION: Index hedges (e.g. short URTH / ES futures) are a RISK-MANAGEMENT
OVERLAY outside the stocks-only competition book. If hedges are disallowed,
use `stocks_only_derisk` instead (scale gross/net inside the stock book).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .rules import RULES
from .regime import regime_policy


def portfolio_beta(
    weights: pd.Series,
    asset_returns: pd.DataFrame,
    market_returns: pd.Series,
    lookback: int | None = 126,
) -> float:
    """OLS beta of the stock book vs a market proxy using *past* returns only."""
    w = weights.reindex(asset_returns.columns).fillna(0.0)
    r = asset_returns
    if lookback is not None and len(r) > lookback:
        r = r.iloc[-lookback:]
    pr = r.fillna(0.0) @ w
    aligned = pd.concat([pr, market_returns.reindex(pr.index)], axis=1, keys=["p", "m"]).dropna()
    if len(aligned) < 40 or aligned["m"].var() < 1e-16:
        return float("nan")
    cov = np.cov(aligned["p"], aligned["m"])[0, 1]
    return float(cov / aligned["m"].var())


def rolling_portfolio_beta(
    weights: pd.Series,
    asset_returns: pd.DataFrame,
    market_returns: pd.Series,
    lookback: int = 126,
    min_obs: int = 40,
) -> pd.Series:
    """Causal rolling beta: at date t uses returns in (t-lookback, t] only."""
    w = weights.reindex(asset_returns.columns).fillna(0.0)
    pr = asset_returns.fillna(0.0) @ w
    aligned = pd.concat([pr, market_returns.reindex(pr.index)], axis=1, keys=["p", "m"]).dropna()
    out = pd.Series(index=aligned.index, dtype=float)
    for i in range(len(aligned)):
        start = max(0, i + 1 - lookback)
        window = aligned.iloc[start : i + 1]
        if len(window) < min_obs or window["m"].var() < 1e-16:
            out.iloc[i] = np.nan
            continue
        out.iloc[i] = float(np.cov(window["p"], window["m"])[0, 1] / window["m"].var())
    return out


def overlay_hedge_weight(
    beta: float,
    hedge_beta_fraction: float,
    hedge_cap: float = 0.30,
) -> float:
    """
    Short hedge weight on a market proxy (negative = short index).
    Sized as -hedge_beta_fraction * beta, capped.
    NOT a competition stock position — overlay assumption.
    """
    if beta is None or (isinstance(beta, float) and np.isnan(beta)):
        return 0.0
    h = -float(hedge_beta_fraction) * float(beta)
    return float(np.clip(h, -hedge_cap, hedge_cap))


def stocks_only_derisk(
    weights: pd.Series,
    gross_scale: float,
    net_scale: float | None = None,
) -> pd.Series:
    """
    Competition-safe alternative: scale the stock book only.

    - `gross_scale` multiplies the unscaled gross (|L|+|S|).
    - `net_scale` multiplies the unscaled net (L+S). If None, net scales with gross
      (same long/short mix).
    Then enforces the 5% hard cap.
    """
    w = weights.astype(float).copy()
    longs = w.clip(lower=0.0)
    shorts = (-w.clip(upper=0.0))
    g0 = float(longs.sum() + shorts.sum())
    n0 = float(longs.sum() - shorts.sum())
    if g0 < 1e-12:
        return w * 0.0

    target_gross = g0 * float(gross_scale)
    if net_scale is None:
        target_net = n0 * float(gross_scale)
    else:
        target_net = n0 * float(net_scale)
    target_net = float(np.clip(target_net, -target_gross, target_gross))
    long_budget = (target_gross + target_net) / 2.0
    short_budget = (target_gross - target_net) / 2.0

    out = pd.Series(0.0, index=w.index, dtype=float)
    lsum = float(longs.sum())
    ssum = float(shorts.sum())
    if lsum > 1e-12 and long_budget > 0:
        out = out + longs * (long_budget / lsum)
    if ssum > 1e-12 and short_budget > 0:
        out = out - shorts * (short_budget / ssum)

    out = out.clip(lower=-RULES.max_abs_weight, upper=RULES.max_abs_weight)
    return out[out.abs() > 1e-12]


def apply_regime_to_book(
    weights: pd.Series,
    regime_id: int,
    mode: str = "stocks_only",
    beta: float | None = None,
    asset_returns: pd.DataFrame | None = None,
    market_returns: pd.Series | None = None,
    beta_lookback: int = 126,
) -> dict:
    """
    mode='stocks_only': scale book (always competition-legal).
    mode='overlay': also propose index hedge weight sized from estimated beta.
    """
    pol = regime_policy(int(regime_id))
    scaled = stocks_only_derisk(weights, pol["gross_scale"], pol["net_scale"])
    out = {
        "policy": pol,
        "stock_weights": scaled,
        "hedge_weight": 0.0,
        "beta_used": None,
        "mode": mode,
        "assumption": None,
    }
    if mode == "overlay":
        out["assumption"] = (
            "Index hedge is a risk overlay outside the stocks-only book; "
            "if disallowed, ignore hedge_weight and use stock_weights only."
        )
        used_beta = beta
        if used_beta is None and asset_returns is not None and market_returns is not None:
            # Beta of the *unscaled* book (risk to hedge), past data only
            used_beta = portfolio_beta(weights, asset_returns, market_returns, lookback=beta_lookback)
        if used_beta is None or (isinstance(used_beta, float) and np.isnan(used_beta)):
            used_beta = float("nan")
        out["beta_used"] = used_beta
        out["hedge_weight"] = overlay_hedge_weight(used_beta, pol["hedge_beta_fraction"])
    return out
