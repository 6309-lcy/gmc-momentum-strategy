"""Buy-and-hold NAV accounting with GMC cost assumptions."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import nav_metrics
from .rules import RULES


def block_nav(weights: pd.Series, prices: pd.DataFrame, costs: bool = True) -> pd.Series:
    """
    Fixed initial units. Cash = 1 - sum(weights) earns zero.
    costs: 10 bps on gross at entry and exit; 2% annual borrow on initial short notional.
    """
    w = weights.astype(float)
    q = prices[w.index].astype(float)
    if q.isna().any().any():
        raise ValueError("Missing prices in evaluation window")
    growth = q / q.iloc[0]
    wealth = (1.0 - w.sum()) + growth @ w
    wealth = wealth.astype(float)
    if costs:
        entry = (RULES.entry_cost_bps / 10000.0) * w.abs().sum()
        borrow = RULES.short_borrow_annual * (-w.clip(upper=0).sum()) * np.arange(len(q)) / RULES.trading_days
        wealth = wealth - entry - borrow
        exit_cost = (RULES.exit_cost_bps / 10000.0) * (w.abs() * growth.iloc[-1]).sum()
        wealth = wealth.copy()
        wealth.iloc[-1] = wealth.iloc[-1] - exit_cost
    wealth.name = "nav"
    return wealth


def evaluate_portfolio(
    weights: pd.Series,
    prices: pd.DataFrame,
    benchmark_prices: pd.DataFrame | None = None,
) -> dict:
    from .data import fund_x_nav

    gross = block_nav(weights, prices, costs=False) * 100.0
    net = block_nav(weights, prices, costs=True) * 100.0
    out = {
        "nav_gross": gross,
        "nav_net": net,
        "metrics_gross": nav_metrics(gross),
        "metrics_net": nav_metrics(net),
    }
    if benchmark_prices is not None:
        fx = fund_x_nav(benchmark_prices.reindex(prices.index).ffill())
        # align length
        fx = fx.reindex(prices.index).ffill()
        fx.iloc[0] = 100.0
        out["nav_fund_x"] = fx
        out["metrics_fund_x"] = nav_metrics(fx)
    # Attribution
    growth = prices[weights.index].iloc[-1] / prices[weights.index].iloc[0] - 1.0
    attr = pd.DataFrame(
        {
            "Weight": weights,
            "Asset return": growth,
            "Contribution": weights * growth,
            "P&L ($m)": weights * growth * (RULES.aum / 1e6),
        }
    ).sort_values("P&L ($m)")
    out["attribution"] = attr
    return out
