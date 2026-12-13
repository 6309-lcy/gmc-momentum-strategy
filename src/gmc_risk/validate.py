"""Walk-forward validation aimed at Sharpe, with costs and rebalancing."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import nav_metrics
from .optimize import build_portfolio_from_raw_prices
from .rules import RULES
from .simulate import simulate_nav


def walk_forward_folds(
    prices: pd.DataFrame,
    block_days: int = 63,
    first_decision: str = "2023-01-03",
    cutoff: str | None = None,
) -> list[tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]]:
    cutoff = pd.Timestamp(cutoff or RULES.cutoff)
    all_dates = prices.loc[:cutoff].index
    start = int(all_dates.searchsorted(pd.Timestamp(first_decision)))
    folds = []
    for i in range(start, len(all_dates) - block_days, block_days):
        decision = all_dates[i]
        train = prices.loc[(prices.index > decision - pd.DateOffset(years=2)) & (prices.index <= decision)]
        test = prices.iloc[i : i + block_days + 1]
        if test.index.max() > cutoff:
            break
        folds.append((train, test, decision))
    return folds


def run_walk_forward(
    prices: pd.DataFrame,
    rebalance: bool = True,
    hard_cap_only: bool = False,
) -> dict:
    folds = walk_forward_folds(prices)
    rows = []
    rets_all = []
    all_actions = []
    for k, (train, test, decision) in enumerate(folds):
        try:
            built = build_portfolio_from_raw_prices(train, exclude_fold=False)
        except Exception as e:
            rows.append({"fold": k + 1, "decision": str(decision.date()), "error": str(e)})
            continue
        w = built["weights"]
        missing = [t for t in w.index if t not in test.columns]
        if missing:
            rows.append({"fold": k + 1, "decision": str(decision.date()), "error": f"missing {missing}"})
            continue
        sim = simulate_nav(
            w,
            test[w.index],
            rebalance=rebalance,
            month_end=True,
            hard_cap_only=hard_cap_only,
            sanitize_jumps=True,
        )
        m = sim["metrics"]
        rows.append({"fold": k + 1, "decision": str(decision.date()), **m, "turnover": sim["turnover"]})
        rr = sim["nav"].pct_change().dropna()
        rets_all.append(rr)
        all_actions.extend(sim["actions"])

    detail = pd.DataFrame(rows)
    if rets_all:
        rr = pd.concat(rets_all)
        overall = {
            "Arithmetic Sharpe": float((rr.mean() * 252 - RULES.risk_free_annual) / (rr.std() * np.sqrt(252))),
            "Ann return": float(rr.mean() * 252),
            "Ann vol": float(rr.std() * np.sqrt(252)),
            "Selection score (mean-2var)": float(rr.mean() * 252 - 2 * rr.var() * 252),
            "N returns": int(len(rr)),
        }
    else:
        overall = {}
    return {"folds": detail, "overall": overall, "actions": all_actions, "n_folds": len(folds)}
