"""Candidate selection and constrained max-Sharpe optimisation.

Competition: each |w| ≤ 5%, stocks from allowlist, shorting allowed, $500m AUM.
Design: 20 long / 10 short, ~80/20 long/short, sector gross ≤35%, min |w|≥1%.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .risk_model import ledoit_wolf_cov
from .rules import RULES, check_portfolio_constraints, sector_of
from .signals import composite_alpha, expected_returns_from_alpha


def select_candidates(
    alpha: pd.Series,
    n_long: int = RULES.n_long,
    n_short: int = RULES.n_short,
    max_per_sector: int = RULES.max_names_per_sector,
) -> tuple[list[str], list[str]]:
    ordered = alpha.sort_values(ascending=False)
    counts: dict[str, int] = {}
    longs: list[str] = []
    shorts: list[str] = []
    for t in ordered.index:
        g = sector_of(t)
        if counts.get(g, 0) < max_per_sector:
            longs.append(t)
            counts[g] = counts.get(g, 0) + 1
        if len(longs) == n_long:
            break
    for t in ordered.index[::-1]:
        g = sector_of(t)
        if t not in longs and counts.get(g, 0) < max_per_sector:
            shorts.append(t)
            counts[g] = counts.get(g, 0) + 1
        if len(shorts) == n_short:
            break
    if len(longs) != n_long or len(shorts) != n_short:
        raise RuntimeError(f"Could not fill book: L={len(longs)} S={len(shorts)}")
    return longs, shorts


def max_sharpe_weights(
    mu: pd.Series,
    cov: pd.DataFrame,
    longs: list[str],
    shorts: list[str],
    risk_free: float = RULES.risk_free_annual,
    long_budget: float = RULES.long_fraction,
    short_budget: float = RULES.short_fraction,
) -> pd.Series:
    names = list(longs) + list(shorts)
    mu_v = mu.reindex(names).astype(float).values
    cov_m = cov.reindex(index=names, columns=names).astype(float).values
    n_l, n_s = len(longs), len(shorts)
    n = n_l + n_s
    lo = RULES.min_abs_weight
    hi = RULES.max_abs_weight

    def signed(x: np.ndarray) -> np.ndarray:
        return np.r_[x[:n_l], -x[n_l:]]

    def neg_sharpe(x: np.ndarray) -> float:
        w = signed(x)
        port_mu = float(w @ mu_v)
        port_var = float(w @ cov_m @ w)
        if port_var <= 1e-18:
            return 1e6
        return -((port_mu - risk_free) / np.sqrt(port_var))

    cons = [
        {"type": "eq", "fun": lambda x: x[:n_l].sum() - long_budget},
        {"type": "eq", "fun": lambda x: x[n_l:].sum() - short_budget},
    ]
    unique_sectors = sorted({sector_of(t) for t in names})
    for g in unique_sectors:
        mask = np.array([1.0 if sector_of(t) == g else 0.0 for t in names])
        cons.append({"type": "ineq", "fun": lambda x, m=mask: RULES.sector_gross_cap - x @ m})

    bounds = [(lo, hi)] * n
    x0 = np.r_[np.full(n_l, long_budget / n_l), np.full(n_s, short_budget / n_s)]
    x0 = np.clip(x0, lo, hi)
    if x0[:n_l].sum() > 0:
        x0[:n_l] *= long_budget / x0[:n_l].sum()
    if x0[n_l:].sum() > 0:
        x0[n_l:] *= short_budget / x0[n_l:].sum()
    x0 = np.clip(x0, lo, hi)

    res = minimize(
        neg_sharpe, x0, method="SLSQP", bounds=bounds, constraints=cons,
        options={"maxiter": 1500, "ftol": 1e-12, "disp": False},
    )
    if not res.success:
        def mv(x):
            w = signed(x)
            return -(w @ mu_v) + 8.0 * (w @ cov_m @ w)

        res = minimize(
            mv, x0, method="SLSQP", bounds=bounds, constraints=cons,
            options={"maxiter": 1500, "ftol": 1e-12, "disp": False},
        )
        if not res.success:
            w = pd.Series(signed(x0), index=names, name="weight")
            return _project_constraints(w, longs, shorts, long_budget, short_budget)

    w = pd.Series(signed(res.x), index=names, name="weight")
    w = _project_constraints(w, longs, shorts, long_budget, short_budget)
    checks = check_portfolio_constraints(w, enforce_design=True)
    if not checks["competition_all_ok"]:
        raise RuntimeError(f"Competition constraint failed: {checks}")
    return w


def _project_constraints(
    w: pd.Series,
    longs: list[str],
    shorts: list[str],
    long_budget: float,
    short_budget: float,
) -> pd.Series:
    hi = RULES.max_abs_weight
    lo = RULES.min_abs_weight
    wl = w.reindex(longs).clip(lower=lo, upper=hi)
    ws = (-w.reindex(shorts)).clip(lower=lo, upper=hi)
    if wl.sum() <= 0 or ws.sum() <= 0:
        raise RuntimeError("Empty book after clip")
    for _ in range(20):
        wl = wl / wl.sum() * long_budget
        ws = ws / ws.sum() * short_budget
        wl = wl.clip(lower=lo, upper=hi)
        ws = ws.clip(lower=lo, upper=hi)
        if (
            np.isclose(wl.sum(), long_budget, atol=1e-5)
            and np.isclose(ws.sum(), short_budget, atol=1e-5)
            and (wl <= hi + 1e-9).all()
            and (ws <= hi + 1e-9).all()
        ):
            break
    out = pd.concat([wl, -ws])
    out.name = "weight"
    return out.clip(lower=-hi, upper=hi)


def build_portfolio(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    signal_weights: dict[str, float] | None = None,
    mu_base: float = 0.05,
    mu_scale: float = 0.10,
) -> dict:
    alpha, normalised, raw = composite_alpha(prices, returns, signal_weights=signal_weights)
    longs, shorts = select_candidates(alpha)
    names = longs + shorts
    mu_all = expected_returns_from_alpha(alpha, base=mu_base, scale=mu_scale)
    cov = ledoit_wolf_cov(returns[names])
    mu = mu_all.reindex(names)
    weights = max_sharpe_weights(mu, cov, longs, shorts)
    return {
        "weights": weights,
        "longs": longs,
        "shorts": shorts,
        "alpha": alpha,
        "mu": mu,
        "cov": cov,
        "normalised_signals": normalised,
        "raw_signals": raw,
        "checks": check_portfolio_constraints(weights),
    }


def build_portfolio_from_raw_prices(
    raw_prices: pd.DataFrame,
    signal_weights: dict[str, float] | None = None,
    exclude_fold: bool = True,
) -> dict:
    from .data import prepare_window

    p, r, _ = prepare_window(raw_prices, exclude_fold=exclude_fold)
    if len(p) < 260:
        raise ValueError(f"Need ≥260 days for signals; got {len(p)}")
    return build_portfolio(p, r, signal_weights=signal_weights)
