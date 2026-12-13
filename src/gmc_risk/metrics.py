"""Performance and risk metrics, including robust VaR estimators."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .rules import RULES


def max_drawdown(nav: pd.Series) -> float:
    dd = nav / nav.cummax() - 1.0
    return float(dd.min())


def nav_metrics(nav: pd.Series, risk_free: float | None = None) -> dict[str, float]:
    risk_free = RULES.risk_free_annual if risk_free is None else risk_free
    n = nav.copy().astype(float)
    rr = n.pct_change().dropna()
    total_ret = float(n.iloc[-1] / n.iloc[0] - 1.0)
    vol = float(rr.std() * np.sqrt(252)) if len(rr) else float("nan")
    sharpe = float((rr.mean() * 252 - risk_free) / (rr.std() * np.sqrt(252))) if rr.std() > 0 else float("nan")
    return {
        "Return": total_ret,
        "Annual volatility": vol,
        "Max drawdown": max_drawdown(n),
        "Arithmetic Sharpe": sharpe,
        "N days": float(len(rr)),
    }


def historical_var(returns: pd.Series, alpha: float = 0.99) -> float:
    """Positive number = loss quantile of portfolio returns."""
    q = float(np.quantile(returns.dropna(), 1 - alpha))
    return -q


def historical_es(returns: pd.Series, alpha: float = 0.975) -> float:
    r = returns.dropna()
    thr = np.quantile(r, 1 - alpha)
    tail = r[r <= thr]
    if len(tail) == 0:
        return historical_var(r, alpha)
    return float(-tail.mean())


def ewma_variance(returns: pd.Series, lam: float = 0.94) -> pd.Series:
    """RiskMetrics-style EWMA variance (daily), causal."""
    r = returns.fillna(0.0).astype(float)
    out = np.empty(len(r))
    v = float(r.iloc[: min(20, len(r))].var()) if len(r) else 0.0
    if not np.isfinite(v) or v <= 0:
        v = 1e-8
    for i, x in enumerate(r.values):
        v = lam * v + (1.0 - lam) * float(x) * float(x)
        out[i] = v
    return pd.Series(out, index=r.index, name="ewma_var")


def ewma_var(returns: pd.Series, alpha: float = 0.99, lam: float = 0.94) -> float:
    """
    Parametric EWMA VaR using the latest EWMA sigma and a normal quantile.
    Positive = loss. Uses only the information in `returns`.
    """
    r = returns.dropna()
    if len(r) < 20:
        return historical_var(r, alpha) if len(r) else float("nan")
    v = ewma_variance(r, lam=lam)
    sigma = float(np.sqrt(v.iloc[-1]))
    from scipy.stats import norm

    z = float(norm.ppf(alpha))
    return z * sigma


def filtered_historical_var(
    returns: pd.Series,
    alpha: float = 0.99,
    lam: float = 0.94,
    window: int | None = 126,
) -> float:
    """
    Filtered historical simulation (FHS) VaR.

    1. Estimate causal EWMA volatility path.
    2. Standardise returns: z_t = r_t / sigma_t.
    3. Take the empirical (1-alpha) quantile of recent z (window).
    4. Rescale by *current* sigma: VaR = -q_z * sigma_T.

    More responsive than plain historical VaR when volatility clusters.
    """
    r = returns.dropna().astype(float)
    if len(r) < 40:
        return historical_var(r, alpha) if len(r) else float("nan")
    v = ewma_variance(r, lam=lam)
    sigma = np.sqrt(v.replace(0.0, np.nan))
    z = (r / sigma).replace([np.inf, -np.inf], np.nan).dropna()
    if window is not None and len(z) > window:
        z = z.iloc[-window:]
    if len(z) < 20:
        return historical_var(r, alpha)
    qz = float(np.quantile(z, 1 - alpha))
    sig_t = float(sigma.iloc[-1])
    return float(-qz * sig_t)


def kupiec_pof_test(n_obs: int, n_breach: int, alpha: float = 0.99) -> dict:
    """
    Kupiec proportion-of-failures test.
    H0: breach rate = 1 - alpha.
    Returns LR statistic and approximate p-value (chi2 df=1).
    """
    from math import log

    p = 1.0 - alpha
    if n_obs <= 0:
        return {"lr": float("nan"), "p_value": float("nan"), "breach_rate": float("nan")}
    rate = n_breach / n_obs
    # Avoid log(0)
    eps = 1e-12
    p_hat = min(max(rate, eps), 1 - eps)
    p = min(max(p, eps), 1 - eps)
    lr = -2.0 * (
        (n_obs - n_breach) * log(1 - p)
        + n_breach * log(p)
        - ((n_obs - n_breach) * log(1 - p_hat) + n_breach * log(p_hat))
    )
    # chi2 sf
    try:
        from scipy.stats import chi2

        pval = float(chi2.sf(lr, df=1))
    except Exception:
        pval = float("nan")
    return {"lr": float(lr), "p_value": pval, "breach_rate": float(rate), "expected_rate": p}


def var_backtest(
    portfolio_returns: pd.Series,
    var_series: pd.Series,
    alpha: float = 0.99,
) -> dict:
    """Compare realised losses to a VaR series (both positive loss convention for VaR)."""
    aligned = pd.concat(
        [portfolio_returns.rename("r"), var_series.rename("var")], axis=1
    ).dropna()
    # Breach when return < -VaR
    breaches = aligned["r"] < -aligned["var"]
    n = int(len(aligned))
    k = int(breaches.sum())
    kt = kupiec_pof_test(n, k, alpha=alpha)
    return {
        "n_obs": n,
        "n_breach": k,
        "breach_rate": kt["breach_rate"],
        "expected_rate": 1 - alpha,
        "kupiec_lr": kt["lr"],
        "kupiec_p_value": kt["p_value"],
        "reject_5pct": bool(kt["p_value"] < 0.05) if np.isfinite(kt["p_value"]) else None,
        "breach_dates": list(aligned.index[breaches]),
    }
