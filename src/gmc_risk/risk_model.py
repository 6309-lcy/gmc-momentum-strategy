"""Covariance estimation: Ledoit–Wolf shrinkage and a simple market+sector factor model."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from .rules import sector_of


def ledoit_wolf_cov(returns: pd.DataFrame, annualise: bool = True) -> pd.DataFrame:
    lw = LedoitWolf().fit(returns.values)
    cov = lw.covariance_
    if annualise:
        cov = cov * 252
    return pd.DataFrame(cov, index=returns.columns, columns=returns.columns)


def market_sector_factor_cov(
    returns: pd.DataFrame,
    annualise: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    One-factor market + sector dummy residual model for risk attribution.
    Returns (annualised factor-model cov, residual variances series).
    """
    r = returns.copy()
    mkt = r.mean(axis=1)
    X_mkt = mkt.values.reshape(-1, 1)
    betas = {}
    resid = pd.DataFrame(index=r.index, columns=r.columns, dtype=float)
    for t in r.columns:
        y = r[t].values
        # OLS beta to equal-weight market
        beta = float(np.linalg.lstsq(X_mkt, y, rcond=None)[0][0])
        betas[t] = beta
        resid[t] = y - beta * mkt.values
    beta_s = pd.Series(betas)
    var_m = float(mkt.var(ddof=1))
    # Sector residual common factor (equal-weight within sector of residuals)
    sectors = pd.Series({t: sector_of(t) for t in r.columns})
    sector_fac = {}
    for s, members in sectors.groupby(sectors).groups.items():
        sector_fac[s] = resid[list(members)].mean(axis=1)
    # Project residuals onto sector factor
    idio = resid.copy()
    sector_beta = {}
    for t in r.columns:
        s = sectors[t]
        sf = sector_fac[s].values.reshape(-1, 1)
        sb = float(np.linalg.lstsq(sf, resid[t].values, rcond=None)[0][0])
        sector_beta[t] = sb
        idio[t] = resid[t].values - sb * sector_fac[s].values
    # Build cov ≈ β β' σ_m² + sector terms + diag(idio)
    n = len(r.columns)
    names = list(r.columns)
    cov = np.zeros((n, n))
    b = beta_s.reindex(names).values
    cov += np.outer(b, b) * var_m
    for s, members in sectors.groupby(sectors).groups.items():
        idx = [names.index(t) for t in members]
        sf_var = float(sector_fac[s].var(ddof=1))
        sb = np.array([sector_beta[names[i]] for i in idx])
        block = np.outer(sb, sb) * sf_var
        for ii, i in enumerate(idx):
            for jj, j in enumerate(idx):
                cov[i, j] += block[ii, jj]
    idio_var = idio.var(ddof=1)
    cov += np.diag(idio_var.reindex(names).values)
    if annualise:
        cov *= 252
        idio_var = idio_var * 252
    return pd.DataFrame(cov, index=names, columns=names), idio_var


def portfolio_vol(weights: pd.Series, cov: pd.DataFrame) -> float:
    w = weights.reindex(cov.index).fillna(0.0).values
    return float(np.sqrt(w @ cov.values @ w))
