"""Multi-signal alpha construction with cross-sectional normalisation."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .rules import sector_of


def cross_sectional_z(x: pd.Series) -> pd.Series:
    mu = x.mean()
    sd = x.std(ddof=0)
    if sd is None or sd < 1e-12 or np.isnan(sd):
        return pd.Series(0.0, index=x.index)
    return (x - mu) / sd


def cross_sectional_rank(x: pd.Series) -> pd.Series:
    return x.rank(pct=True) * 2 - 1


def compute_raw_signals(prices: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
    """Price-only signals. All windows end at the last available training date."""
    p = prices
    r = returns
    # Momentum with skip (12-1, 6-1) and recent 3m
    m12 = p.iloc[-22] / p.iloc[-253] - 1
    m6 = p.iloc[-22] / p.iloc[-127] - 1
    m3 = p.iloc[-1] / p.iloc[-64] - 1
    vol = r.iloc[-126:].std() * np.sqrt(252)
    downside = np.sqrt((r.iloc[-126:].clip(upper=0) ** 2).mean()) * np.sqrt(252)
    skew = r.iloc[-126:].skew()
    # Equal-weight market residual momentum (idiosyncratic 6m)
    mkt = r.mean(axis=1)
    resid = r.sub(mkt, axis=0)
    idio_m6 = (1 + resid.iloc[-127:-21]).prod() - 1
    groups = pd.Series({t: sector_of(t) for t in p.columns})
    relative = m6 - m6.groupby(groups).transform("median")
    # Short-term reversal (last 21d) — often negative for longs; invert so high = good
    st_rev = -(p.iloc[-1] / p.iloc[-22] - 1)
    raw = pd.DataFrame(
        {
            "mom_12_1": m12,
            "mom_6_1": m6,
            "mom_3m": m3,
            "mom_sector_rel": relative,
            "low_vol": -vol,
            "low_downside": -downside,
            "skew": skew,
            "idio_mom_6": idio_m6,
            "st_reversal": st_rev,
        }
    )
    return raw


DEFAULT_SIGNAL_WEIGHTS = {
    # Momentum family (primary GMC-style drivers)
    "mom_12_1": 0.22,
    "mom_6_1": 0.18,
    "mom_3m": 0.10,
    "mom_sector_rel": 0.12,
    "idio_mom_6": 0.10,
    # Quality / risk (improves Sharpe vs raw momentum)
    "low_vol": 0.12,
    "low_downside": 0.08,
    "skew": 0.04,
    "st_reversal": 0.04,
}


def composite_alpha(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    signal_weights: dict[str, float] | None = None,
    normalise: str = "zscore",
) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    """
    Build a composite alpha score.
    Returns (alpha, normalised_signals, raw_signals).
    """
    signal_weights = signal_weights or DEFAULT_SIGNAL_WEIGHTS
    raw = compute_raw_signals(prices, returns)
    norm_fn = cross_sectional_z if normalise == "zscore" else cross_sectional_rank
    normalised = raw.apply(norm_fn, axis=0)
    w = pd.Series(signal_weights)
    w = w / w.sum()
    alpha = normalised.reindex(columns=w.index).fillna(0.0) @ w
    alpha.name = "alpha"
    return alpha, normalised, raw


def expected_returns_from_alpha(
    alpha: pd.Series,
    base: float = 0.05,
    scale: float = 0.10,
) -> pd.Series:
    """Map cross-sectional alpha to annual expected-return inputs for optimisation.

    This is a modelling bridge, not a calibrated forecast. Scale chosen so a ±2σ
    alpha maps to roughly base ± 2*scale annual return.
    """
    return base + scale * alpha
