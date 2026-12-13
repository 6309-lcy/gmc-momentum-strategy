import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gmc_risk.data import load_training_prices, prepare_window
from gmc_risk.regime import REGIME_LABELS, classify_regimes, regime_policy, rolling_market_features
from gmc_risk.signals import composite_alpha
from gmc_risk.hedge import apply_regime_to_book, overlay_hedge_weight, stocks_only_derisk


def test_signals_finite():
    raw = load_training_prices()
    p, r, _ = prepare_window(raw.loc["2024-04-29":"2026-04-28"], exclude_fold=True)
    alpha, norm, raw_s = composite_alpha(p, r)
    assert alpha.notna().all()
    assert np.isfinite(alpha).all()


def test_regime_causal_and_trend_matters():
    raw = load_training_prices()
    p, r, _ = prepare_window(raw.loc["2021-01-01":"2026-04-28"])
    feat = rolling_market_features(r)
    reg = classify_regimes(feat)
    assert set(reg.unique()).issubset(set(REGIME_LABELS))
    assert len(reg) > 100
    # Trend must create both high-vol states when data allows, or at least differ from vol-only
    high = feat["mkt_vol"].expanding(min_periods=63).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False
    ) >= 0.67
    if high.any() and (feat.loc[high, "mkt_trend"] < 0).any() and (feat.loc[high, "mkt_trend"] >= 0).any():
        assert (reg == 3).any()
        assert (reg == 2).any()


def test_regime_policy_net_scale_applied():
    w = pd.Series({"AAPL": 0.05, "MSFT": 0.05, "XOM": -0.02, "PRGO": -0.02})
    # unscaled net=0.06, gross=0.14
    out = stocks_only_derisk(w, gross_scale=0.70, net_scale=0.50)
    # target gross=0.098, target net=0.03
    assert abs(out.abs().sum() - 0.098) < 1e-6
    assert abs(out.sum() - 0.03) < 1e-6


def test_hedge_uses_beta_not_net():
    w = pd.Series({"AAPL": 0.40, "MSFT": 0.20})  # high net
    # Synthetic: portfolio moves half as much as market → beta≈0.5
    idx = pd.bdate_range("2025-01-01", periods=80)
    rng = np.random.default_rng(0)
    mkt = pd.Series(rng.normal(0, 0.01, len(idx)), index=idx)
    asset = pd.DataFrame({"AAPL": 0.5 * mkt + rng.normal(0, 0.001, len(idx)),
                          "MSFT": 0.5 * mkt + rng.normal(0, 0.001, len(idx))}, index=idx)
    res = apply_regime_to_book(w, 3, mode="overlay", asset_returns=asset, market_returns=mkt)
    # net=0.6 would give hedge -0.3 if mis-used; beta≈0.5 → hedge ≈ -0.25
    assert res["beta_used"] is not None and np.isfinite(res["beta_used"])
    assert abs(res["hedge_weight"] - overlay_hedge_weight(res["beta_used"], 0.50)) < 1e-9
    assert abs(res["hedge_weight"] - (-0.5 * 0.6)) > 0.01  # not equal to -fraction*net
