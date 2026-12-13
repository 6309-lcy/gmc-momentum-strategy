import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gmc_risk.optimize import build_portfolio_from_raw_prices
from gmc_risk.rebalance import (
    detect_triggers,
    entry_weights_for_nav_cap,
    plan_rebalance,
    RebalanceTrigger,
    actions_to_frame,
)
from gmc_risk.rules import RULES, COMPETITION_RULES
from gmc_risk.data import load_training_prices


def test_competition_max_is_5pct():
    assert COMPETITION_RULES["max_abs_weight"]["value"] == 0.05
    assert RULES.max_abs_weight == 0.05


def test_build_respects_5pct_cap():
    raw = load_training_prices()
    train = raw.loc["2024-04-29":"2026-04-28"]
    built = build_portfolio_from_raw_prices(train, exclude_fold=True)
    w = built["weights"]
    assert (w.abs() <= 0.05 + 1e-7).all()
    assert built["checks"]["competition_all_ok"]
    assert abs(w[w > 0].sum() - RULES.long_fraction) < 1e-3
    assert abs((-w[w < 0]).sum() - RULES.short_fraction) < 1e-3


def test_hard_cap_rebalance_action():
    cur = pd.Series({"AAPL": 0.07, "MSFT": 0.04, "XOM": -0.03})
    tgt = pd.Series({"AAPL": 0.04, "MSFT": 0.04, "XOM": -0.03})
    triggers = detect_triggers(cur, tgt)
    assert RebalanceTrigger.HARD_CAP in triggers
    dec = plan_rebalance(pd.Timestamp("2026-06-01"), cur, tgt, triggers=[RebalanceTrigger.HARD_CAP])
    assert any(a.ticker == "AAPL" for a in dec.actions)
    assert dec.weights_after["AAPL"] <= 0.05 + 1e-9
    # Other names untouched under hard-cap-only
    assert abs(dec.weights_after.get("MSFT", 0.04) - 0.04) < 1e-9


def test_drift_band_trades_only_offenders():
    cur = pd.Series({"AAPL": 0.06, "MSFT": 0.04, "XOM": -0.02})
    tgt = pd.Series({"AAPL": 0.04, "MSFT": 0.04, "XOM": -0.02})
    dec = plan_rebalance(
        pd.Timestamp("2026-06-01"), cur, tgt, triggers=[RebalanceTrigger.DRIFT_BAND]
    )
    tickers = {a.ticker for a in dec.actions}
    assert tickers == {"AAPL"}
    assert abs(dec.weights_after["AAPL"] - 0.04) < 1e-9
    assert abs(dec.weights_after["MSFT"] - 0.04) < 1e-9
    assert all("drift" in a.reason.lower() or "Drift" in a.reason for a in dec.actions)


def test_entry_nav_cap_scale_keeps_post_cost_within_5pct():
    w = pd.Series({"A": 0.05, "B": 0.05, "C": -0.05, "D": -0.05, "E": 0.05})
    # gross=0.25
    adj = entry_weights_for_nav_cap(w, cost_bps=10.0)
    g = float(adj.abs().sum())
    c = 10.0 / 10000.0
    # After costs NAV≈1-g_orig*c with expo=adj; weight = adj/(1-g_pre*c)
    # Our construction: adj = w*(1-g_pre*c) so weight≈w <=0.05
    post = adj / (1.0 - float(w.abs().sum()) * c)
    assert (post.abs() <= 0.05 + 1e-9).all()


def test_actions_log_has_trigger_and_reason():
    cur = pd.Series({"AAPL": 0.07})
    tgt = pd.Series({"AAPL": 0.05})
    dec = plan_rebalance(pd.Timestamp("2026-05-02"), cur, tgt, triggers=[RebalanceTrigger.HARD_CAP])
    df = actions_to_frame(dec.actions)
    assert "trigger" in df.columns and "reason" in df.columns
    assert df.iloc[0]["trigger"] == RebalanceTrigger.HARD_CAP.value
    assert len(df.iloc[0]["reason"]) > 5


def test_risk_growth_trims_only_grown_riskier_names():
    from gmc_risk.rebalance import risk_growth_offenders, plan_rebalance, RebalanceTrigger

    cur = pd.Series({"AAPL": 0.045, "MSFT": 0.02, "XOM": -0.04})
    tgt = pd.Series({"AAPL": 0.03, "MSFT": 0.04, "XOM": -0.02})
    # AAPL grew in abs exposure; MSFT shrank; XOM grew more short
    trail = pd.Series({"AAPL": 0.40, "MSFT": 0.20, "XOM": 0.35})
    base = pd.Series({"AAPL": 0.25, "MSFT": 0.20, "XOM": 0.20})
    offenders = risk_growth_offenders(cur, tgt, trail, base)
    assert "AAPL" in offenders
    assert "XOM" in offenders
    assert "MSFT" not in offenders  # shrank toward 0 / below target abs
    dec = plan_rebalance(
        pd.Timestamp("2026-06-01"),
        cur,
        tgt,
        triggers=[RebalanceTrigger.RISK_GROWTH],
        trailing_vol=trail,
        baseline_vol=base,
    )
    assert abs(dec.weights_after["AAPL"] - 0.03) < 1e-9
    assert abs(dec.weights_after["MSFT"] - 0.02) < 1e-9  # untouched (not offender)
    assert abs(dec.weights_after["XOM"] - (-0.02)) < 1e-9
    assert all("Risk-growth" in a.reason or "risk_growth" in a.trigger for a in dec.actions)


def test_risk_growth_does_not_top_up_laggards():
    from gmc_risk.rebalance import plan_rebalance, RebalanceTrigger

    # Long that fell below target should NOT be bought back by risk-growth
    cur = pd.Series({"AAPL": 0.02})
    tgt = pd.Series({"AAPL": 0.04})
    trail = pd.Series({"AAPL": 0.50})
    base = pd.Series({"AAPL": 0.20})
    dec = plan_rebalance(
        pd.Timestamp("2026-06-01"),
        cur,
        tgt,
        triggers=[RebalanceTrigger.RISK_GROWTH],
        trailing_vol=trail,
        baseline_vol=base,
    )
    assert dec.actions == [] or all(a.ticker != "AAPL" for a in dec.actions)
    assert abs(dec.weights_after.get("AAPL", 0.02) - 0.02) < 1e-9
