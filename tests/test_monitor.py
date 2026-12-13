import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gmc_risk.monitor import stress_scenarios


def test_historical_stress_windows_are_returns():
    idx = pd.bdate_range("2025-01-01", periods=120)
    rng = np.random.default_rng(1)
    rets = pd.DataFrame(rng.normal(0, 0.01, (120, 3)), index=idx, columns=["AAPL", "MSFT", "XOM"])
    w = pd.Series({"AAPL": 0.05, "MSFT": 0.04, "XOM": -0.03})
    st = stress_scenarios(w, rets).set_index("scenario")["pnl"]
    pr = rets @ w
    nav = (1 + pr).cumprod()
    expected_21 = (nav / nav.shift(21) - 1).min()
    expected_63 = (nav / nav.shift(63) - 1).min()
    assert np.isclose(st["worst_21d"], expected_21)
    assert np.isclose(st["worst_63d"], expected_63)
    assert -1 < st["worst_63d"] < 1


from gmc_risk.metrics import filtered_historical_var, historical_var, var_backtest
from gmc_risk.monitor import compare_var_backtests, rolling_var_series


def test_fhs_var_positive_and_finite():
    idx = pd.bdate_range("2024-01-01", periods=200)
    rng = np.random.default_rng(2)
    r = pd.Series(rng.normal(0, 0.01, 200), index=idx)
    # Inject a vol cluster
    r.iloc[-40:] = rng.normal(0, 0.03, 40)
    v_h = historical_var(r.iloc[-126:], 0.99)
    v_f = filtered_historical_var(r, 0.99, window=126)
    assert np.isfinite(v_f) and v_f > 0
    # FHS should react to the recent high-vol cluster (typically >= hist on quiet+spike mix)
    assert v_f > 0.01


def test_var_backtest_runs():
    idx = pd.bdate_range("2024-01-01", periods=180)
    rng = np.random.default_rng(3)
    r = pd.Series(rng.normal(0, 0.01, 180), index=idx)
    bt = compare_var_backtests(r)
    assert set(bt.index) == {"historical", "ewma", "fhs"}
    assert (bt["n_obs"] > 50).all()
