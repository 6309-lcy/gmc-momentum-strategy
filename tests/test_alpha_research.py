from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from gmc_risk.alpha_research import benchmark, diagnostics, evaluate, inference, regression
from gmc_risk.data import load_training_prices


def test_daily_reset_and_no_silent_missing_or_future_benchmark():
    idx = pd.bdate_range('2024-02-01', periods=3)
    px = pd.DataFrame({'URTH': [100, 110, 99], 'BNDW': [100, 100, 110],
                       '^SPGSCI': [100, 90, 90]}, index=idx)
    np.testing.assert_allclose(benchmark(px, idx), [1, 1.03, 1.03 * .98])
    for bad in (px.drop(idx[1]), px.replace(99, np.nan), px.rename(index={idx[-1]: pd.Timestamp('2026-05-01')})):
        with pytest.raises(ValueError):
            benchmark(bad, idx)


def test_rank_ic_quintiles_and_spread_follow_score_direction():
    signal = pd.Series(range(10), index=list('ABCDEFGHIJ'))
    gains = (signal / 100).iloc[::-1]
    result = diagnostics(signal, gains)
    assert result['ic'] == pytest.approx(1)
    assert result['q1'] == pytest.approx(.005)
    assert result['q5'] == pytest.approx(.085)
    assert diagnostics(-signal, gains)['spread'] == pytest.approx(-.08)
    with pytest.raises(ValueError):
        diagnostics(signal, gains.iloc[1:])


def test_inference_and_benchmark_beta():
    values = np.array([-.01, .01, .03])
    stats = inference(values)
    assert stats['t'] == pytest.approx(np.sqrt(3) / 2)
    assert stats['low'] < 0 < stats['high']
    x = np.array([-.04, .02, .06, -.02, .03])
    result = regression(.005 + 1.3 * (x - .01) + .01, x, .01)
    assert result['beta'] == pytest.approx(1.3)
    assert result['alpha'] == pytest.approx(.005)


def test_two_session_gap_and_holdout_isolation():
    prices = load_training_prices().loc[:'2026-04-27'].tail(566)
    fx = pd.read_csv(ROOT / 'data/raw/fund_x_2023-01-19_2026-04-27.csv', index_col=0, parse_dates=True).tail(64)
    a, detail = evaluate(prices, fx)
    assert a.iloc[0].selection == prices.index[-66]
    assert a.iloc[0].start == prices.index[-64]
    assert a.iloc[0].end == prices.index[-1]
    assert set(detail.horizon) == {5, 21, 42, 63}
    assert len(detail) == 40
    shifted = prices.copy()
    shifted.iloc[-1] *= 1.1
    b, after = evaluate(shifted, fx)
    pd.testing.assert_frame_equal(detail[detail.horizon < 63], after[after.horizon < 63])
    assert b.iloc[0].strategy > a.iloc[0].strategy
    assert b.iloc[0].fund_x == a.iloc[0].fund_x
    with pytest.raises(ValueError):
        evaluate(prices.rename(index={prices.index[-1]: pd.Timestamp('2026-05-01')}), fx)
