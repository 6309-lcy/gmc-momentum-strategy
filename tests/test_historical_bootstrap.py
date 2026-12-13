from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gmc_risk.monte_carlo import generate_historical_block_paths


def test_historical_block_paths_are_seeded_joint_and_pre_entry_only():
    idx = pd.date_range("2026-04-20", periods=11, freq="B")
    rets = pd.DataFrame(
        {"A": np.linspace(-0.02, 0.02, len(idx)), "B": np.linspace(0.03, -0.01, len(idx))},
        index=idx,
    )
    # Deliberately extreme future observations must never enter this forecast.
    with_future = pd.concat([
        rets,
        pd.DataFrame({"A": [0.9], "B": [-0.9]}, index=[pd.Timestamp("2026-05-01")]),
    ])
    entry = pd.Series({"A": 100.0, "B": 50.0})
    dates = pd.date_range("2026-05-01", periods=7, freq="B")

    a = generate_historical_block_paths(with_future, entry, dates, n_paths=20, seed=19, block_size=2)
    b = generate_historical_block_paths(rets, entry, dates, n_paths=20, seed=19, block_size=2)
    c = generate_historical_block_paths(rets, entry, dates, n_paths=20, seed=20, block_size=2)

    assert a.shape == (20, len(dates), 2)
    np.testing.assert_allclose(a, b)
    assert not np.allclose(a, c)
    np.testing.assert_allclose(a[:, 0, :], np.tile(entry.values, (20, 1)))
    assert (a > 0).all()
    sampled = a[:, 1:] / a[:, :-1] - 1
    # Each original pair sums to 1%; A increases by 40 bps within each block.
    np.testing.assert_allclose(sampled.sum(axis=2), 0.01)
    np.testing.assert_allclose(sampled[:, 1::2, 0] - sampled[:, ::2, 0], 0.004)


def test_april_overlap_removes_vendor_scale_and_requires_complete_dates():
    from gmc_risk.forecast import join_april_prices

    history = pd.DataFrame({'A': [100.]}, index=pd.to_datetime(['2026-04-28']))
    extra = pd.DataFrame({'A': [50., 55., 44.]}, index=pd.date_range('2026-04-28', periods=3))
    np.testing.assert_allclose(join_april_prices(history, extra)['A'], [100., 110., 88.])
    for bad in (extra.drop(extra.index[1]), extra.replace(55., np.nan),
                extra.reindex(pd.date_range('2026-04-28', periods=4), fill_value=123.)):
        with pytest.raises(ValueError):
            join_april_prices(history, bad)


def test_calendar_includes_may_first_and_skips_us_market_holidays():
    from gmc_risk.forecast import forecast_dates

    dates = forecast_dates()
    assert len(dates) == 64
    assert list(dates[:2]) == list(pd.to_datetime(['2026-04-30', '2026-05-01']))
    assert dates[-1] == pd.Timestamp('2026-07-31')
    assert not dates.isin(pd.to_datetime(['2026-05-25', '2026-06-19', '2026-07-03'])).any()


@pytest.mark.parametrize('policy', ['BH', 'HardCapRB'])
def test_net_returns_include_entry_and_match_reference_engine(policy):
    from gmc_risk.forecast import portfolio_outcomes
    from gmc_risk.mc_weights import replay_nav_with_weights

    weights = pd.Series({'A': .05, 'B': -.05})
    prices = np.array([[[100., 50.], [115., 48.], [90., 60.], [106., 56.]],
                       [[100., 50.], [98., 56.], [95., 64.], [99., 70.]]])
    frame = portfolio_outcomes(prices, weights, policy)
    for i, path in enumerate(prices):
        px = pd.DataFrame(path, index=pd.bdate_range('2026-04-30', periods=4), columns=weights.index)
        nav = replay_nav_with_weights(weights, px, policy)['nav'].to_numpy()
        assert frame.loc[i, 'Return'] == pytest.approx(nav[-1] - 1, abs=1e-12)
        assert frame.loc[i, 'terminal_nav_$m'] == pytest.approx(nav[-1] * 500)
        nav[0] = 1.0
        assert frame.loc[i, 'Max drawdown'] == pytest.approx((nav / np.maximum.accumulate(nav) - 1).min())


def test_historical_block_paths_reject_invalid_history_and_block_size():
    rets = pd.DataFrame({"A": [0.01, 0.02]}, index=pd.date_range("2026-04-27", periods=2))
    entry = pd.Series({"A": 100.0})
    dates = pd.date_range("2026-05-01", periods=3, freq="B")
    with pytest.raises(ValueError, match="block_size must be positive"):
        generate_historical_block_paths(rets, entry, dates, block_size=0)
    with pytest.raises(ValueError, match="at least block_size"):
        generate_historical_block_paths(rets, entry, dates, block_size=3)


def test_forecast_runs_without_oos_data_and_writes_named_metrics(tmp_path):
    import shutil
    sys.path.insert(0, str(ROOT / 'scripts'))
    from run_historical_bootstrap import run

    for folder in ['data/raw', 'results']:
        (tmp_path / folder).mkdir(parents=True)
    for name in ['training_prices_2026-01.csv', 'training_prices_2026-02.csv',
                 'training_prices_2026-03.csv', 'training_prices_2026-04.csv',
                 'yahoo_adjusted_2026-04-28_30.csv']:
        shutil.copy(ROOT / 'data/raw' / name, tmp_path / 'data/raw')
    shutil.copy(ROOT / 'results/initial_portfolio.csv', tmp_path / 'results')
    run(tmp_path, n_paths=8)
    out = tmp_path / 'results/historical_bootstrap'
    summary = pd.read_csv(out / 'summary_all.csv').set_index(['model', 'policy', 'metric'])
    for model in ['Historical', 'GARCH-t']:
        for policy in ['BH', 'HardCapRB']:
            rows = summary.loc[(model, policy, 'Return')]
            terminal = summary.loc[(model, policy, 'terminal_nav_$m')]
            assert terminal.p50 == pytest.approx(500 * (1 + rows.p50))
            assert 0 <= rows.prob <= 1
    assert (tmp_path / 'charts/historical_bootstrap_returns.png').stat().st_size > 0
