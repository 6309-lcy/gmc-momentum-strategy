import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def test_posterior_uses_uncertainty_of_annual_mean_and_preserves_order():
    from gmc_risk.expected_returns import estimate_means

    # Two observations with annual mean 25%, annual mean standard error 10% and 20%.
    returns = pd.DataFrame({'Z': [.15, .35], 'A': [.05, .45]}) / 252
    table = estimate_means(returns)
    assert list(table.index) == ['Z', 'A']
    np.testing.assert_allclose(table['history_weight'], [.5, .2])
    np.testing.assert_allclose(table['bayesian'], [.15, .09])
    assert estimate_means(pd.concat([returns, returns]))['history_weight'].min() > .2
    with pytest.raises(ValueError):
        estimate_means(returns.iloc[:1])


def test_drift_comparison_keeps_shocks_paired_and_excludes_future():
    from gmc_risk.forecast import model_paths
    from gmc_risk.expected_returns import estimate_means

    rng = np.random.default_rng(31)
    prices = pd.DataFrame((1 + rng.normal(.001, .01, (150, 2))).cumprod(axis=0),
                          index=pd.bdate_range(end='2025-12-31', periods=150))
    dates = pd.bdate_range('2025-12-31', periods=5)
    estimates = estimate_means(prices.pct_change().iloc[1:])
    estimates['factor'] = [.12, -.02]
    opts = dict(n_paths=5, seed=42, block_size=2, dates=dates, means=estimates)
    paths = dict(model_paths(prices, **opts))
    for model in ('Historical', 'GARCH-t'):
        raw = paths[model]
        for method in ('bayesian', 'prior', 'factor'):
            altered = paths[model + '_' + method]
            delta = altered[:, 1:] / altered[:, :-1] - raw[:, 1:] / raw[:, :-1]
            expected = (estimates[method] - estimates.historical).values / 252
            np.testing.assert_allclose(delta, np.broadcast_to(expected, delta.shape), atol=1e-12)
    with pytest.raises(ValueError):
        list(model_paths(prices, **dict(opts, dates=dates[1:])))
    with pytest.raises(ValueError):
        list(model_paths(prices.set_axis(pd.bdate_range(end='2026-05-01', periods=150)),
                         **dict(opts, dates=pd.bdate_range('2026-05-01', periods=3))))


def test_distribution_error_is_zero_for_perfect_forecast():
    from gmc_risk.expected_returns import score

    assert score(np.array([.01, .01]), .01)['crps'] == pytest.approx(0)
    # Equal probability on +/-10%, realised +10%: half the interval at CDF error .5.
    row = score(np.array([-.1, .1]), .1)
    assert row['crps'] == pytest.approx(.05)
    assert row['brier'] == pytest.approx(.25)
    assert row['absolute_error'] == pytest.approx(.1)


def test_validation_uses_only_earlier_prices_for_forecasts():
    from gmc_risk.data import load_training_prices
    from gmc_risk.expected_returns import validate_period

    prices = load_training_prices().iloc[:590].copy()
    first = validate_period(prices, n_paths=8, seed=1, block_size=5)
    prices.iloc[-63:] *= 1.10
    second = validate_period(prices, n_paths=8, seed=1, block_size=5)
    assert len(first) == 8
    assert (first.method == 'factor').sum() == 2
    assert (first['selection_date'] == prices.index[-66]).all()
    assert (first['as_of'] == prices.index[-64]).all()
    assert (first['end'] == prices.index[-1]).all()
    np.testing.assert_allclose(first['mean'], second['mean'], atol=1e-10)
    assert (second['actual'] > first['actual']).all()


def test_report_keeps_original_forecast_and_separates_expected_returns(tmp_path):
    sys.path.insert(0, str(ROOT / 'scripts'))
    from run_expected_returns import run

    run(out=tmp_path, n_paths=10, validation_paths=8, periods=1)
    table = pd.read_csv(tmp_path / 'forecast.csv')
    assert len(table) == 8
    assert set(table.method) == {'historical', 'prior', 'bayesian', 'factor'}
    stocks = pd.read_csv(tmp_path / 'stock_estimates.csv')
    components = ['cash_rate', 'market_contribution', 'sector_contribution', 'momentum_contribution']
    np.testing.assert_allclose(stocks[components].sum(axis=1), stocks.factor)
    assert stocks.factor_as_of.unique().tolist() == ['2026-04-28']
    assert (table.p05 <= table.p50).all() and (table.p50 <= table.p95).all()
    np.testing.assert_allclose(table.median_value_m, 500 * (1 + table.p50))
    scores = pd.read_csv(tmp_path / 'validation.csv')
    assert len(scores) == 8 and (scores.periods == 1).all()
    assert (tmp_path / 'comparison.png').stat().st_size > 0


def test_factor_baskets_exclude_target_and_skip_recent_month():
    from gmc_risk.factors import peer_factors
    from gmc_risk.rules import RULES

    # At the last close, AAPL is the target. MSFT and XOM won the prior
    # ranking; their reversal during the skipped month must not change it.
    names = ['AAPL', 'MSFT', 'XOM', 'JNJ', 'V', 'CAT', 'JPM']
    p = pd.DataFrame(100., index=pd.bdate_range('2023-01-03', periods=254), columns=names)
    p.iloc[-23] = [900, 150, 140, 110, 100, 90, 80]
    p.iloc[-22] = [1, 50, 60, 100, 100, 150, 160]
    p.iloc[-1] = [400, 110, 102, 100, 100, 98, 96]
    factors = peer_factors(p, 'AAPL')
    last = factors.iloc[-1]
    assert last.market == pytest.approx(.01 - RULES.risk_free_annual / 252)
    assert last.sector == pytest.approx(.09)
    assert last.momentum == pytest.approx(.09)
    p['AAPL'] = 100.
    pd.testing.assert_frame_equal(factors, peer_factors(p, 'AAPL'))


def test_factor_fit_recovers_known_exposures_and_excludes_intercept():
    from gmc_risk.factors import factor_estimates, peer_factors
    from gmc_risk.rules import RULES

    rng = np.random.default_rng(77)
    names = ['AAPL', 'MSFT', 'NVDA', 'CAT', 'XOM', 'JPM', 'V', 'JNJ', 'ARRY']
    p = pd.DataFrame(100 * (1 + rng.normal(.001, .01, (550, len(names)))).cumprod(axis=0),
                     index=pd.bdate_range(end='2026-04-28', periods=550), columns=names)
    x = peer_factors(p, 'AAPL').dropna()
    betas = np.array([1.3, .6, -.25])
    daily = x.to_numpy() @ betas + RULES.risk_free_annual / 252 + .0009
    p.loc[x.index, 'AAPL'] = p.loc[:x.index[0], 'AAPL'].iloc[-2] * (1 + daily).cumprod()
    result = factor_estimates(p, ['ARRY', 'AAPL'])
    assert result.index.tolist() == ['ARRY', 'AAPL']
    assert result.at['ARRY', 'sector_contribution'] == 0
    row = result.loc['AAPL']
    np.testing.assert_allclose([row.market_beta, row.sector_beta, row.momentum_beta], betas)
    assert row.factor == pytest.approx(RULES.risk_free_annual + 252 * x.mean().values @ betas)
    with pytest.raises(ValueError):
        factor_estimates(p.iloc[:260], ['AAPL'])
    with pytest.raises(ValueError):
        factor_estimates(p.rename(index={p.index[-1]: pd.Timestamp('2026-05-01')}), ['AAPL'])
