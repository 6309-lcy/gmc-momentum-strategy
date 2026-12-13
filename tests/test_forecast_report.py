import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))


def test_daily_values_reconcile_with_net_outcomes():
    from gmc_risk.forecast import portfolio_nav, portfolio_outcomes

    paths = np.array([[[10., 10.], [13., 9.], [9., 12.], [11., 10.]]])
    weights = pd.Series({'A': .05, 'B': -.03})
    nav = portfolio_nav(paths, weights, 'HardCapRB')
    result = portfolio_outcomes(paths, weights, 'HardCapRB')
    assert nav.shape == (1, 4) and nav[0, 0] == 1
    assert nav[0, 1] > 1 > nav[0, 2]
    assert nav[0, -1] - 1 == pytest.approx(result.at[0, 'Return'])
    assert nav[0, 2] / nav[0, 1] - 1 == pytest.approx(result.at[0, 'Max drawdown'])


def test_tail_and_signed_risk_shares():
    from build_forecast_report import tail_losses, risk_shares

    returns = np.array([-.3, -.1] + [0.] * 38)
    np.testing.assert_allclose(tail_losses(returns), [.005, .20])
    prices = pd.DataFrame({'A': [1., 1.1, .99], 'B': [1., 1.1, .99]})
    weights = pd.Series({'B': -.01, 'A': .05})
    result = risk_shares(prices, weights)
    np.testing.assert_allclose(result.loc[['A', 'B']], [1.25, -.25])


def test_report_rejects_validation_leakage_and_stale_scores():
    from build_forecast_report import check_validation

    folder = ROOT / 'results/expected_returns'
    periods = pd.read_csv(folder / 'periods.csv')
    scores = pd.read_csv(folder / 'validation.csv')
    check_validation(periods, scores)
    with pytest.raises(ValueError):
        check_validation(periods.assign(end='2026-05-01'), scores)
    with pytest.raises(ValueError):
        check_validation(periods, scores.assign(mae=0))
