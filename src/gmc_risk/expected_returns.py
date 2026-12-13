'''Compare historical, fixed, Bayesian and peer-factor return estimates.'''
import numpy as np
import pandas as pd

from .factors import factor_estimates
from .forecast import model_paths, portfolio_outcomes
from .optimize import build_portfolio_from_raw_prices
from .rules import RULES

PRIOR_MEAN = 0.05
PRIOR_SD = 0.10
HORIZON = 63
SELECTION_CLOSES = 501
SELECTION_LAG = 2


def estimate_means(returns: pd.DataFrame) -> pd.DataFrame:
    '''Normal posterior for annual arithmetic means with plug-in sampling variances.'''
    if len(returns) < 2 or not np.isfinite(returns.values).all():
        raise ValueError('Expected two or more complete observations')
    historical = returns.mean() * RULES.trading_days
    se = returns.std(ddof=1) * RULES.trading_days / np.sqrt(len(returns))
    weight = PRIOR_SD**2 / (PRIOR_SD**2 + se**2)
    return pd.DataFrame({
        'historical': historical, 'standard_error': se, 'prior': PRIOR_MEAN,
        'history_weight': weight, 'bayesian': PRIOR_MEAN + weight * (historical - PRIOR_MEAN),
    })


def compare(prices, weights, dates, *, universe, **settings):
    if not prices.columns.equals(weights.index) or not np.isfinite(prices.values).all():
        raise ValueError('Prices must be complete and match the portfolio order')
    means = estimate_means(prices.pct_change(fill_method=None).iloc[1:])
    if universe.index[-1] != prices.index[-SELECTION_LAG - 1]:
        raise ValueError('Factor universe must end at the portfolio selection close')
    means = means.join(factor_estimates(universe, weights.index), validate='one_to_one')
    outcomes = {}
    for label, paths in model_paths(prices, dates=dates, means=means, **settings):
        model, _, method = label.partition('_')
        outcomes[model, method or 'historical'] = portfolio_outcomes(paths, weights, 'HardCapRB')
    return means, outcomes


def score(values, actual):
    '''Empirical continuous ranked probability score, Brier loss and mean errors.'''
    x = np.sort(values)
    n = len(x)
    # Half the expected absolute distance between two draws, without an n x n matrix.
    dispersion = np.dot(2 * np.arange(n) + 1 - n, x) / n**2
    error = x.mean() - actual
    return {
        'actual': actual, 'mean': x.mean(), 'absolute_error': abs(error),
        'squared_error': error**2, 'prob_loss': (x < 0).mean(),
        'brier': ((x < 0).mean() - float(actual < 0))**2,
        'crps': np.abs(x - actual).mean() - dispersion,
    }


def validate_period(prices, **settings):
    '''Use the final 63 returns only to score forecasts made at the preceding close.'''
    if len(prices) < SELECTION_CLOSES + SELECTION_LAG + HORIZON or prices.index.max() >= pd.Timestamp(RULES.entry):
        raise ValueError('Validation requires complete pre-May selection and evaluation windows')
    history = prices.iloc[:-HORIZON]
    selection = history.iloc[:-SELECTION_LAG].tail(SELECTION_CLOSES)
    weights = build_portfolio_from_raw_prices(selection)['weights']
    held = history[weights.index]
    held = held.loc[held.dropna().index[0]:]
    future = prices.iloc[-HORIZON-1:][weights.index]
    _, forecasts = compare(held, weights, future.index, universe=history.iloc[:-SELECTION_LAG], **settings)
    actual = portfolio_outcomes(future.to_numpy()[None, :, :], weights, 'HardCapRB').at[0, 'Return']
    return pd.DataFrame([
        dict(selection_date=selection.index[-1], as_of=history.index[-1], end=future.index[-1],
             model=model, method=method, **score(frame['Return'].to_numpy(), actual))
        for (model, method), frame in forecasts.items()
    ])
