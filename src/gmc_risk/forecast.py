'''April 30 close to July 31 close, with no realised forecast-period inputs.'''
from dataclasses import replace

import numpy as np
import pandas as pd

from .monte_carlo import fit_garch_panel, generate_price_paths, generate_historical_block_paths
from .rebalance import entry_weights_for_nav_cap
from .rules import RULES


def forecast_dates() -> pd.DatetimeIndex:
    # Memorial Day, Juneteenth and the observed Independence Day closure.
    holidays = pd.to_datetime(['2026-05-25', '2026-06-19', '2026-07-03'])
    return pd.bdate_range('2026-04-30', '2026-07-31').difference(holidays)


def join_april_prices(history: pd.DataFrame, snapshot: pd.DataFrame) -> pd.DataFrame:
    overlap = pd.Timestamp('2026-04-28')
    if history.empty or history.index[-1] != overlap or not history.index.is_monotonic_increasing:
        raise ValueError('Expected training history ending April 28')
    if not snapshot.index.equals(pd.date_range(overlap, periods=3)):
        raise ValueError('Expected exactly April 28, 29 and 30')
    snapshot = snapshot.reindex(columns=history.columns)
    for panel in (history, snapshot):
        if not np.isfinite(panel.values).all() or (panel.values <= 0).any():
            raise ValueError('All held stocks need complete, positive prices')
    # Use within-vendor returns across the join; adjusted price levels can differ.
    extension = snapshot.iloc[1:] / snapshot.iloc[0] * history.iloc[-1]
    return pd.concat([history, extension], verify_integrity=True)


def model_paths(prices: pd.DataFrame, *, n_paths: int, seed: int, block_size: int,
                dates: pd.DatetimeIndex | None = None, means: pd.DataFrame | None = None):
    dates = forecast_dates() if dates is None else dates
    if (prices.index.max() != dates[0] or not prices.index.is_monotonic_increasing
            or dates[0] >= pd.Timestamp(RULES.entry)):
        raise ValueError('History must end at the pre-May valuation close')
    returns = prices.pct_change(fill_method=None).iloc[1:]
    entry = prices.iloc[-1]
    settings = dict(n_paths=n_paths, seed=seed, block_size=block_size)
    historical = returns.mean()
    drifts = {'': historical}
    if means is not None:
        for method in ('bayesian', 'prior', 'factor'):
            if method not in means:
                continue
            drifts['_' + method] = means.loc[returns.columns, method] / RULES.trading_days
    for suffix, drift in drifts.items():
        sample = returns + (drift - historical)
        yield 'Historical' + suffix, generate_historical_block_paths(sample, entry, dates, **settings)

    fits, residuals, _ = fit_garch_panel(returns)
    # Advance the variance using the last observed shock before each forecast.
    for name, fit in fits.items():
        variance = fit.omega + fit.alpha * returns[name].iat[-1] ** 2 + fit.beta * fit.last_sigma ** 2
        fits[name] = replace(fit, last_sigma=np.sqrt(variance))
    for suffix, drift in drifts.items():
        yield 'GARCH-t' + suffix, generate_price_paths(
            fits, residuals, entry, dates, drift=drift.to_numpy(), **settings
        )


def portfolio_nav(paths: np.ndarray, weights: pd.Series, policy: str) -> np.ndarray:
    '''Vectorised BH and HardCapRB replay; columns follow the order of weights.'''
    if policy not in ('BH', 'HardCapRB'):
        raise ValueError('Unsupported forecast policy')
    w = entry_weights_for_nav_cap(weights).reindex(weights.index, fill_value=0).to_numpy()
    units = w / paths[:, 0, :]
    cash = 1 - w.sum() - np.abs(w).sum() * RULES.entry_cost_bps / 10000
    # Start at committed capital so entry costs count towards loss probability.
    nav = np.ones(paths.shape[:2])
    for day in range(1, paths.shape[1]):
        prices = paths[:, day, :]
        exposure = units * prices
        short = np.maximum(-exposure, 0).sum(axis=1)
        cash = cash - short * RULES.short_borrow_annual / RULES.trading_days
        value = cash + exposure.sum(axis=1)
        nav[:, day] = value
        if day == paths.shape[1] - 1:
            nav[:, day] -= np.abs(exposure).sum(axis=1) * RULES.exit_cost_bps / 10000
        elif policy == 'HardCapRB':
            limit = RULES.max_abs_weight * value[:, None]
            target = np.clip(exposure, -limit, limit)
            traded = np.abs(target - exposure).sum(axis=1)
            # The original engine records the close before trades; their costs
            # appear in the next day's NAV via the cash balance.
            cash = value - target.sum(axis=1) - traded * RULES.rebalance_cost_bps / 10000
            units = target / prices
    if not np.isfinite(nav).all() or (nav <= 0).any():
        raise ValueError('Invalid or insolvent simulation path; check prices and exposure')
    return nav


def portfolio_outcomes(paths: np.ndarray, weights: pd.Series, policy: str) -> pd.DataFrame:
    nav = portfolio_nav(paths, weights, policy)
    daily = nav[:, 1:] / nav[:, :-1] - 1
    return pd.DataFrame({
        'Return': nav[:, -1] - 1,
        'terminal_nav_$m': nav[:, -1] * RULES.aum / 1e6,
        'Annual volatility': daily.std(axis=1, ddof=1) * np.sqrt(RULES.trading_days),
        'Max drawdown': (nav / np.maximum.accumulate(nav, axis=1) - 1).min(axis=1),
    }).rename_axis('path')
