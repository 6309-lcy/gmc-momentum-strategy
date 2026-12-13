'''Leave-one-out market, sector and momentum estimates from allowlist prices.'''
import numpy as np
import pandas as pd

from .rules import RULES, sector_of


def peer_factors(prices: pd.DataFrame, ticker: str) -> pd.DataFrame:
    peers = prices.drop(columns=ticker)
    returns = peers.pct_change(fill_method=None)
    market = returns.mean(axis=1)
    sector = sector_of(ticker)
    members = [s for s in peers if sector != 'Other' and sector_of(s) == sector]

    # On day t, use the 12-1 momentum ranking known at the preceding close.
    signal = peers.shift(22) / peers.shift(253) - 1
    rank = signal.rank(axis=1, method='first')
    count = signal.count(axis=1)
    third = count // 3
    winners = returns.where(rank.gt(count - third, axis=0)).mean(axis=1)
    losers = returns.where(rank.le(third, axis=0)).mean(axis=1)
    return pd.DataFrame({
        'market': market - RULES.risk_free_annual / RULES.trading_days,
        'sector': returns[members].mean(axis=1) - market if members else 0.,
        'momentum': winners - losers,
    })


def factor_estimates(prices: pd.DataFrame, tickers) -> pd.DataFrame:
    '''Estimate daily sensitivities with an intercept; forecast with zero alpha.'''
    if (prices.empty or prices.index.max() >= pd.Timestamp(RULES.entry)
            or not prices.index.is_monotonic_increasing or not prices.index.is_unique):
        raise ValueError('Expected ordered, unique pre-May prices')
    rf = RULES.risk_free_annual
    days = RULES.trading_days
    rows = []
    for ticker in tickers:
        factors = peer_factors(prices, ticker)
        excess = prices[ticker].pct_change(fill_method=None) - rf / days
        sample = factors.assign(excess=excess).dropna()
        if len(sample) < days or not np.isfinite(sample.values).all():
            raise ValueError(f'{ticker}: need a year of usable factor returns')
        active = ['market', 'momentum'] if sector_of(ticker) == 'Other' else list(factors)
        x = sample[active]
        design = np.column_stack([np.ones(len(x)), x])
        coef, _, rank, _ = np.linalg.lstsq(design, sample.excess, rcond=None)
        if rank < design.shape[1]:
            raise ValueError(f'{ticker}: factor exposures are unidentified')
        beta = pd.Series(coef[1:], index=active).reindex(factors.columns, fill_value=0.)
        premium = sample[factors.columns].mean() * days
        contributions = beta * premium
        rows.append({
            'ticker': ticker, 'factor_as_of': str(sample.index[-1].date()),
            'factor_days': len(sample), 'cash_rate': rf,
            **beta.add_suffix('_beta').to_dict(),
            **premium.add_suffix('_premium').to_dict(),
            **contributions.add_suffix('_contribution').to_dict(),
            'factor': rf + contributions.sum(),
        })
    return pd.DataFrame(rows).set_index('ticker')
