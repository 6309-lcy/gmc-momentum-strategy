'''Cross-sectional signal tests and matched Fund X comparisons before May 2026.'''
import numpy as np
import pandas as pd
from scipy import stats

from .data import fund_x_nav
from .expected_returns import HORIZON, SELECTION_CLOSES, SELECTION_LAG
from .forecast import portfolio_nav
from .optimize import build_portfolio_from_raw_prices
from .rules import RULES

HORIZONS = (5, 21, 42, HORIZON)


def check_calendar(index):
    if (index.empty or index.hasnans or not index.is_unique or not index.is_monotonic_increasing
            or index[-1] >= pd.Timestamp(RULES.entry)):
        raise ValueError('Expected ordered, unique pre-May sessions')


def benchmark(px, dates):
    check_calendar(px.index)
    if not px.index.equals(dates) or not np.isfinite(px.values).all() or (px <= 0).any().any():
        raise ValueError('Fund X needs positive closes for every evaluation date')
    return fund_x_nav(px) / 100


def diagnostics(signal, gains):
    '''Equal-weight forward returns; break quintile boundary ties by ticker.'''
    signal = signal.sort_index()
    gains = gains.reindex(signal.index)
    if (len(signal) < 5 or not np.isfinite(signal).all() or not np.isfinite(gains).all()
            or signal.nunique() < 2 or gains.nunique() < 2):
        raise ValueError('Need complete, varying scores and returns for at least five stocks')
    ic = signal.rank().corr(gains.rank())
    groups = pd.qcut(signal.rank(method='first'), 5, labels=False)
    q = gains.groupby(groups).mean()
    return dict(ic=ic, spread=q[4] - q[0], **{f'q{i+1}': q[i] for i in range(5)})


def inference(values):
    '''Two-sided one-sample t test across non-overlapping evaluation periods.'''
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n < 2 or not np.isfinite(values).all() or values.std() == 0:
        raise ValueError('Need at least two distinct finite period observations')
    se = values.std(ddof=1) / np.sqrt(n)
    mean = values.mean()
    t = mean / se
    margin = stats.t.ppf(.975, n - 1) * se
    return dict(mean=mean, low=mean-margin, high=mean+margin, t=t,
                p=2*stats.t.sf(abs(t), n-1), positive=(values > 0).mean())


def regression(strategy, fund_x, rf):
    '''Single-benchmark excess-return regression, both legs in period units.'''
    fit = stats.linregress(np.asarray(fund_x) - rf, np.asarray(strategy) - rf)
    df = len(strategy) - 2
    margin = stats.t.ppf(.975, df) * fit.intercept_stderr
    return dict(beta=fit.slope, alpha=fit.intercept, r_squared=fit.rvalue**2,
                alpha_low=fit.intercept-margin, alpha_high=fit.intercept+margin,
                alpha_p=2*stats.t.sf(abs(fit.intercept)/fit.intercept_stderr, df)
                if fit.intercept_stderr else np.nan)


def evaluate(prices, fx):
    check_calendar(prices.index)
    check_calendar(fx.index)
    start = prices.index.get_indexer([fx.index[0]])[0]
    if start < SELECTION_CLOSES + SELECTION_LAG - 1 or len(fx) < HORIZON+1 or (len(fx)-1) % HORIZON:
        raise ValueError('Need sufficient selection history and whole 63-session periods')
    nav = benchmark(fx, prices.index[start:])
    periods, detail = [], []
    for i in range(start, len(prices)-1, HORIZON):
        stop = i + 1 - SELECTION_LAG
        train = prices.iloc[stop-SELECTION_CLOSES:stop]
        book = build_portfolio_from_raw_prices(train)
        scores = book['raw_signals'].assign(composite=book['alpha'])
        future = prices.iloc[i:i+HORIZON+1][scores.index]
        if not np.isfinite(future.values).all() or (future <= 0).any().any():
            raise ValueError('Incomplete evaluation prices; do not drop names using future availability')
        dates = dict(selection=train.index[-1], start=future.index[0], end=future.index[-1])
        w = book['weights']
        strategy = portfolio_nav(future[w.index].values[None, :, :], w, 'HardCapRB')[0,-1] - 1
        fund = nav.loc[future.index[-1]] / nav.loc[future.index[0]] - 1
        periods.append(dict(**dates, eligible=len(scores), strategy=strategy, fund_x=fund,
                            active=strategy-fund))
        for h in HORIZONS:
            forward = future.iloc[h] / future.iloc[0] - 1
            for name, signal in scores.items():
                detail.append(dict(**dates, horizon=h, signal=name, return_end=future.index[h],
                                   **diagnostics(signal, forward)))
    return pd.DataFrame(periods), pd.DataFrame(detail)


def signal_summary(detail):
    rows = []
    for (name, horizon), group in detail.groupby(['signal', 'horizon']):
        row = dict(signal=name, horizon=horizon, periods=len(group))
        for metric in ('ic', 'spread'):
            row.update({f'{metric}_{k}': v for k,v in inference(group[metric]).items()})
        row.update(group[['q1','q2','q3','q4','q5']].mean().to_dict())
        rows.append(row)
    table = pd.DataFrame(rows)
    # Holm adjustment across every signal, horizon and both metrics.
    p = table[['ic_p', 'spread_p']].to_numpy().ravel()
    order = p.argsort()
    corrected = np.empty_like(p)
    corrected[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    table[['ic_holm', 'spread_holm']] = corrected.reshape(-1, 2)
    return table
