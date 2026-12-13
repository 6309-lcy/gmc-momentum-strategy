'''Score the saved May-July forecast separately from model fitting.'''
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from gmc_risk.data import fund_x_nav
from gmc_risk.forecast import forecast_dates, portfolio_nav
from gmc_risk.rules import RULES


def replay(prices, weights):
    prices = prices[[*weights.index, 'URTH', 'BNDW', '^SPGSCI']]
    if not prices.index.equals(forecast_dates()) or not np.isfinite(prices.values).all() or (prices <= 0).any().any():
        raise ValueError('Expected complete positive closes for April 30 and all 63 forecast sessions')
    stock_paths = prices[weights.index].values[None, :, :]
    return pd.DataFrame({
        'Strategy': portfolio_nav(stock_paths, weights, 'HardCapRB')[0],
        'Fund X': fund_x_nav(prices) / 100,
    }, index=prices.index)


def main():
    results = ROOT / 'results'
    baseline = results / 'historical_bootstrap'
    meta = json.loads((baseline / 'meta.json').read_text())
    book = results / 'initial_portfolio.csv'
    # Git checkouts can change the CSV line endings.
    data = book.read_bytes().replace(b'\r\n', b'\n')
    if meta['portfolio_sha256'] not in {hashlib.sha256(b).hexdigest() for b in (data, data.replace(b'\n', b'\r\n'))}:
        raise ValueError('Holdings differ from the forecast snapshot')
    weights = pd.read_csv(book, index_col=0).weight
    prices = pd.read_csv(ROOT / 'data/oos/realised_2026-04-30_2026-07-31.csv', index_col=0, parse_dates=True)
    nav = replay(prices, weights)
    capital = meta['aum'] / 1e6
    metrics = pd.DataFrame({
        'net_return': nav.iloc[-1] - 1,
        'ending_usd_m': nav.iloc[-1] * capital,
        'max_drawdown': (nav / nav.cummax() - 1).min(),
        'annual_volatility': nav.pct_change(fill_method=None).std() * np.sqrt(RULES.trading_days),
    })
    saved = pd.read_csv(baseline / 'paths.csv')
    paths = saved.loc[saved.policy == 'HardCapRB'].groupby('model').Return
    realised = metrics.at['Strategy', 'net_return']
    comparison = pd.DataFrame({'mean': paths.mean(), 'median': paths.median(),
                               'realised_minus_mean': realised - paths.mean(),
                               'fraction_below_realised': paths.apply(lambda r: (r < realised).mean())})
    out = results / 'realised'
    out.mkdir(exist_ok=True)
    (nav * capital).to_csv(out / 'daily_usd_m.csv')
    metrics.to_csv(out / 'scorecard.csv', index_label='portfolio')
    comparison.to_csv(out / 'forecast_comparison.csv')

    fig, ax = plt.subplots(figsize=(10, 4), layout='constrained')
    ax.set_title('May to July 2026  |  Cumulative return from the 30 April close',
                 loc='left', weight='bold', fontsize=14, pad=14, color='#152e38')
    ax.axhline(0, color='#829399', lw=.9)
    for name, color in [('Strategy', '#007768'), ('Fund X', '#4656a0')]:
        r = (nav[name] - 1) * 100
        ax.plot(nav.index, r, label=name, lw=2.3, color=color)
        ax.annotate(f'{r.iloc[-1]:+.2f}%', (r.index[-1], r.iloc[-1]), xytext=(6,0),
                    textcoords='offset points', va='center', weight='bold', color=color)
    ax.scatter(nav.index[-1], comparison.at['Historical', 'mean']*100, color='#bb492f',
               marker='D', s=48, label='Bootstrap mean at 31 July')
    ax.set_xlim(nav.index[0], nav.index[-1] + pd.Timedelta(days=12))
    ticks = nav.index[[0, 10, 20, 31, 41, 52, 63]]
    ax.set_xticks(ticks, ticks.strftime('%d %b'))
    ax.yaxis.set_major_formatter('{x:.0f}%')
    ax.grid(axis='y', color='#e0e8ec')
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.legend(loc='lower center', bbox_to_anchor=(.5, -.23), ncols=3, frameon=False)
    fig.savefig(out / 'performance.png', dpi=160)
    plt.close(fig)
    print(metrics.to_string(), comparison.to_string(), sep='\n')


if __name__ == '__main__':
    main()
