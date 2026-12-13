'''Offline comparison of expected returns, keeping the portfolio policy fixed.'''
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from gmc_risk.data import load_training_prices
from gmc_risk.expected_returns import HORIZON, compare, validate_period
from gmc_risk.forecast import forecast_dates, join_april_prices


def plot_comparison(table, path):
    labels = {'historical': 'Historical mean', 'prior': 'Fixed 5% per stock',
              'bayesian': 'Bayesian shrinkage', 'factor': 'Peer factors'}
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharex=True)
    for ax, (model, group) in zip(axes, table.groupby('model', sort=False)):
        for y, row in enumerate(group.itertuples()):
            color = '#007569' if row.method == 'factor' else '#58718a'
            ax.hlines(y, row.p05, row.p95, color=color, lw=1.6)
            ax.hlines(y, row.p25, row.p75, color=color, lw=8)
            ax.scatter(row.p50, y, color='white', edgecolor=color, s=58, zorder=3)
            ax.text(.01, y+.23, labels[row.method], transform=ax.get_yaxis_transform(), weight='bold')
            ax.text(.99, y+.23, f'Median {row.p50:+.2%}   |   Loss {row.prob_loss:.1%}',
                    transform=ax.get_yaxis_transform(), ha='right')
        ax.axvline(0, color='#999999', linestyle=':', zorder=0)
        ax.set_title('Historical bootstrap' if model == 'Historical' else model, loc='left', fontsize=13)
        ax.set_ylim(-.45, len(group) - .3)
        ax.set_yticks([])
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.spines[['top', 'right', 'left']].set_visible(False)
    fig.suptitle('Net portfolio return   |   1 May to 31 July 2026', weight='bold', fontsize=15)
    fig.text(.5, .035, 'Thin line: middle 90% of paths     /     Thick line: middle 50%     /     Circle: median', ha='center')
    fig.tight_layout(rect=(0, .08, 1, .97), w_pad=4)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def run(out=ROOT / 'results/expected_returns', n_paths=5000, validation_paths=2000, periods=13):
    raw = load_training_prices(cutoff='2026-04-28')
    snapshot = pd.read_csv(ROOT / 'data/raw/yahoo_adjusted_2026-04-28_30.csv', index_col=0, parse_dates=True)
    weights = pd.read_csv(ROOT / 'results/initial_portfolio.csv', index_col=0)['weight']
    history = raw[weights.index]
    prices = join_april_prices(history.loc[history.dropna().index[0]:], snapshot)
    settings = dict(seed=42, block_size=5)
    estimates, outcomes = compare(prices, weights, forecast_dates(), universe=raw, n_paths=n_paths, **settings)
    rows = []
    for (model, method), frame in outcomes.items():
        r = frame['Return']
        rows.append(dict(model=model, method=method, paths=len(r), mean=r.mean(),
                         **{f'p{k:02}': r.quantile(k / 100) for k in (5, 25, 50, 75, 95)},
                         median_value_m=frame['terminal_nav_$m'].median(), prob_loss=(r < 0).mean(),
                         median_vol=frame['Annual volatility'].median(),
                         median_drawdown=frame['Max drawdown'].median(),
                         p05_drawdown=frame['Max drawdown'].quantile(.05)))
    forecast = pd.DataFrame(rows)
    print(forecast.round(5).to_string(index=False), flush=True)

    # April 28 lacks a close for FOLD. End on the last complete session.
    panel = raw.loc[:'2026-04-27']
    folds = []
    for offset in reversed(range(periods)):
        window = panel.iloc[:len(panel) - HORIZON * offset]
        folds.append(validate_period(window, n_paths=validation_paths, **settings))
        print(f'Validated through {window.index[-1].date()}', flush=True)
    detail = pd.concat(folds, ignore_index=True)
    scores = detail.groupby(['model', 'method']).agg(
        periods=('actual', 'size'), mae=('absolute_error', 'mean'), mse=('squared_error', 'mean'),
        crps=('crps', 'mean'), brier=('brier', 'mean'))
    scores['rmse'] = np.sqrt(scores.pop('mse'))
    scores['paths_per_period'] = validation_paths
    out.mkdir(parents=True, exist_ok=True)
    estimates.assign(portfolio_weight=weights).to_csv(out / 'stock_estimates.csv', index_label='ticker')
    forecast.to_csv(out / 'forecast.csv', index=False)
    detail.to_csv(out / 'periods.csv', index=False)
    scores.to_csv(out / 'validation.csv')
    plot_comparison(forecast, out / 'comparison.png')
    print(scores.round(5).to_string())


if __name__ == '__main__':
    run()
