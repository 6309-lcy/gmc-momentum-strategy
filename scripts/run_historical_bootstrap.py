#!/usr/bin/env python3
'''Compare two conditional May-July forecasts using only pre-May observations.'''
from __future__ import annotations

import hashlib
import json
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
from gmc_risk.forecast import forecast_dates, join_april_prices, model_paths, portfolio_outcomes
from gmc_risk.monte_carlo import summarise_metric_frame
from gmc_risk.rules import RULES

SEED = 42
BLOCK_SIZE = 5


def plot_distributions(frames, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, metric, title in zip(axes, ['Return', 'Max drawdown'],
                                 ['Net three-month return', 'Largest peak-to-trough decline']):
        bins = np.histogram_bin_edges(pd.concat([f[metric] for f in frames.values()]), bins=45)
        for (model, frame), color in zip(frames.items(), ['#00786f', '#b34d26']):
            values = frame[metric]
            share = np.histogram(values, bins=bins)[0] / len(values)
            ax.stairs(share, bins, color=color, linewidth=1.9,
                      label=f'{model}   median {values.median():+.1%}')
            ax.stairs(share, bins, color=color, fill=True, alpha=.10)
        if metric == 'Return':
            ax.axvline(0, color='#464646', linestyle=':', linewidth=1)
        ax.set_title(title, loc='left', fontsize=12, weight='bold', pad=12)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.18)
        ax.legend(loc='upper left', frameon=False, fontsize=9)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.22)
    axes[0].set_ylabel('Share of simulated paths per bin')
    fig.suptitle('1 May to 31 July 2026   |   5% position trims', fontsize=15, weight='bold')
    fig.text(.5, .035, f'{len(frame):,} paths per model   /   Historical average returns   /   Prices through 30 April 2026',
             ha='center', color='#444444')
    fig.tight_layout(rect=(0, .08, 1, .98), w_pad=3)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def run(root: Path = ROOT, n_paths: int = 5000) -> None:
    raw = root / 'data/raw'
    out = root / 'results/historical_bootstrap'
    charts = root / 'charts'
    book = root / 'results/initial_portfolio.csv'
    snapshot = raw / 'yahoo_adjusted_2026-04-28_30.csv'
    weights = pd.read_csv(book, index_col=0)['weight']
    history = load_training_prices(raw, cutoff='2026-04-28')[weights.index]
    # Begin once every holding has a price. Reject gaps after that date.
    history = history.loc[history.dropna().index[0]:]
    prices = join_april_prices(history, pd.read_csv(snapshot, index_col=0, parse_dates=True))
    settings = dict(n_paths=n_paths, seed=SEED, block_size=BLOCK_SIZE)
    summaries, outcomes, capped = [], [], {}
    for model, paths in model_paths(prices, **settings):
        for policy in ['HardCapRB', 'BH']:
            frame = portfolio_outcomes(paths, weights, policy)
            if policy == 'HardCapRB':
                capped[model] = frame
            summary = summarise_metric_frame(frame).reset_index()
            summaries.append(summary.assign(model=model, policy=policy))
            outcomes.append(frame.reset_index().assign(model=model, policy=policy))
    summary = pd.concat(summaries, ignore_index=True).set_index(['model', 'policy', 'metric'])
    dates = forecast_dates()
    meta = {
        **settings, 'aum': RULES.aum, 'portfolio_cutoff': '2026-04-28',
        'information_cutoff_exclusive': '2026-05-01',
        'first_price_date': str(prices.index[0].date()), 'last_price_date': str(prices.index[-1].date()),
        'training_returns': len(prices) - 1, 'holdings': len(weights),
        'forecast_start': str(dates[1].date()), 'forecast_end': str(dates[-1].date()),
        'simulated_returns': len(dates) - 1,
        'source': 'Training CSVs plus Yahoo adjusted close ratios for April 29 and 30, anchored on April 28.',
        'snapshot_sha256': hashlib.sha256(snapshot.read_bytes()).hexdigest(),
        'portfolio_sha256': hashlib.sha256(book.read_bytes()).hexdigest(),
        'models': {'Historical': 'Joint moving blocks of observed simple returns.',
                   'GARCH-t': 'GARCH(1,1)-t, joint centred residual blocks plus historical means.'},
        'return_basis': 'Ending value divided by initial capital less one; includes entry, trades, borrow and exit.',
        'entry_bps': RULES.entry_cost_bps, 'exit_bps': RULES.exit_cost_bps,
        'trade_bps': RULES.rebalance_cost_bps, 'annual_short_borrow': RULES.short_borrow_annual,
        'prob': 'Share of paths ending below initial capital, shown on Return rows.',
    }
    out.mkdir(parents=True, exist_ok=True)
    charts.mkdir(exist_ok=True)
    summary.to_csv(out / 'summary_all.csv')
    pd.concat(outcomes, ignore_index=True).to_csv(out / 'paths.csv', index=False)
    (out / 'meta.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    plot_distributions(capped, charts / 'historical_bootstrap_returns.png')
    print(summary.xs('HardCapRB', level='policy').round(5).to_string())
    print(f'Forecast files: {out}')


if __name__ == '__main__':
    run()
