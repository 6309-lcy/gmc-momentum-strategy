'''Reproduce the pre-May stock-ranking study and Fund X backtest offline.'''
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

from gmc_risk.alpha_research import evaluate, inference, regression, signal_summary
from gmc_risk.data import RAW_DIR, load_training_prices
from gmc_risk.expected_returns import HORIZON
from gmc_risk.rules import RULES

OUT = ROOT / 'results/alpha_research'
TEAL, BLUE, RED, INK = '#007768', '#4656a0', '#bb492f', '#152e38'


def panels(titles):
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.7), layout='constrained')
    for ax, title in zip(axes, titles):
        ax.set_title(title, loc='left', pad=10, weight='bold', color=INK, fontsize=13)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=INK)
        ax.grid(axis='y', color='#e0e8ec')
    return fig, axes


def plot_benchmark(periods, out):
    fig, (wealth, gap) = panels(['Growth of 100 at each period end',
                                'Strategy minus Fund X per 63 sessions  |  Percentage points'])
    dates = pd.DatetimeIndex([periods.start.iloc[0], *periods.end])
    for key, name, color in [('strategy', 'Strategy after costs', TEAL), ('fund_x', 'Fund X proxy', BLUE)]:
        values = np.r_[100., 100 * (1 + periods[key]).cumprod()]
        wealth.plot(dates, values, marker='o', color=color, lw=2.2, label=name)
        wealth.annotate(f'{values[-1]:.1f}', (dates[-1], values[-1]), xytext=(6,0),
                        textcoords='offset points', va='center', color=color, weight='bold')
    wealth.legend(loc='upper left', frameon=False)
    wealth.set_xticks(dates[::2], dates[::2].strftime('%b %Y'))
    bars = gap.bar(periods.end, 100*periods.active, width=55, color=np.where(periods.active > 0, TEAL, RED))
    gap.axhline(0, lw=.8, color=INK)
    gap.bar_label(bars, fmt='%+.2f', padding=3, size=9)
    gap.margins(y=.16)
    gap.set_xticks(dates[1:], dates[1:].strftime('%b\n%Y'))
    fig.savefig(out / 'fund_x.png', dpi=160)
    plt.close(fig)


def plot_signals(summary, out):
    fig, (rank, buckets) = panels(['Rank correlation with subsequent returns  |  Mean and 95% interval',
                                   'Average 63-session stock return by score group  |  Before costs'])
    rank.axhline(0, lw=.9, color=INK)
    for i, (signal, label, color) in enumerate([
            ('composite', 'Combined score', TEAL), ('mom_6_1', 'Six-month momentum, skipping one month', BLUE)]):
        s = summary[summary.signal == signal].sort_values('horizon')
        distance = [s.ic_mean - s.ic_low, s.ic_high - s.ic_mean]
        rank.errorbar(np.arange(len(s)) + (i-.5)*.1, s.ic_mean, yerr=distance, color=color,
                      marker='o', capsize=4, label=label, linewidth=1.6)
        q = s.set_index('horizon').loc[HORIZON, ['q1','q2','q3','q4','q5']]
        bars = buckets.bar(np.arange(5)+(i-.5)*.36, q*100, width=.34, color=color)
        buckets.bar_label(bars, fmt='%.2f%%', padding=3)
    rank.set_xticks(range(len(s)), [f'{n} sessions' for n in s.horizon])
    rank.legend(frameon=False, loc='upper right', fontsize=10)
    rank.set_ylim(top=rank.get_ylim()[1]+.04)
    buckets.set_xticks(range(5), ['Q1: lowest', 'Q2', 'Q3', 'Q4', 'Q5: highest'])
    buckets.set_ylim(top=buckets.get_ylim()[1]*1.12)
    buckets.yaxis.set_major_formatter('{x:.0f}%')
    fig.savefig(out / 'signals.png', dpi=160)
    plt.close(fig)


def run(out=OUT):
    prices = load_training_prices(cutoff='2026-04-27')
    fx = pd.read_csv(RAW_DIR / 'fund_x_2023-01-19_2026-04-27.csv', index_col=0, parse_dates=True)
    periods, detail = evaluate(prices, fx)
    saved = pd.read_csv(ROOT / 'results/expected_returns/periods.csv', parse_dates=['end'])
    reference = saved.query('model == "Historical" and method == "historical"').set_index('end')
    pd.testing.assert_index_equal(pd.Index(periods.end), reference.index)
    np.testing.assert_allclose(periods.strategy, reference.actual, atol=1e-8, rtol=0)
    summary = signal_summary(detail)
    rf = RULES.risk_free_annual * HORIZON / RULES.trading_days
    result = dict(start=str(periods.start.iloc[0].date()), end=str(periods.end.iloc[-1].date()),
                  periods=len(periods), wins=int((periods.active > 0).sum()),
                  strategy_total=(1 + periods.strategy).prod() - 1,
                  fund_x_total=(1 + periods.fund_x).prod() - 1,
                  active_per_period=inference(periods.active), risk_free_per_period=rf,
                  excess_regression=regression(periods.strategy, periods.fund_x, rf))
    out.mkdir(parents=True, exist_ok=True)
    periods.to_csv(out / 'periods.csv', index=False)
    detail.to_csv(out / 'signal_periods.csv', index=False)
    summary.to_csv(out / 'signals.csv', index=False)
    text = json.dumps(result, indent=2, allow_nan=False)
    (out / 'summary.json').write_text(text + '\n', encoding='utf-8')
    plot_benchmark(periods, out)
    plot_signals(summary, out)
    print(text)


if __name__ == '__main__':
    run()
