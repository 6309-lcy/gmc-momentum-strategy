'''Build the investment brief charts from the saved pre-May research.'''
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from build_forecast_report import (
    BLUE, CAPITAL, GREY, INK, METHODS, RED, RESULTS, TEAL, check_validation,
    risk_shares, tail_losses,
)
from gmc_risk.data import RAW_DIR, load_training_prices
from gmc_risk.forecast import join_april_prices

DEST = Path(__file__).resolve().parents[1] / 'charts' / 'brief'
MODELS = ['Historical', 'GARCH-t']


def canvas(title):
    fig, ax = plt.subplots(figsize=(10, 3.7), layout='constrained')
    ax.set_title(title, loc='left', weight='bold', color=INK, fontsize=15, pad=14)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=GREY, labelsize=11, pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis='x', color='#e0e8ec')
    return fig, ax


def save(fig, name):
    fig.savefig(DEST / f'{name}.png', dpi=160, facecolor='white', pad_inches=.12, bbox_inches='tight')
    plt.close(fig)


def paired(title, labels, series, name, fmt='%.1f'):
    fig, ax = canvas(title)
    y = np.arange(len(labels))
    fig.set_figheight(max(3.7, 1.4 + .76 * len(labels)))
    for i, (label, values, color) in enumerate(series):
        bars = ax.barh(y+.35*(i-.5), values, .28, color=color, label=label)
        ax.bar_label(bars, fmt=fmt, padding=5, fontsize=11, color=INK)
    ax.set_yticks(y, labels)
    ax.set_ylim(len(labels)-.5,-1.15)
    ax.set_xlim(left=0, right=ax.get_xlim()[1]*1.13)
    ax.legend(ncols=2, frameon=False, loc='upper left', fontsize=11)
    save(fig, name)


def sensitivity(forecast):
    base = forecast.loc['Historical'].loc[list(METHODS)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout='constrained')
    for ax, metric, title, color in zip(axes, ['p50', 'prob_loss'],
            ['Median net return', 'Chance of a loss'], [TEAL, RED]):
        values = base[metric] * 100
        bars = ax.barh(range(len(base)), values, height=.52, color=color)
        ax.bar_label(bars, fmt='%.2f%%', padding=5, color=INK, fontsize=11)
        ax.set_xlim(0, values.max()*1.34)
        ax.set_yticks(range(len(base)), list(METHODS.values()) if ax is axes[0] else [])
        ax.invert_yaxis()
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=GREY, labelsize=11)
        ax.set_xticks([])
        ax.set_title(title, loc='left', color=INK, weight='bold', pad=10)
    fig.suptitle('Bootstrap forecast under four stock return assumptions', weight='bold', color=INK, size=15)
    save(fig, 'assumptions')


def concentration(stocks):
    weights = stocks.set_index('ticker').portfolio_weight
    history = load_training_prices(cutoff='2026-04-28')[weights.index]
    snapshot = pd.read_csv(RAW_DIR / 'yahoo_adjusted_2026-04-28_30.csv', index_col=0, parse_dates=True)
    prices = join_april_prices(history.loc[history.dropna().index[0]:], snapshot)
    shares = risk_shares(prices, weights).nlargest(6)
    paired('Six largest contributors to portfolio risk  |  At entry', shares.index,
           [('Absolute position weight', weights.loc[shares.index].abs()*100, GREY),
            ('Share of estimated risk', shares*100, TEAL)], 'risk-shares', '%.1f%%')


def error_comparison(sample):
    without_best = sample[sample.actual < sample.actual.max()]
    def mae(frame):
        return frame.groupby('method').absolute_error.mean().loc[list(METHODS)] * 100
    paired('Bootstrap forecast error  |  Mean absolute difference in percentage points',
           list(METHODS.values()), [('All periods', mae(sample), BLUE),
           ('Excluding the strongest period', mae(without_best), TEAL)], 'forecast-errors', '%.2f')


def benchmark_intervals(summary):
    active, fit = summary['active_per_period'], summary['excess_regression']
    fig, ax = canvas('Lead over Fund X per 63 sessions  |  Percentage points')
    ax.axvline(0, color=GREY, ls='--')
    for y, (est, fields, color) in enumerate([(active, ['low','mean','high'], TEAL),
            (fit, ['alpha_low','alpha','alpha_high'], BLUE)]):
        lo, mid, hi = [100 * est[key] for key in fields]
        ax.hlines(y, lo, hi, color=color, lw=3)
        ax.vlines([lo,hi], y-.07, y+.07, color=color, lw=2)
        ax.scatter(mid, y, color=color, s=100, zorder=3)
        for point in [lo, mid, hi]:
            ax.text(point,y-.16,f'{point:+.2f}',color=INK,ha='center',weight='bold' if point==mid else 'normal')
    ax.set_yticks([0,1], ['Average lead','Alpha after adjusting\nfor Fund X exposure'])
    ax.set_ylim(1.45,-.62)
    ax.margins(x=.1)
    ax.set_xlabel('Dot: estimate     |     Line: 95% confidence interval     |     Dashed line: zero', color=GREY)
    save(fig, 'fund-x-uncertainty')


def signal_ranking(signals):
    labels = {'mom_6_1':'Six-month momentum', 'idio_mom_6':'Market-relative momentum',
              'mom_12_1':'Twelve-month momentum', 'composite':'Combined score',
              'mom_sector_rel':'Sector-relative momentum', 'skew':'Skewness',
              'mom_3m':'Three-month momentum', 'st_reversal':'Short-term reversal',
              'low_downside':'Low downside volatility', 'low_vol':'Low volatility'}
    rows = signals.loc[signals.horizon == 63].sort_values('ic_mean', ascending=False)
    fig, ax = canvas('Stock ranking vs. next 63-session return  |  Mean rank correlation')
    fig.set_figheight(5.3)
    colors = [BLUE if r.signal == 'composite' else TEAL if r.ic_mean >= 0 else RED
              for r in rows.itertuples()]
    bars = ax.barh(range(len(rows)),rows.ic_mean, height=.56, color=colors)
    ax.set_yticks(range(len(rows)),[labels[s] for s in rows.signal])
    ax.bar_label(bars,fmt='%+.3f',padding=5,fontsize=10)
    ax.axvline(0,color=INK,lw=.8)
    ax.invert_yaxis()
    ax.margins(x=.15)
    ax.set_xlabel('Positive values mean higher scores tended to predict higher returns.', color=GREY)
    save(fig,'signal-ranking')


def drawdown_triggers(paths):
    series = []
    for policy, label, color in [('BH', 'Buy and hold', GREY), ('HardCapRB', 'Trim positions to 5%', TEAL)]:
        decline = -paths.loc[(paths.model=='GARCH-t') & (paths.policy==policy), 'Max drawdown']
        rates = [(decline >= level).mean()*100 for level in (.10,.12,.15)]
        series.append((label, rates, color))
    paired('GARCH-t  |  Share of paths reaching each decline from a peak',
           ['10% decline','12% warning','15% review'], series, 'review-triggers', '%.2f%%')


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    src = RESULTS / 'expected_returns'
    forecast = pd.read_csv(src / 'forecast.csv').set_index(['model','method'])
    paths = pd.read_csv(RESULTS / 'historical_bootstrap/paths.csv')
    periods = pd.read_csv(src / 'periods.csv')
    stocks = pd.read_csv(src / 'stock_estimates.csv')
    check_validation(periods, pd.read_csv(src / 'validation.csv'))
    research = RESULTS / 'alpha_research'
    summary = json.loads((research / 'summary.json').read_text(encoding='utf-8'))
    if summary['end'] != periods.end.max() or stocks.factor_as_of.max() >= '2026-05-01':
        raise ValueError('Expected pre-May data')
    sensitivity(forecast)
    concentration(stocks)
    error_comparison(periods[periods.model == 'Historical'])
    benchmark_intervals(summary)
    signal_ranking(pd.read_csv(research / 'signals.csv'))
    drawdown_triggers(paths)

    fig, ax = canvas('31 July portfolio value  |  USD millions')
    ax.axvline(CAPITAL, ls=':', color=GREY)
    for i, model in enumerate(MODELS):
        q = CAPITAL * (1 + forecast.loc[(model,'historical'), ['p05','p25','p50','p75','p95']].values)
        c = [TEAL,BLUE][i]
        ax.hlines(i,q[0],q[4],color=c,lw=2)
        ax.hlines(i,q[1],q[3],color=c,lw=10)
        ax.scatter(q[2],i,s=90,facecolor='white',edgecolor=c,zorder=3,lw=2)
        for x in q[[0,2,4]]:
            ax.text(x,i-.19,f'{x:.1f}',ha='center',color=INK,weight='bold',size=11)
    ax.set_yticks([0,1],['Bootstrap','GARCH-t'])
    ax.set_ylim(1.35,-.55)
    ax.set_xlabel('Thin line: middle 90%     |     Thick line: middle 50%     |     Circle: median     |     Dotted line: starting value',labelpad=10)
    save(fig,'ending-value')

    losses = {}
    for policy in ['HardCapRB','BH']:
        losses[policy] = np.array([tail_losses(paths.loc[(paths.model==m)&(paths.policy==policy),'Return'])
                                   for m in MODELS]) * CAPITAL
    paired('Loss by 31 July  |  USD millions', ['Bootstrap','GARCH-t'],
           [('Loss at the 5th percentile of returns',losses['HardCapRB'][:,0],TEAL),
            ('Average loss in the worst 5%',losses['HardCapRB'][:,1],RED)],'downside')

    sample = periods[periods.model=='Historical']
    means = sample.pivot(index='end',columns='method',values='mean') * 100
    actual = sample.groupby('end').actual.first().reindex(means.index) * 100
    fig, ax = canvas('Earlier three-month returns  |  Bootstrap forecasts vs. observed results')
    ax.grid(False)
    ax.grid(axis='y',color='#e0e8ec')
    x = np.arange(len(actual))
    ax.bar(x,actual,color='#b8cbd3',width=.60,label='Observed')
    ax.axhline(0,color=GREY,lw=.8)
    for col,label,c,marker in [('historical','Historical mean',TEAL,'o'),('factor','Peer factors',RED,'D')]:
        ax.plot(x,means[col],marker=marker,color=c,label=label,lw=2)
    ax.set_xticks(x,pd.to_datetime(actual.index).strftime('%b\n%Y'))
    ax.yaxis.set_major_formatter('{x:.0f}%')
    ax.legend(loc='upper right',frameon=False,ncols=3)
    save(fig,'validation')

    cols = ['cash_rate','market_contribution','sector_contribution','momentum_contribution']
    parts = stocks.portfolio_weight @ stocks[cols] * 100
    np.testing.assert_allclose(parts.sum(), stocks.portfolio_weight @ stocks.factor * 100)
    fig, ax = canvas('Annual return before costs  |  Contributions in percentage points')
    ax.grid(False)
    for i,v in enumerate([*parts,parts.sum()]):
        start = parts.iloc[:i].sum() if i<4 else 0
        ax.bar(i,v,bottom=start,color=INK if i==4 else TEAL if v>=0 else RED,width=.68)
        ax.text(i,max(start,start+v)+.2,f'{v:+.2f}',ha='center',weight='bold',size=12,color=INK)
        if i<4:
            ax.hlines(start+v,i+.34,i+.66,color=GREY,lw=1)
    ax.set_xticks(range(5),['Base rate','Market','Sector','Momentum','Total'])
    ax.set_ylim(0,parts.sum()*1.2)
    save(fig,'return-sources')
    paired('Average loss in the worst 5% of paths  |  USD millions',['Bootstrap','GARCH-t'],
           [('Buy and hold',losses['BH'][:,1],GREY),('Trim positions to 5%',losses['HardCapRB'][:,1],TEAL)],'position-trims')


if __name__ == '__main__':
    main()
