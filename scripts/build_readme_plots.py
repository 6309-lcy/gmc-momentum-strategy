'''Make one GitHub-sized figure per investment question from the saved reports.'''
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from build_forecast_report import BLUE, CAPITAL, GREY, INK, RED, RESULTS, TEAL, tail_losses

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


def paired(title, labels, series, name):
    fig, ax = canvas(title)
    for i, (label, values, color) in enumerate(series):
        bars = ax.barh(np.arange(2)+.35*(i-.5), values, .28, color=color, label=label)
        ax.bar_label(bars, fmt='%.1f', padding=5, fontsize=11, color=INK)
    ax.set_yticks([0,1], labels)
    ax.set_ylim(1.5,-.95)
    ax.set_xlim(left=0, right=ax.get_xlim()[1]*1.09)
    ax.legend(ncols=2, frameon=False, loc='upper left', fontsize=11)
    save(fig, name)


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    src = RESULTS / 'expected_returns'
    forecast = pd.read_csv(src / 'forecast.csv').set_index(['model','method'])
    paths = pd.read_csv(RESULTS / 'historical_bootstrap/paths.csv')
    periods = pd.read_csv(src / 'periods.csv')
    stocks = pd.read_csv(src / 'stock_estimates.csv')
    if periods.end.max() >= '2026-05-01' or stocks.factor_as_of.max() >= '2026-05-01':
        raise ValueError('Expected pre-May data')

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
