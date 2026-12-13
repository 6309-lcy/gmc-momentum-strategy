'''Render the four-page May-July forecast using only pre-May inputs.'''
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from gmc_risk.data import load_training_prices
from gmc_risk.forecast import forecast_dates, join_april_prices, model_paths, portfolio_nav
from gmc_risk.rules import RULES

RESULTS = ROOT / 'results'
OUT = RESULTS / 'forecast_report'
CAPITAL = RULES.aum / 1e6
TEAL, BLUE, RED, INK, GREY = '#007768', '#4656a0', '#bb492f', '#152e38', '#516a74'
MODELS = {'Historical': ('Bootstrap', TEAL), 'GARCH-t': ('GARCH-t', BLUE)}
METHODS = {'historical': 'Historical mean', 'bayesian': 'Bayesian', 'factor': 'Peer factors', 'prior': 'Fixed 5%'}


def tail_losses(returns):
    losses = -np.sort(returns)
    return np.quantile(losses, .95), losses[:int(np.ceil(.05 * len(losses)))].mean()


def risk_shares(prices, weights):
    cov = prices[weights.index].pct_change(fill_method=None).cov()
    components = weights * (cov @ weights)
    return components / components.sum()


def check_validation(periods, scores):
    if (pd.to_datetime(periods.end) >= pd.Timestamp(RULES.entry)).any():
        raise ValueError('Validation extends past the April cutoff')
    groups = ['model', 'method']
    errors = (periods['mean'] - periods.actual).abs().groupby([periods[k] for k in groups]).mean()
    saved = scores.set_index(groups).mae
    if not errors.index.equals(saved.sort_index().index) or not np.allclose(errors, saved.loc[errors.index]):
        raise ValueError('Validation reports disagree')


def report_data():
    directory = RESULTS / 'expected_returns'
    forecast, periods, scores, stocks = [pd.read_csv(directory / f'{f}.csv')
                                        for f in ('forecast', 'periods', 'validation', 'stock_estimates')]
    check_validation(periods, scores)
    stocks = stocks.set_index('ticker')
    if (pd.to_datetime(stocks.factor_as_of) >= pd.Timestamp(RULES.entry)).any():
        raise ValueError('Factor dates exceed the cutoff')
    weights = pd.read_csv(RESULTS / 'initial_portfolio.csv', index_col=0).weight
    stocks = stocks.loc[weights.index]
    np.testing.assert_allclose(weights, stocks.portfolio_weight)
    history = load_training_prices(cutoff='2026-04-28')[weights.index]
    snapshot = pd.read_csv(ROOT / 'data/raw/yahoo_adjusted_2026-04-28_30.csv', index_col=0, parse_dates=True)
    prices = join_april_prices(history.loc[history.dropna().index[0]:], snapshot)
    baseline = RESULTS / 'historical_bootstrap'
    meta = json.loads((baseline / 'meta.json').read_text())
    saved = pd.read_csv(baseline / 'paths.csv').query('policy == "HardCapRB"')
    nav, frames = {}, {}
    settings = {key: meta[key] for key in ('seed', 'block_size', 'n_paths')}
    for model, paths in model_paths(prices, **settings):
        data = saved[saved.model == model].sort_values('path')
        values = portfolio_nav(paths, weights, 'HardCapRB')
        np.testing.assert_allclose(values[:, -1] - 1, data.Return, atol=1e-10)
        dd = (values / np.maximum.accumulate(values, axis=1) - 1).min(axis=1)
        np.testing.assert_allclose(dd, data['Max drawdown'], atol=1e-10)
        nav[model], frames[model] = values, data
    return nav, frames, forecast, periods, scores, stocks, prices


def page(number, section, headline, subtitle, note):
    fig = plt.figure(figsize=(16, 10))
    fig.text(.05, .95, f'GMC     /     {section.upper()}', color=TEAL, size=12, weight='bold')
    fig.text(.95, .95, f'1 MAY - 31 JUL 2026      /      {number:02}    OF    04', ha='right', color=GREY)
    fig.text(.05, .89, headline, size=25, weight='bold')
    fig.text(.05, .852, subtitle, size=13, color=GREY)
    fig.text(.05, .032, note, color=GREY, size=10.5)
    for y in (.83, .07):
        fig.add_artist(plt.Line2D([.05, .95], [y, y], transform=fig.transFigure, color='#c7d4d7'))
    return fig


def panel(fig, rect, title):
    ax = fig.add_axes(rect)
    ax.set_title(title, loc='left', pad=15, size=13, weight='bold')
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#e3ebec')
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, colors=GREY)
    return ax


def pct(axis, digits=0):
    axis.set_major_formatter(PercentFormatter(1, decimals=digits))


def time_ticks(ax, positions):
    dates = forecast_dates()
    ax.set_xticks(positions, dates[positions].strftime('%d %b'))
    ax.set_xlim(positions[0], positions[-1])


def forecast_page(nav, frames, forecast):
    values = nav['Historical'] * CAPITAL
    q = np.percentile(values, [5, 25, 50, 75, 95], axis=0)
    fig = page(1, 'Portfolio forecast', f'The bootstrap median ends at ${q[2,-1]:.1f} million',
               f'Starting capital: ${CAPITAL:.0f} million. The middle 90% of simulated July closes span ${q[0,-1]:.1f} million to ${q[4,-1]:.1f} million.',
               'Prices through 30 Apr 2026. 5,000 paths per scenario, net of costs, with 5% position trims. Historical means unless labelled. Bands show daily percentiles.')
    ax = panel(fig, [.082,.50,.46,.265], 'Portfolio value in USD millions  /  Bootstrap')
    x = np.arange(values.shape[1])
    for low, high, color, label in [(0,4,'#cce8e2','Middle 90%'),(1,3,'#79c5b7','Middle 50%')]:
        ax.fill_between(x, q[low], q[high], color=color, label=label)
    ax.axhline(CAPITAL, ls=':', color=GREY)
    ax.plot(x, q[2], color=TEAL, label='Median', lw=2.5)
    for row in q:
        ax.annotate(f'{row[-1]:.1f}', (63,row[-1]), xytext=(5,0), textcoords='offset points', va='center', color=TEAL)
    time_ticks(ax, [0,20,41,63])
    ax.legend(loc='upper left', fontsize=9)
    ax = panel(fig, [.683,.50,.264,.265], 'Chance of ending below $500 million')
    ax.grid(False)
    for i,(key,(label,color)) in enumerate(MODELS.items()):
        g = forecast[forecast.model == key].set_index('method').loc[list(METHODS)]
        bars = ax.barh(np.arange(4) + (i-.5)*.34, g.prob_loss, .29, label=label, color=color)
        ax.bar_label(bars, labels=[f'{v:.1%}' for v in g.prob_loss], padding=4, fontsize=10)
    ax.set_yticks(range(4), METHODS.values())
    ax.set_ylim(3.6, -1.15)
    ax.set_xlim(0,.6)
    ax.legend(ncols=2, loc='upper left')
    pct(ax.xaxis)
    ax = panel(fig, [.082,.145,.413,.23], 'Net return distribution  /  Share of paths per 2% bin')
    cdf = panel(fig, [.58,.145,.36,.23], 'Probability of returning at most the target')
    for key,(label,color) in MODELS.items():
        r = np.sort(frames[key].Return)
        counts, bins = np.histogram(r, bins=np.linspace(-.30,.30,31))
        ax.stairs(counts / len(r), bins, color=color, lw=2, label=label)
        cdf.step(r, np.arange(1,len(r)+1)/len(r), color=color, label=label, lw=2, where='post')
    for chart in (ax,cdf):
        chart.axvline(0, color=GREY, ls=':')
        chart.legend(loc='upper left')
        pct(chart.xaxis)
        pct(chart.yaxis)
    return fig


def risk_page(nav, frames, forecast):
    tail = {key: tail_losses(g.Return) for key,g in frames.items()}
    fig = page(2, 'Risk analysis', 'How much could the portfolio lose?',
               f'In the worst 5% of outcomes, the average loss is ${tail["Historical"][1]*CAPITAL:.1f} million under the bootstrap and ${tail["GARCH-t"][1]*CAPITAL:.1f} million under GARCH-t.',
               'Historical means unless labelled. Drawdowns use daily closes. Volatility uses 252 sessions per year. The loss threshold is the 95th percentile of net losses.')
    dd = panel(fig,[.085,.495,.39,.26],'Largest peak-to-trough decline  /  Share per 1% bin')
    loss = panel(fig,[.575,.495,.37,.26],'Three-month loss in USD millions')
    vol = panel(fig,[.085,.15,.39,.225],'21-session annual volatility  /  Median and middle 90%')
    risk = panel(fig,[.575,.15,.37,.225],'Mean net return vs. median annual volatility')
    for i,(key,(label,color)) in enumerate(MODELS.items()):
        declines = -frames[key]['Max drawdown']
        counts, bins = np.histogram(declines, bins=np.linspace(0,.25,26))
        dd.stairs(counts / len(declines), bins, color=color, lw=2, label=f'{label}   median {declines.median():.1%}')
        bars = loss.bar(np.arange(2)+(i-.5)*.36, np.array(tail[key])*CAPITAL, .32, color=color, label=label)
        loss.bar_label(bars, fmt='%.1f', padding=4)
        daily = nav[key][:,1:] / nav[key][:,:-1] - 1
        rolling = np.lib.stride_tricks.sliding_window_view(daily,21,axis=1).std(axis=2,ddof=1)*np.sqrt(252)
        low, median, high = np.percentile(rolling,[5,50,95],axis=0)
        vol.fill_between(range(21,64),low,high,color=color,alpha=.13)
        vol.plot(range(21,64),median,color=color,label=label,lw=2)
        g = forecast[forecast.model == key]
        risk.scatter(g.median_vol, g['mean'], s=65, color=color)
        for row in g.itertuples():
            offset = {'factor': 7, 'bayesian': -6}.get(row.method, 0)
            risk.annotate(METHODS[row.method], (row.median_vol,row.mean), xytext=(9,offset),
                          textcoords='offset points', va='center', color=color, fontsize=10)
    dd.legend(loc='upper right')
    pct(dd.xaxis)
    pct(dd.yaxis)
    loss.set_xticks([0,1], ['95% loss threshold (VaR)', 'Worst 5% average (ES)'])
    loss.set_ylim(0, max(y[1] for y in tail.values())*CAPITAL*1.35)
    loss.legend(ncols=2,loc='upper left')
    time_ticks(vol,[21,31,41,52,63])
    vol.legend(ncols=2,loc='upper left')
    vol.set_ylim(top=vol.get_ylim()[1]*1.16)
    pct(vol.yaxis,1)
    risk.set_xlim(.114,.128)
    risk.set_xticks([.115,.118,.121,.124,.127])
    risk.set_ylim(-.001,.041)
    pct(risk.xaxis,1)
    pct(risk.yaxis)
    return fig


def validation_page(periods, scores):
    sample = periods[periods.model == 'Historical']
    actual = sample.groupby('end').actual.first()
    means = sample.pivot(index='end', columns='method', values='mean')
    errors = means.sub(actual, axis=0).abs()
    wins = (errors.historical < errors.factor).sum()
    trimmed = errors.drop(actual.idxmax()).mean() * 100
    fig = page(3, 'Historical validation',
               f'Historical means beat peer factors in {wins} of {len(actual)} periods',
               f'Excluding the strongest period, average absolute errors were {trimmed.historical:.2f} percentage points for historical means and {trimmed.factor:.2f} for peer factors.',
               f'Holdings rebuilt before each 63-session test. Only {(actual < 0).sum()} of {len(actual)} periods ended in a loss, limiting what these tests tell us about downside risk.')
    ax = panel(fig, [.08,.485,.86,.27], 'Forecast vs. observed net return  /  Bootstrap, by period end')
    x = np.arange(len(actual))
    ax.bar(x, actual, color=np.where(actual < 0, '#efbaa8', '#c4d3da'), width=.59, label='Observed')
    ax.axhline(0, color=GREY, lw=.8)
    for method, color, symbol in [('historical',TEAL,'o'), ('factor',RED,'D'), ('bayesian',BLUE,'^')]:
        ax.plot(x, means[method], color=color, marker=symbol, ms=6, lw=1.75, label=METHODS[method])
    ax.legend(loc='upper right', ncols=4)
    ax.set_xticks(x, pd.to_datetime(actual.index).strftime('%b %Y'))
    ax.set_xlim(-.65, len(x)-.35)
    ax.set_ylim(-.04,.17)
    pct(ax.yaxis)
    box = panel(fig, [.125,.145,.335,.21], 'Absolute errors  /  Bootstrap, percentage points')
    box.grid(False)
    box.grid(axis='x', color='#e3ebec')
    for i, name in enumerate(METHODS):
        z = 100 * errors[name]
        lo, med, hi = z.quantile([.25,.5,.75])
        box.hlines(i,z.min(),z.max(),color=GREY)
        box.barh(i,hi-lo,left=lo,height=.42,color='#b5dfd8')
        box.vlines(med,i-.21,i+.21,color=TEAL,lw=2)
        box.scatter(z,np.full(len(z),i),color=INK,s=12,zorder=3)
    box.set_yticks(range(4),METHODS.values())
    box.invert_yaxis()
    box.set_xlabel('Box: middle 50%     |     Dots: individual periods', fontsize=10, labelpad=9)
    ax = panel(fig, [.61,.145,.34,.21], 'Mean absolute error  /  Percentage points')
    ax.grid(False)
    for i,(key,(label,color)) in enumerate(MODELS.items()):
        g = scores[scores.model == key].set_index('method').loc[list(METHODS)]
        bars = ax.barh(np.arange(4)+(i-.5)*.35, g.mae*100, .29, color=color, label=label)
        ax.bar_label(bars, fmt='%.2f', padding=4, fontsize=9)
    ax.set_yticks(range(4),METHODS.values())
    ax.set_ylim(3.5,-1.35)
    ax.set_xlim(0,5.35)
    ax.legend(loc='upper left', ncols=2)
    return fig


def factor_page(stocks, prices):
    weights = stocks.portfolio_weight
    shares = risk_shares(prices, weights)
    cols = ['cash_rate','market_contribution','sector_contribution','momentum_contribution']
    parts = weights @ stocks[cols] * 100
    fig = page(4, 'Factors and holdings', f'Peer factors imply {parts.sum():.2f}% annual return before costs',
               'The waterfall uses signed position weights. The heatmaps show individual stock estimates and sensitivities before weighting.',
               'Factors through 28 Apr. Returns and correlations through 30 Apr. Risk share uses historical covariance at entry weights. Negative shares reduce volatility.')
    ax = panel(fig, [.075,.525,.317,.23], 'Annual return contributions  /  Percentage points')
    for i,v in enumerate([*parts, parts.sum()]):
        start = parts.iloc[:i].sum() if i<4 else 0
        ax.bar(i,v,bottom=start,width=.68,color=INK if i==4 else TEAL if v>=0 else RED)
        ax.text(i,max(start,start+v)+.25,f'{v:+.2f}',ha='center',size=10,weight='bold')
        if i<4:
            ax.hlines(start+v, i+.34,i+.66,color=GREY,lw=.9)
    ax.set_xticks(range(5), ['Base rate','Market','Sector','Momentum','Total'], fontsize=9)
    ax.set_ylim(0,parts.sum()*1.23)
    ax = panel(fig, [.075,.148,.31,.275], 'Largest shares of portfolio risk')
    largest = shares.nlargest(8).sort_values()
    ax.grid(False)
    bars = ax.barh(largest.index,largest, color=TEAL,height=.65)
    ax.bar_label(bars,labels=[f'{v:.1%}' for v in largest],padding=5,fontsize=10)
    ax.set_xlim(0, largest.max()*1.19)
    pct(ax.xaxis)

    order = shares.sort_values(ascending=False).index
    palette = LinearSegmentedColormap.from_list('signed',[RED,'#f6f8f8',TEAL])
    for left,width,columns,labels,title,scale,fmt in [
        (.46,.245,list(METHODS),['History','Bayes','Factor','Fixed'],'Annual return (%)',.54,'.0%'),
        (.75,.20,['market_beta','sector_beta','momentum_beta'],['Market','Sector','Mom.'],'Factor sensitivities',2.55,'.2f')]:
        axis = panel(fig, [left,.128,width,.617],title)
        axis.grid(False)
        cells = stocks.loc[order, columns].values
        axis.imshow(cells, cmap=palette, vmin=-scale, vmax=scale, aspect='auto')
        axis.set_xticks(range(len(columns)),labels,fontsize=9)
        axis.xaxis.tick_top()
        axis.set_yticks(range(len(order)),order,fontsize=8.5)
        for (i,j),v in np.ndenumerate(cells):
            label = format(v,fmt) if abs(v) >= .005 else format(0,fmt)
            if order[i]=='ARRY' and columns[j]=='sector_beta':
                label = 'n/a'
            axis.text(j,i,label,ha='center',va='center',fontsize=8.5,color='white' if abs(v)>.68*scale else INK)
    fig.text(.46,.092,'Teal: positive     /     Rust: negative     /     Mom.: momentum     /     n/a: no sector peers',size=9,color=GREY)
    return fig


def correlation_chart(prices):
    corr = prices.pct_change(fill_method=None).corr()
    fig, ax = plt.subplots(figsize=(13, 12))
    palette = LinearSegmentedColormap.from_list('correlation', [RED,'#f6f8f8',TEAL])
    image = ax.imshow(corr, vmin=-1, vmax=1, cmap=palette)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=9)
    ax.set_yticks(range(len(corr)), corr.index, fontsize=9)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=6)
    ax.spines[:].set_visible(False)
    fig.colorbar(image, ax=ax, fraction=.04, pad=.025, label='Pearson correlation')
    ax.set_title('Daily stock returns  /  Correlation across holdings', loc='left', weight='bold', size=18, pad=20)
    ax.set_xlabel(f'{len(prices)-1:,} daily returns through 30 April 2026. Stock returns exclude portfolio weights and trade direction.', labelpad=16)
    fig.tight_layout(pad=2)
    return fig


def main():
    nav, frames, forecast, periods, scores, stocks, prices = report_data()
    OUT.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'text.color':INK, 'text.parse_math':False, 'axes.labelcolor':GREY, 'font.size':11,
                         'legend.frameon':False, 'legend.fontsize':10, 'pdf.fonttype':42})
    pages = [('01_forecast',forecast_page(nav,frames,forecast)),
             ('02_risk',risk_page(nav,frames,forecast)),
             ('03_validation',validation_page(periods,scores)),
             ('04_factors',factor_page(stocks,prices))]
    with PdfPages(OUT / 'forecast.pdf',metadata={'Title':'GMC | May to July 2026 portfolio forecast'}) as pdf:
        for name,fig in pages:
            pdf.savefig(fig)
            fig.savefig(OUT / f'{name}.png',dpi=150)
            plt.close(fig)
    corr = correlation_chart(prices)
    corr.savefig(OUT / 'correlations.png', dpi=150)
    plt.close(corr)
    print(f'Wrote {len(pages)} pages and correlation matrix to {OUT}')


if __name__ == '__main__':
    main()
