# GMC investment brief: a three-month stock portfolio

**1 May to 31 July 2026 | USD 500 million | 20 long and 10 short positions**

**Recommendation:** Keep the 5% position limit and use the historical bootstrap as the planning case. It projects a mean net gain of **USD 17.95 million**, with a **29.3% chance of finishing below starting capital**. Before committing capital, the committee should decide whether it can tolerate an average loss of **USD 53.2 million** in the worst 5% of scenarios under GARCH-t, our volatility model.

We selected the [30 holdings](results/initial_portfolio.csv) on 28 April from a universe of 123 stocks. The target allocation is 80% long and 20% short, giving 60% net exposure. This reconstruction uses prices dated through **30 April 2026** and simulates the next 63 US trading sessions. Adjusted historical prices can be revised by the data provider.

[Earnings](#1-what-do-we-expect-to-earn) · [Downside](#2-how-much-could-we-lose) · [Validation](#3-why-should-we-trust-the-forecast) · [Fund X and stock selection](#4-where-does-our-investment-advantage-come-from) · [Risk response](#5-what-will-we-do-if-market-conditions-deteriorate) · [Realised performance](#6-realised-performance)

[Four-page report](results/forecast_report/forecast.pdf) · [Technical appendix](TECHNICAL.md) · [Forecast data](results/expected_returns/forecast.csv)

## 1. What do we expect to earn?

**The baseline projects a 3.59% average net return.** We use 5,000 simulated paths per scenario and deduct 0.10% of each trade, including entry and exit, plus 2% annual borrowing costs on short positions.

### How wide is the range of July closing values?

The bootstrap median is **USD 517.9 million**. The middle half of outcomes runs from USD 495.9 million to USD 539.0 million. Both models put the starting capital of USD 500 million inside that range.

![Simulated July closing values. The middle 90% spans USD 465.9 to 570.8 million for the bootstrap and USD 460.7 to 573.3 million for GARCH-t.](charts/brief/ending-value.png)

The **bootstrap** draws five consecutive trading days at a time, keeping all stocks together. **GARCH-t** allows volatility to rise or fall in response to market moves. Both scenarios above assume historical average stock returns persist.

### How much does the forecast depend on past stock returns?

Using market, sector and momentum estimates instead of stock averages lowers the bootstrap median from **3.58% to 1.38%** and raises the chance of loss from **29.3% to 41.5%**. The same simulated market moves drive all four scenarios.

![Bootstrap median return and loss probability for historical averages, Bayesian estimates, peer factors and a fixed annual return of 5%.](charts/brief/assumptions.png)

The Bayesian estimate pulls noisy stock averages toward 5% annually. The fixed case assigns every stock that same annual return. [Compare both simulation models](results/expected_returns/comparison.png).

## 2. How much could we lose?

### What happens in the worst 5% of outcomes?

Under GARCH-t, **5% of paths lose at least USD 39.3 million** by 31 July. The average loss within that group is **USD 53.2 million**, compared with USD 46.0 million under the bootstrap. Individual losses can be larger.

![The bootstrap loss threshold is USD 34.1 million and its worst 5% average is USD 46.0 million. GARCH-t gives USD 39.3 million and USD 53.2 million.](charts/brief/downside.png)

### Does a 5% position limit keep risk evenly distributed?

**VLO, WDC and CNQ account for 15% of starting capital and 27.25% of estimated portfolio risk.** Each starts at the same 5% target weight. Its risk contribution depends on how volatile it is and how it moves with the rest of the portfolio. These are the first three positions to review when risk rises.

![The six largest risk contributors at entry. VLO contributes 9.3% of risk, WDC 9.0% and CNQ 9.0%, despite target weights of 5% each.](charts/brief/risk-shares.png)

## 3. Why should we trust the forecast?

**We tested 13 non-overlapping three-month periods ending by 27 April 2026.** For each test, we rebuilt the portfolio using prior prices, simulated 2,000 paths per scenario, and compared the predicted mean with the subsequent net return.

### When did the forecast miss most?

The largest bootstrap miss came in the period ending **January 2024**. The strategy gained **14.03%** against a forecast of **4.76%** using historical means. In the losing period ending April 2025, the same method projected a 4.81% gain and the strategy lost 2.83%.

![Observed returns and forecasts for 13 earlier periods. The historical mean was closer than the peer-factor estimate in eight periods.](charts/brief/validation.png)

### Did one exceptional quarter decide which method ranked first?

**Historical means ranked first with and without the strongest quarter.** Their average absolute error was 3.33 percentage points across all 13 bootstrap tests. Excluding the strongest quarter reduced it to 2.83 points, compared with 3.22 for peer factors. A typical error of this size is close to the entire projected gain.

![Mean absolute forecast errors for all 13 tests and for the 12 remaining after excluding the strongest quarter. Historical means have the lowest error in both samples.](charts/brief/forecast-errors.png)

**Only one test period ended in a loss.** The sample gives us little evidence about how often severe losses occur. The two models also share the same historical return assumption, so their similar forecasts provide limited independent confirmation. [Period results](results/expected_returns/periods.csv) · [Model scores](results/expected_returns/validation.csv)

## 4. Where does our investment advantage come from?

### Did the portfolio beat Fund X after costs?

**Yes, in 9 of 13 historical periods.** From 19 January 2023 through 27 April 2026, the backtest compounded to **+71.71% after modelled costs** versus **+47.57% for Fund X**, a gap of **24.14 percentage points**. The largest shortfall was 5.15 points in the period ending July 2025.

![Growth of 100 to 171.71 for the strategy and 147.57 for Fund X, with returns relative to Fund X for all 13 periods.](results/alpha_research/fund_x.png)

Fund X is a daily-rebalanced proxy with **50% global equities (URTH), 30% global bonds (BNDW) and 20% commodities (^SPGSCI)**. We assume zero trading costs for the benchmark. [Period returns](results/alpha_research/periods.csv).

### How much of that lead could reflect repeatable skill?

The average lead was **1.23 percentage points per 63 sessions**. Adjusting for how the strategy moved with Fund X gives an estimated alpha of **1.93% per period**. Both 95% confidence intervals include zero. With only 13 periods and different asset exposures, the evidence leaves open whether the strategy has a persistent advantage. [Benchmark regression](results/alpha_research/summary.json).

![The average lead has a 95% interval of minus 1.11 to plus 3.58 points. The interval for alpha is minus 0.80 to plus 4.66 points.](charts/brief/fund-x-uncertainty.png)

### Which signal best predicted the order of stock returns?

**Six-month momentum excluding the latest month** had the strongest average rank correlation with the following 63 sessions, **0.085** versus **0.058** for the combined score. Its correlation was positive in 12 of 13 periods. After adjusting for 80 comparisons, every signal fell short of the 5% significance threshold. We kept the original weights.

![Rank correlations for the nine signals and their combined score. Six-month momentum and market-relative momentum rank highest, while low volatility ranks last.](charts/brief/signal-ranking.png)

### How much more did the highest-ranked stocks earn?

With the combined score, the top fifth beat the bottom fifth by **1.40 percentage points** on average over 63 sessions. Six-month momentum produced a **4.27-point** gap. The middle groups earned uneven returns. These equal-weight comparisons exclude trading costs and portfolio constraints.

![Rank correlation at four horizons and returns by score group for the combined score and six-month momentum.](results/alpha_research/signals.png)

[All signal tests](results/alpha_research/signals.csv) · [Benchmark and signal methodology](TECHNICAL.md#fund-x-and-stock-ranking-tests)

### What drives the current portfolio's expected return?

**Broad market exposure contributes the most: 3.69 percentage points per year.** Momentum contributes 1.34 points and the sector mix subtracts 0.44 points.

![Annual return attribution: base rate plus 2.70 points, market plus 3.69, sector minus 0.44 and momentum plus 1.34, totalling 7.29%.](charts/brief/return-sources.png)

This separate factor estimate is **7.29% annually before costs**. The base component is the assumed 4.5% annual risk-free rate multiplied by 60% net exposure. Each stock is excluded from its own peer group. The model assumes zero persistent stock-specific excess return after accounting for the factors. [See the stock-level estimates](results/expected_returns/stock_estimates.csv).

## 5. What will we do if market conditions deteriorate?

**We trim oversized positions at each trading close and escalate broader portfolio risk for review.** The simulations include the trims. The committee reviews below are proposed actions, and the forecast assumes no benefit from them.

| Trigger | Response |
| --- | --- |
| A long or short exceeds 5% of current portfolio value | Sell the excess long position or buy back part of the short to target 5%. At the final close, exit the portfolio. |
| Portfolio value falls 12% from its peak | Review the largest risk contributors and correlated exposures before adding risk. This is the warning level at 80% of the 15% drawdown limit. |
| The decline reaches 15% | Convene the committee to decide how far to reduce stock exposure. A loss can exceed this threshold before action is taken. |

### How often would the warning and review levels be reached?

Under GARCH-t with trimming, **4.24%** of paths reached the 12% warning level and **1.22%** reached the 15% review level. These are declines from a previous peak during the quarter. A path that reaches 15% also counts toward the 12% warning, even if it recovers by July.

![Under GARCH-t, the 12% warning rate falls from 6.50% to 4.24% with trimming. The 15% review rate falls from 2.14% to 1.22%.](charts/brief/review-triggers.png)

### How much protection do the trims buy, and at what cost?

Under GARCH-t, trimming reduced the average loss in the worst 5% of paths by **USD 6.0 million**, while the median return fell from **3.75% to 3.45%**. The limit reduces single-stock concentration. The portfolio remains exposed to broad market declines.

![Trimming lowers the worst 5% average loss from USD 50.5 to 46.0 million in the bootstrap and from USD 59.2 to 53.2 million in GARCH-t.](charts/brief/position-trims.png)

[Policy comparison](results/historical_bootstrap/summary_all.csv) · [Monitoring thresholds](src/gmc_risk/monitor.py) · [Stock correlations](results/forecast_report/correlations.png)

## 6. Realised performance

### How did the portfolio perform against Fund X from 1 May to 31 July 2026?

**The portfolio gained 6.40% after modelled costs, earning USD 31.99 million on USD 500 million.** The Fund X proxy lost 0.10%. The strategy finished **6.49 percentage points ahead**, calculated before rounding. Its annualised volatility was more than twice that of Fund X, although its largest peak-to-trough decline was smaller.

![Cumulative returns from the 30 April close to 31 July. The strategy finished at +6.40% and Fund X at -0.10%. The bootstrap mean was +3.59%.](results/realised/performance.png)

| Measure | Strategy | Fund X proxy |
| --- | ---: | ---: |
| Three-month return | +6.40% | -0.10% |
| Ending value (USD millions) | 531.99 | 499.52 |
| Maximum drawdown | -3.44% | -4.51% |
| Annualised volatility | 16.11% | 7.74% |

**How close was the forecast?** The return exceeded the bootstrap mean by 2.81 percentage points and the GARCH-t mean by 2.97 points. It landed near the 67th percentile of both saved distributions. One quarter provides limited evidence about forecast accuracy.

**How we measured it.** This is a retrospective reconstruction using observed adjusted closes and simulated trades. We applied the original 30 holdings, 5% trims, trading costs and short borrowing charges over 63 sessions starting at the 30 April close. Fund X resets its weights daily with no additional trading costs. The forecast uses data through 30 April only. The [May to July evaluation](scripts/evaluate_realised.py) reads the later prices separately and leaves the saved forecasts unchanged.

[Daily portfolio values](results/realised/daily_usd_m.csv) · [Scorecard](results/realised/scorecard.csv) · [Forecast comparison](results/realised/forecast_comparison.csv)

---

**Reproduce the plots:** With the [project dependencies](requirements.txt) installed, run `python scripts/run_alpha_research.py` from the project root, then `python scripts/build_readme_plots.py`. For section 6, run `python scripts/evaluate_realised.py` with the [evaluation snapshot](data/oos/realised_2026-04-30_2026-07-31.csv). All three run offline. The [technical appendix](TECHNICAL.md) describes how to rerun the models.
