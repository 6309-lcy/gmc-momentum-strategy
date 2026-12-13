# GMC investment brief: a three-month stock portfolio

**1 May to 31 July 2026 | USD 500 million | 20 long and 10 short positions**

**Recommendation:** Keep the 5% position limit and use the historical bootstrap as the planning case. It projects a mean net gain of **USD 17.95 million**, with a **29.3% chance of finishing below starting capital**. Before committing capital, the committee should decide whether it can tolerate an average loss of **USD 53.2 million** in the worst 5% of scenarios under GARCH-t, our volatility model.

We selected the [30 holdings](results/initial_portfolio.csv) on 28 April from a universe of 123 stocks. The target allocation is 80% long and 20% short, giving 60% net exposure. This reconstruction uses prices dated through **30 April 2026** and simulates the next 63 US trading sessions. Adjusted historical prices can be revised by the data provider.

[Four-page report](results/forecast_report/forecast.pdf) · [Technical appendix](TECHNICAL.md) · [Forecast data](results/expected_returns/forecast.csv)

## 1. What do we expect to earn?

**The baseline projects a 3.59% average net return.** The median ending value is USD 517.9 million. The middle half of outcomes range from USD 495.9 million to USD 539.0 million, so even a fairly ordinary quarter could end in a loss.

![Simulated July closing values. The middle 90% spans USD 465.9 to 570.8 million for the bootstrap and USD 460.7 to 573.3 million for GARCH-t.](charts/brief/ending-value.png)

The **bootstrap** draws five consecutive trading days at a time, keeping all stocks together. **GARCH-t** allows volatility to rise or fall in response to market moves. Both use 5,000 paths and assume historical average stock returns persist. We deduct 0.10% of each trade, including entry and exit, plus 2% annual borrowing costs on short positions.

The biggest uncertainty is the return assumption. Replacing stock averages with market, sector and momentum estimates lowers the bootstrap median from **3.58% to 1.38%** and raises the chance of loss from **29.3% to 41.5%**. [Compare all four assumptions](results/expected_returns/comparison.png).

## 2. How much could we lose?

**In the worst 5% of simulations, the average loss is USD 46.0 million under the bootstrap and USD 53.2 million under GARCH-t.** Individual losses can be larger. These figures measure the shortfall at the end of July relative to the initial USD 500 million.

![The bootstrap loss threshold is USD 34.1 million and its worst 5% average is USD 46.0 million. GARCH-t gives USD 39.3 million and USD 53.2 million.](charts/brief/downside.png)

A **drawdown** measures the fall from a previous peak during the quarter. A decline of at least 10% occurred in **6.1%** of bootstrap paths and **9.6%** of GARCH-t paths. A portfolio can experience that decline and still recover by July. [See drawdowns and rolling volatility](results/forecast_report/02_risk.png).

## 3. Why should we trust the forecast?

**We tested the process on 13 non-overlapping three-month periods ending by 27 April 2026.** For each test, we rebuilt the portfolio using only the information available at the time, simulated 2,000 paths per scenario, and compared the predicted mean with the subsequent net return.

![Observed returns and forecasts for 13 earlier periods. The historical mean was closer than the peer-factor estimate in eight periods.](charts/brief/validation.png)

The historical mean gave the smallest average absolute error under both models. For the bootstrap, that error was **3.33 percentage points**, versus 3.94 for Bayesian estimates and 4.10 for peer factors. Removing the strongest quarter still favoured historical means, 2.83 versus 3.22 points for peer factors.

**Only one test period ended in a loss.** The sample gives us little evidence about how often severe losses occur. The two models also share the same historical return assumption, so their similar forecasts provide limited independent confirmation. [Period results](results/expected_returns/periods.csv) · [Model scores](results/expected_returns/validation.csv)

## 4. Where does our investment advantage come from?

**Our hypothesis is that relative price strength persists.** We favour stronger stocks and short weaker ones, while accounting for volatility and sector concentration. The largest estimated source of return is broad market exposure. Momentum adds an estimated **1.34 percentage points per year**. The evidence for a repeatable stock-selection advantage remains limited.

![Annual return attribution: base rate plus 2.70 points, market plus 3.69, sector minus 0.44 and momentum plus 1.34, totalling 7.29%.](charts/brief/return-sources.png)

This separate factor estimate is **7.29% annually before costs**. The base component is the assumed 4.5% annual risk-free rate multiplied by 60% net exposure. Each stock is excluded from its own peer group. The model assumes zero persistent stock-specific excess return after accounting for the factors. [See the stock-level estimates](results/expected_returns/stock_estimates.csv).

## 5. What will we do if market conditions deteriorate?

**We trim oversized positions at each trading close and escalate broader portfolio risk for review.** The forecast includes the position trims. The additional review steps below are proposed committee actions, and the simulations give them no credit for reducing losses.

| Trigger | Response |
| --- | --- |
| A long or short exceeds 5% of current portfolio value | Sell the excess long position or buy back part of the short to target 5%. At the final close, exit the portfolio. |
| Portfolio value falls 12% from its peak | Review the largest risk contributors and correlated exposures before adding risk. This is the warning level at 80% of the 15% drawdown limit. |
| The decline reaches 15% | Convene the committee to decide how far to reduce stock exposure. A loss can exceed this threshold before action is taken. |

![Trimming lowers the worst 5% average loss from USD 50.5 to 46.0 million in the bootstrap and from USD 59.2 to 53.2 million in GARCH-t.](charts/brief/position-trims.png)

The trade-off is lower upside. Under GARCH-t, trimming reduced the average loss in the worst 5% of paths by **USD 6.0 million**, while the median return fell from **3.75% to 3.45%**. The 5% rule limits single-stock concentration. It leaves the portfolio exposed to a broad market decline.

[Policy comparison](results/historical_bootstrap/summary_all.csv) · [Monitoring thresholds](src/gmc_risk/monitor.py) · [Stock correlations](results/forecast_report/correlations.png)

---

**Reproduce the plots:** From the project root, run `python scripts/build_readme_plots.py` with the [project dependencies](requirements.txt) installed. It reads the saved simulations and validation tables offline. The [technical appendix](TECHNICAL.md) describes how to rerun the models.
