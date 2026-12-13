# GMC technical appendix

[Return to the investment brief](README.md)

The [May to July forecast](#forecast-for-1-may-to-31-july-2026) uses observations through 30 April. The broader research pipeline and earlier studies below include separate retrospective evaluations.

Long/short stock portfolio for the GMC competition aimed at **maximising Sharpe**, with **competition-compliant 5% absolute position caps** (vs **current NAV**), explicit **rebalancing rules and trade actions**, daily **market risk monitoring**, **trend-aware regime detection**, and **regime-conditional hedging** (stocks-only de-risking + optional beta-sized index overlay outside the stocks book).

## Entry portfolio

**The entry portfolio is the unscaled 100% gross max-Sharpe book** in `results/initial_portfolio.csv` (entry weights pre-scaled so post-cost day-1 NAV weights respect 5%).

`results/entry_weights_regime_scaled.csv` is the regime stocks-only alternative at the cutoff. The misleading `oos_entry_weights.csv` has been removed.

## Competition rules (enforced)

| Rule | Value |
|---|---|
| Total book / equity | $500m |
| Max absolute position | **5% of current NAV** |
| Shorting | Allowed |
| Instruments | Operating-company stocks from 123-ticker allowlist |
| Rebalancing | Required: rules + concrete actions |

## Improvements (12 Dec 2026, items 1 / 2 / 4)

1. **Default operating policy = hard-cap trimming.** The old weight-drift band (trade every name back to its entry target) is kept only as `DocumentedRB` for comparison — it bought laggards and sold winners against the momentum signal. The replacement **`RiskGrowthRB`** trims a name only when `|w| > |target| + 1pp` **and** trailing 21d vol ≥ 1.10× the entry 63d baseline. Gross-overshoot and sector-cap safety nets remain.
2. **Regime risk-gate.** Stop resizing the whole book on every regime label change. `RegimeRiskGate` applies stocks-only de-risking only when max utilisation of VaR / ES / vol / drawdown is ≥ 100%, or the state is high_vol_risk_off with utilisation ≥ 80%; it exits when utilisation falls below 60%. Legacy `RegimeDynamic` / overlay kept for comparison. Prefer stocks-only because an index overlay may be disallowed.
3. **Daily price-jump gate (revised after review).** Flag any `|1d return| > 40%`. Hold the flagged price at the pre-jump level for a confirmation window of the next **3 closes**, so it cannot move weights, VaR or trade triggers while under review. If any close in the window gives back more than half the jump, it is a **bad print**: replace only those prints and log them. Otherwise it is a **confirmed level shift**: accept the raw prices from the jump day onward and keep the event logged for review. Confirmed jump-day returns stay in VaR because they are realised moves. The first version carried the last good price forward indefinitely, which froze MRNA's persistent shift for 81 OOS days. With the revised gate all 9 training flags and the MRNA OOS flag are confirmed shifts, so reviewed prices equal raw prices. Real-time window marks are reported as a diagnostic. See `results/price_jumps_*_events.csv`, `results/price_jumps_summary.json` and `charts/price_jump_impact.png`.

## What was fixed earlier (12 Dec 2026, logic pass)

1. **Regime classifier:** trend selects among risk-on / mid / high-vol-trending / risk-off; net **and** gross scales applied; regimes re-evaluated daily after entry.
2. **Hedge overlay:** sized from **rolling portfolio beta** (past data only); stocks-only path retained.
3. **Rebalancing tickets:** always include trigger + reason; entry pre-scale for NAV cap.
4. **VaR:** historical vs EWMA vs FHS backtested; **EWMA** is the monitoring default.


## Forecast for 1 May to 31 July 2026

Open the [four-page forecast report](results/forecast_report/forecast.pdf) for the portfolio value fan, downside risk, 13 historical tests, and stock-level attribution. The [correlation matrix](results/forecast_report/correlations.png) shows daily stock returns before applying long or short weights. To rebuild the PDF and individual images from the saved forecast and validation data, run `.\.venv\Scripts\python.exe scripts\build_forecast_report.py`. The script checks both sets of daily simulations against the saved returns and drawdowns.

Start with the [distribution chart](charts/historical_bootstrap_returns.png) and [forecast table](results/historical_bootstrap/summary_all.csv). `HardCapRB` trims positions above 5% of current net asset value; `BH` is a buy-and-hold benchmark. Both start with the same $500 million and the 30 target weights selected on 28 April in `results/initial_portfolio.csv`.

Run offline from the project folder in PowerShell with the project dependencies installed:

```powershell
.\.venv\Scripts\python.exe scripts\run_historical_bootstrap.py
```

The forecast starts at the **30 April close** and simulates 63 US trading sessions, including the return on 1 May. The calendar is independent of realised prices. The April 28 overlap in `data/raw/yahoo_adjusted_2026-04-28_30.csv` lets the runner append April 29 and 30 returns on a consistent price basis. Yahoo adjusted history can be revised; this is a reconstruction using observations dated before May.

Each model runs 5,000 paths with the same five-day block draws. **Historical** resamples consecutive daily returns across all holdings together. **GARCH-t** fits a volatility model to each holding, then resamples centred shocks jointly and adds each stock's historical mean. Both assume historical average returns are informative, so similar medians are not independent evidence for future gains.

`Return` measures net performance against the original capital, including 10 basis points on entry, trades and exit, and 2% annual short borrow. `prob` on that row is the fraction ending below $500 million. `p05` to `p95` covers the middle 90% of simulated outcomes. `Max drawdown` is the worst peak-to-trough return on each path. `terminal_nav_$m` is ending value in millions. See `results/historical_bootstrap/paths.csv` for individual outcomes and `meta.json` for settings.

### Expected return comparison

Run `.\.venv\Scripts\python.exe scripts\run_expected_returns.py` for the [comparison chart](results/expected_returns/comparison.png), [forecast](results/expected_returns/forecast.csv) and [validation scores](results/expected_returns/validation.csv). This separate experiment holds HardCapRB, trading costs, the two simulation models and the random draws fixed. It uses 5,000 paths per scenario, seed 42 and five-day blocks.

Four methods estimate annual arithmetic returns. `historical` uses each stock's sample mean. `prior` sets all names to 5% per year. `bayesian` combines them using a normal prior with mean 5% and standard deviation 10 percentage points. These are illustrative assumptions. For daily returns with sample standard deviation `s` and `n` observations, the annual mean's estimated standard error is `SE = 252 * s / sqrt(n)`. The posterior mean puts weight `0.10^2 / (0.10^2 + SE^2)` on the historical estimate. This approximation assumes independent daily observations for the standard error. All methods hold the estimated means fixed across paths, so the intervals reflect simulated market moves only.

`factor` uses the 123-stock allowlist through April 28, the last universe snapshot. The April 29-30 extension covers the holdings only and feeds the simulation through April 30. Each historical test uses the same two-session gap. For each stock, the model excludes that stock from its own peer baskets and estimates daily excess-return sensitivities to:

- **Market:** the equal-weighted return of available peers less the project's assumed 4.5% annual risk-free rate divided by 252.
- **Sector:** the equal-weighted sector peer return less the equal-weighted market return. ARRY has no mapped sector, so it uses market and momentum only.
- **Momentum:** the equal-weighted top third minus bottom third of peers ranked daily by price change from 253 to 22 sessions before the return date.

The regression fits an intercept but assumes zero future stock-specific alpha. Each [stock estimate](results/expected_returns/stock_estimates.csv) is the annual risk-free rate plus the sum of factor contributions. Each contribution is the fitted sensitivity (`beta`) times the annualised sample mean of that factor (`premium`). These are custom peer proxies, and their historical premiums can change. Multiply the components by signed portfolio weights to attribute the gross annual estimate before costs and rebalancing.

The [period results](results/expected_returns/periods.csv) cover 13 non-overlapping 63-session forecasts ending by April 27, 2026 (the April 28 FOLD close is missing). Each period rebuilds holdings using the preceding 501 closes ending two sessions before valuation. It estimates returns from available common history through valuation and scores 2,000 paths against the following 63 returns. The fixed stock universe and limited sample constrain generalisation.

Lower scores are better. MAE and RMSE are mean absolute and root mean squared errors of the predicted mean net return. CRPS (continuous ranked probability score) evaluates the whole return distribution. All three are in decimal return units. The Brier score is the average squared error of the probability of a net loss. The original two-model runner retains its historical means.

## Fund X and stock ranking tests

Run `python scripts/run_alpha_research.py` from the project root. The [runner](scripts/run_alpha_research.py) uses the same 13 historical windows as the forecast validation and checks each net strategy return against the saved result. Each selection uses 501 closes, with a two-session gap to the entry close. The 63-session periods share boundary closes but no returns. We rerun the existing optimiser, charge entry, exit, borrow and trimming costs each period and compound net returns. This assumes full liquidation and re-entry at each boundary.

**Fund X.** The [proxy prices](data/raw/fund_x_2023-01-19_2026-04-27.csv) are Yahoo Finance adjusted closes downloaded via `yfinance` from 19 January 2023 to 27 April 2026 inclusive. The 820 closes match the stock calendar exactly. [Fund X](src/gmc_risk/data.py) resets to 50% URTH, 30% BNDW and 20% ^SPGSCI daily, with zero extra execution cost. ETF and commodity-index returns proxy the mandate; the series can differ from actual fund returns and adjusted prices can be revised.

**Relative returns.** [Period results](results/alpha_research/periods.csv) report `active = strategy - fund_x`. The cumulative gap subtracts the two compounded returns. The two-sided t interval for mean active return uses 13 observations. The [single-benchmark regression](results/alpha_research/summary.json) regresses strategy excess returns on Fund X excess returns, subtracting the project rate of 4.5% x 63/252 from both. Estimated beta is 0.65. The intercept (alpha) is +1.93% per period, 95% interval -0.80% to +4.66%, p = 0.148. Fund X combines multiple asset classes and explains only about 27% of strategy return variation. The intercept can include omitted exposures.

**Signal tests.** We freeze the [nine signals and combined score](src/gmc_risk/signals.py) at selection. At 5, 21, 42 and 63 trading sessions after entry, we measure the Spearman rank information coefficient (IC) across all eligible stocks and the gross equal-weight return of each fifth, with Q5 highest. Subtracting the same Fund X return from every stock leaves the rankings and Q5 minus Q1 spread unchanged. These diagnostics ignore costs and portfolio constraints. The [detail](results/alpha_research/signal_periods.csv) and [summary](results/alpha_research/signals.csv) use decimal returns. The chart intervals and raw p-values are pointwise two-sided t results. The Holm correction covers 10 scores x 4 horizons x 2 metrics (IC and spread). The smallest adjusted p-value is 0.096 for 63-session IC of six-month momentum excluding the latest month.

Treat the results as exploratory. We reuse validation periods, assume independent period observations for inference, and use a fixed universe that may introduce survivorship bias. The analysis makes no changes to the portfolio or forecast.

## Earlier Monte Carlo study (1 May close, 62 returns)

Notebook `06_monte_carlo_simulation.ipynb` (HTML: `html/06_monte_carlo_simulation.html`) and `scripts/run_monte_carlo.py` simulate the entry book from the **1 May 2026** close to **31 July 2026** (63 closes, 62 daily returns), using only data up to the 28 April 2026 cutoff for fitting:

1. **GARCH(1,1) with Student-t innovations** for each of the 30 held names. Student-t beats normal for every name. GJR-GARCH has a slightly lower AIC for 17 of 30 names but a higher BIC for most, and the residual bootstrap already carries fat tails, so one symmetric GARCH-t specification is used for all names.
2. **Joint overlapping block bootstrap** (5-day blocks) of **centred** standardised residual days, so correlations and short crash co-movement are kept. Residuals are centred because the zero-mean GARCH fit leaves each stock's historical average return inside them.
3. **Rebalancing inside each path.** Each path is tracked in shares and cash. After every simulated close, weights are recomputed against **current NAV**, the policy's rules run (10 bps costs, 2% short borrow), and the simulated residual feeds the GARCH recursion for the next day's volatility. Policies run through `gmc_risk.mc_weights`, an exact replay of `simulate_nav` that also records daily weights; tests check the replay matches `simulate_nav`.
4. **Policies:** BH, HardCapRB (default), RiskGrowthRB, DocumentedRB, FullMonthEndRB, RegimeRiskGate, all on the same 5,000 paths (seed 42).
5. **Drift variants:** zero, risk-free (4.5%), historical, and alpha-implied. Simulated return levels depend on the drift; volatility, drawdown, cap breaches and turnover are more robust.
6. **Cap statistics:** `cap_hit_days` = days with any |w| > 5% before the day's trades (the BH breach rate); `breach_days_eod` = days still above 5% after trades. The backtest engine does not rebalance on the final day, so a drift above 5% on 31 July is counted.

Outputs: `results/monte_carlo/` (GARCH fits and model choice, per-drift path metrics, summaries, realised comparison, paired policy differences, constant-volatility comparison) and `charts/mc_*.png`.

```bash
PYTHONPATH=src python scripts/run_monte_carlo.py
PYTHONPATH=src python scripts/build_notebook_06.py   # regenerates notebook 06 source only
```

## Reproduce

```bash
cd gmc-sharpe-risk
source .venv/bin/activate
export PYTHONPATH=src
python scripts/run_pipeline.py
pytest -q
for nb in notebooks/*.ipynb; do jupyter nbconvert --to notebook --execute --inplace "$nb"; done
jupyter nbconvert --to html --output-dir html notebooks/*.ipynb
```

Do **not** run `scripts/build_notebooks_0345.py` — it overwrites the long-form notebooks with short stubs.

## Caveats

- Training CSV provenance / corporate actions not independently verified
- OOS prices from yfinance; vendor revisions may change figures
- Limits and costs are educational / illustrative, not regulatory capital
- Overlay hedge may be disallowed; use stocks-only / RegimeRiskGate path
- On corrected prices, RiskGrowthRB (Sharpe 1.02) and RegimeRiskGate (0.62) both trail HardCapRB (1.21) out of sample
- Jump-gate window (3 closes) and half-reversal threshold are design choices; WAL (Mar 2023) reversed 46% inside its window
- Policy rankings over a single 155-day OOS window remain fragile
- Monte Carlo drift is an assumption: trust simulated vol / drawdown / breach / turnover more than median return or Sharpe
- Some GARCH fits sit on the IGARCH boundary (persistence ≈ 1); correlation is via residual bootstrap only (not DCC)

