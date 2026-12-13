#!/usr/bin/env python3
"""Monte Carlo 3-month forecast from 1 May 2026 with GARCH + embedded rebalancing (v2).

v2 fixes relative to the first run:
- standardised residuals are centred, so the drift variant is the only source of mean return;
- cap statistics come from an exact replay of simulate_nav that records daily weights vs current NAV;
- RegimeRiskGate uses the same flags as scripts/run_pipeline.py (risk-growth safety nets + risk gate);
- realised RegimeRiskGate uses the pipeline's universe regime series (results/regimes_oos.csv);
- six policies, four drift variants, path rows aligned by path id across policies.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gmc_risk.data import load_training_prices, returns_from_prices
from gmc_risk.monte_carlo import (
    daily_drift,
    fit_garch_panel,
    fit_model_comparison,
    garch_fit_summary,
    generate_price_paths,
    nav_fan_from_paths,
    percentile_of_realised,
    realised_path_metrics,
    run_policy_simulations,
    simulated_regime_ids,
    summarise_metric_frame,
)
from gmc_risk.rebalance import baseline_vols
from gmc_risk.rules import RULES

OUT = ROOT / "results" / "monte_carlo"
CHARTS = ROOT / "charts"
OUT.mkdir(parents=True, exist_ok=True)

N_PATHS = 5000
SEED = 42
BLOCK_SIZE = 5
N_WORKERS = 6
FAN_PATHS = 1000
POLICIES = ["BH", "HardCapRB", "RiskGrowthRB", "DocumentedRB", "FullMonthEndRB", "RegimeRiskGate"]
DRIFTS = ["zero", "rf", "historical", "alpha"]
HORIZON_END = "2026-07-31"
COMPARE_METRICS = [
    "Return", "Annual volatility", "Max drawdown", "Arithmetic Sharpe", "Turnover",
    "n_tickets", "cap_hit_days", "breach_days_eod", "max_abs_weight_eod", "terminal_nav_$m",
]


def chart_terminal_returns(per_policy, realised, drift_name):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, pol in zip(axes.ravel(), POLICIES):
        df = per_policy[pol]
        ax.hist(df["Return"].values * 100, bins=50, color="steelblue", alpha=0.85, density=True)
        ax.axvline(realised[pol]["Return"] * 100, color="crimson", lw=2, label="realised")
        ax.axvline(df["Return"].median() * 100, color="black", ls="--", lw=1, label="sim median")
        ax.set_title(f"{pol} ({drift_name} drift)")
        ax.set_xlabel("3-month return (%)")
        ax.legend(fontsize=8)
    fig.suptitle(f"Simulated 3-month return distributions, 1 May - 31 Jul 2026, {drift_name} drift")
    fig.tight_layout()
    fig.savefig(CHARTS / f"mc_terminal_returns_{drift_name}.png", dpi=120)
    plt.close(fig)


def chart_fan(fan, realised_nav, drift_name, policy):
    fig, ax = plt.subplots(figsize=(10, 5))
    x = fan.index
    ax.fill_between(x, fan["p05"] * 500, fan["p95"] * 500, color="steelblue", alpha=0.15, label="p05-p95")
    ax.fill_between(x, fan["p25"] * 500, fan["p75"] * 500, color="steelblue", alpha=0.30, label="p25-p75")
    ax.plot(x, fan["p50"] * 500, color="navy", lw=2, label="sim median")
    rn = realised_nav.reindex(x).ffill()
    ax.plot(rn.index, rn.values * 500, color="crimson", lw=2, label="realised")
    ax.axhline(500, color="grey", lw=0.8, ls=":")
    ax.set_title(f"NAV fan ($m) - {policy} - {drift_name} drift")
    ax.set_ylabel("NAV ($m)")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(CHARTS / f"mc_nav_fan_{policy}_{drift_name}.png", dpi=120)
    plt.close(fig)


def chart_policy_compare(summary_all):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, metric in zip(axes, ["Annual volatility", "Max drawdown", "Arithmetic Sharpe"]):
        sub = summary_all[summary_all["metric"] == metric]
        piv = sub.pivot(index="policy", columns="drift", values="p50").reindex(POLICIES)
        piv = piv[[d for d in DRIFTS if d in piv.columns]]
        piv.plot(kind="bar", ax=ax)
        ax.set_title(f"Median {metric} by policy")
        ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(CHARTS / "mc_policy_comparison.png", dpi=120)
    plt.close(fig)


def chart_rebalance_effect(paired):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, drift in zip(axes, ["zero", "historical"]):
        sub = paired[(paired["drift"] == drift)]
        labels = sub["policy"] + "\n" + sub["metric"]
        ax.barh(labels[::-1], sub["median_diff_vs_BH"][::-1])
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(f"Paired median difference vs BH ({drift} drift)")
    fig.tight_layout()
    fig.savefig(CHARTS / "mc_rebalance_effect_vs_bh.png", dpi=120)
    plt.close(fig)


def main():
    t_wall = time.time()
    port = pd.read_csv(ROOT / "results" / "initial_portfolio.csv", index_col=0)
    tickers = list(port.index)
    target_w = port["weight"].astype(float)
    alpha_mu = port["mu"].astype(float)

    raw = load_training_prices()
    train_px = raw[tickers].ffill().dropna()
    train_rets = returns_from_prices(train_px).dropna(how="any")
    oos = pd.read_csv(ROOT / "data" / "oos" / "oos_prices.csv", index_col=0, parse_dates=True)
    oos_px = oos[tickers].loc[RULES.entry : HORIZON_END].ffill().dropna()
    dates = oos_px.index
    entry_prices = oos_px.iloc[0]
    vb = baseline_vols(train_px.iloc[-64:], window=63)
    vb.to_csv(OUT / "vol_baseline.csv")
    train_mkt = train_rets.mean(axis=1)
    train_mkt.name = "mkt_held"
    pipeline_regimes = pd.read_csv(ROOT / "results" / "regimes_oos.csv", index_col=0, parse_dates=True)["regime"]
    print(f"train {train_rets.index.min().date()} -> {train_rets.index.max().date()} ({len(train_rets)} days)")
    print(f"horizon {dates.min().date()} -> {dates.max().date()} ({len(dates)} closes, {len(dates)-1} returns)")

    # ---- GARCH ----
    fits, std_resid, cond_vol = fit_garch_panel(train_rets, prefer="GARCH_t")
    fit_df = garch_fit_summary(fits)
    fit_df.to_csv(OUT / "garch_fits.csv")
    std_resid.to_csv(OUT / "garch_std_resid.csv")
    cmp = fit_model_comparison(train_rets)
    cmp.to_csv(OUT / "garch_model_comparison.csv", index=False)
    aic = cmp.pivot(index="ticker", columns="model", values="aic")
    bic = cmp.pivot(index="ticker", columns="model", values="bic")
    choice = pd.DataFrame({
        "best_aic": aic.idxmin(axis=1),
        "best_bic": bic.idxmin(axis=1),
        "aic_t_minus_normal": aic["GARCH_t"] - aic["GARCH_N"],
        "aic_gjr_minus_garch_t": aic["GJR_t"] - aic["GARCH_t"],
        "bic_gjr_minus_garch_t": bic["GJR_t"] - bic["GARCH_t"],
    })
    choice.to_csv(OUT / "garch_model_choice.csv")
    print("best AIC counts:", choice["best_aic"].value_counts().to_dict())
    print("best BIC counts:", choice["best_bic"].value_counts().to_dict())

    zc = std_resid - std_resid.mean()
    acf1 = std_resid.apply(lambda s: s.autocorr(lag=1))
    acf1_sq = (std_resid ** 2).apply(lambda s: s.autocorr(lag=1))
    boot = {
        "residual_mean_before_centering_median": float(std_resid.mean().median()),
        "residual_mean_before_centering_range": [float(std_resid.mean().min()), float(std_resid.mean().max())],
        "centering": "each name's standardised residuals minus their training mean, before bootstrapping",
        "median_acf1_resid": float(acf1.median()),
        "mean_abs_acf1_resid": float(acf1.abs().mean()),
        "median_acf1_squared_resid": float(acf1_sq.median()),
        "median_skew_resid": float(zc.skew().median()),
        "median_excess_kurtosis_resid": float(zc.kurt().median()),
        "block_size": BLOCK_SIZE,
        "avg_abs_corr_resid": float(
            np.abs(zc.corr().values[np.triu_indices(len(tickers), 1)]).mean()
        ),
    }
    (OUT / "bootstrap_design.json").write_text(json.dumps(boot, indent=2))
    print(json.dumps(boot, indent=1))

    # drift vectors
    drift_rows = {}
    for dk in DRIFTS:
        drift_rows[dk] = pd.Series(
            daily_drift(dk, tickers, hist_returns=train_rets, alpha_mu_annual=alpha_mu) * RULES.trading_days,
            index=tickers,
        )
    drift_tbl = pd.DataFrame(drift_rows)
    drift_tbl["weight"] = target_w
    drift_tbl.to_csv(OUT / "drift_assumptions_annual.csv")
    port_drift = {dk: float((drift_tbl[dk] * target_w).sum()) for dk in DRIFTS}
    print("portfolio-weighted annual drift:", {k: round(v, 4) for k, v in port_drift.items()})

    # ---- realised ----
    realised = realised_path_metrics(
        target_w, oos_px, policies=POLICIES, vol_baseline=vb,
        train_mkt_returns=train_mkt, regime_ids_realised=pipeline_regimes,
    )
    real_rows = []
    for pol, m in realised.items():
        row = {k: v for k, v in m.items() if k != "nav"}
        row["policy"] = pol
        real_rows.append(row)
        m["nav"].to_csv(OUT / f"realised_nav_{pol}.csv", header=["nav"])
    real_df = pd.DataFrame(real_rows).set_index("policy")
    real_df.to_csv(OUT / "realised_metrics.csv")
    held_proxy_regimes = simulated_regime_ids(oos_px, train_mkt)
    agree = float((held_proxy_regimes.astype(float) == pipeline_regimes.reindex(oos_px.index).astype(float)).mean())
    print("realised regime agreement held-proxy vs pipeline universe proxy:", round(agree, 3))

    # ---- Monte Carlo ----
    all_summaries, comparison_rows, paired_rows = [], [], []
    for dk in DRIFTS:
        print(f"\n=== Drift: {dk} ===", flush=True)
        drift_dir = OUT / f"drift_{dk}"
        drift_dir.mkdir(exist_ok=True)
        drift_vec = daily_drift(dk, tickers, hist_returns=train_rets, alpha_mu_annual=alpha_mu)
        t0 = time.time()
        prices = generate_price_paths(
            fits, std_resid, entry_prices, dates, n_paths=N_PATHS, drift=drift_vec,
            seed=SEED, block_size=BLOCK_SIZE,
        )
        print(f"  paths {prices.shape} in {time.time()-t0:.1f}s", flush=True)
        t0 = time.time()
        per_policy = run_policy_simulations(
            prices, dates, tickers, target_w, policies=POLICIES, vol_baseline=vb,
            train_mkt_returns=train_mkt, n_workers=N_WORKERS, chunk_size=40,
        )
        print(f"  policy sims in {time.time()-t0:.1f}s", flush=True)
        for pol, df in per_policy.items():
            df.to_csv(drift_dir / f"paths_{pol}.csv")
            s = summarise_metric_frame(df)
            s.to_csv(drift_dir / f"summary_{pol}.csv")
            s2 = s.copy()
            s2.insert(0, "policy", pol)
            s2.insert(0, "drift", dk)
            all_summaries.append(s2.reset_index())
            rm = realised[pol]
            for metric in COMPARE_METRICS:
                comparison_rows.append({
                    "drift": dk, "policy": pol, "metric": metric,
                    "realised": rm[metric],
                    "sim_p05": float(df[metric].quantile(0.05)),
                    "sim_p50": float(df[metric].median()),
                    "sim_p95": float(df[metric].quantile(0.95)),
                    "sim_mean": float(df[metric].mean()),
                    "realised_percentile": percentile_of_realised(rm[metric], df[metric]),
                })
        # paired differences vs BH and vs HardCap on the same paths
        for ref in ["BH", "HardCapRB"]:
            for pol in POLICIES:
                if pol == ref:
                    continue
                for metric in ["Return", "Annual volatility", "Max drawdown", "Arithmetic Sharpe", "cap_hit_days", "breach_days_eod", "n_tickets", "Turnover"]:
                    diff = per_policy[pol][metric] - per_policy[ref][metric]
                    paired_rows.append({
                        "drift": dk, "reference": ref, "policy": pol, "metric": metric,
                        "median_diff_vs_ref": float(diff.median()),
                        "mean_diff_vs_ref": float(diff.mean()),
                        "p05_diff": float(diff.quantile(0.05)),
                        "p95_diff": float(diff.quantile(0.95)),
                        "share_paths_policy_higher": float((diff > 0).mean()),
                    })

        t0 = time.time()
        for pol in ["BH", "HardCapRB", "RiskGrowthRB", "RegimeRiskGate"]:
            fan = nav_fan_from_paths(
                prices, dates, tickers, target_w, policy=pol, vol_baseline=vb,
                train_mkt_returns=train_mkt, max_paths=FAN_PATHS,
            )
            fan.to_csv(drift_dir / f"nav_fan_{pol}.csv")
            chart_fan(fan, realised[pol]["nav"], dk, pol)
        print(f"  fans in {time.time()-t0:.1f}s", flush=True)
        chart_terminal_returns(per_policy, realised, dk)
        del prices

    # ---- constant-vol comparison (zero drift) to justify GARCH ----
    print("\n=== constant volatility comparison (zero drift) ===", flush=True)
    const_sigma = train_rets.std()
    prices_c = generate_price_paths(
        fits, std_resid, entry_prices, dates, n_paths=N_PATHS,
        drift=daily_drift("zero", tickers), seed=SEED, block_size=BLOCK_SIZE,
        vol_model="constant", const_vol=const_sigma,
    )
    cv = run_policy_simulations(
        prices_c, dates, tickers, target_w, policies=["BH", "HardCapRB"], vol_baseline=vb,
        train_mkt_returns=train_mkt, n_workers=N_WORKERS, chunk_size=40,
    )
    cvdir = OUT / "constant_vol_zero_drift"
    cvdir.mkdir(exist_ok=True)
    cv_rows = []
    for pol, df in cv.items():
        df.to_csv(cvdir / f"paths_{pol}.csv")
        g = pd.read_csv(OUT / "drift_zero" / f"paths_{pol}.csv", index_col=0)
        for metric in ["Return", "Annual volatility", "Max drawdown"]:
            cv_rows.append({
                "policy": pol, "metric": metric,
                "const_p05": float(df[metric].quantile(0.05)), "const_p50": float(df[metric].median()),
                "const_p95": float(df[metric].quantile(0.95)),
                "garch_p05": float(g[metric].quantile(0.05)), "garch_p50": float(g[metric].median()),
                "garch_p95": float(g[metric].quantile(0.95)),
                "realised": realised[pol][metric],
            })
    pd.DataFrame(cv_rows).to_csv(cvdir / "constant_vs_garch.csv", index=False)
    del prices_c

    summary_all = pd.concat(all_summaries, ignore_index=True)
    summary_all.to_csv(OUT / "summary_all.csv", index=False)
    pd.DataFrame(comparison_rows).to_csv(OUT / "realised_vs_simulated.csv", index=False)
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(OUT / "paired_policy_differences.csv", index=False)
    chart_policy_compare(summary_all)
    pr = paired[paired["reference"] == "BH"].rename(columns={"median_diff_vs_ref": "median_diff_vs_BH"})
    pr = pr[pr["metric"].isin(["Annual volatility", "Max drawdown"])]
    chart_rebalance_effect(pr)

    meta = {
        "version": "v2",
        "n_paths": N_PATHS, "seed": SEED, "block_size": BLOCK_SIZE, "fan_paths": FAN_PATHS,
        "policies": POLICIES, "drifts": DRIFTS,
        "horizon": {"start": str(dates.min().date()), "end": str(dates.max().date()), "n_closes": int(len(dates)), "n_returns": int(len(dates) - 1)},
        "information_cutoff": RULES.cutoff, "entry": RULES.entry, "aum": RULES.aum,
        "garch": "GARCH(1,1) with Student-t innovations, zero mean in fit, one fit per held name, residuals centred before bootstrap",
        "bootstrap": "joint overlapping block bootstrap (5 days) of standardised residual days",
        "portfolio_weighted_annual_drift": port_drift,
        "realised_regime_agreement_held_proxy_vs_universe": agree,
        "rebalancing": "exact replay of simulate_nav with pipeline policy flags; weights vs current NAV; 10 bps costs; 2% short borrow",
        "wall_seconds": round(time.time() - t_wall, 1),
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\nDone in {meta['wall_seconds']}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
