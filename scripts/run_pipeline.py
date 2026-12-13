#!/usr/bin/env python3
"""Build portfolio, validate, monitor, regime/hedge, rebalance — write results."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gmc_risk.data import download_oos_prices, fund_x_nav, load_training_prices, prepare_window, returns_from_prices
from gmc_risk.hedge import apply_regime_to_book, portfolio_beta
from gmc_risk.metrics import nav_metrics
from gmc_risk.monitor import compare_var_backtests, daily_risk_report, format_report_text
from gmc_risk.optimize import build_portfolio_from_raw_prices
from gmc_risk.price_quality import (
    CONFIRM_WINDOW,
    REVERT_FRACTION,
    causal_marks,
    classification_counts,
    classify_price_jumps,
    detect_price_jumps,
    jump_summary,
    sanitize_prices,
)
from gmc_risk.rebalance import (
    REBALANCE_POLICY_DOC,
    actions_to_frame,
    baseline_vols,
    entry_weights_for_nav_cap,
)
from gmc_risk.regime import REGIME_LABELS, classify_regimes, regime_policy, rolling_market_features
from gmc_risk.rules import COMPETITION_RULES, DESIGN_CHOICES, RULES, check_portfolio_constraints, sector_of
from gmc_risk.simulate import simulate_nav
from gmc_risk.validate import run_walk_forward

OUT = ROOT / "results"
CHARTS = ROOT / "charts"
OUT.mkdir(exist_ok=True)
CHARTS.mkdir(exist_ok=True)

STALE = [
    "walkforward_folds.csv",
    "walkforward_overall.json",
    "oos_rebalance_actions.csv",
    "oos_entry_weights.csv",
]


def build_causal_regimes(train_returns: pd.DataFrame, oos_returns: pd.DataFrame) -> pd.Series:
    """Expanding-percentile regimes on concatenated returns; OOS slice is causal."""
    both = pd.concat([train_returns, oos_returns]).sort_index()
    both = both[~both.index.duplicated(keep="last")]
    feat = rolling_market_features(both)
    regimes = classify_regimes(feat)
    return regimes


def _act_summary(acts, name):
    df = actions_to_frame(acts)
    if df.empty:
        return {"policy": name, "tickets": 0, "days": 0, "notional_$m": 0.0, "triggers": {}}
    return {
        "policy": name,
        "tickets": int(len(df)),
        "days": int(df["date"].nunique()),
        "notional_$m": float(df["notional_usd"].sum() / 1e6),
        "triggers": df["trigger"].value_counts().to_dict(),
    }


def _metrics_row(sim, overlay=False):
    m = (sim["metrics_overlay"] if overlay and sim.get("metrics_overlay") else sim["metrics"]).copy()
    if "Turnover" not in m:
        m["Turnover"] = float(sim.get("turnover", 0.0))
    return m


def main():
    print("Loading training prices…")
    raw = load_training_prices()
    print(f"  shape={raw.shape}  {raw.index.min().date()} → {raw.index.max().date()}")

    # ---- Price-jump scan on training (informational; eligibility already screens) ----
    print("Scanning training price jumps (>40%)…")
    train_jump_raw = detect_price_jumps(raw)
    train_clean, _, train_events, train_held = classify_price_jumps(raw)
    train_jump_raw.to_csv(OUT / "price_jumps_train_raw.csv", index=False)
    train_events.to_csv(OUT / "price_jumps_train_events.csv", index=False)
    train_held.to_csv(OUT / "price_jumps_train_held_days_causal.csv", index=False)
    # legacy file name from the flawed indefinite carry-forward gate
    if (OUT / "price_jumps_train_sanitized.csv").exists():
        (OUT / "price_jumps_train_sanitized.csv").unlink()
    print("  training raw jumps:", jump_summary(train_jump_raw))
    print("  training classification:", classification_counts(train_events))

    train = raw.loc["2024-04-29": RULES.cutoff]
    print("Building max-Sharpe portfolio…")
    built = build_portfolio_from_raw_prices(train, exclude_fold=True)
    w = built["weights"]
    checks = check_portfolio_constraints(w)
    print("  competition_ok:", checks["competition_all_ok"], "max|w|=", f"{checks['max_abs_weight_observed']:.2%}")
    print("  gross/net:", f"{checks['gross']:.1%}/{checks['net']:.1%}", "L/S", checks["n_long"], checks["n_short"])

    w_entry = entry_weights_for_nav_cap(w)
    print(
        "  entry after NAV-cap scale: max|w|=",
        f"{w_entry.abs().max():.4%}",
        "gross=",
        f"{w_entry.abs().sum():.2%}",
    )

    port = pd.DataFrame(
        {
            "weight": w,
            "entry_weight_nav_cap": w_entry.reindex(w.index).fillna(0.0),
            "sector": [sector_of(t) for t in w.index],
            "side": np.where(w > 0, "long", "short"),
            "position_$m": w * RULES.aum / 1e6,
            "alpha": built["alpha"].reindex(w.index),
            "mu": built["mu"].reindex(w.index),
        }
    ).sort_values("weight", ascending=False)
    port.to_csv(OUT / "initial_portfolio.csv")
    (OUT / "constraint_checks.json").write_text(json.dumps(checks, indent=2, default=str))
    (OUT / "competition_vs_design.json").write_text(
        json.dumps({"competition_rules": COMPETITION_RULES, "design_choices": DESIGN_CHOICES}, indent=2, default=str)
    )
    (OUT / "rebalance_policy.md").write_text(REBALANCE_POLICY_DOC)

    # Vol baseline at cutoff for risk-growth band
    vol_base = baseline_vols(train[list(w.index)].ffill(), window=63)
    vol_base.to_csv(OUT / "vol_baseline_entry.csv")

    print("Walk-forward: BH / hard-cap / documented / risk-growth / full-monthend…")
    wf_bh = run_walk_forward(raw, rebalance=False)
    wf_cap = run_walk_forward(raw, rebalance=True, hard_cap_only=True)
    from gmc_risk.validate import walk_forward_folds
    from gmc_risk.optimize import build_portfolio_from_raw_prices as build

    def wf_custom(*, documented=False, risk_growth=False, month_end=False, hard_cap_only=False, sanitize=True):
        folds = walk_forward_folds(raw)
        rows, rets_all, actions = [], [], []
        for k, (tr, te, decision) in enumerate(folds):
            try:
                b = build(tr, exclude_fold=False)
            except Exception as e:
                rows.append({"fold": k + 1, "decision": str(decision.date()), "error": str(e)})
                continue
            ww = b["weights"]
            if any(t not in te.columns for t in ww.index):
                rows.append({"fold": k + 1, "decision": str(decision.date()), "error": "missing"})
                continue
            vb = baseline_vols(tr[list(ww.index)].ffill(), window=63)
            sim = simulate_nav(
                ww,
                te[ww.index],
                rebalance=True,
                month_end=month_end,
                hard_cap_only=hard_cap_only,
                documented_policy=documented,
                risk_growth_policy=risk_growth,
                sanitize_jumps=sanitize,
                vol_baseline=vb,
            )
            m = sim["metrics"]
            rows.append({"fold": k + 1, "decision": str(decision.date()), **m, "turnover": sim["turnover"]})
            rets_all.append(sim["nav"].pct_change().dropna())
            actions.extend(sim["actions"])
        detail = pd.DataFrame(rows)
        if rets_all:
            rr = pd.concat(rets_all)
            overall = {
                "Arithmetic Sharpe": float(
                    (rr.mean() * 252 - RULES.risk_free_annual) / (rr.std() * np.sqrt(252))
                ),
                "Ann return": float(rr.mean() * 252),
                "Ann vol": float(rr.std() * np.sqrt(252)),
                "Selection score (mean-2var)": float(rr.mean() * 252 - 2 * rr.var() * 252),
                "N returns": int(len(rr)),
            }
        else:
            overall = {}
        return {"folds": detail, "overall": overall, "actions": actions}

    wf_doc = wf_custom(documented=True, month_end=False)
    wf_rg = wf_custom(risk_growth=True, month_end=False)
    wf_full = wf_custom(documented=False, month_end=True, hard_cap_only=False)

    for name, wf in [
        ("bh", wf_bh),
        ("hardcap", wf_cap),
        ("documented", wf_doc),
        ("riskgrowth", wf_rg),
        ("full", wf_full),
    ]:
        wf["folds"].to_csv(OUT / f"walkforward_folds_{name}.csv", index=False)
        (OUT / f"walkforward_overall_{name}.json").write_text(json.dumps(wf["overall"], indent=2))
        print(f"  {name}:", wf["overall"])

    # Training regimes
    _, r_train, _ = prepare_window(train, exclude_fold=True)
    _, r_hist, _ = prepare_window(raw.loc["2021-01-01": RULES.cutoff], exclude_fold=True)
    feat_hist = rolling_market_features(r_hist)
    regimes_hist = classify_regimes(feat_hist)
    regimes_hist.to_csv(OUT / "regimes_train.csv")
    last_regime = int(regimes_hist.iloc[-1])
    print("  regime at cutoff:", last_regime, REGIME_LABELS.get(last_regime), regime_policy(last_regime)["label"])

    mkt_train = r_train.mean(axis=1)
    beta0 = portfolio_beta(w, r_train, mkt_train, lookback=126)
    overlay = apply_regime_to_book(
        w, last_regime, mode="overlay", beta=beta0, asset_returns=r_train, market_returns=mkt_train
    )
    stocks_only = apply_regime_to_book(w, last_regime, mode="stocks_only")
    (OUT / "regime_action_at_entry.json").write_text(
        json.dumps(
            {
                "regime": last_regime,
                "label": REGIME_LABELS.get(last_regime),
                "policy": overlay["policy"],
                "beta_used": overlay["beta_used"],
                "hedge_weight_overlay": overlay["hedge_weight"],
                "assumption": overlay["assumption"],
                "stocks_only_gross": float(stocks_only["stock_weights"].abs().sum()),
                "stocks_only_net": float(stocks_only["stock_weights"].sum()),
                "weight_convention": "current NAV; entry pre-scaled for post-cost 5% cap",
                "preferred_regime_rule": (
                    "risk-gate: derisk stocks-only on hard breach (util>=100%) "
                    "or high_vol_risk_off with util>=80%; exit when util<60%"
                ),
            },
            indent=2,
            default=str,
        )
    )
    stocks_only["stock_weights"].to_csv(OUT / "entry_weights_regime_scaled.csv")

    # Daily risk report on sanitized training prices where available
    train_for_report = train_clean.reindex(train.index).ffill()
    rep = daily_risk_report(
        pd.Timestamp(RULES.cutoff), w, train_for_report, regime_id=last_regime, var_method="ewma"
    )
    (OUT / "sample_daily_report.txt").write_text(format_report_text(rep))
    rep["component_risk"].to_csv(OUT / "component_risk.csv")
    rep["stress"].to_csv(OUT / "stress_scenarios.csv", index=False)
    print(format_report_text(rep))

    # OOS prices
    tickers = list(w.index) + ["^SPGSCI", "URTH", "BNDW"]
    print("OOS download…")
    oos = download_oos_prices(tickers, start="2026-05-01", end="2026-12-12", cache_path=ROOT / "data/oos/oos_prices.csv")
    oos_p_raw = oos[list(w.index)].dropna(how="any")
    print(f"  OOS days={len(oos_p_raw)} {oos_p_raw.index.min().date()}→{oos_p_raw.index.max().date()}")

    # Jump gate on OOS book prices
    oos_jumps_raw = detect_price_jumps(oos_p_raw)
    oos_p, oos_causal, oos_events, oos_held = classify_price_jumps(oos_p_raw)
    oos_jumps_raw.to_csv(OUT / "price_jumps_oos_raw.csv", index=False)
    oos_events.to_csv(OUT / "price_jumps_oos_events.csv", index=False)
    oos_events.to_csv(OUT / "price_jumps_oos.csv", index=False)
    oos_held.to_csv(OUT / "price_jumps_oos_held_days_causal.csv", index=False)
    print("  OOS jump flags:", jump_summary(oos_jumps_raw), classification_counts(oos_events))
    (OUT / "price_jumps_summary.json").write_text(
        json.dumps(
            {
                "threshold": RULES.max_abs_daily_return,
                "handling": "confirmation_window_then_classify",
                "confirmation_window_closes": CONFIRM_WINDOW,
                "revert_fraction_bad_print": REVERT_FRACTION,
                "why": (
                    "Flag |1d move|>40% and hold the pre-jump price for the next 3 closes only. "
                    "If any close in the window gives back more than half the jump -> bad print: "
                    "replace only those prints. Otherwise -> confirmed level shift: accept the raw "
                    "prices from the jump day onward and keep the event logged for review. "
                    "Confirmed jump-day returns stay in VaR because they are realised moves."
                ),
                "training_raw": jump_summary(train_jump_raw),
                "training_classification": classification_counts(train_events),
                "training_events": train_events.assign(date=train_events["date"].astype(str)).to_dict("records"),
                "oos_raw": jump_summary(oos_jumps_raw),
                "oos_classification": classification_counts(oos_events),
                "oos_events": oos_events.assign(date=oos_events["date"].astype(str)).to_dict("records"),
                "reviewed_equals_raw_training": bool(train_clean.equals(raw.astype(float))),
                "reviewed_equals_raw_oos": bool(oos_p.equals(oos_p_raw.astype(float))),
            },
            indent=2,
            default=str,
        )
    )

    univ_cache = ROOT / "data/oos/oos_universe_prices.csv"
    if univ_cache.exists():
        univ = pd.read_csv(univ_cache, index_col=0, parse_dates=True)
    else:
        univ = download_oos_prices(
            sorted(set(raw.columns) | set(w.index)),
            start="2026-05-01",
            end="2026-12-12",
            cache_path=univ_cache,
        )
    common = [c for c in raw.columns if c in univ.columns]
    oos_univ = univ[common].ffill().dropna(how="all")
    r_oos_univ = returns_from_prices(oos_univ).fillna(0.0)
    r_train_univ = returns_from_prices(raw[common].ffill()).fillna(0.0)
    regimes_all = build_causal_regimes(r_train_univ.loc[: RULES.cutoff], r_oos_univ)
    regimes_oos = regimes_all.reindex(oos_p.index).ffill()
    regimes_oos.to_csv(OUT / "regimes_oos.csv")
    if regimes_oos.notna().any():
        vc = regimes_oos.astype(int).value_counts().sort_index()
        switches = int((regimes_oos.astype(float).diff().fillna(0) != 0).sum())
        timeline = {
            "counts": {int(k): int(v) for k, v in vc.items()},
            "labels": {int(k): REGIME_LABELS.get(int(k), str(k)) for k in vc.index},
            "n_switches": switches,
            "first": int(regimes_oos.dropna().iloc[0]),
            "last": int(regimes_oos.dropna().iloc[-1]),
            "segments": [],
        }
        cur = int(regimes_oos.dropna().iloc[0])
        start = regimes_oos.dropna().index[0]
        prev_i = start
        for dt, val in regimes_oos.dropna().astype(int).items():
            if int(val) != cur:
                timeline["segments"].append(
                    {
                        "regime": cur,
                        "label": REGIME_LABELS.get(cur),
                        "start": str(start.date()),
                        "end": str(prev_i.date()),
                    }
                )
                cur = int(val)
                start = dt
            prev_i = dt
        timeline["segments"].append(
            {"regime": cur, "label": REGIME_LABELS.get(cur), "start": str(start.date()), "end": str(prev_i.date())}
        )
        (OUT / "regime_oos_timeline.json").write_text(json.dumps(timeline, indent=2))
        print("  OOS regime counts:", timeline["counts"], "switches:", switches)

    urth = oos["URTH"].reindex(oos_p.index).ffill()

    print("OOS simulations (reviewed prices after confirmation-window jump gate)…")
    # Primary sims use reviewed prices (confirmed shifts kept, bad prints replaced)
    sim_bh = simulate_nav(w, oos_p, rebalance=False, sanitize_jumps=False)  # already sanitized panel
    sim_cap = simulate_nav(w, oos_p, rebalance=True, hard_cap_only=True, month_end=False)
    sim_doc = simulate_nav(w, oos_p, rebalance=True, documented_policy=True, month_end=False)
    sim_rg = simulate_nav(
        w,
        oos_p,
        rebalance=True,
        risk_growth_policy=True,
        month_end=False,
        vol_baseline=vol_base,
    )
    sim_full = simulate_nav(w, oos_p, rebalance=True, hard_cap_only=False, documented_policy=False, month_end=True)

    # Legacy regime: scale on every switch
    sim_reg = simulate_nav(
        w,
        oos_p,
        rebalance=True,
        documented_policy=True,
        month_end=False,
        regime_ids=regimes_oos,
        base_weights=w,
        market_prices=urth,
        overlay=False,
        regime_risk_gate=False,
    )
    sim_reg_ov = simulate_nav(
        w,
        oos_p,
        rebalance=True,
        documented_policy=True,
        month_end=False,
        regime_ids=regimes_oos,
        base_weights=w,
        market_prices=urth,
        overlay=True,
        regime_risk_gate=False,
    )
    # Preferred: risk-gated regime, stocks-only, hard-cap + risk-growth safety
    sim_reg_gate = simulate_nav(
        w,
        oos_p,
        rebalance=True,
        risk_growth_policy=True,
        month_end=False,
        regime_ids=regimes_oos,
        base_weights=w,
        market_prices=urth,
        overlay=False,
        regime_risk_gate=True,
        vol_baseline=vol_base,
    )

    # Unsanitized hard-cap for jump impact comparison
    sim_cap_raw = simulate_nav(w, oos_p_raw, rebalance=True, hard_cap_only=True, month_end=False, sanitize_jumps=False)
    sim_bh_raw = simulate_nav(w, oos_p_raw, rebalance=False, sanitize_jumps=False)
    # Real-time (causal) marks: flagged prices held at pre-jump level during the 3-close window
    sim_bh_causal = simulate_nav(w, oos_causal, rebalance=False)
    sim_cap_causal = simulate_nav(w, oos_causal, rebalance=True, hard_cap_only=True, month_end=False)

    fx = fund_x_nav(oos.reindex(oos_p.index))
    score = pd.DataFrame(
        {
            "BH": _metrics_row(sim_bh),
            "HardCapRB": _metrics_row(sim_cap),
            "RiskGrowthRB": _metrics_row(sim_rg),
            "DocumentedRB": _metrics_row(sim_doc),
            "FullMonthEndRB": _metrics_row(sim_full),
            "RegimeDynamic": _metrics_row(sim_reg),
            "RegimeDynamic+Overlay": _metrics_row(sim_reg_ov, overlay=True),
            "RegimeRiskGate": _metrics_row(sim_reg_gate),
            "FundX": {**nav_metrics(fx / 100.0), "Turnover": 0.0},
            "BH_raw_prices": _metrics_row(sim_bh_raw),
            "HardCapRB_raw_prices": _metrics_row(sim_cap_raw),
            "BH_causal_window_marks": _metrics_row(sim_bh_causal),
            "HardCapRB_causal_window_marks": _metrics_row(sim_cap_causal),
        }
    ).T
    score.to_csv(OUT / "oos_scorecard.csv")
    print(score)

    actions_to_frame(sim_full["actions"]).to_csv(OUT / "oos_rebalance_actions_full.csv", index=False)
    actions_to_frame(sim_cap["actions"]).to_csv(OUT / "oos_rebalance_actions_hardcap.csv", index=False)
    actions_to_frame(sim_doc["actions"]).to_csv(OUT / "oos_rebalance_actions_documented.csv", index=False)
    actions_to_frame(sim_rg["actions"]).to_csv(OUT / "oos_rebalance_actions_riskgrowth.csv", index=False)
    actions_to_frame(sim_reg["actions"]).to_csv(OUT / "oos_rebalance_actions_regime.csv", index=False)
    actions_to_frame(sim_reg_gate["actions"]).to_csv(OUT / "oos_rebalance_actions_regime_gate.csv", index=False)

    act_sum = [
        _act_summary(sim_cap["actions"], "HardCapRB"),
        _act_summary(sim_rg["actions"], "RiskGrowthRB"),
        _act_summary(sim_doc["actions"], "DocumentedRB"),
        _act_summary(sim_full["actions"], "FullMonthEndRB"),
        _act_summary(sim_reg["actions"], "RegimeDynamic"),
        _act_summary(sim_reg_gate["actions"], "RegimeRiskGate"),
    ]
    (OUT / "oos_rebalance_action_summary.json").write_text(json.dumps(act_sum, indent=2, default=str))

    # Regime gate path
    gate_df = pd.DataFrame(
        {
            "regime": sim_reg_gate["regimes"],
            "max_risk_util": sim_reg_gate["risk_util"],
            "derisk_active": sim_reg_gate["regime_gate"],
        }
    )
    gate_df.to_csv(OUT / "oos_regime_gate_path.csv")
    (OUT / "oos_regime_gate_summary.json").write_text(
        json.dumps(
            {
                "days_derisk_active": int(sim_reg_gate["regime_gate"].fillna(False).sum()),
                "n_days": int(len(sim_reg_gate["regime_gate"])),
                "mean_util": float(sim_reg_gate["risk_util"].mean()),
                "max_util": float(sim_reg_gate["risk_util"].max()),
                "enter_threshold": 0.80,
                "hard_breach_threshold": 1.0,
                "exit_threshold": 0.60,
                "mode": "stocks_only_on_hard_breach_or_risk_off_warn",
            },
            indent=2,
        )
    )

    hedge_df = pd.DataFrame(
        {
            "regime": sim_reg_ov["regimes"],
            "beta": sim_reg_ov["betas"],
            "hedge_weight": sim_reg_ov["hedge_weights"],
        }
    )
    hedge_df.to_csv(OUT / "oos_hedge_path.csv")
    (OUT / "oos_hedge_summary.json").write_text(
        json.dumps(
            {
                "mean_beta": float(np.nanmean(sim_reg_ov["betas"])),
                "mean_abs_hedge": float(sim_reg_ov["hedge_weights"].abs().mean()),
                "min_hedge": float(sim_reg_ov["hedge_weights"].min()),
                "max_hedge": float(sim_reg_ov["hedge_weights"].max()),
                "assumption": overlay["assumption"],
            },
            indent=2,
        )
    )

    pd.DataFrame(
        {
            "BH": sim_bh["nav"],
            "HardCapRB": sim_cap["nav"],
            "RiskGrowthRB": sim_rg["nav"],
            "DocumentedRB": sim_doc["nav"],
            "FullMonthEndRB": sim_full["nav"],
            "RegimeDynamic": sim_reg["nav"],
            "RegimeDynamicOverlay": sim_reg_ov["nav_overlay"]
            if sim_reg_ov["nav_overlay"] is not None
            else sim_reg_ov["nav"],
            "RegimeRiskGate": sim_reg_gate["nav"],
            "BH_raw": sim_bh_raw["nav"],
            "HardCapRB_raw": sim_cap_raw["nav"],
            "BH_causal": sim_bh_causal["nav"],
            "HardCapRB_causal": sim_cap_causal["nav"],
            "FundX": fx / 100.0,
        }
    ).to_csv(OUT / "oos_nav.csv")

    # Jump impact on VaR / attribution
    growth_clean = oos_p.iloc[-1] / oos_p.iloc[0] - 1
    growth_raw = oos_p_raw.iloc[-1] / oos_p_raw.iloc[0] - 1
    attr = pd.DataFrame(
        {
            "weight": w,
            "asset_return_sanitized": growth_clean.reindex(w.index),
            "asset_return_raw": growth_raw.reindex(w.index),
            "pnl_$m_sanitized": w * growth_clean.reindex(w.index) * 500,
            "pnl_$m_raw": w * growth_raw.reindex(w.index) * 500,
        }
    ).sort_values("pnl_$m_sanitized")
    attr.to_csv(OUT / "oos_attribution_bh.csv")

    print("VaR backtests…")
    port_train = r_train.reindex(columns=w.index).fillna(0.0) @ w
    bt_train = compare_var_backtests(port_train)
    bt_train.to_csv(OUT / "var_backtest_train.csv")
    port_oos = sim_cap["nav"].pct_change().dropna()
    bt_oos = compare_var_backtests(port_oos)
    bt_oos.to_csv(OUT / "var_backtest_oos.csv")
    port_oos_raw = sim_cap_raw["nav"].pct_change().dropna()
    bt_oos_raw = compare_var_backtests(port_oos_raw)
    bt_oos_raw.to_csv(OUT / "var_backtest_oos_raw_prices.csv")
    bt_oos_causal = compare_var_backtests(sim_cap_causal["nav"].pct_change().dropna())
    bt_oos_causal.to_csv(OUT / "var_backtest_oos_causal_window_marks.csv")
    print("  train:\n", bt_train)
    print("  oos (sanitized):\n", bt_oos)
    print("  oos (raw):\n", bt_oos_raw)

    (OUT / "price_jump_var_impact.json").write_text(
        json.dumps(
            {
                "hardcap_sharpe_sanitized": float(sim_cap["metrics"]["Arithmetic Sharpe"]),
                "hardcap_sharpe_raw": float(sim_cap_raw["metrics"]["Arithmetic Sharpe"]),
                "bh_sharpe_sanitized": float(sim_bh["metrics"]["Arithmetic Sharpe"]),
                "bh_sharpe_raw": float(sim_bh_raw["metrics"]["Arithmetic Sharpe"]),
                "bh_return_sanitized": float(sim_bh["metrics"]["Return"]),
                "bh_return_raw": float(sim_bh_raw["metrics"]["Return"]),
                "mrna_pnl_$m_sanitized": float(attr.loc["MRNA", "pnl_$m_sanitized"]) if "MRNA" in attr.index else None,
                "mrna_pnl_$m_raw": float(attr.loc["MRNA", "pnl_$m_raw"]) if "MRNA" in attr.index else None,
                "bh_return_causal_window_marks": float(sim_bh_causal["metrics"]["Return"]),
                "bh_sharpe_causal_window_marks": float(sim_bh_causal["metrics"]["Arithmetic Sharpe"]),
                "hardcap_sharpe_causal_window_marks": float(sim_cap_causal["metrics"]["Arithmetic Sharpe"]),
                "note": (
                    "sanitized = reviewed prices after the confirmation-window gate; raw = vendor prices; "
                    "causal = real-time marks with flagged prices held during the 3-close window"
                ),
            },
            indent=2,
        )
    )

    # Charts
    fig, ax = plt.subplots(figsize=(12, 6))
    nav_df = pd.read_csv(OUT / "oos_nav.csv", index_col=0, parse_dates=True)
    plot_cols = [c for c in ["BH", "HardCapRB", "RiskGrowthRB", "DocumentedRB", "RegimeRiskGate", "RegimeDynamic", "FundX"] if c in nav_df.columns]
    (nav_df[plot_cols] / nav_df[plot_cols].iloc[0]).plot(ax=ax)
    ax.set_title("OOS NAV (normalised; reviewed prices after jump gate)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(CHARTS / "oos_nav.png", dpi=140)
    plt.close()

    fig, ax = plt.subplots(figsize=(10, 9))
    s = port["weight"].sort_values()
    ax.barh(s.index, s.values, color=["#b54747" if x < 0 else "#227c9d" for x in s.values])
    ax.axvline(0.05, color="orange", ls="--", label="±5% competition cap")
    ax.axvline(-0.05, color="orange", ls="--")
    ax.axvline(0, color="grey")
    ax.set_title("Initial max-Sharpe weights")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHARTS / "initial_weights.png", dpi=140)
    plt.close()

    fig, ax = plt.subplots(figsize=(10, 4))
    for label, wf in [
        ("BH", wf_bh),
        ("HardCap", wf_cap),
        ("RiskGrowth", wf_rg),
        ("Documented", wf_doc),
        ("FullME", wf_full),
    ]:
        if "Arithmetic Sharpe" in wf["folds"].columns:
            ax.plot(wf["folds"]["fold"], wf["folds"]["Arithmetic Sharpe"], marker="o", label=label)
    ax.axhline(0, color="grey", ls=":")
    ax.set_title("Walk-forward fold Sharpes")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(CHARTS / "walkforward_sharpe.png", dpi=140)
    plt.close()

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(feat_hist.index, feat_hist["mkt_vol"], label="EW mkt vol")
    ax2 = ax.twinx()
    ax2.step(regimes_hist.index, regimes_hist.values, where="post", alpha=0.5, color="C1", label="regime")
    ax.set_title("Training vol & regime (0=risk-on,2=hv-trend,3=risk-off)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(CHARTS / "regimes.png", dpi=140)
    plt.close()

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.step(regimes_oos.index, regimes_oos.values, where="post")
    ax.set_title("OOS regime path (causal, re-evaluated daily)")
    ax.set_yticks([0, 1, 2, 3])
    ax.set_yticklabels([REGIME_LABELS[i] for i in range(4)])
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(CHARTS / "regimes_oos.png", dpi=140)
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 4))
    util = pd.Series(rep["utilisation"])
    colors = [
        "#b54747" if rep["breaches"][k] else ("#e6a817" if rep["warnings"][k] else "#227c9d") for k in util.index
    ]
    ax.bar(util.index, util.values, color=colors)
    ax.axhline(1.0, color="red", ls="--")
    ax.axhline(0.8, color="orange", ls=":")
    ax.set_title("Risk limit utilisation at cutoff")
    fig.tight_layout()
    fig.savefig(CHARTS / "limit_utilisation.png", dpi=140)
    plt.close()

    # Jump impact chart
    fig, ax = plt.subplots(figsize=(12, 4))
    (sim_bh["nav"] / sim_bh["nav"].iloc[0]).plot(ax=ax, label="BH reviewed (jump gate)")
    (sim_bh_raw["nav"] / sim_bh_raw["nav"].iloc[0]).plot(ax=ax, label="BH raw", alpha=0.7, ls="--")
    (sim_bh_causal["nav"] / sim_bh_causal["nav"].iloc[0]).plot(ax=ax, label="BH real-time window marks", alpha=0.7, ls=":")
    (sim_cap["nav"] / sim_cap["nav"].iloc[0]).plot(ax=ax, label="HardCap reviewed (jump gate)")
    (sim_cap_raw["nav"] / sim_cap_raw["nav"].iloc[0]).plot(ax=ax, label="HardCap raw", alpha=0.7, ls="--")
    ax.set_title("Price-jump gate impact on OOS NAV")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(CHARTS / "price_jump_impact.png", dpi=140)
    plt.close()

    # Regime gate chart
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(sim_reg_gate["risk_util"].index, sim_reg_gate["risk_util"].values, label="max risk util")
    ax.axhline(0.80, color="orange", ls="--", label="enter 80%")
    ax.axhline(0.60, color="green", ls=":", label="exit 60%")
    ax.fill_between(
        sim_reg_gate["regime_gate"].index,
        0,
        1,
        where=sim_reg_gate["regime_gate"].fillna(False).values,
        alpha=0.15,
        color="red",
        transform=ax.get_xaxis_transform(),
        label="derisk active",
    )
    ax.set_title("Regime risk-gate utilisation (OOS)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(CHARTS / "regime_risk_gate.png", dpi=140)
    plt.close()

    for name in STALE:
        p = OUT / name
        if p.exists():
            p.unlink()
            print("  removed stale", name)

    print("Done →", OUT)


if __name__ == "__main__":
    main()
