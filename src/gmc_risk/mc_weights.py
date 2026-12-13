"""Replay simulate_nav's accounting and decisions while recording daily weights.

Why this exists
---------------
simulate_nav returns NAV, tickets and turnover but not the daily weight path,
so cap-compliance statistics (days with any |w| > 5% of current NAV, before and
after the day's trades) cannot be read off its output. This module mirrors the
simulate_nav loop for the policies used in the Monte Carlo (BH, HardCapRB,
RiskGrowthRB, DocumentedRB, FullMonthEndRB, RegimeRiskGate) and records, for
every day:

* pre_max_abs  - max |w| vs current NAV after marking to market and before trades
* post_max_abs - max |w| vs current NAV after the day's rebalance (post-cost NAV)
* regime / gate - simulated regime id and de-risk flag (regime policy only)

It also returns the NAV path, which tests compare with simulate_nav to prove the
replay is exact.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .hedge import apply_regime_to_book
from .monitor import DEFAULT_LIMITS, risk_utilisation
from .rebalance import (
    RebalanceTrigger,
    baseline_vols,
    detect_triggers,
    entry_weights_for_nav_cap,
    plan_rebalance,
    trailing_vols,
)
from .rules import RULES

MC_POLICIES = ["BH", "HardCapRB", "RiskGrowthRB", "DocumentedRB", "FullMonthEndRB", "RegimeRiskGate"]


def policy_flags(name: str) -> dict:
    """Policy flags exactly as used by scripts/run_pipeline.py for the OOS scorecard."""
    if name == "BH":
        return dict(rebalance=False, month_end=False)
    if name == "HardCapRB":
        return dict(rebalance=True, hard_cap_only=True, month_end=False)
    if name == "RiskGrowthRB":
        return dict(rebalance=True, risk_growth_policy=True, month_end=False)
    if name == "DocumentedRB":
        return dict(rebalance=True, documented_policy=True, month_end=False)
    if name == "FullMonthEndRB":
        return dict(rebalance=True, month_end=True)
    if name == "RegimeRiskGate":
        # pipeline: risk_growth_policy=True + regime_ids + regime_risk_gate=True
        return dict(
            rebalance=True,
            risk_growth_policy=True,
            month_end=False,
            regime=True,
            regime_risk_gate=True,
        )
    raise ValueError(f"unknown policy {name}")


def replay_nav_with_weights(
    target_weights: pd.Series,
    prices: pd.DataFrame,
    policy: str,
    *,
    vol_baseline: pd.Series | None = None,
    regime_ids: pd.Series | None = None,
    base_weights: pd.Series | None = None,
    apply_entry_cap_scale: bool = True,
    vol_ratio: float = 1.10,
    regime_util_enter: float = 0.80,
    regime_util_exit: float = 0.60,
) -> dict:
    flags = policy_flags(policy)
    rebalance = flags.get("rebalance", True)
    month_end = flags.get("month_end", True)
    hard_cap_only = flags.get("hard_cap_only", False)
    documented_policy = flags.get("documented_policy", False)
    risk_growth_policy = flags.get("risk_growth_policy", False)
    use_regime = bool(flags.get("regime", False))
    regime_risk_gate = bool(flags.get("regime_risk_gate", False))
    if use_regime and regime_ids is None:
        raise ValueError("regime policy needs regime_ids")

    names = [t for t in target_weights.index if t in prices.columns]
    w0 = target_weights.reindex(names).astype(float)
    if apply_entry_cap_scale:
        w0 = entry_weights_for_nav_cap(w0).reindex(names).fillna(0.0)
        w0 = w0[w0.abs() > 1e-12]
        names = list(w0.index)

    px = prices[names].astype(float)
    if px.isna().any().any():
        px = px.ffill()
        if px.isna().any().any():
            raise ValueError("Missing prices")

    base = (base_weights if base_weights is not None else target_weights).astype(float)
    base = base.reindex(px.columns).fillna(0.0)

    strategic = w0.reindex(px.columns).fillna(0.0)

    if vol_baseline is None:
        vol_baseline = baseline_vols(px, window=63)
    else:
        vol_baseline = vol_baseline.reindex(px.columns)

    nav0 = 1.0
    units = (w0.reindex(px.columns).fillna(0.0) * nav0) / px.iloc[0]
    cash = nav0 - float((units * px.iloc[0]).sum())
    traded0 = float(w0.abs().sum()) * nav0
    cash -= traded0 * (RULES.entry_cost_bps / 10000.0)

    dates = px.index
    nav_path = []
    actions_all = []
    turnover = 0.0
    prev_regime = None
    derisk_active = False
    asset_rets = px.pct_change(fill_method=None)

    pre_max, post_max, regime_path, gate_path = [], [], [], []
    gross_path = []

    for i, dt in enumerate(dates):
        expo = units * px.loc[dt]
        if i > 0:
            short_exp = float((-expo.clip(upper=0)).sum())
            cash -= short_exp * RULES.short_borrow_annual / RULES.trading_days

        nav = cash + float(expo.sum())
        nav_path.append(nav)

        regime_today = None
        if use_regime:
            if dt in regime_ids.index and pd.notna(regime_ids.loc[dt]):
                regime_today = int(regime_ids.loc[dt])
            else:
                hist = regime_ids.loc[:dt].dropna()
                if len(hist):
                    regime_today = int(hist.iloc[-1])
        regime_path.append(regime_today)
        regime_changed = (
            regime_today is not None and prev_regime is not None and regime_today != prev_regime
        )

        max_util = 0.0
        if i >= 1 and nav > 0:
            past_r = asset_rets.iloc[1:i]
            cur_w_util = expo / nav if nav > 0 else strategic
            if len(past_r) >= 40:
                ru = risk_utilisation(cur_w_util, past_r, limits=DEFAULT_LIMITS, var_method="ewma")
                max_util = float(ru["max_util"])

        regime_scale_change = False
        if regime_today is not None and use_regime:
            if regime_risk_gate:
                hard_breach = max_util >= 1.0
                soft_risk_off = max_util >= regime_util_enter and regime_today == 3
                if derisk_active:
                    if max_util < regime_util_exit:
                        derisk_active = False
                else:
                    if hard_breach or soft_risk_off:
                        derisk_active = True
                gate_path.append(derisk_active)
                if derisk_active:
                    scaled = apply_regime_to_book(base, regime_today, mode="stocks_only")["stock_weights"]
                    new_strategic = scaled.reindex(px.columns).fillna(0.0)
                    new_strategic = new_strategic.clip(-RULES.max_abs_weight, RULES.max_abs_weight)
                else:
                    new_strategic = base.reindex(px.columns).fillna(0.0)
                    if apply_entry_cap_scale:
                        new_strategic = entry_weights_for_nav_cap(new_strategic).reindex(px.columns).fillna(0.0)
                if i > 0 and (new_strategic - strategic).abs().sum() > 1e-4:
                    regime_scale_change = True
                strategic = new_strategic
            else:
                gate_path.append(False)
                if prev_regime is None or regime_changed:
                    scaled = apply_regime_to_book(base, regime_today, mode="stocks_only")["stock_weights"]
                    strategic = scaled.reindex(px.columns).fillna(0.0)
                    if prev_regime is None and apply_entry_cap_scale:
                        strategic = entry_weights_for_nav_cap(strategic).reindex(px.columns).fillna(0.0)
                    else:
                        strategic = strategic.clip(-RULES.max_abs_weight, RULES.max_abs_weight)
                    if regime_changed:
                        regime_scale_change = True
        else:
            gate_path.append(False)

        # weights vs current NAV before any trade today
        w_pre = (expo / nav) if nav > 0 else expo * 0.0
        pre_max.append(float(w_pre.abs().max()))
        gross_path.append(float(w_pre.abs().sum()))

        if not rebalance or i == len(dates) - 1 or i == 0:
            post_max.append(pre_max[-1])
            if regime_today is not None:
                prev_regime = regime_today
            continue
        if nav <= 0:
            post_max.append(pre_max[-1])
            if regime_today is not None:
                prev_regime = regime_today
            continue

        cur_w = expo / nav
        tgt = strategic.reindex(cur_w.index).fillna(0.0)
        for t in strategic.index:
            if t not in cur_w.index and t in px.columns:
                cur_w.loc[t] = 0.0
                units.loc[t] = 0.0

        is_me = bool(month_end) and (dates[i].month != dates[i + 1].month)
        tv = trailing_vols(px, dt, window=21) if risk_growth_policy else None
        triggers = detect_triggers(
            cur_w,
            tgt,
            scheduled=is_me,
            regime_scale_change=regime_scale_change,
            use_risk_growth=risk_growth_policy,
            trailing_vol=tv,
            baseline_vol=vol_baseline if risk_growth_policy else None,
            vol_ratio=vol_ratio,
        )

        if hard_cap_only:
            triggers = [t for t in triggers if t == RebalanceTrigger.HARD_CAP]
        elif risk_growth_policy:
            allowed = {
                RebalanceTrigger.HARD_CAP,
                RebalanceTrigger.RISK_GROWTH,
                RebalanceTrigger.GROSS_OVER,
                RebalanceTrigger.SECTOR_CAP,
                RebalanceTrigger.REGIME,
            }
            if month_end:
                allowed.add(RebalanceTrigger.SCHEDULED)
            triggers = [t for t in triggers if t in allowed]
        elif documented_policy:
            allowed = {
                RebalanceTrigger.HARD_CAP,
                RebalanceTrigger.DRIFT_BAND,
                RebalanceTrigger.GROSS_OVER,
                RebalanceTrigger.SECTOR_CAP,
                RebalanceTrigger.REGIME,
            }
            if month_end:
                allowed.add(RebalanceTrigger.SCHEDULED)
            triggers = [t for t in triggers if t in allowed]
        else:
            triggers = [
                t
                for t in triggers
                if t in (RebalanceTrigger.HARD_CAP, RebalanceTrigger.SCHEDULED, RebalanceTrigger.REGIME)
            ]

        traded_today = False
        if triggers:
            dec = plan_rebalance(
                dt,
                cur_w,
                tgt,
                triggers=triggers,
                aum=nav * RULES.aum,
                trailing_vol=tv,
                baseline_vol=vol_baseline if risk_growth_policy else None,
                vol_ratio=vol_ratio,
            )
            if dec.actions:
                new_w = dec.weights_after.reindex(
                    [t for t in dec.weights_after.index if t in px.columns]
                ).fillna(0.0)
                desired_expo = new_w * nav
                new_units = desired_expo / px.loc[dt, new_w.index]
                old_expo = units.reindex(new_units.index).fillna(0.0) * px.loc[dt, new_units.index]
                traded = float((desired_expo - old_expo).abs().sum())
                dropped = [t for t in units.index if t not in new_units.index]
                if dropped:
                    traded += float((units.reindex(dropped).fillna(0.0) * px.loc[dt, dropped]).abs().sum())
                cash = nav - float(desired_expo.sum())
                cash -= traded * (RULES.rebalance_cost_bps / 10000.0)
                units = new_units
                turnover += traded / max(nav, 1e-12)
                actions_all.extend(dec.actions)
                traded_today = True

        if traded_today:
            expo_after = units.reindex(px.columns).fillna(0.0) * px.loc[dt]
            nav_after = cash + float(expo_after.sum())
            post_max.append(float((expo_after / nav_after).abs().max()) if nav_after > 0 else float("nan"))
        else:
            post_max.append(pre_max[-1])

        if regime_today is not None:
            prev_regime = regime_today

    nav_s = pd.Series(nav_path, index=dates, name="nav")
    expo_end = units * px.iloc[-1]
    nav_end = cash + float(expo_end.sum())
    exit_cost = float(expo_end.abs().sum()) * (RULES.exit_cost_bps / 10000.0)
    nav_s.iloc[-1] = nav_end - exit_cost

    diag = pd.DataFrame(
        {
            "pre_max_abs": pre_max,
            "post_max_abs": post_max,
            "pre_gross": gross_path,
            "regime": regime_path,
            "gate": gate_path,
        },
        index=dates,
    )
    return {
        "nav": nav_s,
        "actions": actions_all,
        "turnover": turnover,
        "diag": diag,
        "entry_weights": w0,
    }


def breach_stats(diag: pd.DataFrame, tol: float = 1e-5) -> dict:
    """Cap statistics from a diagnostic frame (entry day excluded)."""
    d = diag.iloc[1:]
    cap = RULES.max_abs_weight
    pre = d["pre_max_abs"] > cap + tol
    post = d["post_max_abs"] > cap + tol
    return {
        "cap_hit_days": int(pre.sum()),
        "breach_days_eod": int(post.sum()),
        "any_breach_eod": int(post.any()),
        "max_abs_weight_eod": float(d["post_max_abs"].max()),
        "max_abs_weight_pre": float(d["pre_max_abs"].max()),
        "gate_days": int(pd.Series(d["gate"]).fillna(False).astype(bool).sum()),
    }
