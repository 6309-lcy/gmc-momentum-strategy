"""Clean NAV simulator with optional rebalancing, regime gating, jump sanitisation, and costs."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .hedge import apply_regime_to_book, overlay_hedge_weight, portfolio_beta
from .metrics import nav_metrics
from .monitor import DEFAULT_LIMITS, risk_utilisation
from .price_quality import sanitize_prices
from .rebalance import (
    baseline_vols,
    detect_triggers,
    entry_weights_for_nav_cap,
    plan_rebalance,
    trailing_vols,
    RebalanceTrigger,
)
from .regime import regime_policy
from .rules import RULES


def simulate_nav(
    target_weights: pd.Series,
    prices: pd.DataFrame,
    *,
    rebalance: bool = True,
    month_end: bool = True,
    hard_cap_only: bool = False,
    documented_policy: bool = False,
    risk_growth_policy: bool = False,
    strategic_target: pd.Series | None = None,
    apply_entry_cap_scale: bool = True,
    regime_ids: pd.Series | None = None,
    base_weights: pd.Series | None = None,
    market_prices: pd.Series | None = None,
    overlay: bool = False,
    asset_returns_for_beta: pd.DataFrame | None = None,
    beta_lookback: int = 126,
    regime_risk_gate: bool = False,
    regime_util_enter: float = 0.80,
    regime_util_exit: float = 0.60,
    sanitize_jumps: bool = False,
    jump_threshold: float | None = None,
    vol_baseline: pd.Series | None = None,
    vol_ratio: float = 1.10,
) -> dict:
    """
    Start fully invested on prices.index[0].

    Weight convention: fractions of *current NAV*.
    If `apply_entry_cap_scale`, entry targets are pre-scaled so post-cost day-1
    NAV weights respect the 5% competition cap.

    Policies
    --------
    - rebalance=False: buy-and-hold
    - hard_cap_only=True: only hard-cap trims (default operating policy)
    - documented_policy=True: legacy hard-cap + weight-drift-band + gross + sector
    - risk_growth_policy=True: hard-cap + risk-growth band + gross + sector
    - else (legacy "full"): hard-cap anytime + month-end full reset

    Regime
    ------
    If `regime_ids` is provided and `regime_risk_gate` is False (legacy):
      resize stocks-only book on every regime change.
    If `regime_risk_gate` is True (preferred):
      resize only while risk-limit utilisation is elevated
      (enter ≥ regime_util_enter, exit < regime_util_exit), stocks-only.

    Price jumps
    -----------
    If `sanitize_jumps`, apply the confirmation-window jump gate: |1d ret| >
    threshold is held for the next 3 closes, then classified as a bad print
    (replaced) or a confirmed level shift (raw prices accepted, event logged).
    """
    jump_threshold = RULES.max_abs_daily_return if jump_threshold is None else float(jump_threshold)
    names = [t for t in target_weights.index if t in prices.columns]
    w0 = target_weights.reindex(names).astype(float)
    if apply_entry_cap_scale:
        w0 = entry_weights_for_nav_cap(w0).reindex(names).fillna(0.0)
        w0 = w0[w0.abs() > 1e-12]
        names = list(w0.index)

    px_raw = prices[names].astype(float)
    jump_flags = pd.DataFrame()
    if sanitize_jumps:
        px, jump_flags = sanitize_prices(px_raw, threshold=jump_threshold)
    else:
        px = px_raw.copy()
    if px.isna().any().any():
        px = px.ffill()
        if px.isna().any().any():
            raise ValueError("Missing prices")

    base = (base_weights if base_weights is not None else target_weights).astype(float)
    base = base.reindex(px.columns).fillna(0.0)

    strategic = (strategic_target if strategic_target is not None else w0).reindex(px.columns).fillna(0.0)
    if apply_entry_cap_scale and strategic_target is None and regime_ids is None:
        strategic = w0.reindex(px.columns).fillna(0.0)

    # Vol baseline for risk-growth band: prefer caller; else first 63d of panel
    if vol_baseline is None:
        vol_baseline = baseline_vols(px, window=63)
    else:
        vol_baseline = vol_baseline.reindex(px.columns)

    # Initial allocation
    nav0 = 1.0
    units = (w0.reindex(px.columns).fillna(0.0) * nav0) / px.iloc[0]
    cash = nav0 - float((units * px.iloc[0]).sum())
    traded0 = float(w0.abs().sum()) * nav0
    cash -= traded0 * (RULES.entry_cost_bps / 10000.0)

    dates = px.index
    nav_path = []
    actions_all = []
    turnover = 0.0
    hedge_path = []
    beta_path = []
    regime_path = []
    util_path = []
    gate_path = []
    prev_regime = None
    hedge_w = 0.0
    derisk_active = False

    mkt_rets = None
    if market_prices is not None:
        mkt_rets = market_prices.reindex(dates).ffill().pct_change(fill_method=None)
    asset_rets = px.pct_change(fill_method=None)

    for i, dt in enumerate(dates):
        expo = units * px.loc[dt]
        if i > 0:
            short_exp = float((-expo.clip(upper=0)).sum())
            cash -= short_exp * RULES.short_borrow_annual / RULES.trading_days

        nav = cash + float(expo.sum())
        nav_path.append(nav)

        regime_today = None
        if regime_ids is not None:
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

        # Risk utilisation (past returns only: up to previous day)
        max_util = 0.0
        if i >= 1 and nav > 0:
            past_r = asset_rets.iloc[1:i]
            cur_w_util = expo / nav if nav > 0 else strategic
            if len(past_r) >= 40:
                ru = risk_utilisation(cur_w_util, past_r, limits=DEFAULT_LIMITS, var_method="ewma")
                max_util = float(ru["max_util"])
        util_path.append(max_util)

        # Regime strategic target
        regime_scale_change = False
        if regime_today is not None and regime_ids is not None:
            if regime_risk_gate:
                # Conditional regime action (stocks-only):
                # Enter derisk only when a risk limit is near/at breach AND
                # (hard breach util>=1.0, OR high_vol_risk_off with util>=enter).
                # Exit when util falls below exit threshold.
                # This stops scheduled whole-book scaling on every regime label change.
                hard_breach = max_util >= 1.0
                soft_risk_off = (
                    max_util >= regime_util_enter
                    and regime_today == 3  # high_vol_risk_off
                )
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
                # Fire regime trigger when strategic target moves materially
                if i > 0 and (new_strategic - strategic).abs().sum() > 1e-4:
                    regime_scale_change = True
                strategic = new_strategic
            else:
                gate_path.append(False)
                # Legacy: scale on first day and on every regime change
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

        # Beta / overlay (past returns only)
        beta_today = float("nan")
        if overlay and i >= 1:
            past_asset = asset_rets.iloc[1:i]
            if mkt_rets is not None:
                past_mkt = mkt_rets.iloc[1:i]
            else:
                past_mkt = past_asset.mean(axis=1)
            beta_today = portfolio_beta(base, past_asset, past_mkt, lookback=beta_lookback)
            if regime_today is not None and not np.isnan(beta_today):
                # Overlay only when legacy mode, or when risk-gate is active in risk-off
                allow_overlay = (not regime_risk_gate) or (
                    regime_risk_gate and derisk_active and regime_today == 3
                )
                frac = regime_policy(regime_today)["hedge_beta_fraction"] if allow_overlay else 0.0
                new_h = overlay_hedge_weight(beta_today, frac)
                if abs(new_h - hedge_w) > 1e-6 and nav > 0:
                    cash -= abs(new_h - hedge_w) * nav * (RULES.rebalance_cost_bps / 10000.0)
                    nav = cash + float(expo.sum())
                hedge_w = new_h
            else:
                hedge_w = 0.0
        beta_path.append(beta_today)
        hedge_path.append(hedge_w)

        if not rebalance or i == len(dates) - 1 or i == 0:
            if regime_today is not None:
                prev_regime = regime_today
            continue

        if nav <= 0:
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

        if not triggers:
            if regime_today is not None:
                prev_regime = regime_today
            continue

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
        if not dec.actions:
            if regime_today is not None:
                prev_regime = regime_today
            continue

        new_w = dec.weights_after.reindex([t for t in dec.weights_after.index if t in px.columns]).fillna(0.0)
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

        if regime_today is not None:
            prev_regime = regime_today

    nav_s = pd.Series(nav_path, index=dates, name="nav")
    expo_end = units * px.iloc[-1]
    nav_end = cash + float(expo_end.sum())
    exit_cost = float(expo_end.abs().sum()) * (RULES.exit_cost_bps / 10000.0)
    nav_s = nav_s.copy()
    nav_s.iloc[-1] = nav_end - exit_cost

    nav_overlay = None
    if overlay and market_prices is not None:
        mpx = market_prices.reindex(dates).ffill()
        mret = mpx.pct_change(fill_method=None).fillna(0.0)
        h = pd.Series(hedge_path, index=dates).fillna(0.0)
        overlay_pnl = (h.shift(1).fillna(0.0) * mret * nav_s.shift(1).fillna(nav_s.iloc[0])).cumsum()
        avg_abs_h = float(h.abs().mean()) if len(h) else 0.0
        nav_overlay = nav_s + overlay_pnl - avg_abs_h * (RULES.entry_cost_bps + RULES.exit_cost_bps) / 10000.0

    metrics = nav_metrics(nav_s)
    metrics["Turnover"] = float(turnover)

    return {
        "nav": nav_s,
        "nav_overlay": nav_overlay,
        "metrics": metrics,
        "metrics_overlay": (
            {**nav_metrics(nav_overlay), "Turnover": float(turnover)} if nav_overlay is not None else None
        ),
        "actions": actions_all,
        "turnover": turnover,
        "hedge_weights": pd.Series(hedge_path, index=dates, name="hedge_weight"),
        "betas": pd.Series(beta_path, index=dates, name="beta"),
        "regimes": pd.Series(regime_path, index=dates, name="regime"),
        "risk_util": pd.Series(util_path, index=dates, name="max_risk_util"),
        "regime_gate": pd.Series(gate_path, index=dates, name="derisk_active"),
        "entry_weights": w0,
        "jump_flags": jump_flags,
        "prices_used": px,
    }
