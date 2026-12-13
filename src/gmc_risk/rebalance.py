"""Rebalancing rules and concrete trade actions.

Competition requirement (user 2026-12-12): need rebalancing rules and action.
All thresholds below are design parameters unless noted as competition hard caps.

Weight convention
-----------------
Absolute position limits are measured as |position value| / **current NAV**.
Entry sizing should pre-scale so that after entry costs the day-1 weights still
respect the 5% competition cap (see `entry_weights_for_nav_cap`).

Default operating policy (updated 2026-12-12)
---------------------------------------------
Hard-cap trimming is the default. The old weight-drift band (trade any name
back to its entry target) is kept only as a comparison policy because it
buys laggards and sells winners against the momentum signal. The replacement
**risk-growth band** trims a name only when absolute exposure has grown past
the band *and* trailing volatility has risen vs the entry baseline.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd

from .rules import RULES, check_portfolio_constraints, sector_of


class RebalanceTrigger(str, Enum):
    NONE = "none"
    HARD_CAP = "hard_cap_breach"  # competition: |w| > 5%
    DRIFT_BAND = "drift_band"  # legacy design: |w - target| > band → back to target
    RISK_GROWTH = "risk_growth_band"  # design: |w| grew vs target AND vol rose → trim excess
    GROSS_OVER = "gross_over"  # design: gross > max_gross
    SECTOR_CAP = "sector_cap"  # design: sector gross > cap
    SCHEDULED = "scheduled"  # design: calendar (e.g. month-end)
    REGIME = "regime_scale"  # design: regime-driven gross/net change
    SIGNAL_REFRESH = "signal_refresh"  # design: rebuild targets from new alpha


@dataclass
class TradeAction:
    date: pd.Timestamp
    ticker: str
    side: str  # buy / sell / cover / short
    weight_from: float
    weight_to: float
    delta_weight: float
    notional_usd: float
    reason: str
    trigger: str


@dataclass
class RebalanceDecision:
    date: pd.Timestamp
    triggers: list[str]
    actions: list[TradeAction]
    weights_before: pd.Series
    weights_after: pd.Series
    turnover: float
    cost_usd: float
    notes: str


def entry_weights_for_nav_cap(
    weights: pd.Series,
    cost_bps: float | None = None,
    max_abs: float | None = None,
) -> pd.Series:
    """
    Pre-scale target weights so that after paying entry costs from cash,
    |position|/NAV still respects `max_abs`.
    """
    cost_bps = RULES.entry_cost_bps if cost_bps is None else cost_bps
    max_abs = RULES.max_abs_weight if max_abs is None else max_abs
    w = weights.astype(float).copy()
    g = float(w.abs().sum())
    c = float(cost_bps) / 10000.0
    scale = max(1.0 - g * c, 1e-8)
    adj = (w * scale).clip(lower=-max_abs, upper=max_abs)
    return adj[adj.abs() > 1e-12]


def drifted_weights(
    entry_weights: pd.Series,
    prices: pd.DataFrame,
    asof: pd.Timestamp,
) -> pd.Series:
    """Mark-to-market weights as fraction of starting equity (fixed share counts)."""
    px = prices.loc[:asof, entry_weights.index].ffill()
    if px.empty:
        return entry_weights.copy()
    growth = px.iloc[-1] / px.iloc[0]
    return (entry_weights * growth).astype(float)


def current_nav_factor(entry_weights: pd.Series, prices: pd.DataFrame, asof: pd.Timestamp) -> float:
    px = prices.loc[:asof, entry_weights.index].ffill()
    growth = px.iloc[-1] / px.iloc[0]
    return float((1.0 - entry_weights.sum()) + (entry_weights * growth).sum())


def trailing_vols(prices: pd.DataFrame, asof: pd.Timestamp, window: int = 21) -> pd.Series:
    """Annualised trailing realised vol up to asof (past prices only)."""
    hist = prices.loc[:asof].tail(window + 1)
    if len(hist) < max(5, window // 2):
        return pd.Series(dtype=float)
    rets = hist.pct_change(fill_method=None).iloc[1:]
    return rets.std() * np.sqrt(252)


def baseline_vols(prices: pd.DataFrame, window: int = 63) -> pd.Series:
    """Baseline vols from the last `window` days of a price panel (e.g. at entry)."""
    if len(prices) < max(5, window // 2):
        rets = prices.pct_change(fill_method=None).iloc[1:]
    else:
        rets = prices.tail(window + 1).pct_change(fill_method=None).iloc[1:]
    return rets.std() * np.sqrt(252)


def risk_growth_offenders(
    current_w: pd.Series,
    target_w: pd.Series,
    trailing_vol: pd.Series | None,
    baseline_vol: pd.Series | None,
    rules=RULES,
    vol_ratio: float = 1.10,
) -> list[str]:
    """
    Names whose absolute exposure grew past the band AND whose risk rose.

    Trigger (both required):
      1. |current| > |target| + rebalance_band  (position got larger in absolute terms)
      2. trailing_vol >= vol_ratio * baseline_vol  (risk grew vs entry baseline)

    If baseline vol is missing/zero for a name, condition 2 is treated as True
    whenever condition 1 holds (conservative: still trim grown exposure).
    """
    idx = sorted(set(current_w.index) | set(target_w.index))
    cur = current_w.reindex(idx).fillna(0.0)
    tgt = target_w.reindex(idx).fillna(0.0)
    tv = trailing_vol.reindex(idx) if trailing_vol is not None else pd.Series(dtype=float)
    bv = baseline_vol.reindex(idx) if baseline_vol is not None else pd.Series(dtype=float)
    offenders: list[str] = []
    for t in idx:
        if abs(float(cur[t])) <= abs(float(tgt[t])) + rules.rebalance_band + 1e-12:
            continue
        # Grown absolute exposure — check vol rise
        t_vol = float(tv[t]) if t in tv.index and pd.notna(tv.get(t, np.nan)) else float("nan")
        b_vol = float(bv[t]) if t in bv.index and pd.notna(bv.get(t, np.nan)) else float("nan")
        if not np.isfinite(b_vol) or b_vol < 1e-8:
            offenders.append(t)
            continue
        if np.isfinite(t_vol) and t_vol >= vol_ratio * b_vol - 1e-15:
            offenders.append(t)
    return offenders


def detect_triggers(
    current_w: pd.Series,
    target_w: pd.Series,
    rules=RULES,
    scheduled: bool = False,
    regime_scale_change: bool = False,
    signal_refresh: bool = False,
    *,
    use_risk_growth: bool = False,
    trailing_vol: pd.Series | None = None,
    baseline_vol: pd.Series | None = None,
    vol_ratio: float = 1.10,
) -> list[RebalanceTrigger]:
    triggers: list[RebalanceTrigger] = []
    if (current_w.abs() > rules.hard_cap_trigger + 1e-12).any():
        triggers.append(RebalanceTrigger.HARD_CAP)
    aligned = pd.concat([current_w, target_w], axis=1, keys=["c", "t"]).fillna(0.0)
    if use_risk_growth:
        offenders = risk_growth_offenders(
            current_w, target_w, trailing_vol, baseline_vol, rules=rules, vol_ratio=vol_ratio
        )
        if offenders:
            triggers.append(RebalanceTrigger.RISK_GROWTH)
    else:
        if ((aligned["c"] - aligned["t"]).abs() > rules.rebalance_band).any():
            triggers.append(RebalanceTrigger.DRIFT_BAND)
    if aligned["c"].abs().sum() > rules.max_gross + 1e-12:
        triggers.append(RebalanceTrigger.GROSS_OVER)
    sector_gross: dict[str, float] = {}
    for t, wt in current_w.items():
        s = sector_of(t)
        sector_gross[s] = sector_gross.get(s, 0.0) + abs(float(wt))
    if any(v > rules.sector_gross_cap + 1e-9 for v in sector_gross.values()):
        triggers.append(RebalanceTrigger.SECTOR_CAP)
    if scheduled:
        triggers.append(RebalanceTrigger.SCHEDULED)
    if regime_scale_change:
        triggers.append(RebalanceTrigger.REGIME)
    if signal_refresh:
        triggers.append(RebalanceTrigger.SIGNAL_REFRESH)
    return triggers


def _side(w_from: float, w_to: float) -> str:
    dw = w_to - w_from
    if w_from >= 0 and w_to >= 0:
        return "buy" if dw > 0 else "sell"
    if w_from <= 0 and w_to <= 0:
        return "short" if dw < 0 else "cover"
    if w_from > 0 and w_to < 0:
        return "sell_then_short"
    return "cover_then_buy"


def _trim_sector_cap(weights: pd.Series, rules=RULES) -> tuple[pd.Series, dict[str, str]]:
    """Trim largest absolute contributors in overweight sectors down to the design cap."""
    w = weights.astype(float).copy()
    reasons: dict[str, str] = {}
    for _ in range(8):
        sector_gross: dict[str, float] = {}
        for t, wt in w.items():
            s = sector_of(t)
            sector_gross[s] = sector_gross.get(s, 0.0) + abs(float(wt))
        overweight = {s: g for s, g in sector_gross.items() if g > rules.sector_gross_cap + 1e-9}
        if not overweight:
            break
        for sec, g in overweight.items():
            members = [t for t in w.index if sector_of(t) == sec and abs(w[t]) > 1e-12]
            if not members:
                continue
            excess = g - rules.sector_gross_cap
            ordered = sorted(members, key=lambda t: abs(w[t]), reverse=True)
            remaining_excess = excess
            for t in ordered:
                if remaining_excess <= 1e-12:
                    break
                abs_w = abs(float(w[t]))
                cut = min(abs_w * 0.5, remaining_excess)
                new_abs = abs_w - cut
                w[t] = np.sign(w[t]) * new_abs
                reasons[t] = f"sector_cap trim ({sec} gross>{rules.sector_gross_cap:.0%})"
                remaining_excess -= cut
    return w, reasons


def _apply_gross_scale(weights: pd.Series, target_gross: float, rules=RULES) -> tuple[pd.Series, dict[str, str]]:
    w = weights.astype(float).copy()
    g = float(w.abs().sum())
    reasons: dict[str, str] = {}
    if g <= target_gross + 1e-12 or g < 1e-12:
        return w, reasons
    scale = target_gross / g
    w2 = w * scale
    for t in w2.index:
        if abs(w2[t] - w[t]) > 1e-10:
            reasons[t] = f"gross_over scale to {target_gross:.0%}"
    return w2, reasons


def plan_rebalance(
    date: pd.Timestamp,
    current_w: pd.Series,
    target_w: pd.Series,
    rules=RULES,
    triggers: list[RebalanceTrigger] | None = None,
    aum: float | None = None,
    *,
    trailing_vol: pd.Series | None = None,
    baseline_vol: pd.Series | None = None,
    vol_ratio: float = 1.10,
) -> RebalanceDecision:
    """
    Concrete actions matching the documented policy:

    - HARD_CAP: trim only offenders to ±5%
    - DRIFT_BAND (legacy): trade only names beyond the band back to target
    - RISK_GROWTH: trim only names whose |w| grew past target+band AND vol rose,
      back to |target| (never top up a shrunken name)
    - GROSS_OVER: scale the book toward design gross 100%
    - SECTOR_CAP: trim largest contributors in overweight sectors
    - SCHEDULED / SIGNAL_REFRESH / REGIME: move to the provided target (full book)
    """
    aum = rules.aum if aum is None else aum
    triggers = triggers or detect_triggers(current_w, target_w, rules=rules)
    triggers = [t for t in triggers if t != RebalanceTrigger.NONE]
    if not triggers:
        return RebalanceDecision(
            date=date,
            triggers=["none"],
            actions=[],
            weights_before=current_w.copy(),
            weights_after=current_w.copy(),
            turnover=0.0,
            cost_usd=0.0,
            notes="No rebalance",
        )

    idx = sorted(set(current_w.index) | set(target_w.index))
    cur = current_w.reindex(idx).fillna(0.0)
    tgt = target_w.reindex(idx).fillna(0.0).clip(lower=-rules.max_abs_weight, upper=rules.max_abs_weight)
    new_w = cur.copy()
    ticker_trigger: dict[str, str] = {}
    ticker_reason: dict[str, str] = {}
    notes_parts: list[str] = []

    full_reset = any(
        t in triggers
        for t in (RebalanceTrigger.SCHEDULED, RebalanceTrigger.SIGNAL_REFRESH, RebalanceTrigger.REGIME)
    )

    if full_reset:
        new_w = tgt.copy()
        for t in idx:
            if abs(new_w[t] - cur[t]) > 1e-10:
                ticker_trigger[t] = ",".join(
                    x.value
                    for x in triggers
                    if x in (RebalanceTrigger.SCHEDULED, RebalanceTrigger.SIGNAL_REFRESH, RebalanceTrigger.REGIME)
                )
                ticker_reason[t] = (
                    "Full move to target due to "
                    f"{[x.value for x in triggers if x in (RebalanceTrigger.SCHEDULED, RebalanceTrigger.SIGNAL_REFRESH, RebalanceTrigger.REGIME)]}"
                )
        notes_parts.append(
            "Full target reset: "
            + ", ".join(
                t.value
                for t in triggers
                if t in (RebalanceTrigger.SCHEDULED, RebalanceTrigger.SIGNAL_REFRESH, RebalanceTrigger.REGIME)
            )
        )
    else:
        if RebalanceTrigger.HARD_CAP in triggers:
            for t in idx:
                if abs(new_w[t]) > rules.max_abs_weight + 1e-12:
                    new_w[t] = np.sign(new_w[t]) * rules.max_abs_weight
                    ticker_trigger[t] = RebalanceTrigger.HARD_CAP.value
                    ticker_reason[t] = "Hard-cap trim: cut |w|>5% back to 5% of NAV"
            notes_parts.append("Hard-cap trim on offenders")

        if RebalanceTrigger.RISK_GROWTH in triggers:
            offenders = risk_growth_offenders(
                cur, tgt, trailing_vol, baseline_vol, rules=rules, vol_ratio=vol_ratio
            )
            for t in offenders:
                # Trim excess absolute exposure back to |target|; never increase |w|
                target_abs = abs(float(tgt[t]))
                desired = np.sign(float(cur[t])) * target_abs if abs(float(cur[t])) > 1e-12 else float(tgt[t])
                # If target is 0, trim toward 0
                if target_abs < 1e-12:
                    desired = 0.0
                if abs(desired) > abs(float(cur[t])) + 1e-15:
                    continue  # never top up
                if abs(desired - float(new_w[t])) < 1e-10:
                    continue
                new_w[t] = desired
                if t not in ticker_trigger:
                    ticker_trigger[t] = RebalanceTrigger.RISK_GROWTH.value
                elif RebalanceTrigger.RISK_GROWTH.value not in ticker_trigger[t]:
                    ticker_trigger[t] = ticker_trigger[t] + "," + RebalanceTrigger.RISK_GROWTH.value
                tv = float(trailing_vol[t]) if trailing_vol is not None and t in trailing_vol.index else float("nan")
                bv = float(baseline_vol[t]) if baseline_vol is not None and t in baseline_vol.index else float("nan")
                ticker_reason[t] = (
                    f"Risk-growth band: |w| grew past |target|+{rules.rebalance_band:.0%} "
                    f"and vol rose (trail={tv:.2%} vs base={bv:.2%}) → trim excess to |target|"
                )
            notes_parts.append("Risk-growth band: trim only grown+riskier names")

        if RebalanceTrigger.DRIFT_BAND in triggers:
            for t in idx:
                if abs(cur[t] - tgt[t]) > rules.rebalance_band:
                    new_w[t] = tgt[t]
                    if t not in ticker_trigger:
                        ticker_trigger[t] = RebalanceTrigger.DRIFT_BAND.value
                    else:
                        ticker_trigger[t] = ticker_trigger[t] + "," + RebalanceTrigger.DRIFT_BAND.value
                    ticker_reason[t] = (
                        f"Legacy drift band: |w-target|>{rules.rebalance_band:.0%} → trade name back to target"
                    )
            notes_parts.append("Legacy drift-band: trade only names beyond band")

        if RebalanceTrigger.GROSS_OVER in triggers:
            scaled, reasons = _apply_gross_scale(new_w, target_gross=min(1.0, rules.max_gross), rules=rules)
            if float(scaled.abs().sum()) > rules.max_gross + 1e-12:
                scaled, reasons = _apply_gross_scale(new_w, target_gross=1.0, rules=rules)
            for t, reason in reasons.items():
                new_w[t] = scaled[t]
                ticker_trigger[t] = (
                    ticker_trigger.get(t, RebalanceTrigger.GROSS_OVER.value)
                    if t in ticker_trigger
                    else RebalanceTrigger.GROSS_OVER.value
                )
                if RebalanceTrigger.GROSS_OVER.value not in ticker_trigger[t]:
                    ticker_trigger[t] = ticker_trigger[t] + "," + RebalanceTrigger.GROSS_OVER.value
                ticker_reason[t] = reason
            notes_parts.append("Gross overshoot: scale toward 100% gross")

        if RebalanceTrigger.SECTOR_CAP in triggers:
            trimmed, reasons = _trim_sector_cap(new_w, rules=rules)
            for t, reason in reasons.items():
                new_w[t] = trimmed[t]
                if t in ticker_trigger:
                    if RebalanceTrigger.SECTOR_CAP.value not in ticker_trigger[t]:
                        ticker_trigger[t] = ticker_trigger[t] + "," + RebalanceTrigger.SECTOR_CAP.value
                else:
                    ticker_trigger[t] = RebalanceTrigger.SECTOR_CAP.value
                ticker_reason[t] = reason
            notes_parts.append("Sector cap: trim largest contributors in overweight sectors")

    # Always enforce competition hard cap at the end
    for t in new_w.index:
        if abs(new_w[t]) > rules.max_abs_weight + 1e-12:
            new_w[t] = np.sign(new_w[t]) * rules.max_abs_weight
            ticker_trigger.setdefault(t, RebalanceTrigger.HARD_CAP.value)
            ticker_reason.setdefault(t, "Post-clip to 5% NAV cap")
            if "post-clip" not in ";".join(notes_parts):
                notes_parts.append("post-clip to 5% cap")

    actions: list[TradeAction] = []
    for t in idx:
        dw = float(new_w[t] - cur[t])
        if abs(dw) < 1e-8:
            continue
        if t not in ticker_trigger and abs(dw) < rules.rebalance_band * 0.5:
            new_w[t] = cur[t]
            continue
        trig = ticker_trigger.get(t, ",".join(tr.value for tr in triggers))
        reason = ticker_reason.get(t, "; ".join(notes_parts) or "Rebalance")
        actions.append(
            TradeAction(
                date=date,
                ticker=t,
                side=_side(float(cur[t]), float(new_w[t])),
                weight_from=float(cur[t]),
                weight_to=float(new_w[t]),
                delta_weight=dw,
                notional_usd=abs(dw) * aum,
                reason=reason,
                trigger=trig,
            )
        )

    new_w = new_w[new_w.abs() > 1e-10]
    traded = float((new_w.reindex(idx).fillna(0) - cur).abs().sum())
    cost_usd = traded * aum * (rules.rebalance_cost_bps / 10000.0)

    chk = check_portfolio_constraints(new_w, rules=rules, enforce_design=False)
    if not chk["competition_max_abs_ok"]:
        new_w = new_w.clip(lower=-rules.max_abs_weight, upper=rules.max_abs_weight)
        notes_parts.append("final clip to 5%")

    return RebalanceDecision(
        date=date,
        triggers=[t.value for t in triggers],
        actions=actions,
        weights_before=cur[cur.abs() > 1e-12],
        weights_after=new_w,
        turnover=traded,
        cost_usd=cost_usd,
        notes="; ".join(notes_parts) if notes_parts else "Rebalance",
    )


def actions_to_frame(actions: list[TradeAction]) -> pd.DataFrame:
    if not actions:
        return pd.DataFrame(
            columns=[
                "date",
                "ticker",
                "side",
                "weight_from",
                "weight_to",
                "delta_weight",
                "notional_usd",
                "reason",
                "trigger",
            ]
        )
    return pd.DataFrame([a.__dict__ for a in actions])


REBALANCE_POLICY_DOC = """
# Rebalancing policy (competition + design)

## Weight convention
Position weights are **position value / current NAV**. The competition 5% cap is
enforced on that measure. Entry weights are pre-scaled so that after 10 bps entry
costs the day-1 NAV weights still respect 5% (see `entry_weights_for_nav_cap`).

## Competition hard rule
1. **Hard cap (must act; default operating policy):** If any position's absolute
   weight vs current NAV exceeds **5%**, immediately **trim** that name back to 5%
   (sell longs / cover shorts). Other names untouched.

## Design rules (triggers → actions)
2. **Risk-growth band (preferred drift rule):** Act only when a name's
   **absolute exposure grew** past its target by more than **1 percentage point**
   (`|w| > |target| + 1pp`) **and** its trailing 21-day volatility is at least
   **1.10×** its baseline 63-day volatility at entry. **Action:** trim that name
   only back to `|target|` (cut excess risk). Never top up a name that shrank —
   that old behaviour bought laggards / sold winners against the momentum signal.
3. **Legacy drift band (comparison only):** If any name's weight differs from its
   **target** by more than **1 percentage point**, rebalance that name back to
   target. Kept for scorecard comparison; **not** the default.
4. **Gross overshoot:** If gross exposure (|long|+|short|) exceeds **105%** of NAV,
   **scale** the book toward design gross **100%**.
5. **Sector design cap:** If any sector gross exceeds **35%** (design), **trim the
   largest contributors** in that sector until sector gross ≤ 35%.
6. **Scheduled:** Month-end full rebalance to the latest target weights (optional).
7. **Regime risk-gate (preferred regime rule):** Do **not** resize the whole book
   on every regime label change. Recompute risk-limit utilisation (VaR, ES, vol,
   drawdown). Enter stocks-only regime de-risking only when (a) max utilisation
   ≥ **100%** (hard breach), or (b) the state is **high_vol_risk_off** and max
   utilisation ≥ **80%**. Exit de-risking when max utilisation < **60%**. Prefer
   stocks-only actions (index overlay may be disallowed). The older "scale on
   every regime switch" policy is retained for comparison only.
8. **Signal refresh:** On quarterly alpha rebuild, replace targets and trade to
   the new book.

## Cost model (illustrative design)
- **10 bps** of traded notional on each rebalance fill.
- **2% annual** borrow on short notional, accrued daily.

## Price-jump gate (before risk / rebalance)
1. **Flag** any one-day absolute return above **40%**.
2. **Hold** the flagged price for a confirmation window of the next **3 closes**:
   carry the pre-jump price forward so the flagged level cannot move weights,
   VaR or trade triggers while under review.
3. **Bad print:** if any close in the window gives back more than **half** the
   jump, replace only those bad prints with the pre-jump price and log them.
4. **Confirmed level shift:** otherwise accept the raw prices from the jump day
   onward and keep the event logged for review. The confirmed jump-day return
   stays in VaR windows because it is a realised move (check corporate actions
   in review).
The earlier version carried the last good price forward indefinitely, which
wrongly froze persistent level shifts such as MRNA on 19 Aug 2026.

## Action record
Each rebalance produces a ticket list: date, ticker, side (buy/sell/short/cover),
weight_from → weight_to, delta_weight, notional_usd, trigger, reason.
"""
