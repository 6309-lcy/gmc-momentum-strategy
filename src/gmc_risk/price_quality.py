"""Daily price-jump quality gate with a short confirmation window.

Rule (revised 12 Dec 2026 after review)
--------------------------------------
1. **Flag** any one-day absolute move above the threshold (default 40%,
   `RULES.max_abs_daily_return`), measured against the last accepted close.
2. **Hold** the flagged price for a confirmation window of the next
   `CONFIRM_WINDOW = 3` closes: the last good (pre-jump) price is carried
   forward, so the flagged level cannot move weights, VaR or trade triggers
   while the event is under review.
3. **Classify** at the end of the window:
   - *bad print*: if any close in the window (the jump day itself or one of the
     next 3 closes) gives back more than half of the jump, i.e. lies on the
     pre-jump side of the midpoint between the pre-jump price and the jump-day
     price. Only the prints that sit on the jump side of that midpoint are
     replaced (by the pre-jump price); genuine closes are kept.
   - *confirmed level shift*: if no close in the window reverts that far, the
     new level persisted. The raw prices are accepted from the jump day onward
     and the event stays logged for review.
   - *pending review*: if the data ends before the window is complete and no
     reversion has been seen, the hold continues to the end of the data.

Why a 3-close window
--------------------
A bad tick is normally corrected by the vendor or reversed at the next close, so
one or two following closes already reveal most errors. Three closes (about
three trading days, inside a normal T+1/T+2 review cycle) also tolerate a
genuine volatile session right after real news without calling it an error,
while bounding the time a real move is hidden from risk to three days. Longer
windows would delay recognising real news; shorter ones would be more exposed
to a single noisy close.

Why the half-reversal test
--------------------------
A bad print is a level that does not trade in the market, so the price returns
close to where it was. A real repricing can retrace part of the move (MRNA fell
23.5% the day after its +177% jump) but stays on the new side. The midpoint is
the natural, symmetric boundary between "mostly kept" and "mostly given back".

Why confirmed jump-day returns stay in VaR
-----------------------------------------
Once a shift is confirmed it is a realised move that a holder of the stock
actually experienced, so it is genuine tail information; dropping it would
understate VaR. Bad prints are replaced, so they never enter VaR. Caveat: a
confirmed shift caused by an *unadjusted* corporate action (e.g. a split) is
not an economic return; the review log flags every confirmed event so that
such cases can be checked against corporate-action data.

Causality
---------
`sanitize_prices` returns the *reviewed* series used for backtests: after the
window, a confirmed shift is restated from the jump day. `causal_marks` returns
the marks a desk would have used in real time: held during the window, and the
jump-day P&L of a confirmed shift recognised only when the window closes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .rules import RULES

CONFIRM_WINDOW = 3  # next closes inspected after the jump day
REVERT_FRACTION = 0.5  # more than half the jump given back => bad print

EVENT_COLUMNS = [
    "date",
    "ticker",
    "prev_price",
    "price",
    "ret",
    "threshold",
    "window_closes",
    "max_reversal_fraction",
    "classification",
    "decision_date",
    "replaced_dates",
    "n_replaced",
    "action",
]


def detect_price_jumps(
    prices: pd.DataFrame,
    threshold: float | None = None,
) -> pd.DataFrame:
    """Return one row per flagged (date, ticker) jump using raw adjacent prices."""
    threshold = RULES.max_abs_daily_return if threshold is None else float(threshold)
    px = prices.astype(float)
    rows: list[dict] = []
    for col in px.columns:
        s = px[col].dropna()
        s = s[s > 0]
        rets = s.pct_change(fill_method=None).dropna()
        for dt, ret in rets[rets.abs() > threshold + 1e-15].items():
            pos = s.index.get_loc(dt)
            rows.append(
                {
                    "date": pd.Timestamp(dt),
                    "ticker": col,
                    "prev_price": float(s.iloc[pos - 1]),
                    "price": float(s.iloc[pos]),
                    "ret": float(ret),
                    "threshold": threshold,
                    "action": "flag_hold_for_confirmation_window",
                }
            )
    if not rows:
        return pd.DataFrame(
            columns=["date", "ticker", "prev_price", "price", "ret", "threshold", "action"]
        )
    return pd.DataFrame(rows).sort_values(["date", "ticker"]).reset_index(drop=True)


def _reversal_fraction(p: float, pre: float, jump: float) -> float:
    """Share of the jump given back: 0 = still at jump price, 1 = back at pre-jump price."""
    denom = jump - pre
    if abs(denom) < 1e-15:
        return 0.0
    return float((jump - p) / denom)


def _process_series(
    series: pd.Series,
    threshold: float,
    window: int,
    revert_fraction: float,
) -> tuple[pd.Series, pd.Series, list[dict], list[dict]]:
    """Classify jumps in one price series.

    Returns (reviewed_series, causal_series, events, held_rows).
    """
    raw = series.astype(float)
    reviewed = raw.copy()
    causal = raw.copy()
    events: list[dict] = []
    held: list[dict] = []

    valid_pos = [i for i, v in enumerate(raw.values) if np.isfinite(v) and v > 0]
    if not valid_pos:
        return reviewed, causal, events, held

    vals = raw.values.astype(float)
    idx = raw.index
    last_good = float(vals[valid_pos[0]])
    k = 1
    while k < len(valid_pos):
        i = valid_pos[k]
        p = float(vals[i])
        ret = p / last_good - 1.0
        if abs(ret) <= threshold + 1e-15:
            last_good = p
            k += 1
            continue

        # --- jump flagged at valid_pos[k] ---
        pre = last_good
        jump = p
        win_positions = valid_pos[k : k + 1 + window]  # jump day + next `window` closes
        complete = len(win_positions) == window + 1
        fracs = [_reversal_fraction(float(vals[j]), pre, jump) for j in win_positions]
        reverted = [f > revert_fraction + 1e-12 for f in fracs]
        max_frac = float(max(fracs)) if fracs else 0.0

        if any(reverted):
            cls = "bad_print"
        elif complete:
            cls = "confirmed_level_shift"
        else:
            cls = "pending_review"

        # decision date = close that settled the classification
        if cls == "bad_print":
            decision_i = win_positions[reverted.index(True)]
        elif cls == "confirmed_level_shift":
            decision_i = win_positions[-1]
        else:
            decision_i = None

        # causal hold: jump day through the day before the decision (all held days if pending)
        if decision_i is None:
            hold_positions = win_positions
        else:
            hold_positions = [j for j in win_positions if j < decision_i]
        for j in hold_positions:
            causal.iloc[j] = pre
            held.append(
                {
                    "date": pd.Timestamp(idx[j]),
                    "ticker": series.name,
                    "raw_price": float(vals[j]),
                    "held_price": pre,
                    "classification": cls,
                }
            )

        replaced: list[str] = []
        if cls == "bad_print":
            # The bad prints are the closes still on the jump side of the midpoint;
            # closes that reverted are genuine and kept.
            for j, rv in zip(win_positions, reverted):
                if not rv:
                    reviewed.iloc[j] = pre
                    causal.iloc[j] = pre
                    replaced.append(str(pd.Timestamp(idx[j]).date()))
            # continue from the last inspected close, skipping replaced prints
            k_next = k + len(win_positions)
            # last accepted = last genuine (reverted-side) close in window, else pre
            lg = pre
            for j, rv in zip(win_positions, reverted):
                if rv:
                    lg = float(vals[j])
            last_good = lg
            k = k_next
        elif cls == "confirmed_level_shift":
            # accept raw prices from the jump day onward
            last_good = float(vals[win_positions[-1]])
            k = k + len(win_positions)
        else:
            # pending: hold to the end in the reviewed series too (not yet cleared)
            for j in win_positions:
                reviewed.iloc[j] = pre
            k = len(valid_pos)

        action = {
            "bad_print": "replaced_bad_prints_with_pre_jump_price",
            "confirmed_level_shift": "accepted_new_level_from_jump_day_logged_for_review",
            "pending_review": "held_pre_jump_price_window_incomplete",
        }[cls]
        events.append(
            {
                "date": pd.Timestamp(idx[i]),
                "ticker": series.name,
                "prev_price": pre,
                "price": jump,
                "ret": ret,
                "threshold": threshold,
                "window_closes": "; ".join(
                    f"{pd.Timestamp(idx[j]).date()}={float(vals[j]):.4f}" for j in win_positions
                ),
                "max_reversal_fraction": max_frac,
                "classification": cls,
                "decision_date": str(pd.Timestamp(idx[decision_i]).date()) if decision_i is not None else None,
                "replaced_dates": "; ".join(replaced),
                "n_replaced": len(replaced),
                "action": action,
            }
        )
    return reviewed, causal, events, held


def classify_price_jumps(
    prices: pd.DataFrame,
    threshold: float | None = None,
    window: int = CONFIRM_WINDOW,
    revert_fraction: float = REVERT_FRACTION,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run the confirmation-window gate on every column.

    Returns (reviewed_prices, causal_prices, events, held_days).
    Missing values are left untouched (they are not jumps).
    """
    threshold = RULES.max_abs_daily_return if threshold is None else float(threshold)
    raw = prices.astype(float)
    reviewed = raw.copy()
    causal = raw.copy()
    events: list[dict] = []
    held: list[dict] = []
    for col in raw.columns:
        rv, cz, ev, hd = _process_series(raw[col], threshold, window, revert_fraction)
        reviewed[col] = rv
        causal[col] = cz
        events.extend(ev)
        held.extend(hd)
    ev_df = pd.DataFrame(events, columns=EVENT_COLUMNS)
    if not ev_df.empty:
        ev_df = ev_df.sort_values(["date", "ticker"]).reset_index(drop=True)
    hd_df = pd.DataFrame(held, columns=["date", "ticker", "raw_price", "held_price", "classification"])
    if not hd_df.empty:
        hd_df = hd_df.sort_values(["date", "ticker"]).reset_index(drop=True)
    return reviewed, causal, ev_df, hd_df


def sanitize_prices(
    prices: pd.DataFrame,
    threshold: float | None = None,
    window: int = CONFIRM_WINDOW,
    revert_fraction: float = REVERT_FRACTION,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reviewed prices after the confirmation-window gate, plus the event log.

    Confirmed level shifts keep their raw prices; only bad prints (and still
    pending jumps) are replaced. Kept as `sanitize_prices` for callers.
    """
    reviewed, _, events, _ = classify_price_jumps(prices, threshold, window, revert_fraction)
    return reviewed, events


def causal_marks(
    prices: pd.DataFrame,
    threshold: float | None = None,
    window: int = CONFIRM_WINDOW,
    revert_fraction: float = REVERT_FRACTION,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Real-time marks: flagged prices held at the pre-jump price during the window."""
    _, causal, _, held = classify_price_jumps(prices, threshold, window, revert_fraction)
    return causal, held


def jump_summary(flags: pd.DataFrame) -> dict:
    """Compact summary for JSON / notebooks."""
    if flags is None or flags.empty:
        return {"n_flags": 0, "n_tickers": 0, "n_days": 0, "tickers": [], "first": None, "last": None}
    return {
        "n_flags": int(len(flags)),
        "n_tickers": int(flags["ticker"].nunique()),
        "n_days": int(flags["date"].nunique()),
        "tickers": sorted(flags["ticker"].unique().tolist()),
        "first": str(pd.Timestamp(flags["date"].min()).date()),
        "last": str(pd.Timestamp(flags["date"].max()).date()),
        "max_abs_ret": float(flags["ret"].abs().max()) if flags["ret"].notna().any() else None,
    }


def classification_counts(events: pd.DataFrame) -> dict:
    if events is None or events.empty:
        return {"n_events": 0, "confirmed_level_shift": 0, "bad_print": 0, "pending_review": 0, "n_replaced": 0}
    vc = events["classification"].value_counts().to_dict()
    return {
        "n_events": int(len(events)),
        "confirmed_level_shift": int(vc.get("confirmed_level_shift", 0)),
        "bad_print": int(vc.get("bad_print", 0)),
        "pending_review": int(vc.get("pending_review", 0)),
        "n_replaced": int(events["n_replaced"].sum()),
    }
