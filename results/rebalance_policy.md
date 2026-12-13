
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
