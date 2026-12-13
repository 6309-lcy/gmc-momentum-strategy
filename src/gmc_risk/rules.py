"""GMC constraints: competition rules vs design choices.

User correction (2026-12-12): each position absolute weight max 5% of $500m total;
shorting allowed; rebalancing rules and actions required. The prior repo's
5%–15% band is NOT the competition rule.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Competition rules (confirmed by user and/or clearly required for the brief)
# ---------------------------------------------------------------------------
COMPETITION_RULES = {
    "aum": {
        "value": 500_000_000.0,
        "source": "User (2026-12-12): total portfolio $500m; also METHODOLOGY.md equity $500m",
    },
    "max_abs_weight": {
        "value": 0.05,
        "source": "User (2026-12-12): 5% max for each position absolute (NOT the repo 5%–15% band)",
    },
    "shorting_allowed": {
        "value": True,
        "source": "User (2026-12-12): can short; repo also uses long/short",
    },
    "instruments": {
        "value": "operating-company stocks from fixed allowlist",
        "source": "README.md / METHODOLOGY.md: stocks only from 123-ticker allowlist",
    },
    "rebalancing_required": {
        "value": True,
        "source": "User (2026-12-12): need rebalancing rules and action",
    },
    "information_cutoff": {
        "value": "2026-04-28",
        "source": "README.md: information cutoff 28 April 2026; entry 1 May 2026 (design uses this calendar)",
    },
}

# ---------------------------------------------------------------------------
# Design choices (NOT treated as mandatory competition rules)
# ---------------------------------------------------------------------------
DESIGN_CHOICES = {
    "target_gross": {
        "value": 1.0,
        "rationale": "Fully invest $500m gross (|long|+|short|=100% of equity) to use the capital budget",
    },
    "target_net": {
        "value": 0.60,
        "rationale": "60% net (80% long / 20% short) — inspired by old repo but OPTIONAL; labelled design choice",
    },
    "long_fraction": {"value": 0.80, "rationale": "Design choice for directional bias while allowing shorts"},
    "short_fraction": {"value": 0.20, "rationale": "Design choice; not a mandatory competition rule"},
    "n_long": {"value": 20, "rationale": "With 5% cap, need ≥20 names for 100% gross; 20L+10S uses 5% slots"},
    "n_short": {"value": 10, "rationale": "10 shorts × 2% avg ≈ 20% short book under 5% cap"},
    "min_abs_weight": {
        "value": 0.01,
        "rationale": "Design floor 1% to avoid tiny tickets; competition stated max only, no minimum",
    },
    "sector_gross_cap": {
        "value": 0.35,
        "rationale": "Design risk limit (old repo used 45%); NOT a competition rule here",
    },
    "max_names_per_sector": {
        "value": 8,
        "rationale": "Design diversification; old repo's 'at most 4' is NOT enforced as competition rule",
    },
    "costs_entry_exit_bps": {
        "value": 10.0,
        "rationale": "Illustrative 10 bps from repo methodology; apply on rebalance trades too",
    },
    "short_borrow_annual": {
        "value": 0.02,
        "rationale": "Illustrative 2% borrow from repo methodology",
    },
    "risk_growth_band": {
        "value": {"band": 0.01, "vol_ratio": 1.10, "trail_window": 21, "baseline_window": 63},
        "rationale": "Trim only when |w| grew past |target|+1pp AND trailing vol rose ≥1.10× entry baseline; never top up laggards",
    },
    "regime_risk_gate": {
        "value": {"enter_util": 0.80, "exit_util": 0.60},
        "rationale": "Do not scale the book on every regime switch; derisk stocks-only only when max VaR/ES/vol/DD util ≥80%, exit <60%",
    },
    "price_jump_gate": {
        "value": 0.40,
        "rationale": "Flag |1d return|>40%; hold pre-jump price for next 3 closes; >50% reversal in window = bad print (replace only those); otherwise confirmed level shift (accept from jump day, log for review, keep in VaR)",
    },
    "benchmark": {
        "value": "20% ^SPGSCI + 50% URTH + 30% BNDW",
        "rationale": "Fund X proxy from repo — used for comparison, not a portfolio constraint",
    },
}


@dataclass(frozen=True)
class GMCRules:
    # Competition
    aum: float = 500_000_000.0
    max_abs_weight: float = 0.05
    shorting_allowed: bool = True
    cutoff: str = "2026-04-28"
    entry: str = "2026-05-01"
    # Design
    long_fraction: float = 0.80
    short_fraction: float = 0.20
    n_long: int = 20
    n_short: int = 10
    min_abs_weight: float = 0.01
    sector_gross_cap: float = 0.35
    max_names_per_sector: int = 8
    min_coverage: float = 0.98
    max_abs_daily_return: float = 0.40
    entry_cost_bps: float = 10.0
    exit_cost_bps: float = 10.0
    rebalance_cost_bps: float = 10.0
    short_borrow_annual: float = 0.02
    risk_free_annual: float = 0.045
    trading_days: int = 252
    # Rebalance design
    rebalance_band: float = 0.01  # trade if |w - target| > 1pp
    hard_cap_trigger: float = 0.05  # must cut if drifted |w| > 5%
    max_gross: float = 1.05  # soft gross ceiling before trim
    vol_target: float = 0.18  # optional gross scale in high-vol regimes


RULES = GMCRules()

STOCK_ALLOWLIST = set(
    """AAPL ABT ADBE AGCO AMD AMGN AMZN ARRY AVGO AXON AXP BA BAC BBVA BCS BE BHC BIIB BK BKR BLK
    BMRN BMY BP C CACI CAT CBOE CME CNQ COP CRM CRWD CSIQ CVX DB DE DHR DVN DXCM EMR ENPH EOG EQNR
    ERIC FANG FIVN FOLD FSLR FTNT GD GE GILD GOOGL GS HAL HII HON HSBC ICE ILMN ING INTC ISRG ITW
    JNJ JPM KTOS LDOS LLY LMT LYFT MA MCO META MMM MPC MRNA MS MSFT MU NET NOC NOK NVDA ORCL PANW
    PFE PINS PLTR PLUG PODD PRGO PSX QCOM REGN ROK RTX RUN RXRX SAIC SAN SAP SEDG SHEL SLB SPGI STT
    TMO TSLA TTE TXN UBER UBS UNH V VLO VRTX WAL WDC WFC XOM ZS""".split()
)

_SECTOR_GROUPS = {
    "Tech": [
        "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA", "ORCL", "CRM", "ADBE",
        "PLTR", "CRWD", "PANW", "ZS", "FTNT", "NET", "SAIC", "LDOS", "AVGO", "TXN",
        "ERIC", "NOK", "SAP", "UBER", "LYFT", "QCOM", "INTC", "AMD", "MU", "WDC", "PINS", "FIVN",
    ],
    "Healthcare": [
        "LLY", "UNH", "JNJ", "ABT", "TMO", "DHR", "ISRG", "VRTX", "REGN", "BMY",
        "AMGN", "GILD", "ILMN", "DXCM", "PODD", "MRNA", "TDOC", "PFE", "BMRN",
        "BIIB", "PRGO", "BHC", "FOLD", "RXRX",
    ],
    "Finance": [
        "GS", "JPM", "MS", "BAC", "BLK", "V", "MA", "AXP", "SPGI", "ICE", "CME", "CBOE",
        "MCO", "BK", "STT", "DB", "UBS", "BCS", "SAN", "BBVA", "ING", "HSBC", "C", "WFC", "WAL",
    ],
    "Industrials": [
        "LMT", "RTX", "NOC", "GD", "HII", "KTOS", "AXON", "CACI", "HON",
        "GE", "EMR", "ITW", "ROK", "AGCO", "BA", "MMM", "CAT", "DE",
    ],
    "Energy": [
        "XOM", "CVX", "COP", "EOG", "MPC", "PSX", "VLO", "DVN", "FANG",
        "SLB", "HAL", "BKR", "EQNR", "ENPH", "FSLR", "SEDG", "RUN",
        "CSIQ", "BE", "PLUG", "BP", "TTE", "SHEL", "CNQ",
    ],
}

SECTOR: dict[str, str] = {}
for _sec, _tickers in _SECTOR_GROUPS.items():
    for _t in _tickers:
        SECTOR[_t] = _sec


def sector_of(ticker: str) -> str:
    return SECTOR.get(ticker, "Other")


def check_portfolio_constraints(
    weights: pd.Series,
    rules: GMCRules = RULES,
    sector_map: Mapping[str, str] | None = None,
    enforce_design: bool = True,
) -> dict:
    """Verify competition constraints; optionally also design choices."""
    sector_map = sector_map or {t: sector_of(t) for t in weights.index}
    w = weights.astype(float)
    longs = w[w > 0]
    shorts = w[w < 0]
    checks: dict = {
        "competition_max_abs_ok": bool((w.abs() <= rules.max_abs_weight + 1e-7).all()),
        "competition_allowlist_ok": bool(set(w.index).issubset(STOCK_ALLOWLIST)),
        "competition_shorting_ok": bool(rules.shorting_allowed or (shorts.empty)),
        "max_abs_weight_observed": float(w.abs().max()) if len(w) else 0.0,
        "gross": float(w.abs().sum()),
        "net": float(w.sum()),
        "n_long": int(len(longs)),
        "n_short": int(len(shorts)),
        "long_sum": float(longs.sum()) if len(longs) else 0.0,
        "short_abs_sum": float((-shorts).sum()) if len(shorts) else 0.0,
    }
    sector_gross = {}
    sector_counts = {}
    for t, wt in w.items():
        s = sector_map[t]
        sector_gross[s] = sector_gross.get(s, 0.0) + abs(float(wt))
        sector_counts[s] = sector_counts.get(s, 0) + 1
    checks["sector_gross"] = sector_gross
    checks["sector_counts"] = sector_counts
    checks["competition_all_ok"] = all(
        [
            checks["competition_max_abs_ok"],
            checks["competition_allowlist_ok"],
            checks["competition_shorting_ok"],
        ]
    )
    if enforce_design:
        checks["design_long_sum_ok"] = bool(np.isclose(checks["long_sum"], rules.long_fraction, atol=1e-4))
        checks["design_short_sum_ok"] = bool(np.isclose(checks["short_abs_sum"], rules.short_fraction, atol=1e-4))
        checks["design_min_abs_ok"] = bool((w.abs() >= rules.min_abs_weight - 1e-7).all()) if len(w) else True
        checks["design_sector_gross_ok"] = all(
            v <= rules.sector_gross_cap + 1e-6 for v in sector_gross.values()
        )
        checks["design_sector_count_ok"] = all(
            v <= rules.max_names_per_sector for v in sector_counts.values()
        )
        checks["design_n_long_ok"] = checks["n_long"] == rules.n_long
        checks["design_n_short_ok"] = checks["n_short"] == rules.n_short
    return checks
