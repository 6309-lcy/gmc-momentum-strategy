"""Daily market risk monitoring: VaR/ES, exposures, contributions, stress, limits."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .metrics import (
    filtered_historical_var,
    historical_es,
    historical_var,
    ewma_var,
    max_drawdown,
    var_backtest,
)
from .risk_model import ledoit_wolf_cov, portfolio_vol
from .rules import RULES, sector_of


@dataclass
class RiskLimits:
    """Design risk limits for monitoring (not competition rules unless noted)."""
    var_99_pct_nav: float = 0.025
    es_975_pct_nav: float = 0.035
    ann_vol: float = 0.25
    max_drawdown: float = 0.15
    # Competition
    max_name_abs: float = 0.05
    # Design
    max_sector_gross: float = 0.35
    warning_frac: float = 0.80


DEFAULT_LIMITS = RiskLimits()


def risk_utilisation(
    weights: pd.Series,
    asset_returns: pd.DataFrame,
    limits: RiskLimits = DEFAULT_LIMITS,
    var_method: str = "ewma",
) -> dict:
    """Causal utilisation of VaR / ES / vol / drawdown limits (no name/sector).

    Used by the regime risk-gate so regime scaling fires only near a breach.
    """
    cols = [c for c in weights.index if c in asset_returns.columns]
    if not cols or asset_returns.empty:
        return {"max_util": 0.0, "utilisation": {}, "gate_open_80": False}
    w = weights.reindex(cols).fillna(0.0)
    r = asset_returns[cols].fillna(0.0)
    if len(r) < 40:
        return {"max_util": 0.0, "utilisation": {}, "gate_open_80": False}
    port_r = r @ w
    cov = ledoit_wolf_cov(r.tail(min(252, len(r))))
    vol = portfolio_vol(w, cov)
    if var_method == "historical":
        var99 = historical_var(port_r, 0.99)
    elif var_method == "fhs":
        var99 = filtered_historical_var(port_r, 0.99, window=min(126, max(40, len(port_r) // 2)))
    else:
        var99 = ewma_var(port_r, 0.99)
    es975 = historical_es(port_r, 0.975)
    nav = (1 + port_r).cumprod()
    dd = max_drawdown(nav) if len(nav) else 0.0
    util = {
        "VaR99": float(var99 / limits.var_99_pct_nav) if limits.var_99_pct_nav else float("nan"),
        "ES975": float(es975 / limits.es_975_pct_nav) if limits.es_975_pct_nav else float("nan"),
        "Vol": float(vol / limits.ann_vol) if limits.ann_vol else float("nan"),
        "Drawdown": float(abs(dd) / limits.max_drawdown) if limits.max_drawdown else float("nan"),
    }
    vals = [v for v in util.values() if np.isfinite(v)]
    max_util = float(max(vals)) if vals else 0.0
    return {
        "max_util": max_util,
        "utilisation": util,
        "gate_open_80": max_util >= limits.warning_frac,
        "gate_breach": max_util >= 1.0,
    }



def component_risk(weights: pd.Series, cov: pd.DataFrame) -> pd.DataFrame:
    w = weights.reindex(cov.index).fillna(0.0)
    sigma = float(np.sqrt(w.values @ cov.values @ w.values))
    if sigma < 1e-12:
        mcr = pd.Series(0.0, index=cov.index)
    else:
        mcr = pd.Series(cov.values @ w.values / sigma, index=cov.index)
    ccr = mcr * w
    return pd.DataFrame(
        {
            "weight": w,
            "marginal_risk": mcr,
            "component_risk": ccr,
            "pct_risk": ccr / ccr.sum() if ccr.sum() != 0 else ccr,
        }
    )


def stress_scenarios(weights: pd.Series, returns: pd.DataFrame) -> pd.DataFrame:
    """Historical stress windows + parallel shocks."""
    w = weights.reindex(returns.columns).fillna(0.0)
    pr = returns.fillna(0.0) @ w
    rows = []
    for win, label in [(21, "worst_21d"), (63, "worst_63d")]:
        roll = (1 + pr).rolling(win).apply(lambda x: np.prod(x) - 1, raw=True)
        if roll.notna().any():
            rows.append({"scenario": label, "pnl": float(roll.min())})
    for shock, label in [(-0.05, "spot_-5%"), (-0.10, "spot_-10%"), (0.05, "spot_+5%")]:
        rows.append({"scenario": label, "pnl": float((w * shock).sum())})
    for sec in sorted({sector_of(t) for t in w.index}):
        mask = pd.Series({t: sector_of(t) == sec for t in w.index})
        rows.append({"scenario": f"sector_{sec}_-15%", "pnl": float((w[mask] * -0.15).sum())})
    return pd.DataFrame(rows)


def rolling_var_series(
    portfolio_returns: pd.Series,
    method: str = "fhs",
    alpha: float = 0.99,
    hist_window: int = 252,
    fhs_window: int = 126,
) -> pd.Series:
    """Causal one-step VaR series for backtesting."""
    r = portfolio_returns.dropna().astype(float)
    out = pd.Series(index=r.index, dtype=float)
    for i in range(len(r)):
        if method == "historical":
            window = r.iloc[max(0, i + 1 - hist_window) : i + 1]
            if len(window) < 60:
                out.iloc[i] = np.nan
            else:
                out.iloc[i] = historical_var(window, alpha)
        elif method == "ewma":
            window = r.iloc[: i + 1]
            if len(window) < 40:
                out.iloc[i] = np.nan
            else:
                out.iloc[i] = ewma_var(window, alpha)
        else:  # fhs
            window = r.iloc[: i + 1]
            if len(window) < 40:
                out.iloc[i] = np.nan
            else:
                out.iloc[i] = filtered_historical_var(window, alpha, window=fhs_window)
    return out.rename(method)


def daily_risk_report(
    date: pd.Timestamp,
    weights: pd.Series,
    prices: pd.DataFrame,
    lookback: int = 252,
    limits: RiskLimits = DEFAULT_LIMITS,
    regime_id: int | None = None,
    var_method: str = "ewma",
) -> dict:
    """Build one-day monitoring pack. Default VaR is EWMA (best Kupiec behaviour in train+OOS backtests; FHS shown for comparison)."""
    hist = prices.loc[:date].tail(lookback + 1)
    rets = hist.pct_change(fill_method=None).iloc[1:].fillna(0.0)
    cols = [c for c in weights.index if c in rets.columns]
    w = weights.reindex(cols).fillna(0.0)
    r = rets[cols]
    port_r = r @ w
    cov = ledoit_wolf_cov(r)
    vol = portfolio_vol(w, cov)
    var_hist = historical_var(port_r, 0.99)
    var_ewma = ewma_var(port_r, 0.99)
    var_fhs = filtered_historical_var(port_r, 0.99, window=min(126, max(40, len(port_r) // 2)))
    var99 = {"historical": var_hist, "ewma": var_ewma, "fhs": var_fhs}.get(var_method, var_fhs)
    es975 = historical_es(port_r, 0.975)
    nav = (1 + port_r).cumprod()
    dd = max_drawdown(nav) if len(nav) else 0.0
    sector_gross = {}
    for t, wt in w.items():
        s = sector_of(t)
        sector_gross[s] = sector_gross.get(s, 0.0) + abs(float(wt))
    cr = component_risk(w, cov)
    stress = stress_scenarios(w, r)
    mkt = r.mean(axis=1)
    aligned = pd.concat([port_r, mkt], axis=1, keys=["p", "m"]).dropna()
    beta = (
        float(np.cov(aligned["p"], aligned["m"])[0, 1] / aligned["m"].var())
        if aligned["m"].var() > 0
        else float("nan")
    )

    util = {
        "VaR99": var99 / limits.var_99_pct_nav,
        "ES975": es975 / limits.es_975_pct_nav,
        "Vol": vol / limits.ann_vol,
        "Drawdown": abs(dd) / limits.max_drawdown if limits.max_drawdown else np.nan,
        "MaxName": float(w.abs().max()) / limits.max_name_abs,
        "MaxSector": max(sector_gross.values()) / limits.max_sector_gross if sector_gross else 0.0,
    }
    breaches = {k: v > 1.0 for k, v in util.items()}
    warnings = {k: (v > limits.warning_frac and v <= 1.0) for k, v in util.items()}

    return {
        "date": date,
        "gross": float(w.abs().sum()),
        "net": float(w.sum()),
        "n_long": int((w > 0).sum()),
        "n_short": int((w < 0).sum()),
        "ann_vol": vol,
        "var_99": var99,
        "var_99_historical": var_hist,
        "var_99_ewma": var_ewma,
        "var_99_fhs": var_fhs,
        "var_method": var_method,
        "es_975": es975,
        "beta": beta,
        "max_drawdown_lookback": dd,
        "max_name_abs": float(w.abs().max()),
        "sector_gross": sector_gross,
        "utilisation": util,
        "breaches": breaches,
        "warnings": warnings,
        "component_risk": cr.sort_values("component_risk"),
        "stress": stress,
        "regime_id": regime_id,
        "limits": limits,
        "port_returns": port_r,
    }


def format_report_text(rep: dict) -> str:
    lines = [
        f"Daily Market Risk Report — {pd.Timestamp(rep['date']).date()}",
        "=" * 60,
        f"Gross {rep['gross']:.1%} | Net {rep['net']:.1%} | L/S {rep['n_long']}/{rep['n_short']}",
        (
            f"Ann vol {rep['ann_vol']:.2%} | 99% VaR[{rep.get('var_method','fhs')}] "
            f"{rep['var_99']:.2%} (hist {rep.get('var_99_historical', float('nan')):.2%} / "
            f"EWMA {rep.get('var_99_ewma', float('nan')):.2%} / FHS {rep.get('var_99_fhs', float('nan')):.2%}) "
            f"| 97.5% ES {rep['es_975']:.2%}"
        ),
        f"Beta {rep['beta']:.2f} | Lookback max DD {rep['max_drawdown_lookback']:.2%}",
        f"Max name |w| {rep['max_name_abs']:.2%} (competition cap 5% of NAV)",
        f"Sector gross: { {k: f'{v:.1%}' for k,v in rep['sector_gross'].items()} }",
        "",
        "Limit utilisation (1.0 = at limit):",
    ]
    for k, v in rep["utilisation"].items():
        flag = "BREACH" if rep["breaches"][k] else ("WARN" if rep["warnings"][k] else "ok")
        lines.append(f"  {k:10s} {v:.2f}  [{flag}]")
    if rep.get("regime_id") is not None:
        lines.append(f"Regime id: {rep['regime_id']}")
    lines.append("")
    lines.append("Top stress scenarios:")
    st = rep["stress"].sort_values("pnl").head(5)
    for _, row in st.iterrows():
        lines.append(f"  {row['scenario']}: {row['pnl']:.2%}")
    return "\n".join(lines)


def compare_var_backtests(portfolio_returns: pd.Series, alpha: float = 0.99) -> pd.DataFrame:
    """Honest side-by-side Kupiec backtests for historical, EWMA and FHS VaR."""
    rows = []
    for method in ("historical", "ewma", "fhs"):
        vs = rolling_var_series(portfolio_returns, method=method, alpha=alpha)
        # Use VaR known at t-1 to forecast t (no same-day peek)
        bt = var_backtest(portfolio_returns, vs.shift(1), alpha=alpha)
        rows.append(
            {
                "method": method,
                "n_obs": bt["n_obs"],
                "n_breach": bt["n_breach"],
                "breach_rate": bt["breach_rate"],
                "expected_rate": bt["expected_rate"],
                "kupiec_p_value": bt["kupiec_p_value"],
                "reject_5pct": bt["reject_5pct"],
            }
        )
    return pd.DataFrame(rows).set_index("method")
