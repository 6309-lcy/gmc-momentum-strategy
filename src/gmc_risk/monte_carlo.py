"""Monte Carlo paths with GARCH(1,1) volatility and embedded rebalancing.

Design (user 2026-12-12): simulate from 1 May 2026 for ~3 months (63 trading
days). Fit GARCH on prices up to the 28 Apr 2026 information cutoff only.
Each path is a day-by-day recursion:

  1. forecast next-day sigma from GARCH
  2. draw a joint (cross-sectional) shock from bootstrapped standardised residuals
  3. form returns (drift + sigma * z), update prices / holdings / NAV
  4. recompute weights vs *current* NAV
  5. apply the same rebalancing rules as the historical backtests
  6. feed the residual back into the GARCH recursion

Rebalancing therefore sits inside each simulated future, not as a post-hoc
overlay: every path sees the hard-cap trim (and any other policy) fire when that
path's own drifted weights breach the rule.

Implementation note: policies are run through gmc_risk.mc_weights, an exact
replay of simulate_nav (verified identical NAV, tickets and turnover) that also
records daily weights vs current NAV, so cap compliance can be measured.

Drift is an assumption. Variants: zero, risk-free, historical, alpha-implied.
Simulated return levels depend on the drift; risk metrics (vol, drawdown,
cap-breach rates, turnover) are more robust.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, asdict
from typing import Any, Literal

import numpy as np
import pandas as pd

from .metrics import nav_metrics
from .rebalance import baseline_vols
from .regime import classify_regimes, rolling_market_features
from .rules import RULES

DriftKind = Literal["zero", "rf", "historical", "alpha"]
PolicyName = str


@dataclass
class GarchFit:
    ticker: str
    omega: float  # variance intercept (decimal return units^2)
    alpha: float
    beta: float
    nu: float  # Student-t df
    persistence: float
    aic: float
    bic: float
    last_sigma: float  # conditional vol on last training day (decimal daily)
    n_obs: int
    model: str = "GARCH(1,1)-t"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


MODEL_SPECS: dict[str, dict] = {
    "GARCH_N": dict(vol="Garch", p=1, o=0, q=1, dist="normal"),
    "GARCH_t": dict(vol="Garch", p=1, o=0, q=1, dist="t"),
    "GJR_t": dict(vol="GARCH", p=1, o=1, q=1, dist="t"),
}


def fit_model_comparison(returns: pd.DataFrame) -> pd.DataFrame:
    """AIC/BIC of Gaussian GARCH, Student-t GARCH and Student-t GJR-GARCH per name."""
    from arch import arch_model

    rows = []
    for t in returns.columns:
        r_pct = returns[t].dropna().astype(float) * 100.0
        for name, kw in MODEL_SPECS.items():
            res = arch_model(r_pct, mean="Zero", **kw).fit(disp="off", show_warning=False)
            row = {"ticker": t, "model": name, "aic": float(res.aic), "bic": float(res.bic)}
            if "gamma[1]" in res.params.index:
                row["gamma"] = float(res.params["gamma[1]"])
            rows.append(row)
    return pd.DataFrame(rows)


def _fit_one_garch(ticker: str, r: pd.Series, spec: str = "GARCH_t") -> tuple[GarchFit, np.ndarray, np.ndarray]:
    """Fit one GARCH spec on a single return series. Returns fit, std_resid, cond_vol (decimal)."""
    from arch import arch_model

    r = r.dropna().astype(float)
    r_pct = r * 100.0  # arch is numerically happier in percent
    res = arch_model(r_pct, mean="Zero", **MODEL_SPECS[spec]).fit(disp="off", show_warning=False)
    params = res.params
    omega = float(params["omega"]) / 10000.0  # percent^2 -> decimal^2
    alpha = float(params["alpha[1]"])
    beta = float(params["beta[1]"])
    nu = float(params["nu"]) if "nu" in params.index else float("nan")
    cond_vol_pct = np.asarray(res.conditional_volatility, dtype=float)
    std_resid = r_pct.values / cond_vol_pct
    std_resid = np.where(np.isfinite(std_resid), std_resid, 0.0)
    fit = GarchFit(
        ticker=ticker,
        omega=omega,
        alpha=alpha,
        beta=beta,
        nu=nu,
        persistence=alpha + beta,
        aic=float(res.aic),
        bic=float(res.bic),
        last_sigma=float(cond_vol_pct[-1] / 100.0),
        n_obs=int(len(r)),
        model={"GARCH_t": "GARCH(1,1)-t", "GARCH_N": "GARCH(1,1)-normal", "GJR_t": "GJR-GARCH(1,1)-t"}[spec],
    )
    return fit, std_resid, cond_vol_pct / 100.0


def fit_garch_panel(
    returns: pd.DataFrame, *, prefer: str = "GARCH_t"
) -> tuple[dict[str, GarchFit], pd.DataFrame, pd.DataFrame]:
    """Fit one GARCH per column. Returns fits, standardised residuals, conditional vols."""
    returns = returns.dropna(how="any").astype(float)
    fits: dict[str, GarchFit] = {}
    z_cols, s_cols = {}, {}
    for t in returns.columns:
        fit, z, s = _fit_one_garch(t, returns[t], prefer)
        fits[t] = fit
        z_cols[t] = pd.Series(z, index=returns.index)
        s_cols[t] = pd.Series(s, index=returns.index)
    return fits, pd.DataFrame(z_cols), pd.DataFrame(s_cols)


def garch_fit_summary(fits: dict[str, GarchFit]) -> pd.DataFrame:
    return pd.DataFrame([f.to_dict() for f in fits.values()]).set_index("ticker").sort_index()


def daily_drift(
    kind: DriftKind,
    tickers: list[str],
    hist_returns: pd.DataFrame | None = None,
    alpha_mu_annual: pd.Series | None = None,
) -> np.ndarray:
    """Per-name daily drift vector (decimal)."""
    n = len(tickers)
    if kind == "zero":
        return np.zeros(n)
    if kind == "rf":
        return np.full(n, RULES.risk_free_annual / RULES.trading_days)
    if kind == "historical":
        if hist_returns is None:
            raise ValueError("historical drift needs hist_returns")
        return hist_returns[tickers].mean().reindex(tickers).fillna(0.0).values.astype(float)
    if kind == "alpha":
        if alpha_mu_annual is None:
            raise ValueError("alpha drift needs alpha_mu_annual")
        return (alpha_mu_annual.reindex(tickers).fillna(0.0).values / RULES.trading_days).astype(float)
    raise ValueError(f"unknown drift kind {kind}")


def generate_historical_block_paths(
    historical_returns: pd.DataFrame,
    entry_prices: pd.Series,
    dates: pd.DatetimeIndex,
    *,
    n_paths: int = 5000,
    seed: int = 42,
    block_size: int = 5,
) -> np.ndarray:
    """Simulate price paths by resampling joint historical return blocks.

    Return observations dated on or after RULES.entry are excluded so the
    forecast uses information available before the forecast starts.
    """
    if block_size < 1:
        raise ValueError("block_size must be positive")
    if n_paths < 1:
        raise ValueError("n_paths must be positive")

    cutoff = pd.Timestamp(RULES.entry)
    history = historical_returns.loc[historical_returns.index < cutoff]
    tickers = list(entry_prices.index)
    history = history.reindex(columns=tickers).dropna(how="any").astype(float)
    if len(history) < block_size:
        raise ValueError("Need at least block_size complete pre-entry return rows")
    if (history <= -1.0).any().any():
        raise ValueError("Historical simple returns must be greater than -100%")

    values = history.to_numpy()
    n_steps = len(dates) - 1
    if n_steps < 0:
        raise ValueError("dates must contain at least one forecast close")
    rng = np.random.default_rng(seed)
    max_start = len(values) - block_size
    paths = np.empty((n_paths, len(dates), len(tickers)), dtype=float)
    paths[:, 0, :] = entry_prices.reindex(tickers).astype(float).to_numpy()
    if n_steps == 0:
        return paths

    for path_id in range(n_paths):
        sampled = np.empty((n_steps, len(tickers)), dtype=float)
        pos = 0
        while pos < n_steps:
            start = int(rng.integers(0, max_start + 1))
            take = min(block_size, n_steps - pos)
            sampled[pos : pos + take] = values[start : start + take]
            pos += take
        paths[path_id, 1:, :] = paths[path_id, :1, :] * np.cumprod(1.0 + sampled, axis=0)
    return paths


def generate_price_paths(
    fits: dict[str, GarchFit],
    std_resid: pd.DataFrame,
    entry_prices: pd.Series,
    dates: pd.DatetimeIndex,
    *,
    n_paths: int = 5000,
    drift: np.ndarray | None = None,
    seed: int = 42,
    block_size: int = 1,
    center_residuals: bool = True,
    vol_model: str = "garch",
    const_vol: pd.Series | None = None,
    return_sigma: bool = False,
):
    """
    Generate simulated price paths.

    prices[:, 0, :] = entry_prices (1 May close). Each later day compounds one
    simulated return r = drift + sigma * z, where z is a whole historical day of
    (centred) standardised residuals, drawn with an overlapping block bootstrap
    when block_size > 1. sigma follows the GARCH(1,1) recursion, initialised at
    each name's conditional vol on the cutoff date, and is updated with the
    simulated residual so tomorrow's forecast reacts to today's shock.

    vol_model="constant" uses a fixed per-name sigma (const_vol) instead, for
    comparison only.
    """
    tickers = list(entry_prices.index)
    n_assets = len(tickers)
    n_days = len(dates)
    Zr = std_resid[tickers].dropna(how="any")
    # Centre each name's standardised residuals. The GARCH fits use a zero mean,
    # so z still carries each stock's historical average return; without centring
    # the "zero" drift variant would silently be a historical-drift variant and
    # the historical variant would double count. After centring, the drift vector
    # is the only source of average return.
    if center_residuals:
        Zr = Zr - Zr.mean(axis=0)
    Z = Zr.values
    T = Z.shape[0]
    if T < 50:
        raise ValueError("Need more residual history for bootstrap")

    omega = np.array([fits[t].omega for t in tickers])
    alpha = np.array([fits[t].alpha for t in tickers])
    beta = np.array([fits[t].beta for t in tickers])
    sigma0 = np.array([fits[t].last_sigma for t in tickers])
    if vol_model == "constant":
        if const_vol is None:
            raise ValueError("constant vol model needs const_vol")
        sigma0 = const_vol.reindex(tickers).astype(float).values
    px0 = entry_prices.reindex(tickers).astype(float).values
    if drift is None:
        drift = np.zeros(n_assets)
    drift = np.asarray(drift, dtype=float)

    rng = np.random.default_rng(seed)
    n_steps = n_days - 1
    if block_size <= 1:
        idx = rng.integers(0, T, size=(n_paths, n_steps))
    else:
        idx = np.empty((n_paths, n_steps), dtype=np.int64)
        max_start = T - block_size
        for p in range(n_paths):
            pos = 0
            while pos < n_steps:
                start = int(rng.integers(0, max_start + 1))
                take = min(block_size, n_steps - pos)
                idx[p, pos : pos + take] = np.arange(start, start + take)
                pos += take

    prices = np.empty((n_paths, n_days, n_assets), dtype=float)
    prices[:, 0, :] = px0
    sigmas = np.empty((n_paths, n_days, n_assets), dtype=float) if return_sigma else None

    sigma = np.tile(sigma0, (n_paths, 1))
    if return_sigma:
        sigmas[:, 0, :] = sigma
    for d in range(n_steps):
        z = Z[idx[:, d], :]
        e = sigma * z
        r = np.clip(drift + e, -0.80, 5.0)  # guardrail against non-positive prices
        prices[:, d + 1, :] = prices[:, d, :] * (1.0 + r)
        if vol_model == "garch":
            sigma2 = omega + alpha * (e ** 2) + beta * (sigma ** 2)
            sigma = np.sqrt(np.maximum(sigma2, 1e-12))
        if return_sigma:
            sigmas[:, d + 1, :] = sigma

    if return_sigma:
        return prices, sigmas
    return prices


def _path_to_frame(prices_1: np.ndarray, dates: pd.DatetimeIndex, tickers: list[str]) -> pd.DataFrame:
    return pd.DataFrame(prices_1, index=dates, columns=tickers)


_REGIME_BRIDGE = 0.0


def set_regime_bridge(value: float) -> None:
    """Set the cutoff-to-entry market move used to bridge the entry-day return."""
    global _REGIME_BRIDGE
    _REGIME_BRIDGE = float(value)


def simulated_regime_ids(px: pd.DataFrame, train_mkt_returns: pd.Series) -> pd.Series:
    """Causal regime labels for one (simulated or realised) panel.

    Market proxy = equal-weight average return of the held names, prefixed by the
    same proxy on training data up to the cutoff, so the rolling 63-day features
    and expanding vol percentile are defined from day one.
    """
    mkt_path = px.pct_change(fill_method=None).mean(axis=1)
    # The entry-day (1 May) return vs the cutoff close is not in the panel, and a
    # NaN there would propagate through the cumulative drawdown feature and blank
    # every later regime. Bridge it with the known cutoff-to-entry move of the
    # held-name proxy (set by set_regime_bridge before a run).
    if len(mkt_path) and pd.isna(mkt_path.iloc[0]):
        mkt_path.iloc[0] = _REGIME_BRIDGE
    both = pd.concat([train_mkt_returns, mkt_path]).sort_index()
    both = both[~both.index.duplicated(keep="last")]
    feat = rolling_market_features(pd.DataFrame({"mkt": both}))
    return classify_regimes(feat).reindex(px.index).ffill()


def policy_path_metrics(
    target_weights: pd.Series,
    px: pd.DataFrame,
    name: str,
    vol_baseline: pd.Series,
    regime_ids: pd.Series | None,
    keep_nav: bool = False,
) -> dict:
    """Run one policy on one price panel via the exact weight replay."""
    from .mc_weights import breach_stats, replay_nav_with_weights

    rr = replay_nav_with_weights(
        target_weights,
        px,
        name,
        vol_baseline=vol_baseline,
        regime_ids=regime_ids,
        base_weights=target_weights,
    )
    nav = rr["nav"]
    m = dict(nav_metrics(nav))
    m["Turnover"] = float(rr["turnover"])
    m["n_tickets"] = int(len(rr["actions"]))
    bs = breach_stats(rr["diag"])
    n_eval = max(len(nav) - 1, 1)
    m.update(bs)
    m["cap_hit_frac"] = bs["cap_hit_days"] / n_eval
    m["terminal_nav"] = float(nav.iloc[-1])
    m["terminal_nav_$m"] = float(nav.iloc[-1]) * RULES.aum / 1e6
    if keep_nav:
        m["nav"] = nav
    return m


def _simulate_one_path(
    prices_1: np.ndarray,
    dates: pd.DatetimeIndex,
    tickers: list[str],
    target_weights: pd.Series,
    policies: list[str],
    vol_baseline: pd.Series,
    train_mkt_returns: pd.Series | None,
) -> dict[str, dict]:
    px = _path_to_frame(prices_1, dates, tickers)
    regime_ids = None
    if "RegimeRiskGate" in policies and train_mkt_returns is not None:
        regime_ids = simulated_regime_ids(px, train_mkt_returns)
    out: dict[str, dict] = {}
    for name in policies:
        out[name] = policy_path_metrics(
            target_weights, px, name, vol_baseline, regime_ids if name == "RegimeRiskGate" else None
        )
    return out


_W: dict[str, Any] = {}


def _init_worker(payload: dict[str, Any]) -> None:
    _W.clear()
    _W.update(payload)


def _worker_chunk(args: tuple[int, int]) -> list[tuple[int, dict[str, dict]]]:
    start, end = args
    rows = []
    for i in range(start, end):
        rows.append(
            (
                i,
                _simulate_one_path(
                    _W["prices"][i],
                    _W["dates"],
                    _W["tickers"],
                    _W["target_weights"],
                    _W["policies"],
                    _W["vol_baseline"],
                    _W["train_mkt_returns"],
                ),
            )
        )
    return rows


def run_policy_simulations(
    prices: np.ndarray,
    dates: pd.DatetimeIndex,
    tickers: list[str],
    target_weights: pd.Series,
    *,
    policies: list[str] | None = None,
    vol_baseline: pd.Series | None = None,
    train_mkt_returns: pd.Series | None = None,
    n_workers: int = 4,
    chunk_size: int = 25,
) -> dict[str, pd.DataFrame]:
    """
    Simulate each policy on every path. Returns policy -> DataFrame with one row
    per path, indexed by path number, so row k is the same random path for every
    policy (paired comparison).
    """
    policies = policies or ["BH", "HardCapRB", "RiskGrowthRB", "RegimeRiskGate"]
    n_paths = prices.shape[0]
    tw = target_weights.reindex(tickers).astype(float)
    if vol_baseline is None:
        px0 = _path_to_frame(prices[0], dates, tickers)
        vol_baseline = baseline_vols(px0, window=min(63, len(px0) - 1))

    collected: list[tuple[int, dict[str, dict]]] = []
    if n_paths <= 20 or n_workers <= 1:
        for i in range(n_paths):
            collected.append(
                (i, _simulate_one_path(prices[i], dates, tickers, tw, policies, vol_baseline, train_mkt_returns))
            )
    else:
        payload = {
            "prices": prices,
            "dates": dates,
            "tickers": tickers,
            "target_weights": tw,
            "policies": policies,
            "vol_baseline": vol_baseline,
            "train_mkt_returns": train_mkt_returns,
        }
        chunks = [(i, min(i + chunk_size, n_paths)) for i in range(0, n_paths, chunk_size)]
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker, initargs=(payload,)) as ex:
            for rows in ex.map(_worker_chunk, chunks):
                collected.extend(rows)
    collected.sort(key=lambda x: x[0])
    out = {}
    for p in policies:
        df = pd.DataFrame([one[p] for _, one in collected], index=[i for i, _ in collected])
        df.index.name = "path"
        out[p] = df
    return out


SUMMARY_METRICS = [
    "Return",
    "Annual volatility",
    "Max drawdown",
    "Arithmetic Sharpe",
    "Turnover",
    "n_tickets",
    "cap_hit_days",
    "cap_hit_frac",
    "breach_days_eod",
    "max_abs_weight_eod",
    "gate_days",
    "terminal_nav",
    "terminal_nav_$m",
]


def summarise_metric_frame(df: pd.DataFrame, quantiles=(0.05, 0.25, 0.5, 0.75, 0.95)) -> pd.DataFrame:
    """Percentile summary for key columns, plus path probabilities."""
    rows = []
    for c in [c for c in SUMMARY_METRICS if c in df.columns]:
        s = df[c].astype(float)
        row = {"metric": c, "mean": float(s.mean()), "std": float(s.std())}
        for q in quantiles:
            row[f"p{int(q * 100):02d}"] = float(s.quantile(q))
        rows.append(row)
    out = pd.DataFrame(rows).set_index("metric")
    out["prob"] = np.nan
    if "Return" in df.columns:
        out.loc["Return", "prob"] = float((df["Return"] < 0).mean())  # probability of loss
    if "cap_hit_days" in df.columns:
        out.loc["cap_hit_days", "prob"] = float((df["cap_hit_days"] > 0).mean())
    if "breach_days_eod" in df.columns:
        out.loc["breach_days_eod", "prob"] = float((df["breach_days_eod"] > 0).mean())
    return out


def realised_path_metrics(
    target_weights: pd.Series,
    oos_prices: pd.DataFrame,
    *,
    policies: list[str] | None = None,
    vol_baseline: pd.Series | None = None,
    train_mkt_returns: pd.Series | None = None,
    regime_ids_realised: pd.Series | None = None,
) -> dict[str, dict]:
    """Run the same policies on the realised OOS price window.

    regime_ids_realised lets the caller pass the pipeline's universe-based regime
    series so the realised RegimeRiskGate matches the OOS scorecard.
    """
    policies = policies or ["BH", "HardCapRB", "RiskGrowthRB", "RegimeRiskGate"]
    tickers = [t for t in target_weights.index if t in oos_prices.columns]
    px = oos_prices[tickers].ffill().dropna()
    tw = target_weights.reindex(tickers).astype(float)
    if vol_baseline is None:
        raise ValueError("vol_baseline required")
    regime_ids = regime_ids_realised
    if regime_ids is None and "RegimeRiskGate" in policies and train_mkt_returns is not None:
        regime_ids = simulated_regime_ids(px, train_mkt_returns)
    out = {}
    for name in policies:
        out[name] = policy_path_metrics(
            tw, px, name, vol_baseline, regime_ids if name == "RegimeRiskGate" else None, keep_nav=True
        )
    return out


def percentile_of_realised(realised_value: float, simulated: pd.Series) -> float:
    """Empirical percentile of the realised value inside the simulated distribution."""
    s = simulated.astype(float).dropna()
    if len(s) == 0 or not np.isfinite(realised_value):
        return float("nan")
    return float((s <= realised_value).mean())


def nav_fan_from_paths(
    prices: np.ndarray,
    dates: pd.DatetimeIndex,
    tickers: list[str],
    target_weights: pd.Series,
    *,
    policy: str = "HardCapRB",
    vol_baseline: pd.Series | None = None,
    train_mkt_returns: pd.Series | None = None,
    max_paths: int = 500,
) -> pd.DataFrame:
    """NAV fan chart data: percentiles of NAV over time for one policy (serial)."""
    from .mc_weights import replay_nav_with_weights

    n = min(prices.shape[0], max_paths)
    tw = target_weights.reindex(tickers).astype(float)
    if vol_baseline is None:
        raise ValueError("vol_baseline required")
    navs = np.empty((n, len(dates)))
    for i in range(n):
        px = _path_to_frame(prices[i], dates, tickers)
        rid = None
        if policy == "RegimeRiskGate" and train_mkt_returns is not None:
            rid = simulated_regime_ids(px, train_mkt_returns)
        rr = replay_nav_with_weights(tw, px, policy, vol_baseline=vol_baseline, regime_ids=rid, base_weights=tw)
        navs[i] = rr["nav"].reindex(dates).values.astype(float)
    q = np.nanpercentile(navs, [5, 25, 50, 75, 95], axis=0)
    return pd.DataFrame(
        {"p05": q[0], "p25": q[1], "p50": q[2], "p75": q[3], "p95": q[4], "mean": np.nanmean(navs, axis=0)},
        index=dates,
    )
