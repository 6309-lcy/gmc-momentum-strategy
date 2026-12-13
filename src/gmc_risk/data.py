"""Load and clean GMC allowlist prices; optional OOS download."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .rules import RULES, STOCK_ALLOWLIST, sector_of

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
OOS_DIR = ROOT / "data" / "oos"


def load_training_prices(
    raw_dir: Path | None = None,
    cutoff: str | None = None,
) -> pd.DataFrame:
    raw_dir = Path(raw_dir or RAW_DIR)
    cutoff = pd.Timestamp(cutoff or RULES.cutoff)
    files = sorted(raw_dir.glob("training_prices_*.csv"))
    if not files:
        raise FileNotFoundError(f"No training CSVs in {raw_dir}")
    frames = [pd.read_csv(p, index_col=0, parse_dates=True) for p in files]
    px = pd.concat(frames).sort_index()
    px = px[~px.index.duplicated(keep="last")]
    cols = [c for c in px.columns if c in STOCK_ALLOWLIST]
    px = px.loc[:cutoff, cols]
    return px


def returns_from_prices(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change(fill_method=None)


def eligibility_mask(
    prices: pd.DataFrame,
    min_coverage: float | None = None,
    max_abs_ret: float | None = None,
    exclude_fold: bool = False,
) -> pd.Series:
    """GMC eligibility screen on the provided training window."""
    min_coverage = RULES.min_coverage if min_coverage is None else min_coverage
    max_abs_ret = RULES.max_abs_daily_return if max_abs_ret is None else max_abs_ret
    r = returns_from_prices(prices)
    valid = (r.notna().mean() >= min_coverage) & (r.abs().max() <= max_abs_ret) & (prices.min() > 0)
    if exclude_fold and "FOLD" in valid.index and prices.index.max() >= pd.Timestamp("2026-04-27"):
        valid.loc["FOLD"] = False
    return valid.fillna(False)


def prepare_window(
    prices: pd.DataFrame, exclude_fold: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Return cleaned prices, filled returns, and eligibility mask for a decision window."""
    valid = eligibility_mask(prices, exclude_fold=exclude_fold)
    p = prices.loc[:, valid].ffill()
    r = returns_from_prices(p).fillna(0.0)
    return p, r, valid


def download_oos_prices(
    tickers: list[str],
    start: str = "2026-05-01",
    end: str = "2026-12-12",
    cache_path: Path | None = None,
) -> pd.DataFrame:
    """Download adjusted closes for OOS evaluation. Selection must not use these prices."""
    import yfinance as yf

    cache_path = Path(cache_path or (OOS_DIR / "oos_prices.csv"))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        px = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        missing = [t for t in tickers if t not in px.columns]
        if not missing:
            return px.reindex(columns=tickers)
    data = yf.download(
        tickers, start=start, end=end, auto_adjust=True, progress=False, threads=True
    )
    if isinstance(data.columns, pd.MultiIndex):
        px = data["Close"].copy()
    else:
        px = data[["Close"]].copy()
        px.columns = tickers[:1]
    px = px.reindex(columns=tickers)
    px.to_csv(cache_path)
    return px


def fund_x_nav(benchmark_prices: pd.DataFrame) -> pd.Series:
    """Daily-rebalanced Fund X proxy: 20% ^SPGSCI + 50% URTH + 30% BNDW."""
    cols = ["^SPGSCI", "URTH", "BNDW"]
    for c in cols:
        if c not in benchmark_prices.columns:
            raise KeyError(f"Missing benchmark column {c}")
    w = pd.Series({"^SPGSCI": 0.2, "URTH": 0.5, "BNDW": 0.3})
    rets = benchmark_prices[cols].pct_change(fill_method=None)
    port = (rets * w).sum(axis=1).fillna(0.0)
    nav = (1.0 + port).cumprod() * 100.0
    nav.iloc[0] = 100.0
    return nav


def sector_series(tickers) -> pd.Series:
    return pd.Series({t: sector_of(t) for t in tickers})
