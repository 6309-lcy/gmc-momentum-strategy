import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gmc_risk.price_quality import causal_marks, classify_price_jumps, detect_price_jumps, sanitize_prices


def test_persistent_shift_is_confirmed_and_accepted():
    idx = pd.bdate_range("2026-08-17", periods=7)
    px = pd.DataFrame({"MRNA": [64.0, 63.0, 174.0, 133.0, 145.0, 139.0, 159.0]}, index=idx)
    reviewed, events = sanitize_prices(px, threshold=0.40)
    assert len(events) == 1
    assert events.iloc[0]["classification"] == "confirmed_level_shift"
    # confirmed shift: raw prices accepted from the jump day onward (no indefinite freeze)
    pd.testing.assert_series_equal(reviewed["MRNA"], px["MRNA"], check_names=False)
    # real-time marks hold the pre-jump price on the jump day and the next two closes
    causal, held = causal_marks(px, threshold=0.40)
    assert list(held["date"]) == list(idx[2:5])
    assert (causal["MRNA"].iloc[2:5] == 63.0).all()
    assert causal["MRNA"].iloc[5] == 139.0


def test_isolated_bad_print_is_replaced_only_there():
    idx = pd.bdate_range("2026-01-01", periods=7)
    px = pd.DataFrame({"XOM": [100.0, 101.0, 180.0, 102.0, 101.5, 103.0, 102.5]}, index=idx)
    reviewed, _, events, _ = classify_price_jumps(px, threshold=0.40)
    assert events.iloc[0]["classification"] == "bad_print"
    assert reviewed["XOM"].iloc[2] == 101.0
    assert reviewed["XOM"].iloc[3] == 102.0
    assert events.iloc[0]["n_replaced"] == 1


def test_missing_price_is_not_a_jump():
    idx = pd.bdate_range("2026-04-24", periods=3)
    px = pd.DataFrame({"FOLD": [14.49, 14.49, float("nan")]}, index=idx)
    reviewed, events = sanitize_prices(px)
    assert events.empty
    assert pd.isna(reviewed["FOLD"].iloc[2])


def test_detect_raw_jumps():
    idx = pd.bdate_range("2026-08-17", periods=4)
    px = pd.DataFrame({"MRNA": [64.0, 63.0, 174.0, 133.0]}, index=idx)
    flags = detect_price_jumps(px, threshold=0.40)
    assert len(flags) == 1
    assert flags.iloc[0]["ticker"] == "MRNA"
    assert flags.iloc[0]["ret"] > 1.0
