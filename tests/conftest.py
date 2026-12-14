import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

RULES = {"M5": "5min", "M15": "15min", "H1": "60min"}


def make_frames(days: int = 30, seed: int = 0, start: str = "2024-01-01") -> dict:
    """Consistent multi-timeframe OHLCV built from one synthetic 1-minute random walk."""
    rng = np.random.default_rng(seed)
    n = days * 24 * 60
    idx = pd.date_range(start, periods=n, freq="1min")
    price = 100 * np.exp(np.cumsum(rng.normal(0, 0.0008, n)))
    m1 = pd.DataFrame({"close": price}, index=idx)
    m1["open"] = m1["close"].shift(fill_value=price[0])
    noise = np.abs(rng.normal(0, 0.0004, n)) * price
    m1["high"] = m1[["open", "close"]].max(axis=1) + noise
    m1["low"] = m1[["open", "close"]].min(axis=1) - noise
    m1["tick_volume"] = rng.integers(10, 100, n)
    frames = {}
    for tf, rule in RULES.items():
        agg = m1.resample(rule, label="left", closed="left").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "tick_volume": "sum"}
        )
        frames[tf] = agg.dropna().reset_index(names="time")
    return frames


@pytest.fixture
def frames():
    return make_frames()
