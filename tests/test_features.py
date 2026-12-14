import numpy as np
import pandas as pd

from mlbot.config import TIMEFRAME_MINUTES
from mlbot.features import build_features, feature_columns, simulate_trade, triple_barrier_labels
from mlbot.indicators import atr, rsi


def test_rsi_bounds_and_extremes():
    rising = pd.Series(np.arange(1.0, 60.0))
    assert rsi(rising).dropna().eq(100).all()
    flat = pd.Series(np.full(40, 5.0))
    assert rsi(flat).dropna().eq(50).all()
    noisy = pd.Series(np.cumsum(np.random.default_rng(1).normal(size=500)) + 100)
    r = rsi(noisy).dropna()
    assert ((r >= 0) & (r <= 100)).all()


def test_atr_positive_and_not_backfilled(frames):
    a = atr(frames["M5"])
    assert a.iloc[:13].isna().all()
    assert (a.dropna() > 0).all()


def test_feature_columns_stable(frames):
    X, meta = build_features(frames, "M5", ["M15", "H1"])
    assert list(X.columns) == feature_columns("M5", ["M15", "H1"])
    assert len(X) == len(meta) == len(frames["M5"])
    assert not np.isinf(X.to_numpy(dtype=float)).any()


def test_no_lookahead(frames):
    """Changing anything that closes after T must not change features of bars closing at or before T."""
    X, meta = build_features(frames, "M5", ["M15", "H1"])
    cutoff = meta["close_time"].iloc[len(meta) // 2] + pd.Timedelta(minutes=5)  # mid-H1 on purpose

    tampered = {}
    for tf, df in frames.items():
        df = df.copy()
        closes_after = df["time"] + pd.Timedelta(minutes=TIMEFRAME_MINUTES[tf]) > cutoff
        df.loc[closes_after, ["open", "high", "low", "close"]] *= 3.0
        df.loc[closes_after, "tick_volume"] *= 7
        tampered[tf] = df
    X2, _ = build_features(tampered, "M5", ["M15", "H1"])

    known = (meta["close_time"] <= cutoff).to_numpy()
    pd.testing.assert_frame_equal(X[known], X2[known])
    assert not X[~known].equals(X2[~known])  # sanity: the tampering did something


def test_context_uses_only_closed_bars(frames):
    X, meta = build_features(frames, "M5", ["M15", "H1"])
    h1 = frames["H1"].set_index("time")
    # Base bar opening 10:05 closes 10:10. The last closed H1 bar then is 09:00-10:00.
    i = meta.index[meta["time"] == pd.Timestamp("2024-01-10 10:05")][0]
    expected_close = h1.loc[pd.Timestamp("2024-01-10 09:00"), "close"]
    prev_close = h1.loc[pd.Timestamp("2024-01-10 08:00"), "close"]
    assert np.isclose(X.loc[i, "H1_ret1"], expected_close / prev_close - 1)


def _meta(high, low, close, a=1.0):
    n = len(close)
    return pd.DataFrame({"high": high, "low": low, "close": close, "atr": [a] * n,
                         "close_time": pd.date_range("2024", periods=n, freq="5min")})


def test_triple_barrier_labels():
    # Bar 0 closes at 100. Long TP=103, SL=98.5 ; short TP=97, SL=101.5 (ATR 1, sl 1.5, tp 3).
    long_win = _meta([100, 101, 103.5, 100], [100, 99.5, 101, 100], [100, 100.5, 103, 100])
    assert triple_barrier_labels(long_win, 3, 1.5, 3.0).iloc[0] == 1
    short_win = _meta([100, 100.5, 99, 100], [100, 98, 96.5, 100], [100, 99, 97, 100])
    assert triple_barrier_labels(short_win, 3, 1.5, 3.0).iloc[0] == -1
    both_same_bar = _meta([100, 104, 100, 100], [100, 98, 100, 100], [100, 100, 100, 100])
    assert triple_barrier_labels(both_same_bar, 3, 1.5, 3.0).iloc[0] == 0  # worst case: loss
    timeout = _meta([100, 100.5, 100.5, 100.5], [100, 99.5, 99.5, 99.5], [100, 100, 100, 100])
    labels = triple_barrier_labels(timeout, 3, 1.5, 3.0)
    assert labels.iloc[0] == 0
    assert labels.iloc[1:].isna().all()  # no full horizon ahead


def test_simulate_trade_r_multiples():
    m = _meta([100, 101, 103.5, 100], [100, 99.5, 101, 100], [100, 100.5, 103, 100])
    r, exit_idx = simulate_trade(1, 0, m, 3, 1.5, 3.0)
    assert (r, exit_idx) == (2.0, 2)
    r, _ = simulate_trade(-1, 0, m, 3, 1.5, 3.0, cost_atr=0.15)
    assert np.isclose(r, -1.1)
