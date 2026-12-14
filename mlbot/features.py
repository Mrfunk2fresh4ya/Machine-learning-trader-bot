"""Feature building and trade labelling, shared by training, live trading and backtests.

Look-ahead rules:
* MT5 bar timestamps are bar *open* times. A bar is only known once it closes,
  at ``time + timeframe``.
* Each base bar is joined with the most recent context bar that had already
  closed at the base bar's close (``merge_asof`` backward on close time).
* Features are scale-free (ratios, ATR multiples), so one model works across
  price levels.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import TIMEFRAME_MINUTES
from .indicators import add_indicators
from .sessions import time_features as _time_features

_BASE_FEATURES = [
    "ret1",
    "ret3",
    "ret12",
    "c_ema9",
    "c_ema21",
    "c_ema50",
    "c_ema200",
    "ema9_21",
    "trend",
    "rsi",
    "atr_pct",
    "range_atr",
    "body_atr",
    "upper_wick_atr",
    "lower_wick_atr",
    "volume_ratio",
]

TIME_FEATURES = ["tod_sin", "tod_cos", "us_cash", "london", "dow"]

META_COLUMNS = ["time", "close_time", "open", "high", "low", "close", "atr", "ema9", "ema21", "ema50", "ema200"]


def feature_columns(base_tf: str, context_tfs: Sequence[str], time_features: bool = False) -> List[str]:
    cols = [f"{tf}_{name}" for tf in [base_tf, *context_tfs] for name in _BASE_FEATURES]
    if time_features:
        cols += [f"time_{name}" for name in TIME_FEATURES]
    return cols


def _tf_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    d = add_indicators(df)
    c, a = d["close"], d["atr"]
    top = d[["open", "close"]].max(axis=1)
    bottom = d[["open", "close"]].min(axis=1)
    f = pd.DataFrame(index=d.index)
    f["ret1"] = c.pct_change(1)
    f["ret3"] = c.pct_change(3)
    f["ret12"] = c.pct_change(12)
    f["c_ema9"] = c / d["ema9"] - 1
    f["c_ema21"] = c / d["ema21"] - 1
    f["c_ema50"] = c / d["ema50"] - 1
    f["c_ema200"] = c / d["ema200"] - 1
    f["ema9_21"] = d["ema9"] / d["ema21"] - 1
    f["trend"] = np.sign(d["ema50"] - d["ema200"])
    f["rsi"] = d["rsi"] / 100
    f["atr_pct"] = a / c
    f["range_atr"] = (d["high"] - d["low"]) / a
    f["body_atr"] = (d["close"] - d["open"]) / a
    f["upper_wick_atr"] = (d["high"] - top) / a
    f["lower_wick_atr"] = (bottom - d["low"]) / a
    f["volume_ratio"] = d["volume_ratio"]
    f = f.replace([np.inf, -np.inf], np.nan)
    return f, d


def build_features(
    frames: Dict[str, pd.DataFrame], base_tf: str, context_tfs: Sequence[str], time_features: bool = False
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build the feature matrix for every base bar.

    ``frames`` maps timeframe -> OHLCV frame with columns time (bar open),
    open, high, low, close, tick_volume. Returns ``(X, meta)`` with the same
    row order: X holds the model features, meta the base bar prices and
    indicators needed for labelling, exits and charts.
    """
    base = frames[base_tf].sort_values("time").reset_index(drop=True)
    base_feats, base_ind = _tf_features(base)
    meta = base_ind.copy()
    meta["close_time"] = meta["time"] + pd.Timedelta(minutes=TIMEFRAME_MINUTES[base_tf])
    meta = meta[META_COLUMNS]

    X = base_feats.add_prefix(f"{base_tf}_")
    keys = meta[["close_time"]]
    for tf in context_tfs:
        ctx = frames[tf].sort_values("time").reset_index(drop=True)
        ctx_feats, _ = _tf_features(ctx)
        ctx_feats = ctx_feats.add_prefix(f"{tf}_")
        ctx_feats["close_time"] = ctx["time"] + pd.Timedelta(minutes=TIMEFRAME_MINUTES[tf])
        joined = pd.merge_asof(keys, ctx_feats, on="close_time", direction="backward")
        X = pd.concat([X, joined.drop(columns="close_time")], axis=1)

    if time_features:
        # Times are UTC; the features describe the bar's close (known when the bar closes).
        X = pd.concat([X, _time_features(meta["close_time"]).add_prefix("time_")], axis=1)
    return X[feature_columns(base_tf, context_tfs, time_features)], meta


def _first_hit(hit_win: np.ndarray, hit_loss: np.ndarray) -> int:
    """1 if the win barrier is hit strictly first, -1 if the loss barrier is hit
    first or in the same bar (assume the worst), 0 if neither."""
    win = int(np.argmax(hit_win)) if hit_win.any() else None
    loss = int(np.argmax(hit_loss)) if hit_loss.any() else None
    if loss is not None and (win is None or loss <= win):
        return -1
    if win is not None:
        return 1
    return 0


def triple_barrier_labels(meta: pd.DataFrame, horizon: int, sl_atr: float, tp_atr: float) -> pd.Series:
    """Label each bar with the trade that would have won if entered at its close.

    1  -> a long with TP = tp_atr*ATR, SL = sl_atr*ATR hits TP first within ``horizon`` bars
    -1 -> the mirrored short hits its TP first
    0  -> neither (loss or time-out)
    NaN for bars without a full horizon ahead or without ATR.
    """
    high = meta["high"].to_numpy(float)
    low = meta["low"].to_numpy(float)
    close = meta["close"].to_numpy(float)
    atr = meta["atr"].to_numpy(float)
    n = len(close)
    labels = np.full(n, np.nan)
    for i in range(n - horizon):
        a = atr[i]
        if not np.isfinite(a) or a <= 0:
            continue
        hs = high[i + 1 : i + 1 + horizon]
        ls = low[i + 1 : i + 1 + horizon]
        c = close[i]
        if _first_hit(hs >= c + tp_atr * a, ls <= c - sl_atr * a) == 1:
            labels[i] = 1
        elif _first_hit(ls <= c - tp_atr * a, hs >= c + sl_atr * a) == 1:
            labels[i] = -1
        else:
            labels[i] = 0
    return pd.Series(labels, index=meta.index, name="label")


def simulate_trade(
    side: int,
    entry_index: int,
    meta: pd.DataFrame,
    horizon: int,
    sl_atr: float,
    tp_atr: float,
    cost_atr: float = 0.0,
) -> Tuple[float, int]:
    """Simulate one trade entered at the close of ``entry_index``.

    Returns (result in R, exit index) where 1R is the stop-loss distance.
    Uses the same worst-case same-bar rule as the labels.
    """
    a = float(meta["atr"].iloc[entry_index])
    entry = float(meta["close"].iloc[entry_index])
    sl = entry - side * sl_atr * a
    tp = entry + side * tp_atr * a
    end = min(entry_index + horizon, len(meta) - 1)
    for j in range(entry_index + 1, end + 1):
        hi = float(meta["high"].iloc[j])
        lo = float(meta["low"].iloc[j])
        hit_sl = lo <= sl if side == 1 else hi >= sl
        hit_tp = hi >= tp if side == 1 else lo <= tp
        if hit_sl:
            return -1.0 - cost_atr / sl_atr, j
        if hit_tp:
            return tp_atr / sl_atr - cost_atr / sl_atr, j
    exit_price = float(meta["close"].iloc[end])
    return side * (exit_price - entry) / (sl_atr * a) - cost_atr / sl_atr, end
