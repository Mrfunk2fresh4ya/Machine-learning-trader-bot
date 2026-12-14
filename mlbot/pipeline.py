"""Glue shared by the engine, the CLI trainer and the backtester."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd

from .config import BotConfig
from .features import build_features, feature_columns, triple_barrier_labels
from .model import SignalModel


def columns_for(cfg: BotConfig):
    return feature_columns(cfg.base_timeframe, cfg.context_timeframes, cfg.time_features)


def features_for(cfg: BotConfig, frames: Dict[str, pd.DataFrame]):
    return build_features(frames, cfg.base_timeframe, cfg.context_timeframes, cfg.time_features)


def model_path(cfg: BotConfig, symbol: str) -> Path:
    return Path(cfg.model_dir) / f"{symbol}.joblib"


def fetch_frames(market, symbol: str, count: int) -> Dict[str, pd.DataFrame]:
    """Bars for every configured timeframe (continuous back-adjusted series for futures roots)."""
    return market.frames(symbol, count)


def train_from_frames(cfg: BotConfig, symbol: str, frames: Dict[str, pd.DataFrame]) -> SignalModel:
    X, meta = features_for(cfg, frames)
    y = triple_barrier_labels(meta, cfg.horizon_bars, cfg.sl_atr, cfg.tp_atr)
    return SignalModel.train(
        symbol,
        X,
        y,
        columns_for(cfg),
        horizon=cfg.horizon_bars,
        threshold=cfg.min_confidence,
    )


def describe(model: SignalModel, cfg: BotConfig) -> str:
    r = model.report
    be = cfg.breakeven_winrate

    def side(name, n, p, base, s):
        if not n:
            return f"{name}: no signals"
        ok = model.is_trusted(s, be, cfg.min_edge, cfg.min_validation_signals)
        return f"{name}: {n} signals, {p:.0%} won (all bars {base:.0%}) -> {'TRADABLE' if ok else 'not tradable'}"

    return (
        f"{model.symbol}: trained on {r.n_train} bars, tested on newest {r.n_test}. "
        f"Break-even win rate {be:.0%}. "
        + side("Long", r.long_signals, r.long_precision, r.base_rate_long, 1)
        + "; "
        + side("Short", r.short_signals, r.short_precision, r.base_rate_short, -1)
    )
