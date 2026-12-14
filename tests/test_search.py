import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from conftest import make_frames
from mlbot.config import BotConfig
from mlbot.features import build_features
from mlbot.search import Score, evaluate, search

M5 = {"base_timeframe": "M5", "context_timeframes": ["M15", "H1"], "sl_atr": 1.5, "tp_atr": 3.0, "horizon_bars": 36}


@pytest.fixture(scope="module")
def long_frames():
    return make_frames(days=45, seed=3)


# ------------------------------------------------------------------- config
def test_symbol_overrides_apply_and_validate(tmp_path):
    cfg = BotConfig(symbol_overrides={"MGC": {"base_timeframe": "M15", "context_timeframes": ["H1", "H4"], "sl_atr": 1.0}})
    cfg.validate()
    c = cfg.for_symbol("MGC")
    assert (c.base_timeframe, c.context_timeframes, c.sl_atr) == ("M15", ["H1", "H4"], 1.0)
    assert cfg.for_symbol("MES").base_timeframe == "M5"
    path = tmp_path / "c.json"
    cfg.save(path)
    assert BotConfig.load(path).for_symbol("MGC").base_timeframe == "M15"

    with pytest.raises(ValueError, match="not a per-symbol setting"):
        BotConfig(symbol_overrides={"MGC": {"magic": 1}}).validate()
    with pytest.raises(ValueError, match=r"symbol_overrides\[MGC\].*context timeframe M5"):
        BotConfig(symbol_overrides={"MGC": {"base_timeframe": "M15", "context_timeframes": ["M5"]}}).validate()


# ------------------------------------------------------------------- search
def test_holdout_cannot_influence_fold_scores(long_frames):
    """Change every price in the holdout: the fold scores used for choosing must not move."""
    cfg = BotConfig(min_validation_signals=1, min_edge=-1.0)  # trade every signal, so there is something to compare
    base = evaluate(cfg, "SYN", long_frames, M5, cost_price=0.0, folds=2, holdout=0.2)
    assert base.trades > 0

    X, meta = build_features(long_frames, "M5", ["M15", "H1"], cfg.time_features)
    first = int(np.argmax(~X.isna().any(axis=1).to_numpy()))
    cutoff = meta["time"].iloc[first + int((len(X) - first) * 0.8)]
    rng = np.random.default_rng(9)
    altered = {}
    for tf, df in long_frames.items():
        df = df.copy()
        late = df["time"] >= cutoff
        k = rng.uniform(0.8, 1.2, late.sum())
        for col in ["open", "high", "low", "close"]:
            df.loc[late, col] = df.loc[late, col] * k
        altered[tf] = df
    again = evaluate(cfg, "SYN", altered, M5, cost_price=0.0, folds=2, holdout=0.2)
    assert again.r == pytest.approx(base.r)


def test_random_walk_gets_no_recommendation(long_frames):
    grid = [M5, dict(M5, sl_atr=1.0, tp_atr=2.0, horizon_bars=24)]
    result = search(BotConfig(), "SYN", long_frames, cost_price=0.02, grid=grid, folds=2)
    assert not result.recommended
    assert "SYN: walk-forward search (2 candidates), best out-of-sample:" in result.report()


def test_missing_timeframe_is_reported(long_frames):
    grid = [{"base_timeframe": "H1", "context_timeframes": ["H4", "D1"], "sl_atr": 1.5, "tp_atr": 3.0, "horizon_bars": 36}]
    result = search(BotConfig(), "SYN", long_frames, cost_price=0.0, grid=grid)
    assert result.scores[0].note == "timeframe not available" and not result.recommended


def test_score_is_conservative():
    s = Score(M5, trades=40, mean_r=0.10, se_r=0.15)
    assert s.score == pytest.approx(-0.05) and not s.eligible(30)
    assert Score(M5, trades=40, mean_r=0.3, se_r=0.1).eligible(30)
    assert not Score(M5, trades=20, mean_r=0.3, se_r=0.1).eligible(30)


def test_search_recommends_after_positive_holdout(monkeypatch, long_frames):
    """Selection logic: eligible best -> holdout decides."""
    import mlbot.search as srch

    def fake_eval(cfg, symbol, frames, overrides, cost, folds, holdout):
        good = overrides["sl_atr"] == 1.0
        return Score(overrides, trades=60, mean_r=0.4 if good else -0.1, se_r=0.1, folds=folds)

    for holdout_r, expected in [(0.2, True), (-0.1, False)]:
        def fake_holdout(cfg, symbol, frames, score, cost, holdout, r=holdout_r):
            score.holdout_trades, score.holdout_mean_r, score.holdout_total_r = 25, r, r * 25
        monkeypatch.setattr(srch, "evaluate", fake_eval)
        monkeypatch.setattr(srch, "holdout_test", fake_holdout)
        grid = [M5, dict(M5, sl_atr=1.0, tp_atr=2.0)]
        res = srch.search(BotConfig(), "SYN", long_frames, 0.0, grid=grid)
        assert res.recommended is expected and res.best.overrides["sl_atr"] == 1.0


# -------------------------------------------------------- engine uses overrides
def test_engine_uses_symbol_geometry():
    from test_futures import WED_NOON_ET, futures_engine
    eng, broker = futures_engine(WED_NOON_ET, symbol_overrides={"MGC": {"sl_atr": 2.0, "tp_atr": 5.0}})
    eng.cycle()
    assert len(broker.orders) == 1
    _, _, _, sl_d, tp_d = broker.orders[0]
    assert tp_d / sl_d == pytest.approx(2.5)
