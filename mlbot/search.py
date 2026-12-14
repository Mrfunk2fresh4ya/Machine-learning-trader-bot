"""Walk-forward search for per-symbol settings (timeframes and trade geometry).

How it avoids fooling itself:

1. The newest ``holdout`` share of the data is set aside and never used to choose anything.
2. The rest is split into ``folds + 1`` time-ordered blocks. For each fold the model is trained
   on all blocks before it and trades the next block (with a purge gap), exactly as the live bot
   would: same trust gate, same cost filter, spread + commission charged on every trade.
3. Candidates are ranked by a conservative score, the mean trade result minus one standard
   error, on all out-of-sample fold trades pooled. A candidate needs ``min_trades`` trades and a
   positive score to be eligible.
4. The best eligible candidate is trained once more on everything before the holdout and traded
   on the holdout. It is recommended only if it is still profitable there.

Several candidates are tried, so even the winner's fold score is optimistic; the holdout is the
honest number. No result here is a promise about the future.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .backtest import trade_period
from .config import BotConfig
from .features import triple_barrier_labels
from .model import SignalModel
from .pipeline import columns_for, features_for

# Base timeframe -> the context timeframes used with it.
TIMEFRAME_SETS: Dict[str, List[str]] = {"M5": ["M15", "H1"], "M15": ["H1", "H4"], "H1": ["H4", "D1"]}
# (sl_atr, tp_atr, horizon_bars)
GEOMETRIES = [(1.5, 3.0, 36), (1.0, 2.0, 24), (2.0, 2.0, 24), (1.0, 1.5, 12)]
QUICK_GEOMETRIES = [(1.5, 3.0, 36), (1.0, 2.0, 24)]


def candidates(quick: bool = False) -> List[Dict]:
    geos = QUICK_GEOMETRIES if quick else GEOMETRIES
    return [
        {"base_timeframe": base, "context_timeframes": list(ctx), "sl_atr": sl, "tp_atr": tp, "horizon_bars": h}
        for base, ctx in TIMEFRAME_SETS.items()
        for sl, tp, h in geos
    ]


def label(c: Dict) -> str:
    return f"{c['base_timeframe']}+{'/'.join(c['context_timeframes'])} SL{c['sl_atr']:g} TP{c['tp_atr']:g} H{c['horizon_bars']}"


@dataclass
class Score:
    overrides: Dict
    trades: int = 0
    mean_r: float = 0.0
    se_r: float = float("inf")
    folds_positive: int = 0
    folds: int = 0
    note: str = ""
    holdout_trades: int = 0
    holdout_mean_r: Optional[float] = None
    holdout_total_r: Optional[float] = None
    r: List[float] = field(default_factory=list, repr=False)

    @property
    def score(self) -> float:
        return self.mean_r - self.se_r if self.trades > 1 else float("-inf")

    def eligible(self, min_trades: int) -> bool:
        return self.trades >= min_trades and self.score > 0

    def line(self) -> str:
        if self.note:
            return f"  {label(self.overrides):34s} {self.note}"
        s = f"{self.score:+.2f}" if math.isfinite(self.score) else "  n/a"
        return (f"  {label(self.overrides):34s} {self.trades:4d} trades  avg {self.mean_r:+.2f}R  "
                f"score {s}  folds+ {self.folds_positive}/{self.folds}")


@dataclass
class SearchResult:
    symbol: str
    scores: List[Score]
    best: Optional[Score]
    recommended: bool
    reason: str

    def report(self) -> str:
        lines = [f"{self.symbol}: walk-forward search ({len(self.scores)} candidates), best out-of-sample:"]
        lines += [s.line() for s in sorted(self.scores, key=lambda s: s.score, reverse=True)[:3]]
        if self.best is not None and self.best.holdout_mean_r is not None:
            lines.append(f"  holdout for {label(self.best.overrides)}: {self.best.holdout_trades} trades, "
                         f"avg {self.best.holdout_mean_r:+.2f}R, total {self.best.holdout_total_r:+.1f}R")
        lines.append(f"  -> {'RECOMMENDED' if self.recommended else 'nothing recommended'}: {self.reason}")
        return "\n".join(lines)


def _signals(cfg: BotConfig, model: SignalModel, X: pd.DataFrame, start: int, stop: int):
    part = X.iloc[start:stop]
    valid = ~part.isna().any(axis=1).to_numpy()
    sides = np.zeros(len(part), dtype=int)
    if valid.any():
        s, _ = model.signals(part[valid])
        sides[valid] = s
    allowed = {side: model.is_trusted(side, cfg.breakeven_winrate, cfg.min_edge, cfg.min_validation_signals)
               for side in (1, -1)}
    return sides, allowed


def _trade(cfg, symbol, X, y, meta, train_end, test_start, test_stop, cost_price) -> List[float]:
    """Train on rows before ``train_end``, trade ``test_start..test_stop``; returns trade results in R."""
    model = SignalModel.train(symbol, X.iloc[:train_end], y.iloc[:train_end], columns_for(cfg),
                              horizon=cfg.horizon_bars, threshold=cfg.min_confidence)
    sides, allowed = _signals(cfg, model, X, test_start, test_stop)
    rows = trade_period(cfg, meta, sides, allowed, test_start, test_stop, spread_price=cost_price)
    return [row["r"] for row in rows]


def evaluate(cfg: BotConfig, symbol: str, frames: Dict[str, pd.DataFrame], overrides: Dict,
             cost_price: Optional[float], folds: int = 4, holdout: float = 0.2) -> Score:
    """Score one candidate on the walk-forward folds (the holdout is left untouched)."""
    c = replace(cfg, **overrides)
    score = Score(overrides)
    X, meta = features_for(c, {tf: frames[tf] for tf in [c.base_timeframe, *c.context_timeframes]})
    y = triple_barrier_labels(meta, c.horizon_bars, c.sl_atr, c.tp_atr)
    first = int(np.argmax(~X.isna().any(axis=1).to_numpy()))  # first row with all features warmed up
    n = len(X)
    search_end = first + int((n - first) * (1 - holdout))
    block = (search_end - first) // (folds + 1)
    if block < 2 * c.horizon_bars:
        score.note = "not enough history"
        return score
    for k in range(1, folds + 1):
        train_end = first + k * block
        test_stop = first + (k + 1) * block if k < folds else search_end
        try:
            # Train on labels that end before the test block; stop entering trades one horizon before
            # the block ends, so no trade's exit reaches into the next block (or the holdout).
            r = _trade(c, symbol, X, y, meta, train_end - c.horizon_bars, train_end,
                       test_stop - c.horizon_bars, cost_price)
        except ValueError:
            continue  # too few rows / one class in an early fold
        score.folds += 1
        score.folds_positive += int(sum(r) > 0)
        score.r.extend(r)
    if not score.folds:
        score.note = "not enough history"
        return score
    arr = np.asarray(score.r, float)
    score.trades = len(arr)
    if len(arr):
        score.mean_r = float(arr.mean())
        score.se_r = float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else float("inf")
    return score


def holdout_test(cfg: BotConfig, symbol: str, frames: Dict[str, pd.DataFrame], score: Score,
                 cost_price: Optional[float], holdout: float = 0.2) -> None:
    c = replace(cfg, **score.overrides)
    X, meta = features_for(c, {tf: frames[tf] for tf in [c.base_timeframe, *c.context_timeframes]})
    y = triple_barrier_labels(meta, c.horizon_bars, c.sl_atr, c.tp_atr)
    first = int(np.argmax(~X.isna().any(axis=1).to_numpy()))
    n = len(X)
    search_end = first + int((n - first) * (1 - holdout))
    r = _trade(c, symbol, X, y, meta, search_end - c.horizon_bars, search_end, n, cost_price)
    score.holdout_trades = len(r)
    score.holdout_mean_r = float(np.mean(r)) if r else 0.0
    score.holdout_total_r = float(np.sum(r))


def search(cfg: BotConfig, symbol: str, frames: Dict[str, pd.DataFrame], cost_price: Optional[float],
           grid: Optional[Sequence[Dict]] = None, folds: int = 4, holdout: float = 0.2,
           min_trades: int = 30, min_holdout_trades: int = 10,
           progress: Callable[[str], None] = lambda s: None) -> SearchResult:
    """``frames`` must hold every timeframe any candidate uses."""
    grid = list(grid) if grid is not None else candidates()
    scores = []
    for overrides in grid:
        if any(tf not in frames for tf in [overrides["base_timeframe"], *overrides["context_timeframes"]]):
            scores.append(Score(overrides, note="timeframe not available"))
            continue
        try:
            s = evaluate(cfg, symbol, frames, overrides, cost_price, folds, holdout)
        except ValueError as exc:
            s = Score(overrides, note=str(exc))
        progress(s.line())
        scores.append(s)
    eligible = [s for s in scores if s.eligible(min_trades)]
    if not eligible:
        return SearchResult(symbol, scores, None, False,
                            f"no candidate made money out of sample with at least {min_trades} trades")
    best = max(eligible, key=lambda s: s.score)
    holdout_test(cfg, symbol, frames, best, cost_price, holdout)
    if best.holdout_trades < min_holdout_trades:
        return SearchResult(symbol, scores, best, False,
                            f"best candidate made only {best.holdout_trades} trades on the holdout (need {min_holdout_trades})")
    if best.holdout_mean_r <= 0:
        return SearchResult(symbol, scores, best, False, "best candidate lost money on the untouched holdout")
    return SearchResult(symbol, scores, best, True,
                        f"{label(best.overrides)} was profitable in walk-forward folds and on the holdout")
