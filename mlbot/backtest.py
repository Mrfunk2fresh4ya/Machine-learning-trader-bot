"""Walk-forward backtest: train on older data, trade the newer data bar by bar."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .config import BotConfig
from .features import simulate_trade, triple_barrier_labels
from .model import SignalModel
from .pipeline import columns_for, features_for


@dataclass
class BacktestResult:
    symbol: str
    trades: int
    win_rate: float
    avg_r: float
    total_r: float
    profit_factor: float
    max_drawdown_r: float
    first_bar: Optional[pd.Timestamp]
    last_bar: Optional[pd.Timestamp]
    model_report: object
    trade_log: pd.DataFrame

    def summary(self) -> str:
        if not self.trades:
            return f"{self.symbol}: no trades in the test period ({self.first_bar} .. {self.last_bar})"
        return (
            f"{self.symbol}: {self.trades} trades {self.first_bar:%Y-%m-%d} .. {self.last_bar:%Y-%m-%d} | "
            f"win {self.win_rate:.0%} | avg {self.avg_r:+.2f}R | total {self.total_r:+.1f}R | "
            f"PF {self.profit_factor:.2f} | max DD {self.max_drawdown_r:.1f}R"
        )


def trade_period(
    cfg: BotConfig,
    meta: pd.DataFrame,
    sides: np.ndarray,
    allowed: Dict[int, bool],
    start: int,
    stop: int,
    cost_atr: Optional[float] = None,
    spread_price: Optional[float] = None,
) -> List[dict]:
    """Trade rows ``start..stop-1`` of ``meta`` one position at a time.

    ``sides[k]`` is the signal at row ``start + k``. Each trade pays a cost: ``cost_atr`` x ATR
    if given, else ``spread_price`` (price units) converted at that bar's ATR, else config
    ``spread_atr`` x ATR. Trades costing more than ``max_cost_r`` of the stop are skipped, as live.
    """
    rows: List[dict] = []
    i = 0
    n = len(meta)
    while start + i < stop:
        side = int(sides[i])
        idx = start + i
        if side == 0 or not allowed[side] or idx >= n - 1:
            i += 1
            continue
        if cost_atr is not None:
            cost = cost_atr
        elif spread_price is not None:
            cost = spread_price / float(meta["atr"].iloc[idx])
        else:
            cost = cfg.spread_atr
        if cfg.max_cost_r > 0 and cost / cfg.sl_atr > cfg.max_cost_r:
            i += 1  # the live engine would skip this trade as too expensive
            continue
        r, exit_idx = simulate_trade(side, idx, meta, cfg.horizon_bars, cfg.sl_atr, cfg.tp_atr, cost)
        rows.append({"entry_time": meta["close_time"].iloc[idx], "side": side, "r": r,
                     "exit_time": meta["close_time"].iloc[exit_idx]})
        i = exit_idx - start + 1
    return rows


def backtest(
    cfg: BotConfig,
    symbol: str,
    frames: Dict[str, pd.DataFrame],
    train_fraction: float = 0.7,
    cost_atr: Optional[float] = None,
    only_trusted: bool = True,
    spread_price: Optional[float] = None,
) -> BacktestResult:
    """Each trade pays a cost: ``cost_atr`` x ATR if given, else ``spread_price`` (in price
    units, e.g. the broker's current spread) converted at that bar's ATR, else config
    ``spread_atr`` x ATR."""
    X, meta = features_for(cfg, frames)
    y = triple_barrier_labels(meta, cfg.horizon_bars, cfg.sl_atr, cfg.tp_atr)
    n = len(X)
    split = int(n * train_fraction)
    model = SignalModel.train(
        symbol, X.iloc[:split], y.iloc[:split], columns_for(cfg),
        horizon=cfg.horizon_bars, threshold=cfg.min_confidence,
    )

    start = split + cfg.horizon_bars  # purge: no label overlap with training data
    test = X.iloc[start:]
    valid = ~test.isna().any(axis=1).to_numpy()
    sides = np.zeros(len(test), dtype=int)
    if valid.any():
        s, _ = model.signals(test[valid])
        sides[valid] = s
    allowed = {
        side: (not only_trusted)
        or model.is_trusted(side, cfg.breakeven_winrate, cfg.min_edge, cfg.min_validation_signals)
        for side in (1, -1)
    }

    rows = trade_period(cfg, meta, sides, allowed, start, n, cost_atr, spread_price)
    log = pd.DataFrame(rows, columns=["entry_time", "side", "r", "exit_time"])
    r = log["r"].to_numpy(float)
    equity = np.cumsum(r)
    drawdown = float(np.max(np.maximum.accumulate(np.concatenate([[0.0], equity]))[1:] - equity)) if len(r) else 0.0
    gains, losses = r[r > 0].sum(), -r[r < 0].sum()
    return BacktestResult(
        symbol=symbol,
        trades=len(r),
        win_rate=float((r > 0).mean()) if len(r) else 0.0,
        avg_r=float(r.mean()) if len(r) else 0.0,
        total_r=float(r.sum()),
        profit_factor=float(gains / losses) if losses > 0 else float("inf") if gains > 0 else 0.0,
        max_drawdown_r=drawdown,
        first_bar=meta["time"].iloc[start] if start < n else None,
        last_bar=meta["time"].iloc[-1] if n else None,
        model_report=model.report,
        trade_log=log,
    )
