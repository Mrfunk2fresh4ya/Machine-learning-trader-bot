"""The trading engine: one worker thread owns MT5, the models and all decisions.

The GUI talks to it only through two queues: ``commands`` in, ``events`` out.
"""
from __future__ import annotations

import dataclasses
import queue
import threading
import time
import traceback
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from .broker import BrokerError, position_side
from .config import BotConfig
from .features import build_features
from .model import ModelLoadError, SignalModel
from .pipeline import columns_for, describe, fetch_frames, model_path, train_from_frames


@dataclass
class SignalState:
    symbol: str
    side: int  # 1 buy, -1 sell, 0 none
    confidence: Optional[float]
    source: str  # "model", "rule" or "none"
    validated_winrate: Optional[float]
    tradable: bool
    bar_time: Optional[pd.Timestamp]
    note: str = ""


def rule_signal(meta: pd.DataFrame) -> int:
    """EMA9/EMA21 cross on the last closed bar, only in the EMA50/EMA200 trend direction."""
    if len(meta) < 2:
        return 0
    last, prev = meta.iloc[-1], meta.iloc[-2]
    if any(pd.isna(v) for v in (last.ema9, last.ema21, prev.ema9, prev.ema21, last.ema50, last.ema200)):
        return 0
    trend = 1 if last.ema50 > last.ema200 else -1
    if prev.ema9 <= prev.ema21 and last.ema9 > last.ema21 and trend == 1:
        return 1
    if prev.ema9 >= prev.ema21 and last.ema9 < last.ema21 and trend == -1:
        return -1
    return 0


class TradingEngine:
    def __init__(self, config: BotConfig, broker: Any, events: "queue.Queue | None" = None):
        config.validate()
        self.cfg = config
        self.broker = broker
        self.events: queue.Queue = events if events is not None else queue.Queue()
        self.commands: queue.Queue = queue.Queue()
        self.trading_enabled = False
        self.models: Dict[str, SignalModel] = {}
        self.last_bar: Dict[str, pd.Timestamp] = {}
        self.last_atr: Dict[str, float] = {}
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------- lifecycle
    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="engine", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        self.commands.put(("noop",))
        if self._thread:
            self._thread.join(timeout)
        try:
            self.broker.shutdown()
        except Exception:
            pass

    def submit(self, name: str, *args: Any) -> None:
        self.commands.put((name, *args))

    def _run(self) -> None:
        next_cycle = time.monotonic()
        while not self._stop.is_set():
            try:
                cmd = self.commands.get(timeout=max(0.0, next_cycle - time.monotonic()))
            except queue.Empty:
                cmd = None
            try:
                if cmd is not None:
                    self.handle(cmd)
                    continue
                if self.broker.connected:
                    self.cycle()
            except Exception as exc:  # keep the loop alive, but say what broke
                self.log("error", f"{type(exc).__name__}: {exc}")
                self.log("debug", traceback.format_exc())
            if cmd is None:
                next_cycle = time.monotonic() + self.cfg.poll_seconds

    # ---------------------------------------------------------------- events
    def log(self, level: str, message: str) -> None:
        self.events.put(("log", level, message))

    def _emit(self, *event: Any) -> None:
        self.events.put(event)

    # -------------------------------------------------------------- commands
    def handle(self, cmd: tuple) -> None:
        name, *args = cmd
        if name == "noop":
            return
        if name == "connect":
            account = self.broker.connect(args[0] if args else self.cfg.mt5_path)
            self._emit("account", account)
            kind = "DEMO" if account["is_demo"] else "REAL MONEY"
            self.log("info", f"Connected to {account['server']} account {account['login']} ({kind})")
            self.load_models()
        elif name == "set_trading":
            self.trading_enabled = bool(args[0])
            mode = "paper" if self.cfg.paper_mode else "LIVE"
            self.log("trade", f"Auto-trading {'ON (' + mode + ')' if self.trading_enabled else 'OFF'}")
            self._emit("trading", self.trading_enabled)
        elif name == "update_config":
            new = dataclasses.replace(self.cfg, **args[0])
            new.validate()
            self.cfg = new
            self.broker.magic = new.magic
            self._emit("config", dataclasses.asdict(new))
        elif name == "train":
            self.train(args[0] if args else self.cfg.symbols)
        elif name == "close_profitable":
            self.close_bot_positions(only_profitable=True)
        elif name == "close_all":
            self.close_bot_positions(only_profitable=False)
        else:
            self.log("warning", f"Unknown command {name}")

    # ---------------------------------------------------------------- models
    def load_models(self) -> None:
        expected = columns_for(self.cfg)
        for symbol in self.cfg.symbols:
            path = model_path(self.cfg, symbol)
            if not path.exists():
                self.log("info", f"{symbol}: no model yet (click Train models)")
                continue
            try:
                self.models[symbol] = SignalModel.load(path, expected)
                self.log("info", describe(self.models[symbol], self.cfg))
            except ModelLoadError as exc:
                self.models.pop(symbol, None)
                self.log("warning", str(exc))

    def train(self, symbols) -> None:
        for symbol in symbols:
            self.log("info", f"{symbol}: training on {self.cfg.history_bars} bars per timeframe...")
            try:
                frames = fetch_frames(self.broker, self.cfg, symbol, self.cfg.history_bars)
                model = train_from_frames(self.cfg, symbol, frames)
            except (BrokerError, ValueError) as exc:
                self.log("error", f"{symbol}: training failed: {exc}")
                continue
            model.save(model_path(self.cfg, symbol))
            self.models[symbol] = model
            self.log("info", describe(model, self.cfg))
        self._emit("trained", list(self.models))

    # ----------------------------------------------------------------- cycle
    def cycle(self) -> None:
        for symbol in self.cfg.symbols:
            try:
                self.process_symbol(symbol)
            except BrokerError as exc:
                self.log("warning", f"{symbol}: {exc}")
        try:
            self.manage_positions()
        except BrokerError as exc:
            self.log("warning", f"Position management: {exc}")

    def decide(self, symbol: str, X: pd.DataFrame, meta: pd.DataFrame) -> SignalState:
        bar_time = meta["time"].iloc[-1]
        row = X.iloc[[-1]]
        if row.isna().any(axis=None):
            return SignalState(symbol, 0, None, "none", None, False, bar_time, "warming up")
        model = self.models.get(symbol)
        if model is not None:
            side, prob = model.signal(row)
            trusted = side != 0 and model.is_trusted(
                side, self.cfg.breakeven_winrate, self.cfg.min_edge, self.cfg.min_validation_signals
            )
            note = "" if side == 0 or trusted else "model has no validated edge for this side"
            return SignalState(symbol, side, prob, "model", model.report.precision(side), trusted, bar_time, note)
        if self.cfg.allow_rule_signals:
            side = rule_signal(meta)
            return SignalState(symbol, side, None, "rule", None, side != 0, bar_time, "no model: EMA-cross rule")
        return SignalState(symbol, 0, None, "none", None, False, bar_time, "no model")

    def process_symbol(self, symbol: str) -> None:
        frames = fetch_frames(self.broker, self.cfg, symbol, self.cfg.live_bars)
        X, meta = build_features(frames, self.cfg.base_timeframe, self.cfg.context_timeframes)
        atr = float(meta["atr"].iloc[-1])
        if np.isfinite(atr) and atr > 0:
            self.last_atr[symbol] = atr
        state = self.decide(symbol, X, meta)
        self._emit("signal", state)
        self._emit("chart", symbol, meta[["time", "close", "ema9", "ema21"]].tail(80).reset_index(drop=True))

        # Act at most once per closed bar, so a persisting signal cannot stack trades.
        if self.last_bar.get(symbol) == state.bar_time:
            return
        self.last_bar[symbol] = state.bar_time
        if state.side != 0 and state.tradable and symbol in self.last_atr:
            self.act(symbol, state)

    def act(self, symbol: str, state: SignalState) -> None:
        side_name = "BUY" if state.side == 1 else "SELL"
        if not self.trading_enabled:
            self.log("signal", f"{symbol} {side_name} signal ({state.source}); auto-trading is off")
            return
        positions = self.broker.positions()
        mine = [p for p in positions if p.symbol == symbol]
        opposite = [p for p in mine if position_side(p) != state.side]
        same = [p for p in mine if position_side(p) == state.side]
        paper = "[PAPER] " if self.cfg.paper_mode else ""

        for p in opposite:
            self.log("trade", f"{paper}{symbol}: closing #{p.ticket} on opposite {side_name} signal")
            if not self.cfg.paper_mode:
                res = self.broker.close(p, "ML bot reverse")
                if not res.ok:
                    self.log("error", f"{symbol}: close #{p.ticket} failed: {res.message}")
                    return  # don't open the other way while the old trade is still on
        if len(same) >= self.cfg.max_positions_per_symbol:
            self.log("info", f"{symbol}: already {len(same)} {side_name} position(s), limit reached")
            return
        open_count = len(positions) - (0 if self.cfg.paper_mode else len(opposite))
        if open_count >= self.cfg.max_total_positions:
            self.log("info", f"{symbol}: {open_count} bot positions open, total limit reached")
            return

        atr = self.last_atr[symbol]
        sl_d, tp_d = self.cfg.sl_atr * atr, self.cfg.tp_atr * atr
        conf = f" p={state.confidence:.2f}" if state.confidence is not None else ""
        if self.cfg.paper_mode:
            self.log("trade", f"[PAPER] would {side_name} {self.cfg.lot_size} {symbol} SL {sl_d:.5g} TP {tp_d:.5g} away{conf}")
            return
        res = self.broker.open_market(symbol, state.side, self.cfg.lot_size, sl_d, tp_d, f"ML bot {state.source}")
        if res.ok:
            self.log("trade", f"{symbol} {side_name} {self.cfg.lot_size} opened at {res.price}{conf}")
        else:
            self.log("error", f"{symbol} {side_name} failed: {res.message}")

    def manage_positions(self) -> None:
        """Breakeven and time-stop for the bot's own live positions."""
        if not self.trading_enabled or self.cfg.paper_mode:
            return
        for p in self.broker.positions():
            side = position_side(p)
            atr = self.last_atr.get(p.symbol)
            if atr is None:
                continue
            tick = self.broker.tick(p.symbol)
            age_s = int(tick.time) - int(p.time)
            if age_s >= self.cfg.horizon_bars * self.cfg.base_minutes * 60:
                res = self.broker.close(p, "ML bot time stop")
                self.log("trade" if res.ok else "error", f"{p.symbol} #{p.ticket} time stop: {res.message}")
                continue
            moved = (p.price_current - p.price_open) * side
            sl_behind_entry = (p.sl == 0) or (p.sl < p.price_open if side == 1 else p.sl > p.price_open)
            if moved >= self.cfg.breakeven_atr * atr and sl_behind_entry:
                res = self.broker.modify_sl(p, p.price_open)
                self.log("trade" if res.ok else "error", f"{p.symbol} #{p.ticket} SL to breakeven: {res.message}")

    def close_bot_positions(self, only_profitable: bool) -> None:
        closed = 0
        for p in self.broker.positions():
            if only_profitable and p.profit <= 0:
                continue
            res = self.broker.close(p, "ML bot manual close")
            if res.ok:
                closed += 1
            else:
                self.log("error", f"{p.symbol} #{p.ticket} close failed: {res.message}")
        self.log("trade", f"Closed {closed} bot position(s)")
