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
from typing import Any, Dict, List, Optional, Tuple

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
        self.available: List[str] = list(config.symbols)  # narrowed to what the broker offers on connect
        self._attempted: Dict[Tuple[int, str], Any] = {}  # (ticket, action) -> bar, to retry at most once per bar
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------- lifecycle
    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="engine", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        """Stop the worker; it disconnects from MT5 itself (MT5 is only used from that thread)."""
        self._stop.set()
        self.commands.put(("noop",))
        if self._thread:
            self._thread.join(timeout)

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
        try:
            self.broker.shutdown()
        except Exception:
            pass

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
            self.check_symbols()
            self.load_models()
        elif name == "set_trading":
            self.trading_enabled = bool(args[0])
            mode = "paper" if self.cfg.paper_mode else "LIVE"
            self.log("trade", f"Auto-trading {'ON (' + mode + ')' if self.trading_enabled else 'OFF'}")
            self._emit("trading", self.trading_enabled)
        elif name == "update_config":
            try:
                new = dataclasses.replace(self.cfg, **args[0])
                new.validate()
                self.cfg = new
                self.broker.magic = new.magic
            except (TypeError, ValueError) as exc:
                self.log("error", f"Setting not applied: {exc}")
            finally:
                self._emit("config", dataclasses.asdict(self.cfg))  # GUI re-syncs to what is in force
        elif name == "train":
            self.train(args[0] if args else self.cfg.symbols)
        elif name == "close_profitable":
            self.close_bot_positions(only_profitable=True)
        elif name == "close_all":
            self.close_bot_positions(only_profitable=False)
        else:
            self.log("warning", f"Unknown command {name}")

    # --------------------------------------------------------------- symbols
    def check_symbols(self) -> None:
        """Skip symbols the broker does not offer, once, instead of erroring every cycle."""
        self.available = []
        for symbol in self.cfg.symbols:
            if self.broker.has_symbol(symbol):
                self.available.append(symbol)
                continue
            hint = self.broker.suggest_symbols(symbol)
            tip = f"; similar: {', '.join(hint)}" if hint else "; nothing similar on this broker"
            self.log("warning", f"{symbol} is not offered by this broker, skipped{tip}. Edit symbols in config.json.")
            self._emit("signal", SignalState(symbol, 0, None, "none", None, False, None, "not offered by this broker"))

    # ---------------------------------------------------------------- models
    def load_models(self) -> None:
        expected = columns_for(self.cfg)
        for symbol in self.available:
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
        try:
            for symbol in symbols:
                if symbol not in self.available:
                    self.log("warning", f"{symbol}: not offered by this broker, not trained")
                    continue
                self.log("info", f"{symbol}: training on {self.cfg.history_bars} bars per timeframe...")
                try:
                    frames = fetch_frames(self.broker, self.cfg, symbol, self.cfg.history_bars)
                    model = train_from_frames(self.cfg, symbol, frames)
                    model.save(model_path(self.cfg, symbol))
                except (BrokerError, ValueError, OSError) as exc:
                    self.log("error", f"{symbol}: training failed: {exc}")
                    continue
                self.models[symbol] = model
                self.log("info", describe(model, self.cfg))
        finally:
            self._emit("trained", list(self.models))  # re-enables the Train button

    # ----------------------------------------------------------------- cycle
    def cycle(self) -> None:
        try:
            self._emit("account", self.broker.account_summary())
        except BrokerError:
            pass
        for symbol in self.available:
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
                if self._first_try(p, "time_stop"):
                    res = self.broker.close(p, "ML bot time stop")
                    self.log("trade" if res.ok else "error", f"{p.symbol} #{p.ticket} time stop: {res.message}")
                continue
            moved = (p.price_current - p.price_open) * side
            sl_behind_entry = (p.sl == 0) or (p.sl < p.price_open if side == 1 else p.sl > p.price_open)
            if moved >= self.cfg.breakeven_atr * atr and sl_behind_entry and self._first_try(p, "breakeven"):
                res = self.broker.modify_sl(p, p.price_open)
                self.log("trade" if res.ok else "error", f"{p.symbol} #{p.ticket} SL to breakeven: {res.message}")
        open_tickets = {p.ticket for p in self.broker.positions()}
        self._attempted = {k: v for k, v in self._attempted.items() if k[0] in open_tickets}

    def _first_try(self, position: Any, action: str) -> bool:
        """True once per closed bar for each (position, action), so a broker refusal is not retried every cycle."""
        key = (position.ticket, action)
        bar = self.last_bar.get(position.symbol)
        if self._attempted.get(key) == bar:
            return False
        self._attempted[key] = bar
        return True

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
