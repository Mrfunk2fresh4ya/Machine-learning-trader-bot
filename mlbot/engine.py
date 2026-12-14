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
from .market import Market
from .model import ModelLoadError, SignalModel
from .pipeline import columns_for, describe, features_for, model_path, train_from_frames
from .risk import size_position
from .sessions import entry_allowed, globex_status, is_friday_session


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
    contract: str = ""  # what orders go to (front futures contract, or the symbol itself)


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
        self.market = Market(broker, config)
        self.events: queue.Queue = events if events is not None else queue.Queue()
        self.commands: queue.Queue = queue.Queue()
        self.trading_enabled = False
        self.models: Dict[str, SignalModel] = {}
        self.last_bar: Dict[str, pd.Timestamp] = {}
        self.last_atr: Dict[str, float] = {}
        self.available: List[str] = []  # configured symbols the broker offers (set on connect)
        self._attempted: Dict[Tuple[int, str], Any] = {}  # (ticket, action) -> bar: retry once per bar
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
            self.market = Market(self.broker, self.cfg)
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
                self.market.cfg = new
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
        """Resolve each configured name to a spot symbol or a futures root; skip the rest once."""
        self.available = []
        for symbol in self.cfg.symbols:
            try:
                inst = self.market.resolve(symbol)
            except BrokerError as exc:
                self.log("warning", f"{symbol}: {exc}")
                inst = None
            if inst is None:
                why = self.market.why_unavailable(symbol)
                self.log("warning", f"{symbol}: {why}. Skipped; edit symbols in config.json.")
                self._emit("signal", SignalState(symbol, 0, None, "none", None, False, None, why.split(";")[0]))
                continue
            self.available.append(symbol)
            if inst.is_futures:
                try:
                    front = self.market.trade_symbol(symbol)
                    self.log("info", f"{symbol}: futures, trading front contract {front}")
                except BrokerError as exc:
                    self.log("warning", str(exc))

    # ---------------------------------------------------------------- models
    def load_models(self) -> None:
        for symbol in self.available:
            cfg = self.cfg.for_symbol(symbol)
            expected = columns_for(cfg)
            path = model_path(cfg, symbol)
            if not path.exists():
                self.log("info", f"{symbol}: no model yet (click Train models)")
                continue
            try:
                self.models[symbol] = SignalModel.load(path, expected)
                self.log("info", describe(self.models[symbol], cfg))
            except ModelLoadError as exc:
                self.models.pop(symbol, None)
                self.log("warning", str(exc))

    def train(self, symbols) -> None:
        try:
            for symbol in symbols:
                if symbol not in self.available:
                    self.log("warning", f"{symbol}: not offered by this broker, not trained")
                    continue
                cfg = self.cfg.for_symbol(symbol)
                self.log("info", f"{symbol}: training on {cfg.history_bars} bars per timeframe...")
                try:
                    frames = self.market.frames(symbol, cfg.history_bars)
                    model = train_from_frames(cfg, symbol, frames)
                    model.save(model_path(cfg, symbol))
                except (BrokerError, ValueError, OSError) as exc:
                    self.log("error", f"{symbol}: training failed: {exc}")
                    continue
                self.models[symbol] = model
                self.log("info", describe(model, cfg))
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
        cfg = self.cfg.for_symbol(symbol)
        bar_time = meta["time"].iloc[-1]
        row = X.iloc[[-1]]
        if row.isna().any(axis=None):
            return SignalState(symbol, 0, None, "none", None, False, bar_time, "warming up")
        model = self.models.get(symbol)
        if model is not None:
            side, prob = model.signal(row)
            trusted = side != 0 and model.is_trusted(
                side, cfg.breakeven_winrate, cfg.min_edge, cfg.min_validation_signals
            )
            note = "" if side == 0 or trusted else "model has no validated edge for this side"
            return SignalState(symbol, side, prob, "model", model.report.precision(side), trusted, bar_time, note)
        if cfg.allow_rule_signals:
            side = rule_signal(meta)
            return SignalState(symbol, side, None, "rule", None, side != 0, bar_time, "no model: EMA-cross rule")
        return SignalState(symbol, 0, None, "none", None, False, bar_time, "no model")

    def process_symbol(self, symbol: str) -> None:
        cfg = self.cfg.for_symbol(symbol)
        frames = self.market.frames(symbol, cfg.live_bars)
        X, meta = features_for(self.cfg, frames)
        atr = float(meta["atr"].iloc[-1])
        if np.isfinite(atr) and atr > 0:
            self.last_atr[symbol] = atr
        state = self.decide(symbol, X, meta)
        try:
            state.contract = self.market.trade_symbol(symbol)
        except BrokerError as exc:
            state.contract, state.tradable, state.note = "", False, str(exc)
        self._emit("signal", state)
        self._emit("chart", symbol, meta[["time", "close", "ema9", "ema21"]].tail(80).reset_index(drop=True))

        # Act at most once per closed bar, so a persisting signal cannot stack trades.
        if self.last_bar.get(symbol) == state.bar_time:
            return
        self.last_bar[symbol] = state.bar_time
        if state.side != 0 and state.tradable and symbol in self.last_atr:
            self.act(symbol, state)

    def _entry_block(self, symbol: str, trade_symbol: str) -> str:
        """Why a new position may not be opened right now ('' = allowed)."""
        cfg = self.cfg.for_symbol(symbol)
        now = self.broker.now()
        if self.market.uses_cme_session(symbol):
            ok, why = entry_allowed(now, cfg.avoid_close_minutes, cfg.avoid_open_minutes)
            if not ok:
                return why
            if cfg.flat_before_weekend and is_friday_session(now):
                _, to_close, _ = globex_status(now)
                if to_close < 60 + cfg.avoid_close_minutes:
                    return "too close to the weekend close"
        try:
            self.broker.tick(trade_symbol, max_age_s=cfg.stale_quote_seconds)
        except BrokerError as exc:
            return str(exc)
        return ""

    def act(self, symbol: str, state: SignalState) -> None:
        cfg = self.cfg.for_symbol(symbol)
        side_name = "BUY" if state.side == 1 else "SELL"
        trade_symbol = state.contract or symbol
        if not self.trading_enabled:
            self.log("signal", f"{symbol} {side_name} signal ({state.source}); auto-trading is off")
            return
        positions = self.broker.positions()
        mine = [p for p in positions if self.market.owns(symbol, p.symbol)]
        opposite = [p for p in mine if position_side(p) != state.side]
        same = [p for p in mine if position_side(p) == state.side]
        paper = "[PAPER] " if cfg.paper_mode else ""

        for p in opposite:
            self.log("trade", f"{paper}{symbol}: closing #{p.ticket} {p.symbol} on opposite {side_name} signal")
            if not cfg.paper_mode:
                res = self.broker.close(p, "ML bot reverse")
                if not res.ok:
                    self.log("error", f"{symbol}: close #{p.ticket} failed: {res.message}")
                    return  # don't open the other way while the old trade is still on
        if len(same) >= cfg.max_positions_per_symbol:
            self.log("info", f"{symbol}: already {len(same)} {side_name} position(s), limit reached")
            return
        open_count = len(positions) - (0 if cfg.paper_mode else len(opposite))
        if open_count >= cfg.max_total_positions:
            self.log("info", f"{symbol}: {open_count} bot positions open, total limit reached")
            return
        block = self._entry_block(symbol, trade_symbol)
        if block:
            self.log("info", f"{symbol} {side_name} skipped: {block}")
            return

        atr = self.last_atr[symbol]
        sl_d, tp_d = cfg.sl_atr * atr, cfg.tp_atr * atr
        spec = self.broker.spec(trade_symbol)
        tick = self.broker.tick(trade_symbol)
        cost = (tick.ask - tick.bid) + cfg.commission_per_lot / spec.tick_value * spec.tick_size
        if cfg.max_cost_r > 0 and cost > cfg.max_cost_r * sl_d:
            self.log("info", f"{symbol} {side_name} skipped: spread + commission is {cost / sl_d:.0%} of the stop "
                             f"(limit {cfg.max_cost_r:.0%}); try a longer base_timeframe")
            return
        equity = self.broker.account_summary()["equity"]
        volume, size_note = size_position(spec, sl_d, equity, cfg.risk_per_trade_pct,
                                          cfg.lot_size, cfg.max_volume)
        if volume <= 0:
            self.log("info", f"{symbol} {side_name} skipped: {size_note}")
            return
        conf = f" p={state.confidence:.2f}" if state.confidence is not None else ""
        what = f"{side_name} {volume:g} {trade_symbol} SL {sl_d:.5g} TP {tp_d:.5g} away (risk {size_note}){conf}"
        if cfg.paper_mode:
            self.log("trade", f"[PAPER] would {what}")
            return
        res = self.broker.open_market(trade_symbol, state.side, volume, sl_d, tp_d, f"ML bot {state.source}")
        if res.ok:
            self.log("trade", f"Opened {what} at {res.price}")
        else:
            self.log("error", f"{symbol} {side_name} failed: {res.message}")

    # ------------------------------------------------------------ management
    def manage_positions(self) -> None:
        """Rolls, weekend flattening, time stop and breakeven for the bot's own live positions."""
        if not self.trading_enabled or self.cfg.paper_mode:
            return
        now = self.broker.now()
        for p in self.broker.positions():
            symbol = self.market.instrument_of(p.symbol)
            if symbol is None:
                continue  # an instrument no longer in the config: leave it to the user
            inst = self.market.instruments[symbol]
            cfg = self.cfg.for_symbol(symbol)
            if inst.is_futures:
                try:
                    front = self.market.trade_symbol(symbol)
                except BrokerError as exc:
                    self.log("warning", f"{p.symbol} #{p.ticket}: cannot roll: {exc}")
                    front = p.symbol
                if p.symbol != front:
                    if self._first_try(p, "roll"):
                        self.roll_position(p, symbol, front)
                    continue
            if self.cfg.flat_before_weekend and self.market.uses_cme_session(symbol) and is_friday_session(now):
                _, to_close, _ = globex_status(now)
                if 0 <= to_close <= self.cfg.avoid_close_minutes and self._first_try(p, "weekend"):
                    res = self.broker.close(p, "ML bot weekend flat")
                    self.log("trade" if res.ok else "error", f"{p.symbol} #{p.ticket} flat before weekend: {res.message}")
                    continue
            atr = self.last_atr.get(symbol)
            if atr is None:
                continue
            side = position_side(p)
            tick = self.broker.tick(p.symbol)
            age_s = int(tick.time) - int(p.time)
            if age_s >= cfg.horizon_bars * cfg.base_minutes * 60:
                if self._first_try(p, "time_stop"):
                    res = self.broker.close(p, "ML bot time stop")
                    self.log("trade" if res.ok else "error", f"{p.symbol} #{p.ticket} time stop: {res.message}")
                continue
            moved = (p.price_current - p.price_open) * side
            sl_behind_entry = (p.sl == 0) or (p.sl < p.price_open if side == 1 else p.sl > p.price_open)
            if moved >= cfg.breakeven_atr * atr and sl_behind_entry and self._first_try(p, "breakeven"):
                res = self.broker.modify_sl(p, p.price_open)
                self.log("trade" if res.ok else "error", f"{p.symbol} #{p.ticket} SL to breakeven: {res.message}")
        open_tickets = {p.ticket for p in self.broker.positions()}
        self._attempted = {k: v for k, v in self._attempted.items() if k[0] in open_tickets}

    def roll_position(self, p: Any, symbol: str, front: str) -> None:
        """Move a position from an old contract to the front contract, keeping its stop/target distances."""
        cfg = self.cfg.for_symbol(symbol)
        side = position_side(p)
        sl_d = abs(p.price_current - p.sl) if p.sl else cfg.sl_atr * self.last_atr.get(symbol, 0.0)
        tp_d = abs(p.tp - p.price_current) if p.tp else cfg.tp_atr * self.last_atr.get(symbol, 0.0)
        res = self.broker.close(p, "ML bot roll out")
        if not res.ok:
            self.log("error", f"{symbol}: roll close of #{p.ticket} {p.symbol} failed: {res.message}")
            return
        if cfg.roll_positions == "close" or sl_d <= 0:
            self.log("trade", f"{symbol}: closed #{p.ticket} {p.symbol} (contract rolled to {front})")
            return
        res = self.broker.open_market(front, side, p.volume, sl_d, tp_d, "ML bot roll in")
        self.log("trade" if res.ok else "error",
                 f"{symbol}: rolled {'BUY' if side == 1 else 'SELL'} {p.volume:g} {p.symbol} -> {front}: {res.message}")

    def _first_try(self, position: Any, action: str) -> bool:
        """True once per closed bar for each (position, action), so a broker refusal is not retried every cycle."""
        key = (position.ticket, action)
        symbol = self.market.instrument_of(position.symbol) or position.symbol
        bar = self.last_bar.get(symbol)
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
