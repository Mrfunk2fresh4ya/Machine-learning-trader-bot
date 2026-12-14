"""Thin, defensive wrapper around the MetaTrader5 package.

All calls go through one ``MT5Broker`` object owned by the engine thread.
Only positions carrying the bot's magic number are ever listed or touched.
All times handed out are UTC (the server's clock offset is measured on connect).
"""
from __future__ import annotations

import difflib
import time
from dataclasses import dataclass
from typing import Any, List, Optional

import pandas as pd

from .futures import Contract, make_contracts, now_utc
from .risk import InstrumentSpec, floor_volume

BUY, SELL = 0, 1  # MT5 position.type values


class BrokerError(Exception):
    pass


@dataclass
class OrderResult:
    ok: bool
    message: str
    ticket: Optional[int] = None
    price: Optional[float] = None


def position_side(position: Any) -> int:
    return 1 if position.type == BUY else -1


def normalize_volume(volume: float, vmin: float, vmax: float, step: float) -> float:
    """Round a lot size down to the broker's step; 0.0 if below the minimum (never upsized)."""
    spec = InstrumentSpec("", 1.0, 1.0, vmin, vmax, step, 0)
    return floor_volume(volume, spec)


class MT5Broker:
    def __init__(self, magic: int, deviation: int = 20):
        self.magic = magic
        self.deviation = deviation
        self.utc_offset = pd.Timedelta(0)  # server time - UTC
        self._mt5: Any = None

    # ------------------------------------------------------------ connection
    @property
    def connected(self) -> bool:
        return self._mt5 is not None

    def connect(self, path: str = "") -> dict:
        try:
            import MetaTrader5 as mt5  # Windows-only package, imported lazily
        except ImportError as exc:
            raise BrokerError("The MetaTrader5 package is not installed (pip install MetaTrader5)") from exc
        ok = mt5.initialize(path=path) if path else mt5.initialize()
        if not ok:
            raise BrokerError(f"MT5 initialize failed: {mt5.last_error()}")
        if mt5.account_info() is None:
            mt5.shutdown()
            raise BrokerError("MT5 is running but not logged in to an account")
        self._mt5 = mt5
        self.utc_offset = self._measure_utc_offset()
        return self.account_summary()

    def _measure_utc_offset(self) -> pd.Timedelta:
        """Server clock minus UTC, from the freshest quote in Market Watch (rounded to 30 min)."""
        mt5 = self._api()
        now = time.time()
        best = None
        for s in (mt5.symbols_get() or ())[:2000]:
            if not s.visible:
                continue
            t = mt5.symbol_info_tick(s.name)
            if t is None or not t.time:
                continue
            diff = t.time - now
            if best is None or abs(diff - round(diff / 1800) * 1800) < abs(best - round(best / 1800) * 1800):
                best = diff
            if abs(diff) < 120:  # a live quote on a UTC server: done
                break
        if best is None:
            return pd.Timedelta(0)
        return pd.Timedelta(minutes=30 * round(best / 1800))

    def shutdown(self) -> None:
        if self._mt5 is not None:
            self._mt5.shutdown()
            self._mt5 = None

    def _api(self) -> Any:
        if self._mt5 is None:
            raise BrokerError("Not connected to MT5")
        return self._mt5

    def account_summary(self) -> dict:
        mt5 = self._api()
        info = mt5.account_info()
        if info is None:
            raise BrokerError(f"account_info failed: {mt5.last_error()}")
        return {
            "login": info.login,
            "server": info.server,
            "balance": info.balance,
            "equity": info.equity,
            "currency": info.currency,
            "is_demo": info.trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO,
        }

    def now(self) -> pd.Timestamp:
        return now_utc()

    # --------------------------------------------------------------- symbols
    def has_symbol(self, symbol: str) -> bool:
        """True if ``symbol`` exists and can be traded (some brokers list data-only symbols)."""
        info = self._api().symbol_info(symbol)
        return info is not None and int(getattr(info, "trade_mode", 4)) != 0

    def symbol_status(self, symbol: str) -> str:
        """'tradable', 'disabled' (exists but data only) or 'missing'."""
        info = self._api().symbol_info(symbol)
        if info is None:
            return "missing"
        return "disabled" if int(getattr(info, "trade_mode", 4)) == 0 else "tradable"

    def _retry(self, fn, tries: int = 15, wait: float = 0.2):
        """MT5 returns nothing while it downloads history for a newly selected symbol: retry briefly."""
        out = None
        for _ in range(tries):
            out = fn()
            if out is not None and len(out):
                return out
            time.sleep(wait)
        return out

    def suggest_symbols(self, symbol: str, limit: int = 5) -> List[str]:
        """Broker symbols that look like ``symbol`` (e.g. EURUSD -> EURUSD.m, XAUUSD -> GOLD)."""
        names = [s.name for s in (self._api().symbols_get() or ())]
        aliases = {"XAUUSD": ["GOLD", "XAU"], "XAGUSD": ["SILVER", "XAG"]}
        keys = [symbol.upper(), symbol.upper()[:3], *aliases.get(symbol.upper(), [])]
        contains = [n for n in names if any(n.upper().startswith(k) for k in keys)]
        contains.sort(key=lambda n: (len(n), n))
        # Fuzzy matches must share the base asset (first 3 letters): XAUUSD must not suggest AUDUSD.
        close = [
            n for n in difflib.get_close_matches(symbol, names, n=limit * 4, cutoff=0.75)
            if n.upper()[:3] == symbol.upper()[:3]
        ]
        out: List[str] = []
        for n in close + contains:
            if n not in out:
                out.append(n)
        return out[:limit]

    def contracts(self, root: str) -> List[Contract]:
        """Futures contracts of ``root`` (any trade mode), oldest first."""
        infos = self._api().symbols_get(group=f"{root}*") or ()
        return make_contracts(root, infos)

    def _symbol_info(self, symbol: str) -> Any:
        mt5 = self._api()
        info = mt5.symbol_info(symbol)
        if info is None:
            hint = self.suggest_symbols(symbol)
            extra = f" (similar on this broker: {', '.join(hint)})" if hint else " (this broker has nothing similar)"
            raise BrokerError(f"Unknown symbol {symbol}{extra}")
        if not info.visible:
            if not mt5.symbol_select(symbol, True):
                raise BrokerError(f"Cannot select symbol {symbol}")
            info = mt5.symbol_info(symbol)
        return info

    def spec(self, symbol: str) -> InstrumentSpec:
        i = self._symbol_info(symbol)
        tick_size = float(i.trade_tick_size or i.point)
        tick_value = float(i.trade_tick_value or 0.0)
        if tick_value <= 0:
            raise BrokerError(f"{symbol}: broker reports no tick value; cannot size or cost trades")
        return InstrumentSpec(symbol, tick_size, tick_value, float(i.volume_min), float(i.volume_max),
                              float(i.volume_step), int(i.digits), int(i.trade_stops_level), float(i.point))

    # ------------------------------------------------------------------ data
    def _frame(self, arr: Any, symbol: str, timeframe: str) -> pd.DataFrame:
        if arr is None or len(arr) == 0:
            raise BrokerError(f"No {timeframe} data for {symbol}: {self._api().last_error()}")
        df = pd.DataFrame(arr)
        df["time"] = pd.to_datetime(df["time"], unit="s") - self.utc_offset
        return df

    def rates(self, symbol: str, timeframe: str, count: int) -> pd.DataFrame:
        """The last ``count`` *closed* bars (the still-forming bar is excluded), times in UTC."""
        mt5 = self._api()
        self._symbol_info(symbol)
        tf = getattr(mt5, f"TIMEFRAME_{timeframe}")
        return self._frame(self._retry(lambda: mt5.copy_rates_from_pos(symbol, tf, 1, count)), symbol, timeframe)

    def rates_range(
        self, symbol: str, timeframe: str, start: Optional[pd.Timestamp], end: Optional[pd.Timestamp], count: int
    ) -> pd.DataFrame:
        """Closed bars with start <= time < end (UTC), at most the last ``count``. Empty frame if none."""
        from .config import TIMEFRAME_MINUTES

        mt5 = self._api()
        self._symbol_info(symbol)
        tf = getattr(mt5, f"TIMEFRAME_{timeframe}")
        if start is None:
            arr = self._retry(lambda: mt5.copy_rates_from_pos(symbol, tf, 0, count + 1))
        else:
            stop = (end if end is not None else self.now() + pd.Timedelta(days=1)) + self.utc_offset
            begin = (start + self.utc_offset).to_pydatetime()
            arr = self._retry(lambda: mt5.copy_rates_range(symbol, tf, begin, stop.to_pydatetime()), tries=5)
        if arr is None or len(arr) == 0:
            return pd.DataFrame(columns=["time", "open", "high", "low", "close", "tick_volume", "spread", "real_volume"])
        df = self._frame(arr, symbol, timeframe)
        closed = df["time"] + pd.Timedelta(minutes=TIMEFRAME_MINUTES[timeframe]) <= self.now()
        df = df[closed]
        if start is not None:
            df = df[df["time"] >= start]
        if end is not None:
            df = df[df["time"] < end]
        return df.tail(count).reset_index(drop=True)

    def daily(self, symbol: str, count: int = 400) -> Optional[pd.DataFrame]:
        mt5 = self._api()
        try:
            self._symbol_info(symbol)
        except BrokerError:
            return None
        arr = self._retry(lambda: mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_D1, 0, count))
        if arr is None or len(arr) == 0:
            return None
        df = pd.DataFrame(arr)
        df["time"] = pd.to_datetime(df["time"], unit="s") - self.utc_offset
        return df

    def tick(self, symbol: str, max_age_s: Optional[float] = None) -> Any:
        """Latest quote; waits briefly after selecting a symbol. Raises if there is no usable quote."""
        mt5 = self._api()
        self._symbol_info(symbol)
        t = None
        for _ in range(10):
            t = mt5.symbol_info_tick(symbol)
            if t is not None and t.time and t.bid > 0 and t.ask > 0:
                break
            time.sleep(0.2)
        if t is None or not t.time or t.bid <= 0 or t.ask <= 0:
            raise BrokerError(f"No quote for {symbol} (market closed or not subscribed)")
        if max_age_s is not None:
            age = time.time() - (t.time - self.utc_offset.total_seconds())
            if age > max_age_s:
                raise BrokerError(f"Quote for {symbol} is {age / 60:.0f} min old (market closed?)")
        return t

    def spread_price(self, symbol: str) -> float:
        """Typical spread in price units: current spread, at least one tick."""
        info = self._symbol_info(symbol)
        tick_size = float(info.trade_tick_size or info.point)
        return max(float(info.spread) * float(info.point), tick_size)

    def positions(self, symbol: Optional[str] = None) -> List[Any]:
        """The bot's open positions. Raises on API error instead of returning 'none'."""
        mt5 = self._api()
        res = mt5.positions_get(symbol=symbol) if symbol else mt5.positions_get()
        if res is None:
            raise BrokerError(f"positions_get failed: {mt5.last_error()}")
        return [p for p in res if p.magic == self.magic]

    # ---------------------------------------------------------------- orders
    def _filling(self, info: Any) -> int:
        mt5 = self._api()
        mode = int(getattr(info, "filling_mode", 0))
        if mode & 1:
            return mt5.ORDER_FILLING_FOK
        if mode & 2:
            return mt5.ORDER_FILLING_IOC
        return mt5.ORDER_FILLING_RETURN

    def _send(self, request: dict, check: bool = False) -> OrderResult:
        mt5 = self._api()
        if check:
            chk = mt5.order_check(request)
            if chk is None:
                return OrderResult(False, f"order_check failed: {mt5.last_error()}")
            if chk.retcode != 0:
                return OrderResult(False, f"rejected by pre-check: retcode {chk.retcode} {chk.comment}"
                                          f" (free margin after: {getattr(chk, 'margin_free', '?')})")
        res = mt5.order_send(request)
        if res is None:
            return OrderResult(False, f"order_send returned nothing: {mt5.last_error()}")
        if res.retcode not in (mt5.TRADE_RETCODE_DONE, mt5.TRADE_RETCODE_PLACED):
            return OrderResult(False, f"retcode {res.retcode}: {res.comment}")
        return OrderResult(True, res.comment, ticket=getattr(res, "order", None), price=getattr(res, "price", None))

    def open_market(
        self, symbol: str, side: int, volume: float, sl_distance: float, tp_distance: float, comment: str
    ) -> OrderResult:
        """Market order with SL/TP at the given distances from the fill side of the quote.
        ``volume`` must already be sized; it is only rounded down to the volume step."""
        mt5 = self._api()
        info = self._symbol_info(symbol)
        spec = self.spec(symbol)
        tick = self.tick(symbol)
        vol = floor_volume(volume, spec)
        if vol <= 0:
            return OrderResult(False, f"volume {volume} is below {symbol} minimum {spec.volume_min}")
        min_distance = max((spec.stops_level_points + 1) * spec.point, spec.tick_size)
        sl_distance = max(sl_distance, min_distance)
        tp_distance = max(tp_distance, min_distance)
        price = tick.ask if side == 1 else tick.bid
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": vol,
            "type": mt5.ORDER_TYPE_BUY if side == 1 else mt5.ORDER_TYPE_SELL,
            "price": price,
            "sl": spec.round_price(price - side * sl_distance),
            "tp": spec.round_price(price + side * tp_distance),
            "deviation": self.deviation,
            "magic": self.magic,
            "comment": comment[:31],
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": self._filling(info),
        }
        return self._send(request, check=True)

    def close(self, position: Any, comment: str = "ML bot close") -> OrderResult:
        mt5 = self._api()
        info = self._symbol_info(position.symbol)
        tick = self.tick(position.symbol)
        is_buy = position.type == BUY
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": position.symbol,
            "volume": position.volume,
            "type": mt5.ORDER_TYPE_SELL if is_buy else mt5.ORDER_TYPE_BUY,
            "position": position.ticket,
            "price": tick.bid if is_buy else tick.ask,
            "deviation": self.deviation,
            "magic": self.magic,
            "comment": comment[:31],
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": self._filling(info),
        }
        return self._send(request)

    def modify_sl(self, position: Any, new_sl: float) -> OrderResult:
        mt5 = self._api()
        spec = self.spec(position.symbol)
        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "symbol": position.symbol,
            "position": position.ticket,
            "sl": spec.round_price(new_sl),
            "tp": position.tp,
            "magic": self.magic,
        }
        return self._send(request)
