"""Thin, defensive wrapper around the MetaTrader5 package.

All calls go through one ``MT5Broker`` object owned by the engine thread.
Only positions carrying the bot's magic number are ever listed or touched.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, List, Optional

import pandas as pd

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
    """Round a lot size down to the broker's step. Returns 0.0 if it is below the minimum
    (never silently trades more than asked)."""
    if volume < vmin - 1e-12:
        return 0.0
    volume = min(volume, vmax)
    steps = math.floor((volume - vmin) / step + 1e-9)
    decimals = max(0, -int(math.floor(math.log10(step)))) if step < 1 else 0
    return round(vmin + steps * step, decimals)


class MT5Broker:
    def __init__(self, magic: int, deviation: int = 20):
        self.magic = magic
        self.deviation = deviation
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
        return self.account_summary()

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

    # ------------------------------------------------------------------ data
    def _symbol_info(self, symbol: str) -> Any:
        mt5 = self._api()
        info = mt5.symbol_info(symbol)
        if info is None:
            hint = self.suggest_symbols(symbol)
            extra = f" (similar on this broker: {', '.join(hint)})" if hint else " (this broker has nothing similar)"
            raise BrokerError(f"Unknown symbol {symbol}{extra}")
        if not info.visible and not mt5.symbol_select(symbol, True):
            raise BrokerError(f"Cannot select symbol {symbol}")
        return info

    def has_symbol(self, symbol: str) -> bool:
        return self._api().symbol_info(symbol) is not None

    def suggest_symbols(self, symbol: str, limit: int = 5) -> List[str]:
        """Broker symbols that look like ``symbol`` (e.g. EURUSD -> EURUSD.m, XAUUSD -> GOLD)."""
        import difflib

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

    def rates(self, symbol: str, timeframe: str, count: int) -> pd.DataFrame:
        """The last ``count`` *closed* bars (the still-forming bar is excluded)."""
        mt5 = self._api()
        self._symbol_info(symbol)
        tf = getattr(mt5, f"TIMEFRAME_{timeframe}")
        arr = mt5.copy_rates_from_pos(symbol, tf, 1, count)
        if arr is None or len(arr) == 0:
            raise BrokerError(f"No {timeframe} data for {symbol}: {mt5.last_error()}")
        df = pd.DataFrame(arr)
        df["time"] = pd.to_datetime(df["time"], unit="s")
        return df

    def tick(self, symbol: str) -> Any:
        mt5 = self._api()
        t = mt5.symbol_info_tick(symbol)
        if t is None:
            raise BrokerError(f"No tick for {symbol}: {mt5.last_error()}")
        return t

    def spread_price(self, symbol: str) -> float:
        info = self._symbol_info(symbol)
        return float(info.spread) * float(info.point)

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

    def _send(self, request: dict) -> OrderResult:
        mt5 = self._api()
        res = mt5.order_send(request)
        if res is None:
            return OrderResult(False, f"order_send returned nothing: {mt5.last_error()}")
        if res.retcode not in (mt5.TRADE_RETCODE_DONE, mt5.TRADE_RETCODE_PLACED):
            return OrderResult(False, f"retcode {res.retcode}: {res.comment}")
        return OrderResult(True, res.comment, ticket=getattr(res, "order", None), price=getattr(res, "price", None))

    def open_market(
        self, symbol: str, side: int, volume: float, sl_distance: float, tp_distance: float, comment: str
    ) -> OrderResult:
        mt5 = self._api()
        info = self._symbol_info(symbol)
        tick = self.tick(symbol)
        vol = normalize_volume(volume, info.volume_min, info.volume_max, info.volume_step)
        if vol <= 0:
            return OrderResult(False, f"lot {volume} is below {symbol} minimum {info.volume_min}")
        min_distance = (info.trade_stops_level + 1) * info.point
        sl_distance = max(sl_distance, min_distance)
        tp_distance = max(tp_distance, min_distance)
        price = tick.ask if side == 1 else tick.bid
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": vol,
            "type": mt5.ORDER_TYPE_BUY if side == 1 else mt5.ORDER_TYPE_SELL,
            "price": price,
            "sl": round(price - side * sl_distance, info.digits),
            "tp": round(price + side * tp_distance, info.digits),
            "deviation": self.deviation,
            "magic": self.magic,
            "comment": comment[:31],
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": self._filling(info),
        }
        return self._send(request)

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
        info = self._symbol_info(position.symbol)
        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "symbol": position.symbol,
            "position": position.ticket,
            "sl": round(new_sl, info.digits),
            "tp": position.tp,
            "magic": self.magic,
        }
        return self._send(request)
