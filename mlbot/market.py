"""Instruments: one name in config.symbols -> where its data comes from and what to trade.

* Spot / CFD symbols (EURUSD, XAUUSD) trade and chart as themselves.
* Futures roots (MGC, M6E, MES) chart a ratio back-adjusted continuous series built from
  their dated contracts and trade the current front contract (e.g. MGCG27).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import pandas as pd

from .broker import BrokerError
from .config import BotConfig
from .futures import Contract, ContinuousFeed, parse_contract


# Spot names -> the CME micro futures that track them (suggested when the spot is unavailable).
FUTURES_FOR = {
    "XAUUSD": "MGC (micro gold) or GCE",
    "EURUSD": "M6E (micro EUR/USD) or EU6",
    "US500": "MES (micro S&P 500)",
    "SPX500": "MES (micro S&P 500)",
    "NAS100": "MNQ (micro Nasdaq-100)",
    "USOIL": "MCLE (micro WTI)",
    "WTI": "MCLE (micro WTI)",
    "BTCUSD": "MBT (micro bitcoin), if your broker lists it",
    "ETHUSD": "MET (micro ether), if your broker lists it",
    "SOLUSD": "Solana futures, if your broker lists them",
}


@dataclass
class Instrument:
    name: str
    kind: str  # "spot" or "futures"
    feed: Optional[ContinuousFeed] = None

    @property
    def is_futures(self) -> bool:
        return self.kind == "futures"


class Market:
    def __init__(self, broker: Any, cfg: BotConfig):
        self.broker = broker
        self.cfg = cfg
        self.instruments: Dict[str, Instrument] = {}

    def resolve(self, name: str) -> Optional[Instrument]:
        """Spot if the broker trades ``name`` itself, futures if it has dated contracts of it, else None."""
        if name in self.instruments:
            return self.instruments[name]
        inst = None
        if self.broker.has_symbol(name):
            inst = Instrument(name, "spot")
        else:
            contracts = self.broker.contracts(name)
            if contracts:
                feed = ContinuousFeed(
                    name,
                    list_contracts=lambda n=name: self.broker.contracts(n),
                    rates_range=self.broker.rates_range,
                    daily=self.broker.daily,
                    min_days_to_expiry=self.cfg.min_days_to_expiry,
                )
                inst = Instrument(name, "futures", feed)
        if inst is not None:
            self.instruments[name] = inst
        return inst

    def why_unavailable(self, name: str) -> str:
        status = getattr(self.broker, "symbol_status", lambda n: "missing")(name)
        if status == "disabled":
            futures = FUTURES_FOR.get(name.upper())
            tip = f"; trade its future instead: {futures}" if futures else ""
            return f"exists on this broker but trading is disabled (data only){tip}"
        hint = [h for h in self.broker.suggest_symbols(name) if h != name]
        futures = FUTURES_FOR.get(name.upper())
        tips = ([f"futures: {futures}"] if futures else []) + ([f"similar: {', '.join(hint)}"] if hint else [])
        return "not offered by this broker" + (f"; {'; '.join(tips)}" if tips else "")

    def frames(self, name: str, count: int, timeframes=None) -> Dict[str, pd.DataFrame]:
        """Closed bars for the symbol's timeframes (or the ones given), continuous for futures roots."""
        inst = self.instruments[name]
        cfg = self.cfg.for_symbol(name)
        tfs = list(timeframes) if timeframes else [cfg.base_timeframe, *cfg.context_timeframes]
        if not inst.is_futures:
            return {tf: self.broker.rates(name, tf, count) for tf in tfs}
        now = self.broker.now()
        out = {}
        for tf in tfs:
            df = inst.feed.bars(tf, count, now)
            if not len(df):
                raise BrokerError(f"{name}: no {tf} bars in its contracts")
            out[tf] = df
        return out

    def trade_symbol(self, name: str) -> str:
        """The symbol orders go to: the name itself, or the front contract of a futures root."""
        inst = self.instruments[name]
        if not inst.is_futures:
            return name
        front = inst.feed.front(self.broker.now())
        if front is None:
            raise BrokerError(f"{name}: no tradable contract (all close-only or within "
                              f"{self.cfg.min_days_to_expiry:g} days of expiry)")
        return front.symbol

    def owns(self, name: str, position_symbol: str) -> bool:
        inst = self.instruments.get(name)
        if inst is None:
            return False
        if inst.is_futures:
            return parse_contract(position_symbol, name) is not None
        return position_symbol == name

    def instrument_of(self, position_symbol: str) -> Optional[str]:
        for name in self.instruments:
            if self.owns(name, position_symbol):
                return name
        return None

    def uses_cme_session(self, name: str) -> bool:
        mode = self.cfg.session_filter
        if mode == "none":
            return False
        if mode == "cme":
            return True
        inst = self.instruments.get(name)
        return bool(inst and inst.is_futures)

    def contracts_report(self, name: str) -> List[str]:
        """Human-readable roll schedule for the `contracts` command."""
        inst = self.instruments[name]
        if not inst.is_futures:
            return [f"{name}: spot/CFD symbol, no contracts"]
        now = self.broker.now()
        inst.feed.refresh(now, force=True)
        lines = []
        for seg in inst.feed.segments:
            c: Contract = seg.contract
            exp = c.expiry.date() if c.expiry is not None else "?"
            span = f"{seg.start.date() if seg.start is not None else '...'} -> {seg.end.date() if seg.end is not None else 'now'}"
            lines.append(f"  {c.symbol:9} expires {exp}  used {span}")
        front = inst.feed.front(now)
        lines.append(f"  trading now: {front.symbol if front else 'NONE'}")
        return lines
