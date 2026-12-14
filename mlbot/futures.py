"""Exchange futures: contract discovery, volume-based rolls and back-adjusted continuous series.

Contracts are named ROOT + month code + year, e.g. MGCG27 = Micro Gold February 2027
(older ones use a one-digit year: GCEG7 = 2017).

Roll rule (the usual one for traders): hold the contract with the most volume. Each pair
of consecutive contracts rolls on the first day the newer one trades more than the older
one, and never later than ``min_days_to_expiry`` before the older one expires. A contract
that is close-only or too close to expiry is never chosen for new trades.

The continuous series is ratio back-adjusted at every roll, so percentage returns, EMA
distances and ATR/price ratios are continuous; absolute older prices are not the prices
that traded. Live orders always use the real front-contract quote.
"""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import pandas as pd

MONTH_CODES = "FGHJKMNQUVXZ"
TRADE_MODE_FULL = 4
TRADE_MODE_CLOSE_ONLY = 3


@dataclass(frozen=True)
class Contract:
    symbol: str
    root: str
    year: int
    month: int
    expiry: Optional[pd.Timestamp]  # UTC, naive
    trade_mode: int

    @property
    def sort_key(self) -> Tuple[int, int]:
        return (self.year, self.month)

    def days_to_expiry(self, now: pd.Timestamp) -> Optional[float]:
        if self.expiry is None:
            return None
        return (self.expiry - now).total_seconds() / 86400

    def tradable(self, now: pd.Timestamp, min_days_to_expiry: float) -> bool:
        days = self.days_to_expiry(now)
        return self.trade_mode == TRADE_MODE_FULL and (days is None or days > min_days_to_expiry)


def parse_contract(symbol: str, root: str) -> Optional[Tuple[int, int]]:
    """'MGCG27' with root 'MGC' -> (2027, 2). Returns None if it is not a contract of ``root``."""
    m = re.fullmatch(re.escape(root) + r"([FGHJKMNQUVXZ])(\d{1,2})", symbol)
    if not m:
        return None
    digits = m.group(2)
    year = 2000 + int(digits) if len(digits) == 2 else 2010 + int(digits)
    return year, MONTH_CODES.index(m.group(1)) + 1


def make_contracts(root: str, infos: Sequence) -> List[Contract]:
    """Build contracts of ``root`` from MT5 symbol_info-like objects, oldest first."""
    out = []
    for info in infos:
        ym = parse_contract(info.name, root)
        if ym is None:
            continue
        exp = int(getattr(info, "expiration_time", 0) or 0)
        # Some old contracts carry no expiry: estimate it from the contract month.
        expiry = pd.Timestamp(exp, unit="s") if exp > 0 else pd.Timestamp(ym[0], ym[1], 1) + pd.Timedelta(days=27)
        out.append(Contract(info.name, root, ym[0], ym[1], expiry, int(getattr(info, "trade_mode", 0))))
    return sorted(out, key=lambda c: c.sort_key)


def _daily_volume(df: Optional[pd.DataFrame]) -> pd.Series:
    if df is None or not len(df):
        return pd.Series(dtype=float)
    col = "real_volume" if "real_volume" in df and df["real_volume"].sum() > 0 else "tick_volume"
    return df.set_index(pd.to_datetime(df["time"]).dt.normalize())[col].astype(float).groupby(level=0).sum()


@dataclass(frozen=True)
class Segment:
    contract: Contract
    start: Optional[pd.Timestamp]  # first bar time owned by this contract (None = open-ended)
    end: Optional[pd.Timestamp]  # first bar time owned by the next contract (None = current)


def roll_schedule(
    contracts: Sequence[Contract],
    daily: Dict[str, pd.DataFrame],
    now: pd.Timestamp,
    min_days_to_expiry: float = 2.0,
) -> List[Segment]:
    """Which contract owns which period, ending with the contract to trade now.

    ``daily`` maps contract symbol -> D1 bars (time, tick_volume[, real_volume]).
    Contracts without any data are ignored.
    """
    usable = [c for c in contracts if daily.get(c.symbol) is not None and len(daily[c.symbol])]
    if not usable:
        return []
    rolls: List[pd.Timestamp] = []
    for a, b in zip(usable, usable[1:]):
        va, vb = _daily_volume(daily[a.symbol]), _daily_volume(daily[b.symbol])
        both = pd.concat([va, vb], axis=1, keys=["a", "b"]).fillna(0.0)
        cross = both.index[both["b"] > both["a"]]
        deadline = a.expiry - pd.Timedelta(days=min_days_to_expiry) if a.expiry is not None else None
        if len(cross):
            # The crossover day's volume is only known once that day ends: roll at the next day.
            roll = cross[0] + pd.Timedelta(days=1)
        elif deadline is not None:
            roll = deadline.normalize()
        else:
            roll = va.index[-1] + pd.Timedelta(days=1)
        if deadline is not None:
            roll = min(roll, deadline.normalize())
        rolls.append(roll)
    # Rolls must be increasing; a later pair can't roll before an earlier one.
    for i in range(1, len(rolls)):
        rolls[i] = max(rolls[i], rolls[i - 1])

    segments = []
    for i, c in enumerate(usable):
        start = rolls[i - 1] if i > 0 else None
        end = rolls[i] if i < len(rolls) else None
        if start is not None and end is not None and end <= start:
            continue  # owned no time at all
        segments.append(Segment(c, start, end))

    # Only rolls that have happened count: drop segments that start in the future.
    segments = [s for s in segments if s.start is None or s.start <= now]
    if segments:
        last = segments[-1]
        segments[-1] = Segment(last.contract, last.start, None)
    return segments


def front_contract(
    segments: Sequence[Segment], contracts: Sequence[Contract], now: pd.Timestamp, min_days_to_expiry: float
) -> Optional[Contract]:
    """The contract to open new trades in: the volume leader, or the next tradable one after it."""
    if not segments:
        return None
    leader = segments[-1].contract
    ordered = sorted(contracts, key=lambda c: c.sort_key)
    for c in ordered[ordered.index(leader):] if leader in ordered else ordered:
        if c.tradable(now, min_days_to_expiry):
            return c
    return None


OVERLAP = pd.Timedelta(days=1)


def _ratio_at_roll(old: pd.DataFrame, new: pd.DataFrame, roll: pd.Timestamp) -> float:
    """new/old close at the last timestamp before ``roll`` where both contracts have a bar."""
    o = old.drop_duplicates("time").set_index("time")["close"]
    n = new.drop_duplicates("time").set_index("time")["close"]
    common = o.index.intersection(n.index)
    common = common[common < roll]
    if len(common):
        t = common.max()
        if o.loc[t]:
            return float(n.loc[t] / o.loc[t])
    # No shared bar: compare the old contract's last close with the new one's first bar after it.
    if not len(o):
        return 1.0
    after = n[n.index >= o.index.max()]
    if len(after) and o.iloc[-1]:
        return float(after.iloc[0] / o.iloc[-1])
    return 1.0


def stitch(pieces: Sequence[Tuple[Segment, pd.DataFrame]]) -> pd.DataFrame:
    """Join per-segment bars (oldest first) into one ratio back-adjusted series.

    Each frame may start up to a day before its segment (the overlap is used to measure the
    price gap at the roll at one common timestamp) and is then trimmed to the segment.
    """
    items = [(seg, df.sort_values("time").reset_index(drop=True)) for seg, df in pieces if df is not None and len(df)]
    if not items:
        return pd.DataFrame(columns=["time", "open", "high", "low", "close", "tick_volume", "contract"])
    parts: List[pd.DataFrame] = []
    factor = 1.0
    for k in range(len(items) - 1, -1, -1):
        seg, df = items[k]
        own = df
        if seg.start is not None:
            own = own[own["time"] >= seg.start]
        if seg.end is not None:
            own = own[own["time"] < seg.end]
        own = own.copy()
        own[["open", "high", "low", "close"]] = own[["open", "high", "low", "close"]] * factor
        own["contract"] = seg.contract.symbol
        parts.append(own)
        if k > 0:
            prev_seg, prev_df = items[k - 1]
            factor *= _ratio_at_roll(prev_df, df, seg.start if seg.start is not None else df["time"].iloc[0])
    out = pd.concat(parts[::-1], ignore_index=True)
    return out.drop_duplicates("time", keep="last").sort_values("time").reset_index(drop=True)


class ContinuousFeed:
    """Back-adjusted continuous bars for one futures root, with caching of finished segments.

    ``rates_range(symbol, tf, start, end)`` must return bars with start <= time < end
    (start/end may be None for open-ended); ``daily(symbol)`` returns D1 bars.
    """

    def __init__(
        self,
        root: str,
        list_contracts: Callable[[], List[Contract]],
        rates_range: Callable[[str, str, Optional[pd.Timestamp], Optional[pd.Timestamp], int], pd.DataFrame],
        daily: Callable[[str], Optional[pd.DataFrame]],
        min_days_to_expiry: float = 2.0,
        refresh_seconds: float = 3600.0,
        max_contracts_back: int = 12,
    ):
        self.root = root
        self._list_contracts = list_contracts
        self._rates_range = rates_range
        self._daily = daily
        self.min_days = min_days_to_expiry
        self.refresh_seconds = refresh_seconds
        self.max_back = max_contracts_back
        self.contracts: List[Contract] = []
        self.segments: List[Segment] = []
        self._schedule_at: Optional[pd.Timestamp] = None
        self._cache: Dict[Tuple[str, str, Optional[pd.Timestamp], Optional[pd.Timestamp], int], pd.DataFrame] = {}

    def refresh(self, now: pd.Timestamp, force: bool = False) -> None:
        if not force and self._schedule_at is not None and (now - self._schedule_at).total_seconds() < self.refresh_seconds:
            return
        contracts = self._list_contracts()
        # Only recent contracts matter: those expired over max_back months ago are skipped.
        recent = [c for c in contracts if c.expiry is None or c.expiry >= now - pd.DateOffset(months=self.max_back)]
        recent = [c for c in recent if c.year <= now.year + 2]
        daily = {c.symbol: self._daily(c.symbol) for c in recent}
        self.contracts = recent
        self.segments = roll_schedule(recent, daily, now, self.min_days)
        self._schedule_at = now

    def front(self, now: pd.Timestamp) -> Optional[Contract]:
        self.refresh(now)
        return front_contract(self.segments, self.contracts, now, self.min_days)

    def bars(self, timeframe: str, count: int, now: pd.Timestamp) -> pd.DataFrame:
        """The last ``count`` closed bars of the continuous series."""
        self.refresh(now)
        if not self.segments:
            raise ValueError(f"No contract data for futures root {self.root}")
        pieces: List[Tuple[Segment, pd.DataFrame]] = []
        total = 0
        for seg in reversed(self.segments):
            fetch_from = seg.start - OVERLAP if seg.start is not None else None
            key = (seg.contract.symbol, timeframe, fetch_from, seg.end, count)
            if seg.end is not None and key in self._cache:
                df = self._cache[key]  # finished segment: never changes
            else:
                df = self._rates_range(seg.contract.symbol, timeframe, fetch_from, seg.end, count)
                if seg.end is not None and df is not None and len(df):
                    self._cache[key] = df
            pieces.append((seg, df))
            owned = 0 if df is None else int((df["time"] >= seg.start).sum()) if seg.start is not None else len(df)
            total += owned
            if total >= count:
                break
        pieces.reverse()
        out = stitch(pieces)
        return out.tail(count).reset_index(drop=True)


def now_utc() -> pd.Timestamp:
    return pd.Timestamp(dt.datetime.now(dt.timezone.utc)).tz_localize(None)
