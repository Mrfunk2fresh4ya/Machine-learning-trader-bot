import queue
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from conftest import make_frames
from mlbot.broker import BUY, SELL, OrderResult
from mlbot.config import BotConfig
from mlbot.engine import TradingEngine
from mlbot.futures import (
    TRADE_MODE_CLOSE_ONLY, TRADE_MODE_FULL, Contract, ContinuousFeed, Segment, front_contract,
    make_contracts, parse_contract, roll_schedule, stitch,
)
from mlbot.risk import InstrumentSpec, floor_volume, size_position
from mlbot.sessions import eastern_offset_hours, entry_allowed, globex_status, is_friday_session, time_features

T = pd.Timestamp


# ----------------------------------------------------------------- contracts
def test_parse_contract():
    assert parse_contract("MGCG27", "MGC") == (2027, 2)
    assert parse_contract("GCEZ7", "GCE") == (2017, 12)
    assert parse_contract("M6EH27", "M6E") == (2027, 3)
    assert parse_contract("MGCG27", "GCE") is None
    assert parse_contract("MGCEG27", "MGC") is None  # a different root that starts the same
    assert parse_contract("@GCE", "GCE") is None


def _info(name, exp=None, mode=TRADE_MODE_FULL):
    return SimpleNamespace(name=name, expiration_time=int(T(exp).timestamp()) if exp else 0, trade_mode=mode)


def test_make_contracts_sorts_and_estimates_missing_expiry():
    cs = make_contracts("MGC", [_info("MGCJ27", "2027-04-28"), _info("MGCG7"), _info("MGCG27", "2027-02-24"),
                                _info("OTHER")])
    assert [c.symbol for c in cs] == ["MGCG7", "MGCG27", "MGCJ27"]
    assert cs[0].expiry == T("2017-02-28")


def _daily(vols, start="2026-11-20"):
    idx = pd.date_range(start, periods=len(vols), freq="D")
    return pd.DataFrame({"time": idx, "tick_volume": vols, "real_volume": vols})


def test_roll_on_volume_crossover_next_day():
    a = Contract("XZ26", "X", 2026, 12, T("2026-12-29"), TRADE_MODE_FULL)
    b = Contract("XG27", "X", 2027, 2, T("2027-02-24"), TRADE_MODE_FULL)
    daily = {"XZ26": _daily([100, 100, 90, 50, 20]), "XG27": _daily([1, 10, 80, 60, 200])}
    segs = roll_schedule([a, b], daily, now=T("2026-12-10"))
    assert [s.contract.symbol for s in segs] == ["XZ26", "XG27"]
    assert segs[1].start == T("2026-11-24")  # crossover on the 23rd, effective the next day
    assert segs[-1].end is None


def test_roll_not_before_day_is_complete():
    a = Contract("XZ26", "X", 2026, 12, T("2026-12-29"), TRADE_MODE_FULL)
    b = Contract("XG27", "X", 2027, 2, T("2027-02-24"), TRADE_MODE_FULL)
    daily = {"XZ26": _daily([100, 100]), "XG27": _daily([1, 200])}  # crossover today (Nov 21)
    segs = roll_schedule([a, b], daily, now=T("2026-11-21 20:00"))
    assert segs[-1].contract.symbol == "XZ26"


def test_roll_by_deadline_without_crossover():
    a = Contract("XZ26", "X", 2026, 12, T("2026-12-10"), TRADE_MODE_FULL)
    b = Contract("XG27", "X", 2027, 2, T("2027-02-24"), TRADE_MODE_FULL)
    daily = {"XZ26": _daily([100] * 25), "XG27": _daily([1] * 25)}
    segs = roll_schedule([a, b], daily, now=T("2026-12-09"), min_days_to_expiry=3)
    assert segs[-1].contract.symbol == "XG27"
    assert segs[-1].start == T("2026-12-07")


def test_front_skips_close_only_and_expiring():
    now = T("2026-12-15")
    z = Contract("XZ26", "X", 2026, 12, T("2026-12-29"), TRADE_MODE_CLOSE_ONLY)
    g = Contract("XG27", "X", 2027, 2, T("2027-02-24"), TRADE_MODE_FULL)
    segs = [Segment(z, None, None)]
    assert front_contract(segs, [z, g], now, 3).symbol == "XG27"
    soon = Contract("XZ26", "X", 2026, 12, T("2026-12-16"), TRADE_MODE_FULL)
    assert front_contract([Segment(soon, None, None)], [soon, g], now, 3).symbol == "XG27"
    assert front_contract([Segment(g, None, None)], [g], now, 3).symbol == "XG27"


# ------------------------------------------------------------------ stitching
def _bars(times, prices):
    p = np.asarray(prices, float)
    return pd.DataFrame({"time": times, "open": p, "high": p * 1.001, "low": p * 0.999, "close": p,
                         "tick_volume": 10})


def test_stitch_ratio_back_adjusts_roll_gap():
    times = pd.date_range("2026-01-01", periods=200, freq="h")
    underlying = 100 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.002, 200)))
    roll = times[120]
    a = Contract("A", "X", 2026, 1, None, 4)
    b = Contract("B", "X", 2026, 2, None, 4)
    old = _bars(times[:130], underlying[:130] * 1.00)  # older contract (trades until a bit after the roll)
    new = _bars(times[96:], underlying[96:] * 1.02)  # newer contract, 2% contango, fetched with overlap
    out = stitch([(Segment(a, None, roll), old), (Segment(b, roll, None), new)])
    assert len(out) == 200 and out["time"].is_monotonic_increasing
    np.testing.assert_allclose(out["close"].to_numpy(), underlying * 1.02, rtol=1e-12)
    assert list(out["contract"].iloc[[0, 119, 120, -1]]) == ["A", "A", "B", "B"]


def test_continuous_feed_caches_finished_segments():
    times = pd.date_range("2026-11-01", periods=24 * 40, freq="h")
    px = 100 + np.arange(len(times)) * 0.01
    contracts = [Contract("XZ26", "X", 2026, 12, T("2026-12-29"), 4), Contract("XG27", "X", 2027, 2, T("2027-02-24"), 4)]
    full = {"XZ26": _bars(times, px), "XG27": _bars(times, px * 1.01)}
    daily = {"XZ26": _daily([100] * 40, "2026-11-01"), "XG27": _daily([1] * 20 + [500] * 20, "2026-11-01")}
    calls = []

    def rates_range(sym, tf, start, end, count):
        calls.append(sym)
        df = full[sym]
        if start is not None:
            df = df[df["time"] >= start]
        if end is not None:
            df = df[df["time"] < end]
        return df.tail(count).reset_index(drop=True)

    feed = ContinuousFeed("X", lambda: contracts, rates_range, lambda s: daily[s], min_days_to_expiry=3)
    now = T("2026-12-10 12:00")
    a = feed.bars("H1", 600, now)
    b = feed.bars("H1", 600, now)
    assert len(a) == 600
    pd.testing.assert_frame_equal(a, b)
    assert calls.count("XZ26") == 1  # finished segment fetched once
    assert calls.count("XG27") == 2  # live segment refreshed every time
    assert feed.front(now).symbol == "XG27"


# ------------------------------------------------------------------- sessions
def test_eastern_dst():
    assert eastern_offset_hours(T("2026-07-01 12:00")) == -4
    assert eastern_offset_hours(T("2026-12-15 12:00")) == -5
    assert eastern_offset_hours(T("2026-03-08 06:59")) == -5  # DST starts 2nd Sunday of March, 2am ET
    assert eastern_offset_hours(T("2026-03-08 07:00")) == -4
    assert eastern_offset_hours(T("2026-11-01 05:59")) == -4  # ends 1st Sunday of November
    assert eastern_offset_hours(T("2026-11-01 06:00")) == -5


@pytest.mark.parametrize("utc,is_open", [
    ("2026-12-16 17:00", True),   # Wed 12:00 ET
    ("2026-12-16 22:30", False),  # Wed 17:30 ET, daily break
    ("2026-12-16 23:30", True),   # Wed 18:30 ET, evening session
    ("2026-12-19 15:00", False),  # Saturday
    ("2026-12-20 22:00", False),  # Sun 17:00 ET
    ("2026-12-20 23:05", True),   # Sun 18:05 ET
    ("2026-12-18 22:05", False),  # Fri 17:05 ET, weekend
])
def test_globex_open(utc, is_open):
    assert globex_status(T(utc))[0] is is_open


def test_entry_windows():
    ok, why = entry_allowed(T("2026-12-18 21:50"), 15, 5)  # Fri 16:50 ET: 10 min to the weekend close
    assert not ok and "to the session close" in why
    ok, _ = entry_allowed(T("2026-12-16 23:02"), 15, 5)  # 2 min after the evening open
    assert not ok
    assert entry_allowed(T("2026-12-16 17:00"), 15, 5)[0]
    assert is_friday_session(T("2026-12-18 15:00")) and not is_friday_session(T("2026-12-16 15:00"))


def test_time_features_bounded():
    f = time_features(pd.Series(pd.date_range("2026-01-01", periods=500, freq="37min")))
    assert f.notna().all().all()
    assert f["tod_sin"].between(-1, 1).all() and set(f["us_cash"].unique()) <= {0.0, 1.0}


# ----------------------------------------------------------------------- risk
MGC = InstrumentSpec("MGCG27", tick_size=0.1, tick_value=1.0, volume_min=1, volume_max=100, volume_step=1, digits=1)


def test_size_by_risk():
    # 10.0 stop on micro gold = 100 ticks x $1 = $100 per contract
    assert size_position(MGC, 10.0, 100_000, 0.5, 0, 0)[0] == 5
    assert size_position(MGC, 10.0, 100_000, 0.5, 0, 2)[0] == 2  # capped
    vol, why = size_position(MGC, 10.0, 10_000, 0.5, 0, 0)  # $50 budget < $100 for one contract
    assert vol == 0 and "over the" in why
    assert size_position(MGC, 10.0, 10_000, 0.0, 3, 0)[0] == 3  # fixed size
    assert size_position(MGC, 10.0, 10_000, 0.0, 2.7, 0)[0] == 2  # never rounded up


def test_tick_rounding():
    eu6 = InstrumentSpec("EU6H27", 0.00005, 6.25, 1, 100, 1, 5)
    assert eu6.round_price(1.074237) == pytest.approx(1.07425)
    assert MGC.round_price(2412.34) == pytest.approx(2412.3)
    assert floor_volume(0.5, MGC) == 0.0


# ------------------------------------------------------------ engine, futures
class FuturesBroker:
    """A fake broker offering futures root 'MGC' with two contracts; G27 is the volume leader."""

    def __init__(self, now):
        self.magic = 777
        self.connected = True
        self._now = now
        frames = make_frames(days=30, seed=5, start=str(now - pd.Timedelta(days=30)))
        self.full = {"MGCZ26": frames, "MGCG27": {tf: df.assign(**{c: df[c] * 1.01 for c in ["open", "high", "low", "close"]})
                                                     for tf, df in frames.items()}}
        self.cons = [Contract("MGCZ26", "MGC", 2026, 12, T("2026-12-29"), TRADE_MODE_CLOSE_ONLY),
                     Contract("MGCG27", "MGC", 2027, 2, T("2027-02-24"), TRADE_MODE_FULL)]
        self.open_positions, self.orders, self.closed = [], [], []
        self._ticket = 500

    def now(self):
        return self._now

    def has_symbol(self, s):
        return False

    def symbol_status(self, s):
        return "missing"

    def suggest_symbols(self, s):
        return []

    def contracts(self, root):
        return self.cons if root == "MGC" else []

    def daily(self, s):
        n = 30
        vols = [100] * n if s == "MGCZ26" else [1] * 10 + [500] * (n - 10)
        return _daily(vols, str((self._now - pd.Timedelta(days=n)).date()))

    def rates_range(self, s, tf, start, end, count):
        df = self.full[s][tf]
        df = df[df["time"] + pd.Timedelta(minutes={"M5": 5, "M15": 15, "H1": 60}[tf]) <= self._now]
        if start is not None:
            df = df[df["time"] >= start]
        if end is not None:
            df = df[df["time"] < end]
        return df.tail(count).reset_index(drop=True)

    def spec(self, s):
        return InstrumentSpec(s, 0.1, 1.0, 1, 100, 1, 1)

    def tick(self, s, max_age_s=None):
        return SimpleNamespace(time=int(self._now.timestamp()), bid=2400.0, ask=2400.1)

    def account_summary(self):
        return {"login": 1, "server": "F", "balance": 100_000.0, "equity": 100_000.0, "currency": "USD", "is_demo": True}

    def positions(self, symbol=None):
        return [p for p in self.open_positions if p.magic == self.magic]

    def add_position(self, symbol, side, sl=0.0, tp=0.0):
        self._ticket += 1
        p = SimpleNamespace(ticket=self._ticket, symbol=symbol, type=BUY if side == 1 else SELL, magic=self.magic,
                            volume=2.0, price_open=2390.0, price_current=2400.0, sl=sl, tp=tp, profit=20.0,
                            time=int(self._now.timestamp()) - 600)
        self.open_positions.append(p)
        return p

    def open_market(self, symbol, side, volume, sl_d, tp_d, comment):
        self.orders.append((symbol, side, volume, round(sl_d, 6), round(tp_d, 6)))
        self.add_position(symbol, side)
        return OrderResult(True, "done", price=2400.0)

    def close(self, p, comment=""):
        self.closed.append(p.ticket)
        self.open_positions.remove(p)
        return OrderResult(True, "closed")

    def modify_sl(self, p, sl):
        return OrderResult(True, "ok")

    def shutdown(self):
        pass


class Always:
    def __init__(self, side):
        self.side = side
        self.report = SimpleNamespace(precision=lambda s: 0.6)

    def signal(self, row):
        return self.side, 0.7

    def is_trusted(self, *a):
        return True


def futures_engine(now, **cfg):
    config = BotConfig(symbols=["MGC"], magic=777, paper_mode=False, risk_per_trade_pct=0.5, max_volume=3, **cfg)
    broker = FuturesBroker(now)
    eng = TradingEngine(config, broker, queue.Queue())
    eng.check_symbols()
    eng.models["MGC"] = Always(1)
    eng.trading_enabled = True
    return eng, broker


def _logs(eng):
    out = []
    while not eng.events.empty():
        e = eng.events.get()
        if e[0] == "log":
            out.append(e[2])
    return out


WED_NOON_ET = T("2026-12-16 17:00:30")


def test_futures_trade_goes_to_front_contract_with_risk_size():
    eng, broker = futures_engine(WED_NOON_ET)
    assert eng.available == ["MGC"]
    eng.cycle()
    assert len(broker.orders) == 1, _logs(eng)
    symbol, side, volume, sl_d, _ = broker.orders[0]
    assert symbol == "MGCG27" and side == 1
    expected = min(3, int(500 // (sl_d / 0.1 * 1.0)))  # 0.5% of 100k = $500 risk
    assert volume == expected


def test_futures_no_entry_when_market_closed():
    eng, broker = futures_engine(T("2026-12-19 15:00"))  # Saturday
    eng.cycle()
    assert broker.orders == []
    assert any("market closed" in m for m in _logs(eng))


def test_spot_rules_ignore_sessions_unless_asked():
    eng, broker = futures_engine(T("2026-12-19 15:00"), session_filter="none")
    eng.cycle()
    assert len(broker.orders) == 1


def test_position_on_old_contract_is_rolled():
    eng, broker = futures_engine(WED_NOON_ET)
    eng.models["MGC"] = Always(0)
    old = broker.add_position("MGCZ26", -1, sl=2410.0, tp=2370.0)
    eng.cycle()
    assert old.ticket in broker.closed
    assert broker.orders == [("MGCG27", -1, 2.0, 10.0, 30.0)]  # same side, size and stop/target distances


def test_roll_mode_close_only_closes():
    eng, broker = futures_engine(WED_NOON_ET, roll_positions="close")
    eng.models["MGC"] = Always(0)
    old = broker.add_position("MGCZ26", 1, sl=2380.0)
    eng.cycle()
    assert old.ticket in broker.closed and broker.orders == []


def test_flat_before_weekend():
    eng, broker = futures_engine(T("2026-12-18 21:50"), flat_before_weekend=True)  # Fri 16:50 ET
    eng.models["MGC"] = Always(0)
    p = broker.add_position("MGCG27", 1, sl=2380.0)
    eng.cycle()
    assert p.ticket in broker.closed


def test_expensive_trades_skipped():
    eng, broker = futures_engine(WED_NOON_ET, commission_per_lot=500.0)  # absurd commission
    eng.cycle()
    assert broker.orders == []
    assert any("spread + commission is" in m for m in _logs(eng))


def test_backtest_skips_expensive_trades(frames=None):
    from mlbot.backtest import backtest
    frames = make_frames()
    cfg = BotConfig(max_cost_r=0.2)
    cheap = backtest(cfg, "SYN", frames, only_trusted=False, cost_atr=0.0)
    dear = backtest(cfg, "SYN", frames, only_trusted=False, cost_atr=1.0)  # 1 ATR cost vs 1.5 ATR stop
    assert dear.trades == 0 and cheap.trades >= 0
