import queue
from types import SimpleNamespace

import pandas as pd
import pytest

from conftest import make_frames
from mlbot.broker import BUY, SELL, MT5Broker, OrderResult, normalize_volume
from mlbot.config import BotConfig
from mlbot.engine import TradingEngine
from mlbot.risk import InstrumentSpec

MAGIC = 777


class FakeBroker:
    """In-memory stand-in for MT5Broker."""

    def __init__(self, frames, magic=MAGIC):
        self.magic = magic
        self.frames = frames
        self.offset = 0  # how many bars of the history are hidden (moves time forward when decreased)
        self.connected = True
        self.open_positions = []
        self.orders = []
        self.closed = []
        self.sl_changes = []
        self._ticket = 100
        self.symbols = {"AAA"}
        self.shutdowns = 0

    def rates(self, symbol, tf, count):
        df = self.frames[tf]
        end = len(df) - self.offset
        return df.iloc[max(0, end - count) : end].reset_index(drop=True)

    def positions(self, symbol=None):
        return [p for p in self.open_positions if p.magic == self.magic and (symbol is None or p.symbol == symbol)]

    def now(self):
        last = self.frames["M5"].iloc[len(self.frames["M5"]) - self.offset - 1]
        return last.time + pd.Timedelta(minutes=5, seconds=1)

    def tick(self, symbol, max_age_s=None):
        return SimpleNamespace(time=int(self.now().timestamp()), bid=100.0, ask=100.1)

    def spec(self, symbol):
        return InstrumentSpec(symbol, 0.01, 0.01, 0.01, 100.0, 0.01, 2)

    def contracts(self, root):
        return []

    def symbol_status(self, symbol):
        return "tradable" if symbol in self.symbols else "missing"

    def add_position(self, symbol, side, magic=MAGIC, price_open=100.0, price_current=100.0, sl=0.0, age_min=0, profit=0.0):
        self._ticket += 1
        now = self.tick(symbol).time
        p = SimpleNamespace(ticket=self._ticket, symbol=symbol, type=BUY if side == 1 else SELL, magic=magic,
                            volume=0.01, price_open=price_open, price_current=price_current, sl=sl, tp=0.0,
                            profit=profit, time=now - age_min * 60)
        self.open_positions.append(p)
        return p

    def open_market(self, symbol, side, volume, sl_d, tp_d, comment):
        self.orders.append((symbol, side, volume, sl_d, tp_d))
        self.add_position(symbol, side)
        return OrderResult(True, "done", price=1.0)

    def close(self, position, comment=""):
        self.closed.append(position.ticket)
        self.open_positions.remove(position)
        return OrderResult(True, "closed")

    def modify_sl(self, position, sl):
        self.sl_changes.append((position.ticket, sl))
        position.sl = sl
        return OrderResult(True, "modified")

    def has_symbol(self, symbol):
        return symbol in self.symbols

    def suggest_symbols(self, symbol):
        return ["EURUSD.m"] if symbol.startswith("EUR") else []

    def account_summary(self):
        return {"login": 1, "server": "Fake", "balance": 10000.0, "equity": 10000.0, "currency": "USD", "is_demo": True}

    def shutdown(self):
        self.shutdowns += 1


class StubModel:
    def __init__(self, side, trusted=True):
        self.side, self.trusted = side, trusted
        self.report = SimpleNamespace(precision=lambda s: 0.6)

    def signal(self, row):
        return self.side, 0.7

    def is_trusted(self, side, *a):
        return self.trusted


@pytest.fixture(scope="module")
def market():
    return make_frames(days=20, seed=3)  # enough H1 bars for the EMA200 warm-up


def make_engine(market, side=1, paper=False, trading=True, **cfg):
    config = BotConfig(symbols=["AAA"], paper_mode=paper, magic=MAGIC, **cfg)
    broker = FakeBroker(market)
    broker.offset = 50
    eng = TradingEngine(config, broker, queue.Queue())
    eng.check_symbols()
    eng.models["AAA"] = StubModel(side)
    eng.trading_enabled = trading
    logs(eng)
    return eng, broker


def logs(eng):
    out = []
    while not eng.events.empty():
        e = eng.events.get()
        if e[0] == "log":
            out.append(e[2])
    return out


def test_opens_once_per_bar(market):
    eng, broker = make_engine(market, max_positions_per_symbol=5, max_total_positions=5)
    for _ in range(5):
        eng.cycle()  # same closed bar every time
    assert len(broker.orders) == 1
    broker.offset -= 1  # new bar
    eng.cycle()
    assert len(broker.orders) == 2


def test_position_limits(market):
    eng, broker = make_engine(market, max_positions_per_symbol=1)
    eng.cycle()
    broker.offset -= 1
    eng.cycle()
    assert len(broker.orders) == 1
    assert any("limit reached" in m for m in logs(eng))


def test_paper_mode_sends_nothing(market):
    eng, broker = make_engine(market, paper=True)
    eng.cycle()
    assert broker.orders == []
    assert any("[PAPER] would BUY" in m for m in logs(eng))


def test_trading_off_sends_nothing(market):
    eng, broker = make_engine(market, trading=False)
    eng.cycle()
    assert broker.orders == []


def test_untrusted_model_side_not_traded(market):
    eng, broker = make_engine(market)
    eng.models["AAA"] = StubModel(1, trusted=False)
    eng.cycle()
    assert broker.orders == []


def test_reverses_on_opposite_signal(market):
    eng, broker = make_engine(market, side=-1)
    old = broker.add_position("AAA", 1)
    eng.cycle()
    assert broker.closed == [old.ticket]
    assert broker.orders and broker.orders[0][1] == -1


def test_manual_positions_untouched(market):
    eng, broker = make_engine(market, side=-1)
    manual = broker.add_position("AAA", 1, magic=0, price_current=200.0, age_min=10_000)
    eng.cycle()
    eng.close_bot_positions(only_profitable=False)
    assert manual in broker.open_positions
    assert manual.ticket not in broker.closed
    assert all(t != manual.ticket for t, _ in broker.sl_changes)


def test_breakeven_and_time_stop(market):
    eng, broker = make_engine(market, side=0)
    eng.cycle()  # fills last_atr
    atr = eng.last_atr["AAA"]
    winner = broker.add_position("AAA", 1, price_open=100.0, price_current=100.0 + 1.1 * atr, sl=99.0)
    loser = broker.add_position("AAA", -1, price_open=100.0, price_current=100.0 + 0.5 * atr, sl=101.0)
    stale = broker.add_position("AAA", 1, age_min=eng.cfg.horizon_bars * 5 + 1)
    eng.manage_positions()
    assert (winner.ticket, 100.0) in broker.sl_changes
    assert all(t != loser.ticket for t, _ in broker.sl_changes)
    assert stale.ticket in broker.closed


def test_warming_up_blocks_trades(market):
    eng, broker = make_engine(market)
    eng.cfg.live_bars = 260
    broker.frames = {tf: df.iloc[:120] for tf, df in market.items()}
    broker.offset = 0
    eng.cycle()
    assert broker.orders == []


def test_normalize_volume():
    assert normalize_volume(0.013, 0.01, 100, 0.01) == 0.01
    assert normalize_volume(0.25, 0.1, 100, 0.1) == 0.2
    assert normalize_volume(0.05, 0.1, 100, 0.1) == 0.0  # below minimum: refuse, don't upsize
    assert normalize_volume(500, 0.01, 50, 0.01) == 50


def test_real_broker_filters_magic_and_raises_on_error():
    from mlbot.broker import BrokerError

    b = MT5Broker(magic=5)
    mine, other = SimpleNamespace(magic=5), SimpleNamespace(magic=6)
    b._mt5 = SimpleNamespace(positions_get=lambda **kw: (mine, other), last_error=lambda: (1, "x"))
    assert b.positions() == [mine]
    b._mt5.positions_get = lambda **kw: None
    with pytest.raises(BrokerError):
        b.positions()


def test_config_validation(tmp_path):
    cfg = BotConfig()
    cfg.validate()
    with pytest.raises(ValueError):
        BotConfig(context_timeframes=["M1"]).validate()
    path = tmp_path / "c.json"
    loaded = BotConfig.load(path)  # creates defaults
    assert path.exists() and loaded == BotConfig()
    assert BotConfig().paper_mode is True


def test_unknown_symbols_skipped_once(market):
    eng, broker = make_engine(market)
    eng.cfg.symbols = ["AAA", "EURXXX", "ZZZ"]
    eng.check_symbols()
    msgs = logs(eng)
    assert eng.available == ["AAA"]
    assert any("EURXXX: not offered" in m and "EURUSD.m" in m for m in msgs)
    assert any(m.startswith("ZZZ: not offered by this broker.") for m in msgs)
    eng.cycle()
    eng.cycle()
    assert not any("ZZZ" in m for m in logs(eng))  # no repeated errors every cycle


def test_broker_refusal_retried_once_per_bar(market):
    eng, broker = make_engine(market, side=0)
    eng.cycle()
    atr = eng.last_atr["AAA"]
    p = broker.add_position("AAA", 1, price_open=100.0, price_current=100.0 + 2 * atr, sl=99.0)
    calls = []
    broker.modify_sl = lambda pos, sl: calls.append(sl) or OrderResult(False, "retcode 10016: invalid stops")
    for _ in range(4):
        eng.manage_positions()
    assert len(calls) == 1
    broker.offset -= 1
    eng.cycle()  # new bar -> one more try
    assert len(calls) == 2


def test_bad_setting_rejected_and_reported(market):
    eng, _ = make_engine(market)
    eng.handle(("update_config", {"lot_size": -1}))
    events = []
    while not eng.events.empty():
        events.append(eng.events.get())
    assert eng.cfg.lot_size == 0.01
    assert any(e[0] == "log" and "Setting not applied" in e[2] for e in events)
    assert any(e[0] == "config" and e[1]["lot_size"] == 0.01 for e in events)


def test_worker_disconnects_on_stop(market):
    eng, broker = make_engine(market)
    eng.cfg.poll_seconds = 0.05
    eng.start()
    eng.stop()
    assert broker.shutdowns == 1


def test_train_skips_unavailable_and_always_reports(market, tmp_path):
    eng, broker = make_engine(market, model_dir=str(tmp_path))
    eng.available = []
    eng.train(["AAA"])
    events = []
    while not eng.events.empty():
        events.append(eng.events.get())
    assert any(e[0] == "trained" for e in events)
    assert not list(tmp_path.iterdir())


def test_suggest_symbols():
    names = ["EURUSD.m", "EURGBP", "GOLD", "XAUUSD+", "GCEG21", "BTCUSD", "AUDUSD"]
    b = MT5Broker(magic=1)
    b._mt5 = SimpleNamespace(symbols_get=lambda: [SimpleNamespace(name=n) for n in names])
    assert b.suggest_symbols("EURUSD")[0] == "EURUSD.m"
    gold = b.suggest_symbols("XAUUSD")
    assert "XAUUSD+" in gold and "GOLD" in gold and "AUDUSD" not in gold
    assert b.suggest_symbols("SOLUSD") == []
