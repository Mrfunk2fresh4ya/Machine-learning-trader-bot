import numpy as np
import pandas as pd
import pytest

from mlbot.backtest import backtest
from mlbot.config import BotConfig
from mlbot.model import ModelLoadError, SignalModel
from mlbot.pipeline import train_from_frames


def _learnable(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    f = rng.normal(size=n)
    X = pd.DataFrame({"f": f, "g": rng.normal(size=n)})
    y = np.where(f > 0.7, 1, np.where(f < -0.7, -1, 0))
    flip = rng.random(n) < 0.1
    y[flip] = 0
    return X, pd.Series(y.astype(float))


def test_learns_signal_and_is_trusted():
    X, y = _learnable()
    m = SignalModel.train("TEST", X, y, ["f", "g"], horizon=5, threshold=0.5)
    r = m.report
    assert r.long_signals > 50 and r.short_signals > 50
    assert r.long_precision > 0.8 and r.short_precision > 0.8
    assert m.is_trusted(1, breakeven=0.33, min_edge=0.05, min_signals=30)
    assert m.signal(pd.DataFrame({"f": [2.0], "g": [0.0]}))[0] == 1
    assert m.signal(pd.DataFrame({"f": [-2.0], "g": [0.0]}))[0] == -1
    assert m.signal(pd.DataFrame({"f": [0.0], "g": [0.0]}))[0] == 0


def test_untrusted_when_below_breakeven():
    X, y = _learnable()
    m = SignalModel.train("TEST", X, y, ["f", "g"], horizon=5, threshold=0.5)
    assert not m.is_trusted(1, breakeven=0.95, min_edge=0.05, min_signals=30)
    assert not m.is_trusted(1, breakeven=0.3, min_edge=0.0, min_signals=10**6)


def test_save_load_roundtrip_and_column_check(tmp_path):
    X, y = _learnable()
    m = SignalModel.train("TEST", X, y, ["f", "g"], horizon=5, threshold=0.5)
    path = tmp_path / "m.joblib"
    m.save(path)
    loaded = SignalModel.load(path, ["f", "g"])
    row = pd.DataFrame({"f": [1.5], "g": [0.3]})
    assert loaded.signal(row) == m.signal(row)
    with pytest.raises(ModelLoadError):
        SignalModel.load(path, ["f", "h"])


def test_old_pickle_rejected(tmp_path):
    import joblib

    path = tmp_path / "old.pkl"
    joblib.dump({"not": "a model"}, path)
    with pytest.raises(ModelLoadError):
        SignalModel.load(path, ["f"])


def test_too_little_data():
    X, y = _learnable(n=300)
    with pytest.raises(ValueError):
        SignalModel.train("TEST", X, y, ["f", "g"], horizon=5, threshold=0.5)


def test_train_and_backtest_on_market_like_data(frames):
    cfg = BotConfig()
    model = train_from_frames(cfg, "SYN", frames)
    assert model.report.n_test > 0
    result = backtest(cfg, "SYN", frames, only_trusted=False)
    assert result.trades == len(result.trade_log)
    if result.trades:
        # a random walk has no edge: costs should keep it from looking great
        assert result.avg_r < 0.5
        assert (result.trade_log["exit_time"] >= result.trade_log["entry_time"]).all()
        # one position at a time
        entries = result.trade_log["entry_time"].to_numpy()
        exits = result.trade_log["exit_time"].to_numpy()
        assert (entries[1:] >= exits[:-1]).all()


def test_backtest_charges_spread(frames):
    cfg = BotConfig(max_cost_r=0)  # measure cost charging alone, without the cost filter
    free = backtest(cfg, "SYN", frames, only_trusted=False, cost_atr=0.0)
    costly = backtest(cfg, "SYN", frames, only_trusted=False, spread_price=0.5)
    if free.trades:
        assert costly.trades == free.trades
        assert costly.total_r < free.total_r
