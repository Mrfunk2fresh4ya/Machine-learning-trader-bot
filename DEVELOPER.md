# Developer Notes

## Architecture

```
 GUI (main thread)  --commands-->  TradingEngine (worker thread)  -->  MT5Broker --> MetaTrader 5
                    <--events----
```

- **One worker thread** owns the MT5 connection, the models and every decision.
  The Tkinter GUI never calls MT5 and the engine never touches widgets: they talk through
  `engine.commands` and `engine.events` queues. The GUI drains events every 200 ms.
- Every `poll_seconds` the engine runs a **cycle**: for each symbol fetch closed bars for
  the base and context timeframes, build features, decide, act; then manage positions.

## Data and features (`features.py`)

- `MT5Broker.rates()` asks for bars starting at position 1, so the still-forming bar is
  never used.
- Indicators (`indicators.py`) use Wilder's RSI/ATR and EMAs with warm-up periods; nothing is
  back-filled, so early rows are NaN and are skipped instead of filled with future values.
- Features are scale-free (returns, distance to EMAs, ATR multiples, RSI/100, volume ratio)
  so a model is not tied to the price level.
- Context timeframes are joined with `merge_asof(direction="backward")` on **close time**:
  a base bar closing at 10:10 sees the H1 bar 09:00-10:00, never 10:00-11:00.
  `tests/test_features.py::test_no_lookahead` changes every bar closing after a cut-off and
  checks that no earlier feature changes.

## Labels and model (`features.py`, `model.py`)

- `triple_barrier_labels`: for each bar, would a long (TP `tp_atr`, SL `sl_atr`) hit TP
  first within `horizon_bars`? Would the mirrored short? If both barriers fall in one bar,
  it counts as a loss.
- `SignalModel.train`: time-ordered split, oldest 75 % train / newest 25 % test, with a gap
  of `horizon_bars` so training labels cannot see the test period.
  `HistGradientBoostingClassifier` (fast, no TensorFlow).
- The report stores, per side, how many test bars produced a signal and how often that
  trade actually won. `is_trusted` requires `precision >= breakeven + min_edge` on at least
  `min_validation_signals` signals. Break-even = `sl / (sl + tp)`. Time-outs count as
  losses, which is conservative.
- Models are saved as `models/<SYMBOL>.joblib` with the feature list, scikit-learn version
  and report. Loading refuses files with different features or library versions.

## Instruments and futures (`market.py`, `futures.py`)

- `Market.resolve(name)`: tradable symbol -> spot; otherwise, if the broker lists contracts
  `NAME + month code + year` -> futures root with a `ContinuousFeed`; else unavailable (with a
  reason: missing, or data-only, plus futures suggestions).
- `roll_schedule`: per consecutive contract pair, roll at the day after the first full day the
  newer contract's D1 volume (real volume if available) exceeds the older's, capped at
  `expiry - min_days_to_expiry`. Contracts without an expiry get one estimated from their month.
- `front_contract`: the volume leader, or the next contract if the leader is close-only or too
  near expiry. This is what orders go to.
- `stitch`: each newer contract is fetched from one day before its roll; the ratio
  new/old close at the last common timestamp before the roll scales all older bars.
- `ContinuousFeed.bars` caches finished segments; only the current one is re-read each cycle.
- Positions belong to a root if their symbol parses as one of its contracts.

## Risk, costs, sessions (`risk.py`, `sessions.py`)

- `size_position`: `risk_pct` of equity / (stop distance / tick size x tick value), floored to the
  volume step, capped by `max_volume`; 0 if the minimum size exceeds the budget.
- Cost filter: (spread + commission in price) / stop distance must be <= `max_cost_r`, live and
  in backtests.
- `sessions.py` converts UTC to US Eastern with the DST rules (no tz database needed) and
  implements Globex hours. `MT5Broker` measures the server clock offset at connect and returns
  all bar times in UTC.

## Settings search (`search.py`)

- `evaluate`: features/labels for one candidate; first fully warmed-up row to the start of the
  holdout is cut into `folds + 1` blocks. Fold k trains on labels ending before block k+1
  (`train_end - horizon`) and enters trades in block k+1 until one horizon before its end, so no
  exit reaches the next block or the holdout. Trades go through `backtest.trade_period`, the
  same loop the backtester uses (trust gate, cost filter).
- Score = pooled mean R - standard error; eligible with >= `min_trades` and score > 0.
- `holdout_test` retrains on everything before the holdout and trades it once.
  `test_holdout_cannot_influence_fold_scores` checks that holdout prices cannot change fold scores.
- `BotConfig.symbol_overrides` holds per-symbol `SYMBOL_KEYS`; `cfg.for_symbol(symbol)` is used
  by the engine, `Market.frames`, train and backtest.

## Engine rules (`engine.py`)

- Acts at most once per closed bar per symbol (`last_bar`), so a lasting signal can't stack trades.
- Opposite signal: close the bot's opposite position first; if that fails, don't open.
- Limits: `max_positions_per_symbol` for the signal's side, `max_total_positions` across symbols.
- Management (live mode only): breakeven once price moved `breakeven_atr` x ATR; time stop
  after `horizon_bars` base bars, measured in server time (`tick.time - position.time`).
- `BrokerError` covers every failed MT5 call. A failed `positions_get` raises; it is never
  read as "no positions".

## Broker (`broker.py`)

- Lot sizes are rounded **down** to `volume_step`; below `volume_min` the order is refused.
- SL/TP are pushed out to at least the symbol's stops level and rounded to its digits.
- The filling mode is picked from `symbol_info.filling_mode` (FOK, IOC, else RETURN).
- `order_send` returning `None` is handled.

## Backtest (`backtest.py`)

Trains on the first 70 % (with its own 75/25 validation inside), then walks the rest bar
by bar with the same signal and trust rules, one position at a time, charging
`spread_atr` x ATR per trade. Results are in R (1R = stop distance).

## Tests

```bash
pip install pytest
python -m pytest
```

The suite uses synthetic data and a fake broker, so it needs neither MT5 nor a network.

## Extending

- **Symbols/timeframes**: edit `config.json`, then retrain (feature names include the timeframe).
- **Features**: add to `_BASE_FEATURES` and `_tf_features`; old models will refuse to
  load until retrained.
- **Another model**: anything with `predict_proba` and `classes_` can replace the estimator
  in `SignalModel.train`.
