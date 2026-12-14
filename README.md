# ML Trading Bot for MetaTrader 5

A machine-learning trading bot for MetaTrader 5 with a desktop GUI, a command-line
trainer and a walk-forward backtester. Trades spot/CFD symbols **and exchange futures**
(tested on AMP Global's MT5 CME feed).

> **Risk warning.** This is experimental software. Trading leveraged products can lose
> more than you deposit. Run it in **paper mode** and on a **demo account** first; the
> authors accept no responsibility for losses. Nothing here is financial advice.

## What it does

- Trades **XAUUSD, EURUSD, ETHUSD and SOLUSD** by default (any MT5 symbols via `config.json`).
- Builds features on the **M5** chart with **M15** and **H1** context, using only bars
  that had already closed (no look-ahead).
- Labels history with the **exact trade the bot places**: entry at bar close, stop-loss
  1.5 x ATR, take-profit 3 x ATR, 36-bar time stop. A gradient-boosting model per symbol
  learns which trades won.
- Validates every model on the **newest 25 % of the data** it never saw, and only trades a
  side (long/short) whose validated win rate beats break-even (33 % for 1.5:3) by a margin.
  The GUI shows that validated win rate next to each signal.
- Without a model it can fall back to an EMA 9/21 cross in the EMA 50/200 trend direction.
- Opens **at most one trade per closed bar**, respects per-symbol and total position limits,
  reverses on an opposite signal, moves the stop to breakeven after 1 ATR, and closes
  trades at the time stop.
- Only ever touches **its own positions** (identified by a magic number); manual trades
  are left alone.
- **Paper mode is on by default** and auto-trading is off at start. Going live asks for
  confirmation and warns loudly on a real-money account.

## Futures

Put a futures **root** in `symbols` (e.g. `MGC`, `M6E`, `MES`, `MNQ`) and the bot handles the rest:

- **Front contract by volume.** Each contract rolls to the next on the first full day the next one
  trades more, never later than `min_days_to_expiry` before expiry. Close-only (delivery month)
  contracts are never opened. `python main.py contracts MGC` prints the schedule.
- **Back-adjusted continuous history.** Expired contracts are stitched and ratio-adjusted at
  each roll (the gap is measured at one common timestamp), so training sees no fake roll jumps.
  Finished contracts are cached; live polling only refreshes the front one.
- **Position rolls.** A bot position in a contract that is no longer the front is closed and
  reopened in the new front with the same side, size and stop/target distances
  (`roll_positions: "close"` just closes it).
- **Risk sizing in whole contracts.** `risk_per_trade_pct` sizes from equity and the contract's
  tick value, rounded down; if one contract already exceeds the budget the trade is skipped.
  `max_volume` caps it.
- **Costs.** `commission_per_lot` + the live spread are charged in backtests, and a trade is skipped
  when they exceed `max_cost_r` of the stop (default 20%). Micro EUR/USD on M5, for example,
  is skipped because costs are ~100% of a 3-tick stop.
- **CME sessions.** No entries near the daily 17:00 ET break or right after the 18:00 ET open,
  optional `flat_before_weekend`, and no entries on a stale quote (holidays). Exchange time is
  computed from UTC with US daylight-saving rules; the MT5 server clock offset is measured
  on connect.
- Orders are rounded to the contract's **tick size** and **pre-checked for margin**.

Ready-made config for AMP micro futures:

```bash
python main.py --config configs/amp-futures.json contracts
python main.py --config configs/amp-futures.json train
python main.py --config configs/amp-futures.json backtest
python main.py --config configs/amp-futures.json
```

Set `commission_per_lot` in that file to your real round-turn commission (the preset assumes $2).

## Finding settings per symbol

```bash
python main.py --config configs/amp-futures.json search           # report only
python main.py --config configs/amp-futures.json search --apply   # store winners + retrain
```

Tries 3 timeframe sets (M5, M15, H1 base) x 4 stop/target/time-stop combinations per symbol:

- **Walk-forward:** the model is retrained on everything before each of 4 test blocks and trades
  that block exactly as live: same trust gate, cost filter, spread + commission.
- **Conservative ranking:** mean trade result minus one standard error, needing >= 30 trades.
- **Untouched holdout:** the newest 20% of data is never used for choosing. The winner is
  recommended only if it is still profitable there (>= 10 trades).
- `--apply` writes winners to `symbol_overrides` in the config and retrains those models;
  symbols without a winner are left as they are.

Expect "nothing recommended" often: that means no setting showed a reliable edge after costs,
and the bot correctly stays out.

## Requirements

- Windows with the MetaTrader 5 terminal, logged in to an account
- Python 3.9+
- `pip install -r requirements.txt`

## Usage

```bash
python main.py                    # GUI
python main.py train              # train models for all symbols (or: train EURUSD XAUUSD)
python main.py backtest           # walk-forward backtest; add --csv to save trades
python main.py backtest --all-signals   # include sides the model is not trusted on
python main.py contracts          # futures: roll schedule and current front contract
```

In the GUI: **Connect** -> **Train models** -> watch the signals table in paper mode ->
only then untick *Paper mode* and **Start auto-trading** on a demo account.

Settings live in `config.json`, created with defaults on first run. The important ones:

| Key | Default | Meaning |
|---|---|---|
| `symbols` | XAUUSD, EURUSD, ETHUSD, SOLUSD | Use your broker's exact names (e.g. `EURUSD.m`) |
| `sl_atr`, `tp_atr`, `horizon_bars` | 1.5, 3.0, 36 | Trade geometry; also used for labels. Retrain after changing |
| `min_confidence` | 0.5 | Model probability needed for a signal. Retrain after changing |
| `min_edge`, `min_validation_signals` | 0.05, 30 | How much a side must beat break-even, on how many test signals |
| `lot_size` | 0.01 | Lots/contracts per trade when `risk_per_trade_pct` is 0 (never rounded *up*) |
| `risk_per_trade_pct`, `max_volume` | 0, 0 | Size from % of equity at risk; cap per trade (0 = off) |
| `commission_per_lot`, `max_cost_r` | 0, 0.2 | Round-turn commission; skip trades costing more than this share of the stop |
| `min_days_to_expiry`, `roll_positions` | 3, roll | Futures roll timing and what to do with open positions |
| `session_filter`, `flat_before_weekend` | auto, false | CME session rules (auto = futures only); close before the weekend |
| `time_features` | true | Time-of-day / session features for the model |
| `max_positions_per_symbol`, `max_total_positions` | 1, 3 | Position limits |
| `paper_mode` | true | Log trades instead of sending them |
| `allow_rule_signals` | true | EMA-cross fallback for symbols without a model |
| `magic` | 20250225 | Tag on the bot's orders |
| `symbol_overrides` | {} | Per-symbol timeframes / geometry (written by `search --apply`) |

## Project layout

```
main.py            entry point (gui / train / backtest)
mlbot/config.py    settings
mlbot/indicators.py, features.py   indicators, features, triple-barrier labels
mlbot/model.py     model training, validation, save/load
mlbot/broker.py    MetaTrader 5 wrapper
mlbot/market.py    symbol -> spot or futures root (data + what to trade)
mlbot/futures.py   contracts, volume rolls, back-adjusted continuous series
mlbot/risk.py      position sizing, tick rounding
mlbot/sessions.py  CME hours, US Eastern time, session features
mlbot/engine.py    trading engine (one worker thread)
mlbot/gui.py       Tkinter GUI
mlbot/backtest.py  walk-forward backtest
mlbot/search.py    walk-forward settings search with holdout
tests/             pytest suite (no MT5 needed)
```

See [DEVELOPER.md](DEVELOPER.md) for internals and [QUICKSTART.md](QUICKSTART.md) for a
step-by-step first run.

## Security note

Model files are loaded with joblib (pickle), which can execute code. Only load model
files you trained yourself; the `models/` folder is git-ignored for that reason.

## License

MIT, see [LICENSE](LICENSE).
