# ML Trading Bot for MetaTrader 5

A machine-learning trading bot for MetaTrader 5 with a desktop GUI, a command-line
trainer and a walk-forward backtester.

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
| `lot_size` | 0.01 | Lots per trade (never rounded *up* to a broker minimum) |
| `max_positions_per_symbol`, `max_total_positions` | 1, 3 | Position limits |
| `paper_mode` | true | Log trades instead of sending them |
| `allow_rule_signals` | true | EMA-cross fallback for symbols without a model |
| `magic` | 20250225 | Tag on the bot's orders |

## Project layout

```
main.py            entry point (gui / train / backtest)
mlbot/config.py    settings
mlbot/indicators.py, features.py   indicators, features, triple-barrier labels
mlbot/model.py     model training, validation, save/load
mlbot/broker.py    MetaTrader 5 wrapper
mlbot/engine.py    trading engine (one worker thread)
mlbot/gui.py       Tkinter GUI
mlbot/backtest.py  walk-forward backtest
tests/             pytest suite (no MT5 needed)
```

See [DEVELOPER.md](DEVELOPER.md) for internals and [QUICKSTART.md](QUICKSTART.md) for a
step-by-step first run.

## Security note

Model files are loaded with joblib (pickle), which can execute code. Only load model
files you trained yourself; the `models/` folder is git-ignored for that reason.

## License

MIT, see [LICENSE](LICENSE).
