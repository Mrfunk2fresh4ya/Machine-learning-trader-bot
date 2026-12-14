# Quick Start

1. **Install MetaTrader 5** and log in, ideally to a **demo** account. Leave it running.
   In *Tools > Options > Charts*, set *Max bars in chart* to at least 50000 so training
   has enough history.

2. **Install the bot**
   ```bash
   git clone https://github.com/Mrfunk2fresh4ya/Machine-learning-trader-bot.git
   cd Machine-learning-trader-bot
   pip install -r requirements.txt
   ```

3. **Check symbol names.** Run `python main.py train` once. It creates `config.json`.
   If a symbol says `Unknown symbol`, edit `symbols` in `config.json` to your broker's
   names (look in MT5's *Market Watch*, e.g. `EURUSD.m`, `XAUUSD+`, `ETHUSD#`).

4. **Train and backtest**
   ```bash
   python main.py train
   python main.py backtest
   ```
   Each symbol prints its validated long/short win rate and whether it is *TRADABLE*.
   "Not tradable" means the model did not beat break-even on unseen data. The bot will
   not trade that side, and that is the correct outcome, not an error.

5. **Paper trade in the GUI**
   ```bash
   python main.py
   ```
   Click **Connect** (the terminal path is optional if MT5 is already running), then
   **Start auto-trading** with *Paper mode* ticked. The log shows `[PAPER] would BUY ...`
   for each trade it would have placed. Let it run for a while.

6. **Demo trading.** Untick *Paper mode*. The bot asks for confirmation and shows
   whether the account is DEMO or REAL MONEY.

## AMP Global (CME futures)

AMP's MT5 server has no spot gold or crypto, and its EURUSD is data-only. Use the futures preset:

```bash
python main.py --config configs/amp-futures.json contracts   # MGC, M6E, MES, MNQ -> front contracts
python main.py --config configs/amp-futures.json train
python main.py --config configs/amp-futures.json backtest
python main.py --config configs/amp-futures.json             # GUI
```

The "Trades" column in the GUI shows which contract orders go to (e.g. `MGC -> MGCG27`).
Contracts roll automatically. Edit `commission_per_lot` to your actual round-turn commission.

## Buttons

- **Start / Stop auto-trading**: signals are always shown; orders only go out while this is on.
- **Train models**: retrains every symbol from MT5 history (takes a few seconds each).
- **Close bot's profitable / Close all bot positions**: only positions the bot opened.

## Troubleshooting

| Message | Fix |
|---|---|
| `MT5 initialize failed` | Start MT5, or set the terminal path (`terminal64.exe`) |
| `not logged in` | Log in to an account in MT5 |
| `X is not offered by this broker` | Use a name from the "similar" list in `config.json`, or remove the symbol. Futures brokers (e.g. AMP) list gold/crypto only as dated contracts (`GCEG21`, `ETH21`) that expire; the bot is built for continuous spot/CFD symbols, so use a CFD broker demo for XAUUSD/ETHUSD/SOLUSD |
| `only N usable rows` | Increase *Max bars in chart* in MT5, or `history_bars` |
| `lot ... is below ... minimum` | Raise `lot_size` to the symbol's minimum |
| `retcode 10030` (unsupported filling) | Report it; the bot picks FOK/IOC/RETURN from the symbol settings |
| `trained with different features` | You changed timeframes: retrain |
