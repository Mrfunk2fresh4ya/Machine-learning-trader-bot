"""ML Trading Bot for MetaTrader 5 (spot/CFD symbols and exchange futures).

    python main.py                       # open the GUI (paper mode by default)
    python main.py train                 # train models for all symbols in config.json
    python main.py backtest              # walk-forward backtest with spread + commission
    python main.py contracts MGC M6E     # show futures roll schedule and front contract
    python main.py --config configs/amp-futures.json ...   # use another config
"""
from __future__ import annotations

import argparse
import sys

from mlbot.broker import BrokerError, MT5Broker
from mlbot.config import BotConfig


def _connect(cfg: BotConfig, path: str):
    from mlbot.market import Market

    broker = MT5Broker(cfg.magic, cfg.deviation_points)
    account = broker.connect(path or cfg.mt5_path)
    kind = "DEMO" if account["is_demo"] else "REAL MONEY"
    offset = broker.utc_offset.total_seconds() / 3600
    print(f"Connected to {account['server']} #{account['login']} ({kind}), server clock UTC{offset:+g}")
    return broker, Market(broker, cfg)


def _resolve(market, symbol: str):
    inst = market.resolve(symbol)
    if inst is None:
        raise BrokerError(market.why_unavailable(symbol))
    return inst


def cmd_gui(cfg: BotConfig, args) -> int:
    from mlbot.engine import TradingEngine
    from mlbot.gui import run_gui

    if args.mt5_path:
        cfg.mt5_path = args.mt5_path
    engine = TradingEngine(cfg, MT5Broker(cfg.magic, cfg.deviation_points))
    run_gui(cfg, engine, args.config)
    return 0


def cmd_train(cfg: BotConfig, args) -> int:
    from mlbot.pipeline import describe, model_path, train_from_frames

    broker, market = _connect(cfg, args.mt5_path)
    failed = 0
    try:
        for symbol in args.symbols or cfg.symbols:
            try:
                _resolve(market, symbol)
                frames = market.frames(symbol, cfg.history_bars)
                model = train_from_frames(cfg, symbol, frames)
                model.save(model_path(cfg, symbol))
            except (BrokerError, ValueError, OSError) as exc:
                print(f"{symbol}: FAILED: {exc}")
                failed += 1
                continue
            print(describe(model, cfg))
    finally:
        broker.shutdown()
    return 1 if failed else 0


def cmd_backtest(cfg: BotConfig, args) -> int:
    from mlbot.backtest import backtest

    broker, market = _connect(cfg, args.mt5_path)
    try:
        for symbol in args.symbols or cfg.symbols:
            try:
                _resolve(market, symbol)
                frames = market.frames(symbol, cfg.history_bars)
                cost_price = None
                if args.cost_atr is None:
                    trade_symbol = market.trade_symbol(symbol)
                    spec = broker.spec(trade_symbol)
                    commission = cfg.commission_per_lot / spec.tick_value * spec.tick_size
                    cost_price = broker.spread_price(trade_symbol) + commission
                result = backtest(cfg, symbol, frames, cost_atr=args.cost_atr, spread_price=cost_price,
                                  only_trusted=not args.all_signals)
            except (BrokerError, ValueError) as exc:
                print(f"{symbol}: FAILED: {exc}")
                continue
            print(result.summary())
            if args.csv:
                out = f"backtest_{symbol}.csv"
                result.trade_log.to_csv(out, index=False)
                print(f"  trades written to {out}")
    finally:
        broker.shutdown()
    return 0


def cmd_contracts(cfg: BotConfig, args) -> int:
    broker, market = _connect(cfg, args.mt5_path)
    try:
        for symbol in args.symbols or cfg.symbols:
            try:
                _resolve(market, symbol)
                print(symbol)
                for line in market.contracts_report(symbol):
                    print(line)
            except BrokerError as exc:
                print(f"{symbol}: {exc}")
    finally:
        broker.shutdown()
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="ML trading bot for MetaTrader 5")
    parser.add_argument("--config", default="config.json", help="config file (created with defaults if missing)")
    parser.add_argument("--mt5-path", default="", help="path to terminal64.exe (overrides config)")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("gui", help="open the GUI (default)")
    p_train = sub.add_parser("train", help="train models from MT5 history")
    p_train.add_argument("symbols", nargs="*")
    p_bt = sub.add_parser("backtest", help="walk-forward backtest from MT5 history")
    p_bt.add_argument("symbols", nargs="*")
    p_bt.add_argument("--cost-atr", type=float, default=None,
                      help="fixed cost per trade in ATR (default: current spread + commission_per_lot)")
    p_bt.add_argument("--all-signals", action="store_true", help="also trade sides the model is not trusted on")
    p_bt.add_argument("--csv", action="store_true", help="write each symbol's trades to a CSV")
    p_c = sub.add_parser("contracts", help="show futures contracts, roll dates and the front contract")
    p_c.add_argument("symbols", nargs="*")
    args = parser.parse_args(argv)

    try:
        cfg = BotConfig.load(args.config)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    command = {"train": cmd_train, "backtest": cmd_backtest, "contracts": cmd_contracts}.get(args.command, cmd_gui)
    try:
        return command(cfg, args)
    except BrokerError as exc:
        print(f"MT5: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
