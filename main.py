"""ML Trading Bot for MetaTrader 5 (spot/CFD symbols and exchange futures).

    python main.py                       # open the GUI (paper mode by default)
    python main.py train                 # train models for all symbols in config.json
    python main.py backtest              # walk-forward backtest with spread + commission
    python main.py contracts MGC M6E     # show futures roll schedule and front contract
    python main.py search [--apply]      # walk-forward search for per-symbol settings
    python main.py --config configs/amp-futures.json ...   # use another config
"""
from __future__ import annotations

import argparse
import sys

from mlbot.broker import BrokerError, MT5Broker
from mlbot.config import TIMEFRAME_MINUTES, BotConfig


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


def _cost_price(broker, market, cfg: BotConfig, symbol: str) -> float:
    """Round-trip cost per trade in price units: current spread + commission."""
    trade_symbol = market.trade_symbol(symbol)
    spec = broker.spec(trade_symbol)
    return broker.spread_price(trade_symbol) + cfg.commission_per_lot / spec.tick_value * spec.tick_size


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
                c = cfg.for_symbol(symbol)
                frames = market.frames(symbol, c.history_bars)
                model = train_from_frames(c, symbol, frames)
                model.save(model_path(c, symbol))
            except (BrokerError, ValueError, OSError) as exc:
                print(f"{symbol}: FAILED: {exc}")
                failed += 1
                continue
            print(describe(model, c))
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
                c = cfg.for_symbol(symbol)
                frames = market.frames(symbol, c.history_bars)
                cost_price = None if args.cost_atr is not None else _cost_price(broker, market, c, symbol)
                result = backtest(c, symbol, frames, cost_atr=args.cost_atr, spread_price=cost_price,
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


def cmd_search(cfg: BotConfig, args) -> int:
    from mlbot.pipeline import describe, model_path, train_from_frames
    from mlbot.search import TIMEFRAME_SETS, candidates, search

    timeframes = sorted({tf for base, ctx in TIMEFRAME_SETS.items() for tf in [base, *ctx]},
                        key=TIMEFRAME_MINUTES.get)
    broker, market = _connect(cfg, args.mt5_path)
    changed = False
    try:
        for symbol in args.symbols or cfg.symbols:
            try:
                _resolve(market, symbol)
                cost = _cost_price(broker, market, cfg, symbol)
                frames = {}
                for tf in timeframes:
                    try:
                        frames[tf] = market.frames(symbol, cfg.history_bars, timeframes=[tf])[tf]
                    except BrokerError as exc:
                        print(f"{symbol}: no {tf} history ({exc})")
                span = ", ".join(f"{tf} from {df['time'].iloc[0]:%Y-%m-%d}" for tf, df in frames.items() if len(df))
                print(f"{symbol}: searching; cost per trade {cost:.5g} (spread + commission); history {span}")
                result = search(cfg, symbol, frames, cost, grid=candidates(args.quick), folds=args.folds,
                                holdout=args.holdout, progress=lambda line: print(line, flush=True))
            except (BrokerError, ValueError) as exc:
                print(f"{symbol}: FAILED: {exc}")
                continue
            print(result.report())
            if args.apply and result.recommended:
                cfg.symbol_overrides[symbol] = dict(result.best.overrides)
                c = cfg.for_symbol(symbol)
                model = train_from_frames(c, symbol, {tf: frames[tf] for tf in [c.base_timeframe, *c.context_timeframes]})
                model.save(model_path(c, symbol))
                print(f"  applied to {args.config}; retrained: {describe(model, c)}")
                changed = True
            elif args.apply and symbol in cfg.symbol_overrides:
                print(f"  {symbol} keeps its existing settings {cfg.symbol_overrides[symbol]}")
            print()
    finally:
        broker.shutdown()
    if changed:
        cfg.validate()
        cfg.save(args.config)
    elif not args.apply:
        print("Nothing written. Add --apply to store recommended settings in the config and retrain.")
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
    p_s = sub.add_parser("search", help="walk-forward search for per-symbol timeframes and trade geometry")
    p_s.add_argument("symbols", nargs="*")
    p_s.add_argument("--folds", type=int, default=4, help="walk-forward folds (default 4)")
    p_s.add_argument("--holdout", type=float, default=0.2, help="newest share of data kept for the final check")
    p_s.add_argument("--quick", action="store_true", help="fewer stop/target combinations")
    p_s.add_argument("--apply", action="store_true", help="write recommended settings to the config and retrain")
    p_c = sub.add_parser("contracts", help="show futures contracts, roll dates and the front contract")
    p_c.add_argument("symbols", nargs="*")
    args = parser.parse_args(argv)

    try:
        cfg = BotConfig.load(args.config)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    command = {"train": cmd_train, "backtest": cmd_backtest, "contracts": cmd_contracts, "search": cmd_search}.get(args.command, cmd_gui)
    try:
        return command(cfg, args)
    except BrokerError as exc:
        print(f"MT5: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
