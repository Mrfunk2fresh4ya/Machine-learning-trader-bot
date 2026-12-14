"""Bot configuration, loaded from / saved to a JSON file."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Dict, List

TIMEFRAME_MINUTES = {
    "M1": 1,
    "M5": 5,
    "M15": 15,
    "M30": 30,
    "H1": 60,
    "H4": 240,
    "D1": 1440,
}

# Settings that may differ per symbol (written by `python main.py search --apply`).
SYMBOL_KEYS = ("base_timeframe", "context_timeframes", "sl_atr", "tp_atr", "horizon_bars", "breakeven_atr",
               "min_confidence")


@dataclass
class BotConfig:
    # Markets
    symbols: List[str] = field(default_factory=lambda: ["XAUUSD", "EURUSD", "ETHUSD", "SOLUSD"])
    base_timeframe: str = "M5"
    context_timeframes: List[str] = field(default_factory=lambda: ["M15", "H1"])
    history_bars: int = 20000  # bars per timeframe used for training
    live_bars: int = 400  # bars per timeframe fetched each cycle

    # Trade geometry, in ATR multiples of the base timeframe.
    # The same numbers are used to label training data, so the model learns
    # exactly the trade the bot will place.
    sl_atr: float = 1.5
    tp_atr: float = 3.0
    horizon_bars: int = 36  # time stop: close a trade after this many base bars
    breakeven_atr: float = 1.0  # move SL to entry once price moved this far in favour

    # Model gating
    min_confidence: float = 0.5  # class probability needed for a model signal
    min_edge: float = 0.05  # validated win rate must beat break-even by this much
    min_validation_signals: int = 30  # ...measured on at least this many test signals
    allow_rule_signals: bool = True  # EMA-cross fallback when a symbol has no model

    # Risk
    lot_size: float = 0.01  # fixed size per trade (lots or contracts) when risk_per_trade_pct is 0
    risk_per_trade_pct: float = 0.0  # >0: size each trade to risk this % of equity at the stop
    max_volume: float = 0.0  # cap per trade (0 = none)
    max_positions_per_symbol: int = 1
    max_total_positions: int = 3
    magic: int = 20250225  # identifies the bot's own positions
    deviation_points: int = 20

    # Futures (a symbol that is not tradable as-is but has dated contracts, e.g. MGC -> MGCG27)
    min_days_to_expiry: float = 3.0  # never open, and roll out of, contracts closer to expiry than this
    roll_positions: str = "roll"  # "roll": move open positions to the new front contract; "close": just close
    commission_per_lot: float = 0.0  # round-turn commission per lot/contract, account currency
    max_cost_r: float = 0.2  # skip trades whose spread + commission exceeds this fraction of the stop (0 = off)

    # Sessions
    session_filter: str = "auto"  # "auto" (CME rules for futures), "cme" (all symbols) or "none"
    avoid_close_minutes: float = 15.0  # no new entries this close to a session close
    avoid_open_minutes: float = 5.0  # ...or this soon after a session open
    flat_before_weekend: bool = False  # close bot positions before the Friday close
    stale_quote_seconds: float = 180.0  # no entries when the last quote is older than this
    time_features: bool = True  # add time-of-day / session features to the model

    # Runtime
    paper_mode: bool = True  # log trades instead of sending them
    poll_seconds: float = 5.0
    mt5_path: str = ""
    model_dir: str = "models"

    # Backtest
    spread_atr: float = 0.05  # round-trip cost assumed when MT5 spread is unknown

    # Per-symbol settings, e.g. {"MGC": {"base_timeframe": "M15", "context_timeframes": ["H1", "H4"]}}
    symbol_overrides: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def for_symbol(self, symbol: str) -> "BotConfig":
        """This config with the symbol's own overrides applied."""
        overrides = self.symbol_overrides.get(symbol)
        return replace(self, **overrides) if overrides else self

    @property
    def base_minutes(self) -> int:
        return TIMEFRAME_MINUTES[self.base_timeframe]

    @property
    def breakeven_winrate(self) -> float:
        """Win rate at which a trade with these SL/TP distances breaks even (before costs)."""
        return self.sl_atr / (self.sl_atr + self.tp_atr)

    def validate(self) -> None:
        errors = []
        for tf in [self.base_timeframe, *self.context_timeframes]:
            if tf not in TIMEFRAME_MINUTES:
                errors.append(f"unknown timeframe {tf!r}")
        for tf in self.context_timeframes:
            if tf in TIMEFRAME_MINUTES and TIMEFRAME_MINUTES[tf] <= TIMEFRAME_MINUTES.get(self.base_timeframe, 0):
                errors.append(f"context timeframe {tf} must be longer than base {self.base_timeframe}")
        if not self.symbols:
            errors.append("no symbols configured")
        if self.sl_atr <= 0 or self.tp_atr <= 0:
            errors.append("sl_atr and tp_atr must be positive")
        if self.horizon_bars < 1:
            errors.append("horizon_bars must be at least 1")
        if not 0 < self.min_confidence < 1:
            errors.append("min_confidence must be between 0 and 1")
        if self.lot_size <= 0:
            errors.append("lot_size must be positive")
        if self.max_positions_per_symbol < 1 or self.max_total_positions < 1:
            errors.append("position limits must be at least 1")
        if self.roll_positions not in ("roll", "close"):
            errors.append("roll_positions must be 'roll' or 'close'")
        if self.session_filter not in ("auto", "cme", "none"):
            errors.append("session_filter must be 'auto', 'cme' or 'none'")
        if not 0 <= self.risk_per_trade_pct <= 5:
            errors.append("risk_per_trade_pct must be between 0 and 5")
        if self.max_cost_r < 0:
            errors.append("max_cost_r must not be negative")
        if self.max_volume < 0 or self.commission_per_lot < 0 or self.min_days_to_expiry < 0:
            errors.append("max_volume, commission_per_lot and min_days_to_expiry must not be negative")
        if self.live_bars < 260:
            errors.append("live_bars must be at least 260 (EMA200 warm-up)")
        for symbol, overrides in self.symbol_overrides.items():
            bad = set(overrides) - set(SYMBOL_KEYS)
            if bad:
                errors.append(f"symbol_overrides[{symbol}]: not a per-symbol setting: {sorted(bad)}")
                continue
            try:
                replace(self, **overrides, symbol_overrides={}).validate()
            except ValueError as exc:
                errors.append(f"symbol_overrides[{symbol}]: {str(exc).replace('Invalid config: ', '')}")
        if errors:
            raise ValueError("Invalid config: " + "; ".join(errors))

    @classmethod
    def load(cls, path: str | Path) -> "BotConfig":
        path = Path(path)
        if not path.exists():
            cfg = cls()
            cfg.save(path)
            return cfg
        data = json.loads(path.read_text(encoding="utf-8"))
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown config keys in {path}: {sorted(unknown)}")
        cfg = cls(**data)
        cfg.validate()
        return cfg

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")
