"""Position sizing from risk, and price rounding to the instrument's tick."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class InstrumentSpec:
    symbol: str
    tick_size: float
    tick_value: float  # account currency per tick per 1 lot/contract
    volume_min: float
    volume_max: float
    volume_step: float
    digits: int
    stops_level_points: int = 0
    point: float = 0.0

    def round_price(self, price: float) -> float:
        ticks = round(price / self.tick_size)
        return round(ticks * self.tick_size, max(self.digits, 0) + 2)

    def money_per_unit_move(self, distance: float) -> float:
        """Account currency gained/lost per lot for a price move of ``distance``."""
        return distance / self.tick_size * self.tick_value


def floor_volume(volume: float, spec: InstrumentSpec) -> float:
    if volume < spec.volume_min - 1e-12:
        return 0.0
    volume = min(volume, spec.volume_max)
    steps = math.floor((volume - spec.volume_min) / spec.volume_step + 1e-9)
    decimals = max(0, -int(math.floor(math.log10(spec.volume_step)))) if spec.volume_step < 1 else 0
    return round(spec.volume_min + steps * spec.volume_step, decimals)


def size_position(
    spec: InstrumentSpec,
    sl_distance: float,
    equity: float,
    risk_pct: float,
    fixed_volume: float,
    max_volume: float,
) -> Tuple[float, str]:
    """Volume to trade and a note.

    risk_pct > 0: risk that % of equity between entry and stop, rounded *down* to the volume
    step; if even the minimum size would risk more, the trade is skipped (0 volume).
    risk_pct == 0: trade ``fixed_volume`` (rounded down to the step).
    The result never exceeds ``max_volume`` (0 = no cap).
    """
    if sl_distance <= 0 or spec.tick_size <= 0 or spec.tick_value <= 0:
        return 0.0, "invalid stop distance or contract spec"
    risk_one = spec.money_per_unit_move(sl_distance)
    if risk_pct > 0:
        budget = equity * risk_pct / 100.0
        wanted = budget / risk_one
        if wanted < spec.volume_min:
            return 0.0, (f"min size {spec.volume_min:g} risks {risk_one * spec.volume_min:.2f}, "
                         f"over the {budget:.2f} budget ({risk_pct:g}% of equity)")
    else:
        wanted = fixed_volume
    if max_volume > 0:
        wanted = min(wanted, max_volume)
    vol = floor_volume(wanted, spec)
    if vol <= 0:
        return 0.0, f"size {wanted:g} is below the minimum {spec.volume_min:g}"
    return vol, f"{vol:g} x risk {risk_one:.2f} = {vol * risk_one:.2f}"
