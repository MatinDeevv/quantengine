from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Protocol

from .models import Candle, Signal


class Strategy(Protocol):
    name: str

    def reset(self) -> None: ...

    def on_candle(
        self, candle: Candle, history: Sequence[Candle], position_side: int | None
    ) -> Signal: ...


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _std(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = _mean(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))


class MomentumStrategy:
    name = "momentum"

    def __init__(self, short_window: int = 10, long_window: int = 30, threshold: float = 0.0) -> None:
        if not 1 <= short_window < long_window:
            raise ValueError("short_window must be smaller than long_window")
        if threshold < 0 or not math.isfinite(threshold):
            raise ValueError("threshold must be non-negative and finite")
        self.short_window = short_window
        self.long_window = long_window
        self.threshold = threshold

    def reset(self) -> None:
        return None

    def on_candle(self, candle: Candle, history: Sequence[Candle], position_side: int | None) -> Signal:
        closes = [item.close for item in history[-(self.long_window - 1) :]] + [candle.close]
        if len(closes) < self.long_window:
            return Signal("hold")
        short = _mean(closes[-self.short_window :])
        long = _mean(closes[-self.long_window :])
        if short > long * (1.0 + self.threshold):
            return Signal("long", reason="moving-average momentum")
        if short < long * (1.0 - self.threshold):
            return Signal("short", reason="moving-average momentum")
        return Signal("exit" if position_side is not None else "hold", reason="momentum neutral")


class MeanReversionStrategy:
    name = "mean-reversion"

    def __init__(self, window: int = 20, entry_z: float = 1.5, exit_z: float = 0.25) -> None:
        if window < 2 or entry_z <= 0 or exit_z < 0 or exit_z >= entry_z:
            raise ValueError("require window >= 2 and 0 <= exit_z < entry_z")
        self.window = window
        self.entry_z = entry_z
        self.exit_z = exit_z

    def reset(self) -> None:
        return None

    def on_candle(self, candle: Candle, history: Sequence[Candle], position_side: int | None) -> Signal:
        closes = [item.close for item in history[-(self.window - 1) :]] + [candle.close]
        if len(closes) < self.window:
            return Signal("hold")
        mean = _mean(closes)
        deviation = _std(closes)
        if deviation == 0:
            return Signal("hold")
        z_score = (candle.close - mean) / deviation
        if z_score <= -self.entry_z:
            return Signal("long", reason="oversold deviation")
        if z_score >= self.entry_z:
            return Signal("short", reason="overbought deviation")
        if position_side is not None and abs(z_score) <= self.exit_z:
            return Signal("exit", reason="reverted to mean")
        return Signal("hold")


class BreakoutStrategy:
    name = "breakout"

    def __init__(self, lookback: int = 20) -> None:
        if lookback < 2:
            raise ValueError("lookback must be at least 2")
        self.lookback = lookback

    def reset(self) -> None:
        return None

    def on_candle(self, candle: Candle, history: Sequence[Candle], position_side: int | None) -> Signal:
        if len(history) < self.lookback:
            return Signal("hold")
        window = history[-self.lookback :]
        ceiling = max(item.high for item in window)
        floor = min(item.low for item in window)
        midpoint = (ceiling + floor) / 2.0
        if candle.close > ceiling:
            return Signal("long", reason="range breakout")
        if candle.close < floor:
            return Signal("short", reason="range breakdown")
        if position_side == 1 and candle.close < midpoint:
            return Signal("exit", reason="failed upside breakout")
        if position_side == -1 and candle.close > midpoint:
            return Signal("exit", reason="failed downside breakout")
        return Signal("hold")


class VolatilityStrategy:
    name = "volatility"

    def __init__(self, window: int = 20, multiplier: float = 1.5) -> None:
        if window < 3 or multiplier <= 0 or not math.isfinite(multiplier):
            raise ValueError("require window >= 3 and positive multiplier")
        self.window = window
        self.multiplier = multiplier

    def reset(self) -> None:
        return None

    def on_candle(self, candle: Candle, history: Sequence[Candle], position_side: int | None) -> Signal:
        if len(history) < self.window:
            return Signal("hold")
        closes = [item.close for item in history[-self.window :]] + [candle.close]
        returns = [math.log(closes[i] / closes[i - 1]) for i in range(1, len(closes))]
        baseline = _mean([abs(value) for value in returns[:-1]])
        current = returns[-1]
        if baseline > 0 and abs(current) > baseline * self.multiplier:
            return Signal("long" if current > 0 else "short", reason="volatility expansion")
        if position_side is not None and abs(current) < baseline:
            return Signal("exit", reason="volatility contraction")
        return Signal("hold")


_STRATEGIES = {
    "momentum": MomentumStrategy,
    "mean-reversion": MeanReversionStrategy,
    "mean_reversion": MeanReversionStrategy,
    "meanreversion": MeanReversionStrategy,
    "breakout": BreakoutStrategy,
    "volatility": VolatilityStrategy,
}


def create_strategy(name: str, **params: object) -> Strategy:
    key = name.strip().lower()
    try:
        return _STRATEGIES[key](**params)
    except KeyError as exc:
        raise ValueError(f"unknown strategy: {name}") from exc


def default_parameter_grid(name: str) -> dict[str, list[object]]:
    key = name.strip().lower()
    if key == "momentum":
        return {"short_window": [5, 10], "long_window": [20, 30]}
    if key in {"mean-reversion", "mean_reversion", "meanreversion"}:
        return {"window": [15, 20], "entry_z": [1.25, 1.5]}
    if key == "breakout":
        return {"lookback": [10, 20, 30]}
    if key == "volatility":
        return {"window": [15, 20], "multiplier": [1.25, 1.5]}
    raise ValueError(f"unknown strategy: {name}")
