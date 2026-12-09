from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any


_ACTIONS = {"long", "short", "exit", "hold"}


def _finite(value: float, name: str) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


@dataclass(frozen=True, slots=True)
class Candle:
    timestamp: int
    open: float
    high: float
    low: float
    close: float
    volume: float

    def __post_init__(self) -> None:
        if self.timestamp < 0:
            raise ValueError("timestamp must be non-negative")
        for name in ("open", "high", "low", "close", "volume"):
            _finite(getattr(self, name), name)
        if min(self.open, self.high, self.low, self.close) <= 0:
            raise ValueError("prices must be positive")
        if self.volume < 0:
            raise ValueError("volume must be non-negative")
        if self.high < max(self.open, self.close) or self.low > min(self.open, self.close):
            raise ValueError("high and low must contain open and close")


@dataclass(frozen=True, slots=True)
class Signal:
    action: str
    quantity: float | None = None
    stop_loss: float | None = None
    take_profit: float | None = None
    reason: str = ""

    def __post_init__(self) -> None:
        if self.action not in _ACTIONS:
            raise ValueError(f"action must be one of {sorted(_ACTIONS)}")
        if self.quantity is not None and (not math.isfinite(self.quantity) or self.quantity <= 0):
            raise ValueError("quantity must be positive and finite")
        for name in ("stop_loss", "take_profit"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value <= 0 or value >= 1):
                raise ValueError(f"{name} must be between 0 and 1")


@dataclass(frozen=True, slots=True)
class Trade:
    side: str
    quantity: float
    entry_timestamp: int
    exit_timestamp: int
    entry_price: float
    exit_price: float
    gross_pnl: float
    commission: float
    net_pnl: float
    exit_reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "side": self.side,
            "quantity": self.quantity,
            "entry_timestamp": self.entry_timestamp,
            "exit_timestamp": self.exit_timestamp,
            "entry_price": self.entry_price,
            "exit_price": self.exit_price,
            "gross_pnl": self.gross_pnl,
            "commission": self.commission,
            "net_pnl": self.net_pnl,
            "exit_reason": self.exit_reason,
        }


@dataclass(frozen=True, slots=True)
class BacktestConfig:
    initial_cash: float = 100_000.0
    commission_rate: float = 0.0005
    spread_bps: float = 1.0
    slippage_bps: float = 0.5
    position_fraction: float = 0.95
    fixed_quantity: float | None = None
    default_stop_loss: float | None = None
    default_take_profit: float | None = None
    annual_periods: int = 252
    allow_short: bool = True

    def __post_init__(self) -> None:
        if not math.isfinite(self.initial_cash) or self.initial_cash <= 0:
            raise ValueError("initial_cash must be positive and finite")
        for name in ("commission_rate", "spread_bps", "slippage_bps"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be non-negative and finite")
        if not math.isfinite(self.position_fraction) or not 0 < self.position_fraction <= 1:
            raise ValueError("position_fraction must be in (0, 1]")
        if self.fixed_quantity is not None and (
            not math.isfinite(self.fixed_quantity) or self.fixed_quantity <= 0
        ):
            raise ValueError("fixed_quantity must be positive and finite")
        for name in ("default_stop_loss", "default_take_profit"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or not 0 < value < 1):
                raise ValueError(f"{name} must be between 0 and 1")
        if self.annual_periods <= 0:
            raise ValueError("annual_periods must be positive")


@dataclass
class BacktestResult:
    strategy: str
    initial_cash: float
    final_cash: float
    equity_curve: list[tuple[int, float]] = field(default_factory=list)
    trades: list[Trade] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)

    @property
    def total_return(self) -> float:
        return self.final_cash / self.initial_cash - 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "initial_cash": self.initial_cash,
            "final_cash": self.final_cash,
            "equity_curve": [[timestamp, value] for timestamp, value in self.equity_curve],
            "trades": [trade.to_dict() for trade in self.trades],
            "metrics": self.metrics,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "BacktestResult":
        trades = [Trade(**trade) for trade in payload.get("trades", [])]
        equity = [(int(timestamp), float(value)) for timestamp, value in payload.get("equity_curve", [])]
        return cls(
            strategy=str(payload["strategy"]),
            initial_cash=float(payload["initial_cash"]),
            final_cash=float(payload["final_cash"]),
            equity_curve=equity,
            trades=trades,
            metrics={str(k): float(v) for k, v in payload.get("metrics", {}).items()},
        )
