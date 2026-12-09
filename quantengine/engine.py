from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Iterable

from .metrics import calculate_metrics
from .models import BacktestConfig, BacktestResult, Candle, Signal, Trade
from .strategies import Strategy


@dataclass
class _Position:
    side: int
    quantity: float
    entry_timestamp: int
    entry_price: float
    entry_commission: float
    stop_price: float | None
    take_price: float | None


class _Portfolio:
    def __init__(self, config: BacktestConfig) -> None:
        self.config = config
        self.cash = config.initial_cash
        self.position: _Position | None = None
        self.trades: list[Trade] = []

    def _execution_price(self, raw_price: float, buy: bool) -> float:
        spread = self.config.spread_bps / 20_000.0
        slippage = self.config.slippage_bps / 10_000.0
        return raw_price * (1.0 + spread + slippage if buy else 1.0 - spread - slippage)

    def equity(self, mark_price: float) -> float:
        if self.position is None:
            return self.cash
        return self.cash + self.position.side * self.position.quantity * mark_price

    def _quantity(self, fill_price: float, signal: Signal, mark_price: float) -> float:
        if signal.quantity is not None:
            return signal.quantity
        if self.config.fixed_quantity is not None:
            return self.config.fixed_quantity
        return max(0.0, self.equity(mark_price) * self.config.position_fraction / fill_price)

    def open(self, side: int, candle: Candle, signal: Signal) -> None:
        if side < 0 and not self.config.allow_short:
            return
        buy = side > 0
        fill_price = self._execution_price(candle.open, buy)
        quantity = self._quantity(fill_price, signal, candle.open)
        if quantity <= 0:
            return
        commission = fill_price * quantity * self.config.commission_rate
        if buy:
            self.cash -= fill_price * quantity + commission
        else:
            self.cash += fill_price * quantity - commission
        stop_loss = signal.stop_loss if signal.stop_loss is not None else self.config.default_stop_loss
        take_profit = signal.take_profit if signal.take_profit is not None else self.config.default_take_profit
        self.position = _Position(
            side=side,
            quantity=quantity,
            entry_timestamp=candle.timestamp,
            entry_price=fill_price,
            entry_commission=commission,
            stop_price=(fill_price * (1.0 - stop_loss) if side > 0 and stop_loss else
                        fill_price * (1.0 + stop_loss) if side < 0 and stop_loss else None),
            take_price=(fill_price * (1.0 + take_profit) if side > 0 and take_profit else
                        fill_price * (1.0 - take_profit) if side < 0 and take_profit else None),
        )

    def close(self, raw_price: float, timestamp: int, reason: str) -> None:
        position = self.position
        if position is None:
            return
        buy = position.side < 0
        fill_price = self._execution_price(raw_price, buy)
        commission = fill_price * position.quantity * self.config.commission_rate
        if buy:
            self.cash -= fill_price * position.quantity + commission
        else:
            self.cash += fill_price * position.quantity - commission
        gross = (fill_price - position.entry_price) * position.quantity * position.side
        self.trades.append(
            Trade(
                side="long" if position.side > 0 else "short",
                quantity=position.quantity,
                entry_timestamp=position.entry_timestamp,
                exit_timestamp=timestamp,
                entry_price=position.entry_price,
                exit_price=fill_price,
                gross_pnl=gross,
                commission=position.entry_commission + commission,
                net_pnl=gross - position.entry_commission - commission,
                exit_reason=reason,
            )
        )
        self.position = None

    def process_signal(self, signal: Signal, candle: Candle) -> None:
        if signal.action in {"hold", "exit"}:
            if signal.action == "exit":
                self.close(candle.open, candle.timestamp, "signal")
            return
        side = 1 if signal.action == "long" else -1
        if self.position is not None:
            if self.position.side == side:
                return
            self.close(candle.open, candle.timestamp, "reversal")
        self.open(side, candle, signal)

    def process_stops(self, candle: Candle) -> None:
        position = self.position
        if position is None:
            return
        # Stop is checked first when both levels occur in one candle.
        if position.side > 0:
            if position.stop_price is not None and candle.open <= position.stop_price:
                self.close(candle.open, candle.timestamp, "stop-loss")
            elif position.take_price is not None and candle.open >= position.take_price:
                self.close(candle.open, candle.timestamp, "take-profit")
            elif position.stop_price is not None and candle.low <= position.stop_price:
                self.close(position.stop_price, candle.timestamp, "stop-loss")
            elif position.take_price is not None and candle.high >= position.take_price:
                self.close(position.take_price, candle.timestamp, "take-profit")
        else:
            if position.stop_price is not None and candle.open >= position.stop_price:
                self.close(candle.open, candle.timestamp, "stop-loss")
            elif position.take_price is not None and candle.open <= position.take_price:
                self.close(candle.open, candle.timestamp, "take-profit")
            elif position.stop_price is not None and candle.high >= position.stop_price:
                self.close(position.stop_price, candle.timestamp, "stop-loss")
            elif position.take_price is not None and candle.low <= position.take_price:
                self.close(position.take_price, candle.timestamp, "take-profit")


class BacktestEngine:
    """Signals are generated after a close and filled at the following open."""

    def __init__(self, config: BacktestConfig | None = None) -> None:
        self.config = config or BacktestConfig()

    def run(self, candles: Iterable[Candle], strategy: Strategy) -> BacktestResult:
        series = list(candles)
        portfolio = _Portfolio(self.config)
        strategy.reset()
        equity_curve: list[tuple[int, float]] = []
        pending: Signal | None = None
        history: list[Candle] = []
        for index, candle in enumerate(series):
            if pending is not None:
                portfolio.process_signal(pending, candle)
                pending = None
            portfolio.process_stops(candle)
            signal = strategy.on_candle(candle, history, portfolio.position.side if portfolio.position else None)
            history.append(candle)
            if index == len(series) - 1:
                portfolio.close(candle.close, candle.timestamp, "end-of-data")
                equity = portfolio.cash
            else:
                equity = portfolio.equity(candle.close)
            equity_curve.append((candle.timestamp, equity))
            if signal.action != "hold":
                pending = signal
        metrics = calculate_metrics(
            self.config.initial_cash,
            equity_curve,
            portfolio.trades,
            self.config.annual_periods,
        )
        return BacktestResult(
            strategy=strategy.name,
            initial_cash=self.config.initial_cash,
            final_cash=portfolio.cash,
            equity_curve=equity_curve,
            trades=portfolio.trades,
            metrics=metrics,
        )
