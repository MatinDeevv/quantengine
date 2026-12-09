from __future__ import annotations

import math
from collections.abc import Sequence

from .models import Trade


def calculate_metrics(
    initial_cash: float,
    equity_curve: Sequence[tuple[int, float]],
    trades: Sequence[Trade],
    annual_periods: int = 252,
) -> dict[str, float]:
    """Return finite metrics; undefined ratios are reported as zero."""
    if initial_cash <= 0 or annual_periods <= 0:
        raise ValueError("initial_cash and annual_periods must be positive")
    values = [float(value) for _, value in equity_curve]
    final_cash = values[-1] if values else initial_cash
    total_return = final_cash / initial_cash - 1.0
    returns = [current / previous - 1.0 for previous, current in zip(values, values[1:]) if previous > 0]
    mean_return = sum(returns) / len(returns) if returns else 0.0
    volatility = math.sqrt(sum((value - mean_return) ** 2 for value in returns) / len(returns)) if returns else 0.0
    sharpe = math.sqrt(annual_periods) * mean_return / volatility if volatility > 0 else 0.0
    downside = [min(value, 0.0) for value in returns]
    downside_deviation = math.sqrt(sum(value * value for value in downside) / len(downside)) if downside else 0.0
    sortino = math.sqrt(annual_periods) * mean_return / downside_deviation if downside_deviation > 0 else 0.0
    peak = initial_cash
    max_drawdown = 0.0
    for value in values:
        peak = max(peak, value)
        if peak > 0:
            max_drawdown = max(max_drawdown, (peak - value) / peak)
    wins = [trade.net_pnl for trade in trades if trade.net_pnl > 0]
    losses = [trade.net_pnl for trade in trades if trade.net_pnl < 0]
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0.0
    expectancy = sum(trade.net_pnl for trade in trades) / len(trades) if trades else 0.0
    win_rate = len(wins) / len(trades) if trades else 0.0
    return {
        "total_return": total_return,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_drawdown,
        "profit_factor": profit_factor,
        "expectancy": expectancy,
        "win_rate": win_rate,
        "trade_count": float(len(trades)),
        "gross_profit": gross_profit,
        "gross_loss": gross_loss,
    }
