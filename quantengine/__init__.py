"""A deterministic, standard-library quantitative research engine."""

from .data import SQLiteMarketData, generate_candles
from .engine import BacktestEngine
from .metrics import calculate_metrics
from .models import BacktestConfig, BacktestResult, Candle, Signal, Trade
from .strategies import create_strategy

__all__ = [
    "BacktestConfig",
    "BacktestEngine",
    "BacktestResult",
    "Candle",
    "SQLiteMarketData",
    "Signal",
    "Trade",
    "calculate_metrics",
    "create_strategy",
    "generate_candles",
]

__version__ = "1.0.0"
