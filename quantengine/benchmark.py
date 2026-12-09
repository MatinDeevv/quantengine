from __future__ import annotations

import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any

from .data import SQLiteMarketData, generate_candles
from .engine import BacktestEngine
from .models import BacktestConfig
from .strategies import create_strategy


def run_benchmark(count: int = 100_000, seed: int = 7) -> dict[str, Any]:
    tracemalloc.start()
    started = time.perf_counter()
    candles = list(generate_candles(count=count, seed=seed))
    generation_seconds = time.perf_counter() - started
    with tempfile.TemporaryDirectory(prefix="quantengine-benchmark-") as directory:
        path = str(Path(directory) / "market.sqlite")
        started = time.perf_counter()
        with SQLiteMarketData(path) as store:
            stored_count = store.write(candles)
        storage_seconds = time.perf_counter() - started
        strategies: dict[str, dict[str, Any]] = {}
        for name in ("momentum", "mean-reversion", "breakout", "volatility"):
            started = time.perf_counter()
            result = BacktestEngine(BacktestConfig()).run(candles, create_strategy(name))
            strategies[name] = {
                "seconds": time.perf_counter() - started,
                "trades": len(result.trades),
                "final_cash": result.final_cash,
            }
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        "candles": count,
        "stored_count": stored_count,
        "generation_seconds": generation_seconds,
        "storage_seconds": storage_seconds,
        "strategies": strategies,
        "memory_current_mb": current / 1_048_576,
        "memory_peak_mb": peak / 1_048_576,
    }
