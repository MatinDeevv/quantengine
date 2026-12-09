from __future__ import annotations

from collections.abc import Iterable, Mapping

from .engine import BacktestEngine
from .models import BacktestConfig, Candle
from .optimizer import optimize_strategy
from .strategies import create_strategy, default_parameter_grid


def walk_forward_validate(
    candles: list[Candle],
    strategy_name: str,
    train_size: int,
    test_size: int,
    grid: Mapping[str, Iterable[object]] | None = None,
    config: BacktestConfig | None = None,
    step: int | None = None,
    workers: int = 1,
) -> dict[str, object]:
    """Optimize only on each train slice, then test on its strictly later slice."""
    if train_size <= 0 or test_size <= 0:
        raise ValueError("train_size and test_size must be positive")
    if step is None:
        step = test_size
    if step <= 0:
        raise ValueError("step must be positive")
    if not candles:
        raise ValueError("candles must not be empty")
    config = config or BacktestConfig()
    grid = default_parameter_grid(strategy_name) if grid is None else grid
    folds: list[dict[str, object]] = []
    fold_number = 0
    train_end = train_size
    while train_end + test_size <= len(candles):
        train = candles[:train_end]
        test = candles[train_end:train_end + test_size]
        rankings = optimize_strategy(train, strategy_name, grid, config, workers=workers)
        best = rankings[0]
        test_result = BacktestEngine(config).run(test, create_strategy(strategy_name, **best["params"]))
        folds.append(
            {
                "fold": fold_number,
                "train_start": train[0].timestamp,
                "train_end_exclusive": test[0].timestamp,
                "test_start": test[0].timestamp,
                "test_end": test[-1].timestamp,
                "parameters": best["params"],
                "train_score": best["score"],
                "train_metrics": best["metrics"],
                "test_metrics": test_result.metrics,
            }
        )
        fold_number += 1
        train_end += step
    metric_names = (
        "total_return", "sharpe", "sortino", "max_drawdown",
        "profit_factor", "expectancy", "win_rate",
    )
    aggregate = {
        name: sum(float(fold["test_metrics"].get(name, 0.0)) for fold in folds) / len(folds) if folds else 0.0
        for name in metric_names
    }
    return {
        "strategy": strategy_name,
        "train_size": train_size,
        "test_size": test_size,
        "step": step,
        "folds": folds,
        "aggregate": aggregate,
    }
