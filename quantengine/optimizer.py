from __future__ import annotations

from collections.abc import Iterable, Mapping
import itertools
import multiprocessing as mp

from .engine import BacktestEngine
from .models import BacktestConfig, Candle
from .strategies import create_strategy


def parameter_combinations(grid: Mapping[str, Iterable[object]] | None) -> list[dict[str, object]]:
    if not grid:
        return [{}]
    names = list(grid)
    values = [list(grid[name]) for name in names]
    if any(not options for options in values):
        return []
    return [dict(zip(names, combination)) for combination in itertools.product(*values)]


def _evaluate(candles: list[Candle], strategy_name: str, params: dict[str, object], config: BacktestConfig, objective: str) -> dict[str, object]:
    result = BacktestEngine(config).run(candles, create_strategy(strategy_name, **params))
    return {
        "strategy": strategy_name,
        "params": params,
        "score": result.metrics.get(objective, 0.0),
        "metrics": result.metrics,
    }


_WORKER_CANDLES: list[Candle] = []
_WORKER_NAME = ""
_WORKER_CONFIG: BacktestConfig | None = None
_WORKER_OBJECTIVE = "sharpe"


def _init_worker(candles: list[Candle], strategy_name: str, config: BacktestConfig, objective: str) -> None:
    global _WORKER_CANDLES, _WORKER_NAME, _WORKER_CONFIG, _WORKER_OBJECTIVE
    _WORKER_CANDLES = candles
    _WORKER_NAME = strategy_name
    _WORKER_CONFIG = config
    _WORKER_OBJECTIVE = objective


def _evaluate_worker(params: dict[str, object]) -> dict[str, object]:
    assert _WORKER_CONFIG is not None
    return _evaluate(_WORKER_CANDLES, _WORKER_NAME, params, _WORKER_CONFIG, _WORKER_OBJECTIVE)


def optimize_strategy(
    candles: list[Candle],
    strategy_name: str,
    grid: Mapping[str, Iterable[object]] | None = None,
    config: BacktestConfig | None = None,
    objective: str = "sharpe",
    workers: int | None = None,
) -> list[dict[str, object]]:
    """Evaluate a parameter grid with spawn-safe multiprocessing when requested."""
    if not candles:
        raise ValueError("candles must not be empty")
    config = config or BacktestConfig()
    combinations = parameter_combinations(grid)
    if not combinations:
        return []
    if workers is None:
        workers = min(mp.cpu_count() or 1, len(combinations))
    if workers <= 1 or len(combinations) == 1:
        results = [_evaluate(candles, strategy_name, params, config, objective) for params in combinations]
    else:
        workers = min(workers, len(combinations))
        context = mp.get_context("spawn")
        with context.Pool(
            processes=workers,
            initializer=_init_worker,
            initargs=(candles, strategy_name, config, objective),
        ) as pool:
            results = list(pool.map(_evaluate_worker, combinations))
    return sorted(results, key=lambda item: float(item["score"]), reverse=True)
