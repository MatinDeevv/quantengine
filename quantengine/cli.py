from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .benchmark import run_benchmark
from .dashboard import write_dashboard
from .data import SQLiteMarketData, generate_candles
from .engine import BacktestEngine
from .models import BacktestConfig
from .optimizer import optimize_strategy
from .strategies import create_strategy, default_parameter_grid
from .walkforward import walk_forward_validate


def _load(path: str) -> list:
    with SQLiteMarketData(path) as store:
        return list(store.read())


def _config(args: argparse.Namespace) -> BacktestConfig:
    return BacktestConfig(
        initial_cash=args.initial_cash,
        commission_rate=args.commission_rate,
        spread_bps=args.spread_bps,
        slippage_bps=args.slippage_bps,
        position_fraction=args.position_fraction,
        default_stop_loss=args.stop_loss,
        default_take_profit=args.take_profit,
    )


def _params(value: str | None) -> dict[str, Any]:
    return json.loads(value) if value else {}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="quantengine", description="Deterministic quantitative research engine")
    sub = parser.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("generate", help="generate deterministic candles into SQLite")
    generate.add_argument("--database", required=True)
    generate.add_argument("--count", type=int, default=100_000)
    generate.add_argument("--seed", type=int, default=7)
    inspect = sub.add_parser("inspect", help="inspect a SQLite market database")
    inspect.add_argument("--database", required=True)
    backtest = sub.add_parser("backtest", help="run one strategy")
    backtest.add_argument("--database", required=True)
    backtest.add_argument("--strategy", required=True, choices=("momentum", "mean-reversion", "breakout", "volatility"))
    backtest.add_argument("--params")
    backtest.add_argument("--output")
    backtest.add_argument("--dashboard")
    _add_cost_args(backtest)
    optimize = sub.add_parser("optimize", help="multiprocess parameter optimization")
    optimize.add_argument("--database", required=True)
    optimize.add_argument("--strategy", required=True, choices=("momentum", "mean-reversion", "breakout", "volatility"))
    optimize.add_argument("--grid", help="JSON object mapping parameter names to arrays")
    optimize.add_argument("--workers", type=int)
    optimize.add_argument("--objective", default="sharpe")
    optimize.add_argument("--output")
    _add_cost_args(optimize)
    walk = sub.add_parser("walk-forward", help="strict chronological walk-forward validation")
    walk.add_argument("--database", required=True)
    walk.add_argument("--strategy", required=True, choices=("momentum", "mean-reversion", "breakout", "volatility"))
    walk.add_argument("--train-size", type=int, required=True)
    walk.add_argument("--test-size", type=int, required=True)
    walk.add_argument("--step", type=int)
    walk.add_argument("--grid")
    walk.add_argument("--workers", type=int, default=1)
    walk.add_argument("--output")
    _add_cost_args(walk)
    dashboard = sub.add_parser("dashboard", help="render a standalone HTML dashboard")
    dashboard.add_argument("--input", required=True)
    dashboard.add_argument("--output", required=True)
    benchmark = sub.add_parser("benchmark", help="benchmark generation, storage, speed and memory")
    benchmark.add_argument("--count", type=int, default=100_000)
    benchmark.add_argument("--seed", type=int, default=7)
    return parser


def _add_cost_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--initial-cash", type=float, default=100_000.0)
    parser.add_argument("--commission-rate", type=float, default=0.0005)
    parser.add_argument("--spread-bps", type=float, default=1.0)
    parser.add_argument("--slippage-bps", type=float, default=0.5)
    parser.add_argument("--position-fraction", type=float, default=0.95)
    parser.add_argument("--stop-loss", type=float)
    parser.add_argument("--take-profit", type=float)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "generate":
        with SQLiteMarketData(args.database) as store:
            count = store.write(generate_candles(args.count, args.seed))
        print(json.dumps({"database": args.database, "count": count}))
    elif args.command == "inspect":
        with SQLiteMarketData(args.database) as store:
            first, last = store.first_last()
            print(json.dumps({"database": args.database, "count": store.count(), "first_timestamp": first, "last_timestamp": last}))
    elif args.command == "backtest":
        candles = _load(args.database)
        result = BacktestEngine(_config(args)).run(candles, create_strategy(args.strategy, **_params(args.params)))
        payload = result.to_dict()
        if args.output:
            Path(args.output).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        if args.dashboard:
            write_dashboard(result, args.dashboard)
        print(json.dumps({"strategy": result.strategy, "final_cash": result.final_cash, "metrics": result.metrics}))
    elif args.command == "optimize":
        candles = _load(args.database)
        grid = json.loads(args.grid) if args.grid else default_parameter_grid(args.strategy)
        results = optimize_strategy(candles, args.strategy, grid, _config(args), args.objective, args.workers)
        if args.output:
            Path(args.output).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(json.dumps({"evaluations": len(results), "best": results[0] if results else None}))
    elif args.command == "walk-forward":
        candles = _load(args.database)
        grid = json.loads(args.grid) if args.grid else default_parameter_grid(args.strategy)
        result = walk_forward_validate(candles, args.strategy, args.train_size, args.test_size, grid, _config(args), args.step, args.workers)
        if args.output:
            Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({"folds": len(result["folds"]), "aggregate": result["aggregate"]}))
    elif args.command == "dashboard":
        write_dashboard(json.loads(Path(args.input).read_text(encoding="utf-8")), args.output)
        print(json.dumps({"output": args.output}))
    elif args.command == "benchmark":
        print(json.dumps(run_benchmark(args.count, args.seed), indent=2))
    return 0
