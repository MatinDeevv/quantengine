from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from quantengine.benchmark import run_benchmark
from quantengine.dashboard import render_dashboard
from quantengine.data import SQLiteMarketData, generate_candles
from quantengine.engine import BacktestEngine
from quantengine.metrics import calculate_metrics
from quantengine.models import BacktestConfig, Candle, Signal, Trade
from quantengine.optimizer import optimize_strategy, parameter_combinations
from quantengine.strategies import (
    BreakoutStrategy,
    MeanReversionStrategy,
    MomentumStrategy,
    VolatilityStrategy,
    create_strategy,
)
from quantengine.walkforward import walk_forward_validate


def make_candle(
    index: int,
    close: float,
    open_price: float | None = None,
    high: float | None = None,
    low: float | None = None,
) -> Candle:
    open_price = close if open_price is None else open_price
    high = max(open_price, close) * 1.001 if high is None else high
    low = min(open_price, close) * 0.999 if low is None else low
    return Candle(index * 86_400, open_price, high, low, close, 1_000.0)


class ScheduledStrategy:
    name = "scheduled"

    def __init__(self, schedule: dict[int, Signal]):
        self.schedule = schedule
        self.seen_history_lengths: list[int] = []

    def reset(self) -> None:
        self.seen_history_lengths.clear()

    def on_candle(self, candle: Candle, history, position_side):
        self.seen_history_lengths.append(len(history))
        return self.schedule.get(candle.timestamp, Signal("hold"))


class CandleTests(unittest.TestCase):
    def test_candle_rejects_negative_timestamp(self):
        with self.assertRaises(ValueError):
            Candle(-1, 1, 1, 1, 1, 1)

    def test_candle_rejects_nonpositive_price(self):
        with self.assertRaises(ValueError):
            Candle(1, 0, 1, 1, 1, 1)

    def test_candle_rejects_invalid_high(self):
        with self.assertRaises(ValueError):
            Candle(1, 1, 1, 1, 2, 1)

    def test_candle_rejects_negative_volume(self):
        with self.assertRaises(ValueError):
            Candle(1, 1, 1, 1, 1, -1)

    def test_generator_is_deterministic(self):
        self.assertEqual(list(generate_candles(10, seed=11)), list(generate_candles(10, seed=11)))

    def test_generator_respects_count_and_spacing(self):
        candles = list(generate_candles(4, start=10, interval_seconds=3))
        self.assertEqual([c.timestamp for c in candles], [10, 13, 16, 19])

    def test_generator_rejects_negative_count(self):
        with self.assertRaises(ValueError):
            list(generate_candles(-1))

    def test_generator_produces_valid_ohlcv(self):
        for candle in generate_candles(100, seed=3):
            self.assertLessEqual(candle.low, candle.open)
            self.assertGreaterEqual(candle.high, candle.close)
            self.assertGreater(candle.volume, 0)


class SQLiteTests(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            with SQLiteMarketData(str(Path(directory) / "data.sqlite")) as store:
                candles = list(generate_candles(5))
                self.assertEqual(store.write(candles), 5)
                self.assertEqual(list(store.read()), candles)

    def test_range_is_ordered_and_end_exclusive(self):
        with tempfile.TemporaryDirectory() as directory:
            with SQLiteMarketData(str(Path(directory) / "data.sqlite")) as store:
                candles = list(generate_candles(5, start=100, interval_seconds=10))
                store.write(candles)
                self.assertEqual(list(store.read(start=110, end=130)), candles[1:3])

    def test_limit_and_count(self):
        with tempfile.TemporaryDirectory() as directory:
            with SQLiteMarketData(str(Path(directory) / "data.sqlite")) as store:
                store.write(generate_candles(5))
                self.assertEqual(len(list(store.read(limit=2))), 2)
                self.assertEqual(store.count(), 5)

    def test_first_last_empty(self):
        with tempfile.TemporaryDirectory() as directory:
            with SQLiteMarketData(str(Path(directory) / "data.sqlite")) as store:
                self.assertEqual(store.first_last(), (None, None))

    def test_duplicate_timestamp_replaces(self):
        with tempfile.TemporaryDirectory() as directory:
            with SQLiteMarketData(str(Path(directory) / "data.sqlite")) as store:
                store.write([make_candle(1, 10), make_candle(1, 12)])
                self.assertEqual(store.count(), 1)
                self.assertEqual(next(store.read()).close, 12)

    def test_negative_limit_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with SQLiteMarketData(str(Path(directory) / "data.sqlite")) as store:
                with self.assertRaises(ValueError):
                    list(store.read(limit=-1))


class SignalAndStrategyTests(unittest.TestCase):
    def test_signal_rejects_unknown_action(self):
        with self.assertRaises(ValueError):
            Signal("buy")

    def test_signal_rejects_nonpositive_quantity(self):
        with self.assertRaises(ValueError):
            Signal("long", quantity=0)

    def test_signal_rejects_invalid_stop(self):
        with self.assertRaises(ValueError):
            Signal("long", stop_loss=1)

    def test_momentum_warmup(self):
        self.assertEqual(MomentumStrategy(2, 3).on_candle(make_candle(0, 10), [], None).action, "hold")

    def test_momentum_long(self):
        strategy = MomentumStrategy(2, 3)
        history = [make_candle(i, value) for i, value in enumerate((10, 10, 10))]
        self.assertEqual(strategy.on_candle(make_candle(3, 12), history, None).action, "long")

    def test_momentum_short(self):
        strategy = MomentumStrategy(2, 3)
        history = [make_candle(i, value) for i, value in enumerate((12, 12, 12))]
        self.assertEqual(strategy.on_candle(make_candle(3, 10), history, None).action, "short")

    def test_mean_reversion_long(self):
        strategy = MeanReversionStrategy(4, 1.0, 0.2)
        history = [make_candle(i, value) for i, value in enumerate((10, 10, 10, 10))]
        self.assertEqual(strategy.on_candle(make_candle(4, 8), history, None).action, "long")

    def test_mean_reversion_short(self):
        strategy = MeanReversionStrategy(4, 1.0, 0.2)
        history = [make_candle(i, value) for i, value in enumerate((10, 10, 10, 10))]
        self.assertEqual(strategy.on_candle(make_candle(4, 12), history, None).action, "short")

    def test_mean_reversion_zero_variance_holds(self):
        strategy = MeanReversionStrategy(3)
        history = [make_candle(i, 10) for i in range(3)]
        self.assertEqual(strategy.on_candle(make_candle(3, 10), history, None).action, "hold")

    def test_breakout_long_uses_previous_bars(self):
        strategy = BreakoutStrategy(3)
        history = [make_candle(i, value, high=value + 0.5, low=value - 0.5) for i, value in enumerate((10, 11, 12))]
        self.assertEqual(strategy.on_candle(make_candle(3, 13), history, None).action, "long")

    def test_breakout_short_uses_previous_bars(self):
        strategy = BreakoutStrategy(3)
        history = [make_candle(i, value, high=value + 0.5, low=value - 0.5) for i, value in enumerate((12, 11, 10))]
        self.assertEqual(strategy.on_candle(make_candle(3, 8), history, None).action, "short")

    def test_volatility_long(self):
        strategy = VolatilityStrategy(3, 1.2)
        history = [make_candle(i, value) for i, value in enumerate((10, 10.1, 10.0))]
        self.assertEqual(strategy.on_candle(make_candle(3, 11), history, None).action, "long")

    def test_volatility_short(self):
        strategy = VolatilityStrategy(3, 1.2)
        history = [make_candle(i, value) for i, value in enumerate((10, 9.9, 10.0))]
        self.assertEqual(strategy.on_candle(make_candle(3, 9), history, None).action, "short")

    def test_strategy_factory_alias(self):
        self.assertIsInstance(create_strategy("mean_reversion"), MeanReversionStrategy)

    def test_strategy_factory_rejects_unknown(self):
        with self.assertRaises(ValueError):
            create_strategy("unknown")

    def test_strategy_parameter_validation(self):
        with self.assertRaises(ValueError):
            MomentumStrategy(5, 5)


class EngineTests(unittest.TestCase):
    def test_config_rejects_invalid_commission(self):
        with self.assertRaises(ValueError):
            BacktestConfig(commission_rate=-1)

    def test_config_rejects_invalid_position_fraction(self):
        with self.assertRaises(ValueError):
            BacktestConfig(position_fraction=0)

    def test_empty_backtest(self):
        result = BacktestEngine().run([], ScheduledStrategy({}))
        self.assertEqual(result.final_cash, 100_000)
        self.assertEqual(result.trades, [])

    def test_signal_fills_on_next_open(self):
        candles = [make_candle(0, 100), make_candle(1, 110, open_price=120), make_candle(2, 110)]
        strategy = ScheduledStrategy({candles[0].timestamp: Signal("long"), candles[1].timestamp: Signal("exit")})
        result = BacktestEngine(BacktestConfig(commission_rate=0, spread_bps=0, slippage_bps=0, position_fraction=1)).run(candles, strategy)
        self.assertEqual(len(result.trades), 1)
        self.assertEqual(result.trades[0].entry_price, 120)

    def test_history_has_no_current_or_future_candle(self):
        candles = list(generate_candles(5))
        strategy = ScheduledStrategy({})
        BacktestEngine().run(candles, strategy)
        self.assertEqual(strategy.seen_history_lengths, [0, 1, 2, 3, 4])

    def test_long_trade_profit(self):
        candles = [make_candle(0, 100), make_candle(1, 110, open_price=100), make_candle(2, 110)]
        result = BacktestEngine(BacktestConfig(commission_rate=0, spread_bps=0, slippage_bps=0, position_fraction=1)).run(candles, ScheduledStrategy({candles[0].timestamp: Signal("long")}))
        self.assertGreater(result.final_cash, result.initial_cash)

    def test_short_trade_profit(self):
        candles = [make_candle(0, 100), make_candle(1, 90, open_price=100), make_candle(2, 90)]
        result = BacktestEngine(BacktestConfig(commission_rate=0, spread_bps=0, slippage_bps=0, position_fraction=1)).run(candles, ScheduledStrategy({candles[0].timestamp: Signal("short")}))
        self.assertGreater(result.final_cash, result.initial_cash)

    def test_stop_loss_closes_trade(self):
        candles = [make_candle(0, 100), make_candle(1, 100, low=90), make_candle(2, 100)]
        config = BacktestConfig(commission_rate=0, spread_bps=0, slippage_bps=0, position_fraction=1, default_stop_loss=.05)
        result = BacktestEngine(config).run(candles, ScheduledStrategy({candles[0].timestamp: Signal("long")}))
        self.assertEqual(result.trades[0].exit_reason, "stop-loss")

    def test_take_profit_closes_trade(self):
        candles = [make_candle(0, 100), make_candle(1, 100, high=110), make_candle(2, 100)]
        config = BacktestConfig(commission_rate=0, spread_bps=0, slippage_bps=0, position_fraction=1, default_take_profit=.05)
        result = BacktestEngine(config).run(candles, ScheduledStrategy({candles[0].timestamp: Signal("long")}))
        self.assertEqual(result.trades[0].exit_reason, "take-profit")

    def test_stop_wins_when_both_levels_hit(self):
        candles = [make_candle(0, 100), make_candle(1, 100, high=120, low=80), make_candle(2, 100)]
        config = BacktestConfig(commission_rate=0, spread_bps=0, slippage_bps=0, position_fraction=1, default_stop_loss=.05, default_take_profit=.05)
        result = BacktestEngine(config).run(candles, ScheduledStrategy({candles[0].timestamp: Signal("long")}))
        self.assertEqual(result.trades[0].exit_reason, "stop-loss")

    def test_commission_reduces_profit(self):
        candles = [make_candle(0, 100), make_candle(1, 110), make_candle(2, 110)]
        free = BacktestEngine(BacktestConfig(commission_rate=0, spread_bps=0, slippage_bps=0, position_fraction=1)).run(candles, ScheduledStrategy({candles[0].timestamp: Signal("long")}))
        charged = BacktestEngine(BacktestConfig(commission_rate=.01, spread_bps=0, slippage_bps=0, position_fraction=1)).run(candles, ScheduledStrategy({candles[0].timestamp: Signal("long")}))
        self.assertGreater(free.final_cash, charged.final_cash)

    def test_spread_and_slippage_reduce_profit(self):
        candles = [make_candle(0, 100), make_candle(1, 110), make_candle(2, 110)]
        free = BacktestEngine(BacktestConfig(commission_rate=0, spread_bps=0, slippage_bps=0, position_fraction=1)).run(candles, ScheduledStrategy({candles[0].timestamp: Signal("long")}))
        costly = BacktestEngine(BacktestConfig(commission_rate=0, spread_bps=100, slippage_bps=100, position_fraction=1)).run(candles, ScheduledStrategy({candles[0].timestamp: Signal("long")}))
        self.assertGreater(free.final_cash, costly.final_cash)

    def test_fixed_quantity_sizes_position(self):
        candles = [make_candle(0, 100), make_candle(1, 110), make_candle(2, 110)]
        config = BacktestConfig(commission_rate=0, spread_bps=0, slippage_bps=0, fixed_quantity=2)
        result = BacktestEngine(config).run(candles, ScheduledStrategy({candles[0].timestamp: Signal("long")}))
        self.assertEqual(result.trades[0].quantity, 2)

    def test_signal_quantity_overrides_config(self):
        candles = [make_candle(0, 100), make_candle(1, 110), make_candle(2, 110)]
        config = BacktestConfig(commission_rate=0, spread_bps=0, slippage_bps=0, fixed_quantity=2)
        result = BacktestEngine(config).run(candles, ScheduledStrategy({candles[0].timestamp: Signal("long", quantity=3)}))
        self.assertEqual(result.trades[0].quantity, 3)

    def test_end_of_data_liquidates(self):
        candles = [make_candle(0, 100), make_candle(1, 110)]
        config = BacktestConfig(commission_rate=0, spread_bps=0, slippage_bps=0, position_fraction=1)
        result = BacktestEngine(config).run(candles, ScheduledStrategy({candles[0].timestamp: Signal("long")}))
        self.assertEqual(result.trades[0].exit_reason, "end-of-data")

    def test_short_can_be_disabled(self):
        candles = [make_candle(0, 100), make_candle(1, 90), make_candle(2, 90)]
        result = BacktestEngine(BacktestConfig(allow_short=False)).run(candles, ScheduledStrategy({candles[0].timestamp: Signal("short")}))
        self.assertEqual(result.trades, [])

    def test_reversal_closes_and_reopens(self):
        candles = [make_candle(0, 100), make_candle(1, 100), make_candle(2, 100), make_candle(3, 100)]
        strategy = ScheduledStrategy({candles[0].timestamp: Signal("long"), candles[1].timestamp: Signal("short")})
        result = BacktestEngine(BacktestConfig(commission_rate=0, spread_bps=0, slippage_bps=0)).run(candles, strategy)
        self.assertEqual(len(result.trades), 2)
        self.assertEqual(result.trades[0].exit_reason, "reversal")


class MetricsOptimizationTests(unittest.TestCase):
    def test_metrics_no_trades_are_finite(self):
        metrics = calculate_metrics(100, [(0, 100), (1, 100)], [])
        self.assertTrue(all(abs(value) < 1e9 for value in metrics.values()))

    def test_metrics_total_return(self):
        self.assertAlmostEqual(calculate_metrics(100, [(0, 100), (1, 110)], [])["total_return"], .1)

    def test_metrics_drawdown(self):
        metrics = calculate_metrics(100, [(0, 100), (1, 120), (2, 90)], [])
        self.assertAlmostEqual(metrics["max_drawdown"], .25)

    def test_metrics_trade_ratios(self):
        trades = [
            Trade("long", 1, 0, 1, 10, 12, 2, 0, 2, "x"),
            Trade("long", 1, 2, 3, 10, 9, -1, 0, -1, "x"),
        ]
        metrics = calculate_metrics(100, [(0, 100), (1, 101)], trades)
        self.assertEqual(metrics["profit_factor"], 2)
        self.assertEqual(metrics["win_rate"], .5)
        self.assertEqual(metrics["expectancy"], .5)

    def test_parameter_grid_cartesian_product(self):
        self.assertEqual(len(parameter_combinations({"a": [1, 2], "b": [3, 4]})), 4)

    def test_parameter_grid_empty(self):
        self.assertEqual(parameter_combinations({"a": []}), [])

    def test_optimizer_returns_sorted_results(self):
        candles = list(generate_candles(120, seed=4))
        results = optimize_strategy(candles, "breakout", {"lookback": [5, 10]}, workers=1)
        self.assertEqual(len(results), 2)
        self.assertGreaterEqual(results[0]["score"], results[1]["score"])

    def test_optimizer_empty_candles_rejected(self):
        with self.assertRaises(ValueError):
            optimize_strategy([], "breakout", {"lookback": [5]}, workers=1)

    def test_optimizer_multiprocessing_path(self):
        candles = list(generate_candles(80, seed=5))
        results = optimize_strategy(candles, "breakout", {"lookback": [5, 10]}, workers=2)
        self.assertEqual(len(results), 2)


class WalkForwardDashboardCliTests(unittest.TestCase):
    def test_walk_forward_has_nonoverlapping_boundaries(self):
        candles = list(generate_candles(80, seed=8))
        result = walk_forward_validate(candles, "breakout", 30, 10, {"lookback": [5, 10]}, workers=1)
        self.assertEqual(len(result["folds"]), 5)
        for fold in result["folds"]:
            self.assertLessEqual(fold["train_end_exclusive"], fold["test_start"])

    def test_walk_forward_uses_future_test_slice(self):
        candles = list(generate_candles(50, seed=9))
        result = walk_forward_validate(candles, "breakout", 20, 10, {"lookback": [5]}, workers=1)
        self.assertEqual(result["folds"][0]["test_start"], candles[20].timestamp)

    def test_walk_forward_aggregate_exists(self):
        result = walk_forward_validate(list(generate_candles(40)), "breakout", 20, 10, {"lookback": [5]}, workers=1)
        self.assertIn("sharpe", result["aggregate"])

    def test_dashboard_is_standalone_and_interactive(self):
        html = render_dashboard({"strategy": "x", "metrics": {"sharpe": 1}, "equity_curve": [[1, 100]], "trades": []})
        self.assertIn("<canvas", html)
        self.assertIn('type="range"', html)
        self.assertNotIn("script src=", html)

    def test_result_serialization(self):
        result = BacktestEngine().run([make_candle(0, 100), make_candle(1, 100)], ScheduledStrategy({}))
        restored = result.from_dict(result.to_dict())
        self.assertEqual(restored.metrics, result.metrics)

    def test_cli_generate_inspect_and_backtest(self):
        with tempfile.TemporaryDirectory() as directory:
            database = str(Path(directory) / "market.sqlite")
            output = str(Path(directory) / "result.json")
            command = [sys.executable, "-m", "quantengine"]
            generated = subprocess.run(command + ["generate", "--database", database, "--count", "12"], capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(generated.stdout)["count"], 12)
            inspected = subprocess.run(command + ["inspect", "--database", database], capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(inspected.stdout)["count"], 12)
            backtested = subprocess.run(command + ["backtest", "--database", database, "--strategy", "breakout", "--output", output], capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(backtested.stdout)["strategy"], "breakout")
            self.assertTrue(Path(output).exists())

    def test_cli_dashboard(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "result.json"
            target = Path(directory) / "dashboard.html"
            source.write_text(json.dumps({"strategy": "x", "metrics": {}, "equity_curve": [], "trades": []}), encoding="utf-8")
            subprocess.run([sys.executable, "-m", "quantengine", "dashboard", "--input", str(source), "--output", str(target)], check=True, capture_output=True, text=True)
            self.assertIn("QuantEngine dashboard", target.read_text(encoding="utf-8"))

    def test_benchmark_reports_speed_and_memory(self):
        result = run_benchmark(100, seed=2)
        self.assertEqual(result["stored_count"], 100)
        self.assertGreaterEqual(result["memory_peak_mb"], 0)
        self.assertIn("momentum", result["strategies"])


if __name__ == "__main__":
    unittest.main()
