from __future__ import annotations

from collections.abc import Iterable, Iterator
import math
import random
import sqlite3
from typing import Any

from .models import Candle


DEFAULT_START = 1_609_459_200
DEFAULT_INTERVAL = 86_400


def generate_candles(
    count: int = 100_000,
    seed: int = 7,
    start: int = DEFAULT_START,
    interval_seconds: int = DEFAULT_INTERVAL,
) -> Iterator[Candle]:
    """Yield deterministic OHLCV candles with several synthetic regimes."""
    if count < 0:
        raise ValueError("count must be non-negative")
    if interval_seconds <= 0:
        raise ValueError("interval_seconds must be positive")
    rng = random.Random(seed)
    previous_close = 100.0
    for index in range(count):
        regime = 0.00018 * math.sin(index / 170.0) + 0.00010 * math.sin(index / 43.0)
        shock = rng.gauss(0.0, 0.006 + 0.002 * (1.0 + math.sin(index / 97.0)))
        open_price = previous_close * math.exp(rng.gauss(0.0, 0.0015))
        close_price = max(0.01, open_price * math.exp(regime + shock))
        spread = abs(rng.gauss(0.0025, 0.001)) + 0.0002
        high = max(open_price, close_price) * (1.0 + spread)
        low = min(open_price, close_price) * max(0.01, 1.0 - spread * (0.8 + rng.random() * 0.4))
        volume = 1_000_000.0 * (1.0 + 0.35 * rng.random() + 0.25 * abs(shock) / 0.01)
        yield Candle(
            timestamp=start + index * interval_seconds,
            open=open_price,
            high=high,
            low=low,
            close=close_price,
            volume=volume,
        )
        previous_close = close_price


class SQLiteMarketData:
    """SQLite-backed OHLCV store with parameterized range queries."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.connection = sqlite3.connect(path)
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.initialize()

    def initialize(self) -> None:
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS candles (
                timestamp INTEGER PRIMARY KEY,
                open REAL NOT NULL CHECK(open > 0),
                high REAL NOT NULL CHECK(high > 0),
                low REAL NOT NULL CHECK(low > 0),
                close REAL NOT NULL CHECK(close > 0),
                volume REAL NOT NULL CHECK(volume >= 0),
                CHECK(high >= open AND high >= close),
                CHECK(low <= open AND low <= close)
            );
            CREATE INDEX IF NOT EXISTS idx_candles_timestamp ON candles(timestamp);
            """
        )
        self.connection.commit()

    def write(self, candles: Iterable[Candle]) -> int:
        rows = ((c.timestamp, c.open, c.high, c.low, c.close, c.volume) for c in candles)
        with self.connection:
            self.connection.executemany(
                """
                INSERT OR REPLACE INTO candles(timestamp, open, high, low, close, volume)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return self.count()

    def read(
        self,
        start: int | None = None,
        end: int | None = None,
        limit: int | None = None,
    ) -> Iterator[Candle]:
        query = "SELECT timestamp, open, high, low, close, volume FROM candles"
        clauses: list[str] = []
        args: list[Any] = []
        if start is not None:
            clauses.append("timestamp >= ?")
            args.append(start)
        if end is not None:
            clauses.append("timestamp < ?")
            args.append(end)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY timestamp"
        if limit is not None:
            if limit < 0:
                raise ValueError("limit must be non-negative")
            query += " LIMIT ?"
            args.append(limit)
        cursor = self.connection.execute(query, args)
        for row in cursor:
            yield Candle(*row)

    def count(self) -> int:
        return int(self.connection.execute("SELECT COUNT(*) FROM candles").fetchone()[0])

    def first_last(self) -> tuple[int | None, int | None]:
        row = self.connection.execute("SELECT MIN(timestamp), MAX(timestamp) FROM candles").fetchone()
        return row[0], row[1]

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "SQLiteMarketData":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()
