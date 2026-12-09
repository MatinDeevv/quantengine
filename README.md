# QuantEngine

QuantEngine is a deterministic quantitative research engine implemented with Python's standard library only.

Commands:

    python3 -m quantengine generate --database market.sqlite --count 100000
    python3 -m quantengine backtest --database market.sqlite --strategy momentum --output result.json --dashboard dashboard.html
    python3 -m quantengine optimize --database market.sqlite --strategy breakout --workers 4
    python3 -m quantengine walk-forward --database market.sqlite --strategy momentum --train-size 50000 --test-size 10000
    python3 -m quantengine benchmark --count 100000
    python3 -m unittest discover -s tests -v

Signals are generated after a candle closes and filled at the following candle's open. Stops and take-profits are checked against the current bar after pending orders; if both levels occur in one bar, the stop is conservatively selected. Walk-forward folds use expanding training data and strictly later test data.
