# Contributing

1. Open an issue describing the research or data-contract change.
2. Do not commit licensed/raw market data or credentials.
3. Keep reusable calculations in `src/mstrbtc`; notebooks should orchestrate and explain.
4. Add tests for time alignment, point-in-time availability, and methodology versions.
5. Run `ruff check .`, `mypy src`, `pytest`, and the notebook smoke runner before submitting.

Results must remain descriptive/inferential. Trading signals, P&L backtests, and investment
recommendations are outside this repository's scope.

