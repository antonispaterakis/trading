# Trading Engine

Honest, walk-forward-validated crypto backtesting engine with a live forward test running.

**Read `progress.md` first, always** — it is the complete project state: seven phases of findings (including rejected ideas — do not re-propose them), pre-registered judgment criteria for the running forward test, hard rules, and an Operations Handoff section with commands and environment details.

Non-negotiables:
- Backtest honesty over flattering results. Every filter/feature touching a test window must be causal and proven causal by test.
- The live daemon's config is FROZEN (see progress.md Phase 7 / Operations Handoff). Do not touch it.
- Use `.venv/bin/python`; run the three test scripts before landing changes; format with `uvx ruff format`.
- The user prefers short work chunks with clear stopping points (limited plan credits).
