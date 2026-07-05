# Trading Engine

Honest, walk-forward-validated crypto backtesting engine with a live forward test running.

**Read `progress.md` first, always** — it is the complete project state: seven phases of findings (including rejected ideas — do not re-propose them), pre-registered judgment criteria for the running forward test, hard rules, and an Operations Handoff section with commands and environment details.

Non-negotiables:
- Backtest honesty over flattering results. Every filter/feature touching a test window must be causal and proven causal by test.
- The live daemon's config is FROZEN (see progress.md Phase 7 / Operations Handoff). Do not touch it.
- Never replay or relabel historical/already-used data as new forward evidence, regardless of framing (e.g. a "simulated live environment" fed with old bars). The 2021-2024 and 2024-2026 windows are spent — see progress.md Phase 6 contamination note. Only genuinely new calendar time counts as evidence. Historical replay is fine ONLY as a mechanical/integration test of the pipeline (does the code run, does it log correctly) — never as a source of a performance number.
- Use `.venv/bin/python`; run the three test scripts before landing changes; format with `uvx ruff format`.
- The user prefers short work chunks with clear stopping points (limited plan credits).
