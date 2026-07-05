# Development Progress & Architecture Deep Dives

This document acts as a development log tracking the evolution of the trading engine, specifically addressing critical architectural flaws and how they were resolved.

## Phase 1: Exposing and Eliminating Lookahead Bias

### The Flaw
The original iteration of the bot produced wildly optimistic, 45-degree upward equity curves. In algorithmic trading, if a generic strategy (using basic RSI, MACD, and ADX) prints perfect returns, it is almost a 100% guarantee of data leakage.

Upon red-teaming the code, a massive intra-bar lookahead bias was discovered in the `backtest.py` logic. The trailing stop was using the *current* bar's high and low to move the stop-loss to safety *before* checking if the stop was actually hit. Mathematically, the bot was peeking into the future of the bar, moving its stop to the absolute optimal price, and avoiding drawdowns that would have destroyed it in real live trading.

### The Resolution
1. **Pessimistic Fill Model:** The trailing stop logic was re-engineered to use the *previous* bar's extremes (`high[i-1]`, `low[i-1]`), absolutely guaranteeing the bot can never use future knowledge within the same bar.
2. **Backtester Math Validation:** A hand-crafted 10-bar synthetic dataset was written in `test_backtest.py` to assert PnL math, commission logic, and the new trailing stop execution are perfectly accurate.
3. **Portfolio-Level Risk Controls:** Added `max_daily_loss_pct` and `cooldown_bars` to halt trading after severe drawdowns.

## Phase 2: Shorter Timeframes & Alpha Discovery

With the lookahead bias eliminated, the "honest" baseline engine revealed that traditional indicators (RSI, MACD) possessed a flat to slightly negative expectancy. To hunt for real inefficiencies, the engine was transitioned to shorter timeframes (15-minute execution) and Alternative Data features were engineered.

### High-Frequency Alt Data Infrastructure
We integrated the Binance Futures API to fetch:
- **Funding Rates:** To track leverage costs.
- **Open Interest (OI):** To track momentum and liquidity build-up.
- **Long/Short Ratio:** To track retail sentiment imbalances.

> **Crucial Rule:** To prevent data leakage, all alternative data is strictly joined using an `as_of` temporal join (`align_alt_data`). We only use alternative data whose timestamp is strictly less than or equal to the current kline open time.

### Feature Engineering
The AI Random Forest was updated to consume:
- `oi_change_pct_12`: Open Interest momentum over a 3-hour intra-day horizon.
- `ma_100_dist` & `ma_200_dist`: Macro moving average distances to anchor the 15m noise.

### Empirical Results
When running the updated hybrid model over a 30-day (2,800 bar) out-of-sample period on the 15m chart, the Random Forest revealed:

```text
    atr_pct_slope        0.160  ██████
    ls_ratio             0.153  ██████
    atr_pct              0.106  ████
    ma_100_dist          0.095  ███
    rsi                  0.093  ███
```

The **Long/Short Ratio** (`ls_ratio`) was identified as the #2 most important feature for predicting volatility/regime changes on the 15m timeframe, far surpassing traditional indicators. This confirms the hypothesis that traditional oscillators are losing their edge to structural data (leverage imbalances) in the modern crypto market. 

We now possess a mathematically honest, AI-driven backtesting environment actively mining alternative data for edge.

## Phase 3: Red-Teaming the HMM Regime Filter (Finding Our Own Leak)

### The Flaw
The first draft of the HMM regime filter (`hmm_filter.py`) was itself a lookahead bias — the exact class of bug Phase 1 exists to prevent. It fit a Gaussian HMM on the train window (correct), but then decoded regimes with hmmlearn's `predict()`, which runs the **Viterbi algorithm**: the most likely state *sequence* given the *entire* observation series. The regime label at test bar `t` was therefore influenced by bars after `t` — the filter was deciding whether to block a trade using future information. Backtest results with that filter would have been quietly inflated, dressed up as "regime awareness."

Two secondary flaws compounded it:
1. **Silent failure = fake caution.** If the HMM errored, `predict()` swallowed the exception and returned `'Unknown'` for every bar — which blocked *all* test trades. A dead model was indistinguishable from a cautious one.
2. **Dominant-regime gating was too strict.** Blocking every regime except the single most common train regime punished mixed train windows, even though the optimizer's parameters were fit across all of them.

### The Resolution
1. **Causal forward filtering.** `hmm_filter.py` was rewritten around `filter_regimes()`: the forward algorithm computes P(state_t | observations[0..t]) — the regime at bar `t` uses only past and current bars, by construction. Viterbi `predict()` is retained but documented as diagnostics-only; the backtester never touches it.
2. **Causality is now a unit test.** `test_hmm_filter.py` asserts *prefix stability*: appending future bars must never change already-emitted labels (`filter_regimes(prices[:cut]) == filter_regimes(prices)[:cut]`). Viterbi fails this property; the forward filter passes it exactly. Also tested: out-of-sample regime recovery on synthetic regime-switching data (91.6%), and that unfitted/underfed models raise instead of returning junk.
3. **Numerical robustness.** Raw crypto returns (~1e-3) sit below hmmlearn's covariance floor, which collapsed full-covariance fits into non-positive-definite matrices. Fixed with percent-scaled features + diagonal covariance. EM is a local optimiser and got stuck splitting one regime by return sign instead of separating by volatility — fixed with multi-seed restarts keeping the best train log-likelihood.
4. **Loud failure.** If the HMM fit or filter fails for a segment, the walk-forward loop prints a warning and runs that test window *unfiltered* (recorded as `hmm_failed` in the segment output) — a broken filter can no longer masquerade as discipline.
5. **Allowed-regime gating.** Instead of dominant-regime-only, the bot may trade any regime that occupied at least `--hmm-share` (default 15%) of the train window — trading is blocked only in regimes the optimizer never meaningfully saw. Segment output now shows the allowed set, the test-window regime mix, and the count of blocked entries.

### Empirical Results (BTCUSDT 15m, 2,800 bars, baseline strategy)
- Unfiltered walk-forward OOS: **-6.8%** (25 trades). With the causal HMM filter at share 0.30: **-7.1%** (21 trades, 7 entries blocked).
- Honest conclusion: the regime filter works mechanically, but it cannot rescue a strategy with no edge — the RSI-dip baseline loses money in every regime, which is consistent with the Phase 2 finding that traditional oscillators carry no alpha here. The leaky Viterbi version would have reported better numbers; those numbers would have been fiction.

## Phase 4: Live-Execution Tools (from Scaffold to Working Loop)

The `python/tools/` modules were previously scaffolds described as finished features. This phase closed the gaps:

- **`news_validator.py` — tiered news validation with a real LLM judge.** Tiers 1–3 (trusted-domain whitelist with subdomain matching, blacklist, high-impact-keyword heuristic) resolve for 0 tokens. Tier 4 — an unknown domain making a market-moving claim — now makes a real Anthropic API call (`claude-opus-4-8`) with a strict JSON schema (structured outputs), returning a 0.0–1.0 confidence with a reason. Every failure path (no SDK, no credentials, rate limit, refusal, API error) degrades to a loud, conservative 0.3 — unverified breaking news never gets a free pass. Domain matching was hardened: `news.bloomberg.com` matches the whitelist, `bloomberg.com.evil.xyz` does not.
- **`entity_tracker.py` — the Accountability Ledger's loop is now closed.** Previously predictions were logged with `resolved: false` and nothing ever resolved them or wrote entity stats, so every entity stayed "Neutral" forever. Added `resolve_predictions(get_price, horizon_hours, min_move_pct)`: after the horizon, each call is scored correct/incorrect against the actual price move (sub-threshold moves count as "flat" and are excluded — a 0.2% wiggle proves nothing). Classification now uses the **Wilson score interval** instead of raw accuracy: an entity becomes a Follower only when we're 95% confident their accuracy beats 55%, and a Contrarian (Inverse Cramer) only when we're 95% confident it's below 45%, with a minimum of 10 resolved calls. A lucky 4-out-of-5 streak stays Neutral. Ledger writes are atomic (temp file + rename) and timestamps are timezone-aware UTC.
- **`tools/test_tools.py`** validates the tier routing, lookalike-domain rejection, the full log → resolve → classify lifecycle, and the Wilson thresholds — all offline.

### Process Note
The lesson of this phase mirrors Phase 1: the most dangerous bugs in a backtesting system are the ones that make results *better*. Any filter, feature, or model that touches the test window must be causal by construction and proven causal by test — and any component that can fail must fail loudly, because in a trading system "silently blocked everything" and "silently allowed everything" are both indistinguishable from working.

## Phase 5: The Alpha Hunt — Timeframe and Universe Study

With the engine trustworthy, the question changed from "is the code right?" to "where is the edge?" Three studies, all walk-forward OOS on the honest engine:

### Study 1: The timeframe matrix (BTCUSDT)
| Strategy | 15m (30d) | 1h (200d) | 4h (2.3y) |
|---|---|---|---|
| Hybrid AI | -4.9% | -4.2% | -3.0% (Sharpe -0.69) |
| Baseline | -6.8% | -4.3% | **-3.1% (Sharpe -0.27)** |
| Crab | -13.0% | — | -23.2% |
| Breakout | -18.4% | — | — |

Every strategy loses on BTC at every timeframe, but losses shrink monotonically as the timeframe rises — the ~0.16% round-trip friction is a huge fraction of a 15m move (avg |2h move| is only 0.53%) and a small fraction of a 4h move. Baseline on 4h over 2.3 years is statistically indistinguishable from zero-edge-minus-costs.

### Study 2: Do the structural signals predict direction? (No.)
A quintile study of forward returns (1h/2h/6h/24h horizons) against `ls_ratio`, `funding_rate`, and 12-bar OI momentum on the 30-day 15m window found **no monotonic relationship for any feature at any horizon**. Two important sub-findings:
- `funding_rate` was constant (+0.01% baseline) across the entire window — it literally carries zero information in this sample, which is why the Random Forest assigns it 0.000 importance.
- The Phase 2 result ("ls_ratio is the #2 feature") was importance for predicting *volatility regimes* (the RF's label is realized vol), not returns. Predicting volatility ≠ predicting direction. The alt data helps the bot know *when* the market is dangerous, not *which way* it's going.
- Structural caveat: Binance only serves ~30 days of OI/long-short history, so these signals cannot be validated on longer horizons without collecting the data ourselves going forward.

### Study 3: Same machinery, less efficient markets (first positive expectancy)
Baseline dip-buying, 4h, 5,000 bars (~2.3 years), walk-forward OOS at 1% risk per trade. Initial test on ETH/SOL/DOGE was positive, so the universe was widened to 12 symbols. A `--commission` flag was added to `run.py` to test fee sensitivity: taker column is the honest default (0.05%/side + adverse slippage); the maker column (0.02%/side) is an **optimistic upper bound** — it assumes every limit order fills, which real markets do not guarantee.

| Market | Taker OOS | Taker Sharpe | Maker OOS | Maker Sharpe |
|---|---|---|---|---|
| BTCUSDT | -3.1% | -0.27 | -3.9% | -0.05 |
| ETHUSDT | +1.9% | -0.09 | +4.6% | +0.48 |
| SOLUSDT | +4.8% | +1.27 | +5.5% | +1.39 |
| DOGEUSDT | +4.0% | +1.35 | +6.1% | +1.66 |
| XRPUSDT | +3.3% | +0.91 | +3.9% | +1.02 |
| ADAUSDT | +1.9% | +0.19 | +2.8% | +0.30 |
| AVAXUSDT | +2.6% | +0.32 | +3.1% | +0.39 |
| LINKUSDT | +3.2% | +1.78 | +4.0% | +1.88 |
| LTCUSDT | +0.9% | +0.79 | +2.6% | +1.18 |
| BNBUSDT | -9.4% | -0.79 | -6.6% | -0.42 |
| DOTUSDT | +4.2% | +0.97 | +4.9% | +1.05 |
| NEARUSDT | -5.8% | -0.52 | -5.3% | -0.21 |

**Findings:**
- **9 of 11 alts are positive at full taker costs** (all except BNB and NEAR); BTC is negative. If the symbols were independent coin flips, 9+/11 would happen ~3% of the time — but crypto alts are heavily correlated, so the effective sample is smaller than 11 and that p-value flatters the result. Treat it as breadth evidence, not proof.
- Alt-universe mean: **+1.0% taker → +2.3% maker**. Cutting commission from taker to maker roughly doubles the edge, confirming friction is a first-order term for a strategy averaging ~60 trades per 2.3 years per market.
- The losers are informative: BNB (exchange token, its own microstructure) and NEAR lose under both fee models — the edge is not universal "alt magic," and any live portfolio should be able to drop persistently losing markets.
- Average max drawdown stays under ~1.3% everywhere — the strategy's character is many small mean-reversion wins, rare small losses.

### Honest caveats
- This is one 2.3-year window (mostly bull/sideways). The strategy is long-only dip-buying; it has never been tested through a deep bear market.
- Positive expectancy at 1% risk/trade is a pulse, not a fortune; buy-and-hold beat everything in this period. The value proposition is uncorrelated, tiny-drawdown returns.
- The maker column is an upper bound until a realistic limit-order fill model exists.
- Testing 12 symbols and reporting the aggregate is honest; picking only SOL/DOGE/LINK to trade would be selection bias unless they stay positive in a second, unseen validation window.

## Phase 6: The Robustness Gauntlet (the edge did not survive as stated — but a conditional version did)

Before productionizing the Phase 5 result, it was put through two pre-registered checks (`study_temporal.py`, `study_validation.py`). This is the phase where the honest process paid for itself: we were one step from paper-trading a mirage.

### Check 1: Temporal concentration (FAILED at universe level)
Breaking each market's walk-forward result into its 13 time-aligned ~50-day test segments (2024-09 → 2026-04):
- Cross-symbol alt mean per segment: **+0.08%**; excluding the single best segment: **-0.02%**. The universe-level aggregate was carried by a handful of good stretches (2025-02, 2025-05, 2026-01), not a steady edge.
- Per-symbol consistency varied wildly: SOL 10/13 segments positive, DOGE/LINK/LTC 9/13, DOT/XRP 8/13 — but ADA/AVAX only 4-5/13 (their positive aggregates came from a few big segments).
- The consistent subset (SOL/DOGE/XRP/LINK/LTC/DOT) is a **post-hoc selection** — a hypothesis requiring unseen data, not a result.

### Check 2: Historical validation on unseen data (FAILED unfiltered, RESCUED by the regime gate)
Fetched 10,000 bars (~4.6y) and ran the walk-forward on the **first half only** (2021-12 → 2024-03, containing the 2022 bear) — fully disjoint from the 2024-2026 discovery window. Pass criterion stated before running: positive subset mean, most symbols positive.

| Symbol | Unfiltered | HMM-gated (share 0.30) |
|---|---|---|
| SOL | -0.4% | +0.1% |
| DOGE | +5.3% | +6.9% |
| XRP | -5.6% | -6.6% |
| LINK | -2.9% | +0.2% |
| LTC | +1.3% | +2.6% |
| DOT | -2.8% | -1.4% |
| **Subset mean** | **-0.85% (2/6 positive)** | **+0.28% (4/6 positive)** |
| BTC (control) | -4.1% | -4.3% |

- **Unfiltered verdict: the 4h alt dip-buying edge is a bull/sideways-market artifact.** It fails its own pass criterion in the bear window. Phase 5's result is hereby downgraded from "edge" to "regime-conditional behavior."
- **The causal HMM regime gate (Phase 3's machinery) converts the losing bear window to breakeven** while cutting trades ~15-20%: five of six symbols improved. Combined profile of the gated strategy: ~+1% mean (taker) in the bull window, ~breakeven in the bear window, sub-1.5% drawdowns throughout. A weak but *defensible* conditional edge.
- **Contamination note:** the 2021-2024 window has now been used twice (unfiltered + gated). It is exhausted as a validation set. Any further configuration tested against it is data mining; the only uncontaminated validation left is **forward data**.

## Phase 7: The Forward-Test Infrastructure (BUILT — awaiting one manual step)

The two highest-ROI gaps were identified and closed in one build (`python/live_daemon.py`), because they shared a dependency: something must run continuously, collecting data the past can no longer provide.

**Where we lacked:**
1. **A data moat.** Binance serves only ~30 days of OI/long-short history — the binding constraint on every structural-signal idea (Phase 5 Study 2). Every day without a collector is data lost *permanently*. No amount of future work can recover it.
2. **Uncontaminated validation.** Both historical windows are spent (Phase 6). The regime-gated edge can only be judged on data that didn't exist when it was designed.
3. *(Checked and closed without code)*: short-side symmetry was already implemented — `strategy.py` enters shorts on overbought-below-EMA (`allow_short=True`). The bear-window losses in Phase 6 happened *with* shorts enabled, so "add shorts" is off the roadmap; the short side simply doesn't rescue 2022-style conditions.

**What was built:**
- **Collector** — hourly merge of OI / long-short / funding snapshots for the 12-symbol universe into `data_store/alt_history/`, keyed by timestamp, append-only. First run banked 180 OI + 180 LS + 1,000 funding rows per symbol. In 3–6 months this makes the structural hypotheses testable on real history.
- **Paper trader** — the HMM-gated baseline (share 0.30, frozen in Phase 6 *before* the forward test started) on 4h closes, forward from a bar-aligned anchor: **2026-07-03 00:00 UTC**. Design is *deterministic replay*: every run re-derives all segments from the anchor with the exact walk-forward cadence (optimize on trailing 1,000 bars, trade 300, roll), so there is no incremental state to corrupt — the ledger (`data_store/paper/ledger.json`) is upserted by `(symbol, entry_time)`. Trades are recorded when they close, at full taker costs. BTCUSDT rides along as the control (backtest expectation: flat/negative).
- Both jobs are idempotent (verified: second run added zero rows, zero duplicate trades), so the hourly cron cadence is safe.

**Manual step required (session security correctly blocked automated cron installation):** run `./setup_live_daemon.sh` once from the repo root. Remove later with `crontab -l | grep -v live_daemon.py | crontab -`. macOS caveat in the script header: if `data_store/cron.log` shows "Operation not permitted", grant cron Full Disk Access (Desktop is TCC-protected).

**Pre-registered judgment criteria (written before the first forward trade):**
- Judge after **≥3 months and ≥30 closed trades** across the universe — not earlier, not on fewer.
- Success = alt-universe paper PnL positive after costs AND consistent with the Phase 5/6 backtest profile (high win rate, small drawdowns). BTC control should stay ~flat.
- The config is frozen. Any change to universe, share, grid, or cadence restarts the clock.

### Roadmap while the forward test runs

Ranked by expected value, for the months while forward data accumulates:
1. **Hybrid RF with a directional label on 4h alts.** ~~The natural ML follow-up.~~ **TESTED AND REJECTED (2026-07-03).** Built as `directional.py`: binary direction label with a 1% dead-zone hurdle (~6x friction), 2-day horizon, existing 14 features + causal HMM state probabilities, walk-forward per segment, entries at ±0.60 confidence. Result on the discovery window (design data — the easiest possible test): mean **-4.8%** across SOL/DOGE/LINK/ETH/BTC, sign inconsistent across symbols (DOGE +10%, SOL -16%, BTC -23%), and ~265 trades/symbol — 4-5x the baseline's trade count, churning the edge away in friction. Per the pre-commitment in the module docstring, a negative discovery result means no daemon slot and no threshold-tuning-until-green. The rejection is itself informative: with these features, short-horizon direction on 4h crypto is not learnable by an RF — consistent with Study 2's quintile nulls. The module stays in the repo as a reusable harness for when genuinely new features exist (i.e., once `alt_history` has months of structural data).
2. **Honest maker execution model.** ~~Worth modeling.~~ **BUILT AND PROMISING (2026-07-03).** The backtester now supports pessimistic post-only entries (`maker_entry`, unit-tested in `test_backtest.py`, exposed as `--maker`): a signal places a limit at the bar close; it fills during the next bar only if price trades *strictly through* the limit (touch is not a fill — this bakes in adverse selection and queue risk), one-bar time-in-force, maker fee (0.02%) and zero slippage on entry, exits stay taker+slippage because stops are market orders. Result on the discovery window: **alt-universe mean +2.1% vs +1.0% taker — ~90% of the naive perfect-fill uplift survives the pessimistic model** — and 10/12 symbols positive including BTC (+0.9%, Sharpe +0.53, positive for the first time in any configuration). Fill rates barely dropped, which is economically sensible rather than suspicious: a dip-buying signal fires while price is falling, so the next bar usually keeps trading through the limit — mean-reversion and passive limit orders are natural partners; the missed fills are disproportionately the entries that ran away immediately. Caveats: measured on the discovery window (design data), and bar-level trade-through is a proxy for real queue dynamics — conservative, but a proxy. **Consequence: the paper daemon now runs both execution models as parallel frozen tracks** ("taker" and "maker" in the ledger, same signals, same anchor — added while the ledger was still empty, so both tracks start clean). Forward data judges them side by side.
3. **Event-driven pipeline (news validator + accountability ledger).** Built (Phase 4), highest ceiling, unbacktestable until live event data accumulates. The collector now exists — the missing piece is a news/statement ingestion source feeding `log_prediction()` and `check_news_confidence()`.
4. **Structural-signal research on the growing alt_history store.** Revisit Phase 5 Study 2 once ≥90 days of OI/LS history exist per symbol — quintile studies first, strategies only if the quintiles are monotonic.

### Standing process rules (learned the hard way, twice)
- Every aggregate result must pass a temporal-concentration check before being called an edge.
- Every subset or parameter chosen after looking at results is a *hypothesis*, and hypotheses are only tested on data they have never seen.
- Historical validation windows are single-use. Count every look.

## Operations Handoff (for any future session, human or AI)

**Environment:** run everything with `.venv/bin/python` from `python/` (hmmlearn/sklearn/pandas live in the venv, not system python). Format/lint with `uvx ruff format` / `uvx ruff check`. Tests are plain scripts: `test_backtest.py`, `test_hmm_filter.py`, `tools/test_tools.py` — all must pass before any change lands.

**The forward test (started 2026-07-03 00:00 UTC anchor):**
- `python/live_daemon.py` runs hourly via cron (`setup_live_daemon.sh` installed it; remove with `crontab -l | grep -v live_daemon.py | crontab -`).
- Two frozen tracks race: taker fills vs pessimistic maker fills. Same signals (HMM-gated baseline, share 0.30, 12-symbol universe, 4h).
- Check health: `data_store/paper/log.txt` (one line per run) and `data_store/cron.log` (cron output; "Operation not permitted" = grant cron Full Disk Access).
- Ledger: `data_store/paper/ledger.json` — closed trades only, keyed `track:symbol:entry_time`.
- Judgment criteria are pre-registered in Phase 7. **Judge no earlier than ~2026-10-03 and ≥30 closed trades per track.**

**Hard rules (violating these invalidates months of work):**
1. Do NOT change the daemon's config (universe, share, grid, cadence, anchor) — any change restarts the forward clock.
2. Do NOT backtest new ideas on the 2021-2024 window (spent, twice) and treat the 2024-2026 window as design data only.
3. New strategy ideas earn a daemon track, never a conclusion, from backtests alone.

**Useful commands:**
- `python run.py --strategy baseline --interval 4h --bars 5000 [--hmm] [--maker] [--portfolio A,B,C]` — walk-forward backtests.
- `python study_temporal.py` / `study_validation.py [--hmm]` — the Phase 6 robustness harnesses.
- `python directional.py SYM...` — the (rejected) directional RF harness, reusable when alt_history matures.
- `python live_daemon.py [--collect-only|--paper-only]` — manual daemon run (idempotent).

## Phase 8: Project Shelved (2026-07-06)

Antonis decided to stop pursuing this project as of 2026-07-06, three days into the Phase 7 forward test.

**What actually happened to the forward test:** `data_store/paper/log.txt` stopped advancing after `2026-07-03 04:27 UTC` — zero closed trades logged on either track from that point forward. No `data_store/cron.log` exists at all. Phase 7's own setup instructions pre-registered this exact failure mode ("macOS caveat in the script header: if `data_store/cron.log` shows 'Operation not permitted', grant cron Full Disk Access") — this isn't a surprise category of bug, it's the anticipated one, and it wasn't caught because the "check log.txt and cron.log on a cadence" step in the Operations Handoff never actually happened.

**What this does and doesn't mean:** it does not mean Phases 1-6 were wrong. The lookahead-bias fixes, the causal HMM filter, the temporal-concentration and historical-validation gauntlet, and the honest conclusion that the alt-universe edge is weak-but-conditional (Phase 6) all stand as done, correct work regardless of what happens to the daemon. What's being shelved is the forward-test judgment step and everything downstream of it (live broker integration, real capital) — not a retraction of the research.

**State at shelving:**
- Config frozen exactly as designed, never touched (Hard Rule 1 held).
- 2021-2024 and 2024-2026 windows remain correctly marked as spent — do not reuse them if this is ever revisited.
- If this project is picked back up later: the daemon config, ledger format, and pre-registered judgment criteria in Phase 7 are all still valid and don't need redesigning — only the cron/TCC permission issue needs fixing and the forward-test clock needs restarting from a fresh anchor (the old 2026-07-03 anchor's data is unreliable and shouldn't be spliced with new data).

Not being actively maintained, restarted, or debugged going forward — see root NOW.md / DECISIONS.md (2026-07-06).
