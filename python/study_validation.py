"""Out-of-sample historical validation for the 4h alt mean-reversion edge.

The temporal study (study_temporal.py) showed the 2024-2026 universe-level
edge is concentrated in a few periods, but a subset of symbols (SOL, DOGE,
XRP, LINK, LTC, DOT) was positive in 8-13 of 13 segments. Selecting that
subset AFTER seeing the data is a hypothesis, not a result — so this script
tests it on data the hypothesis has never seen: the 2021-2023 half of a
10,000-bar history, fully disjoint from the 2024-2026 discovery window.

Pass criterion (stated before running): the subset's mean OOS return over
the validation window is positive and most symbols individually are.

Run: .venv/bin/python python/study_validation.py
"""

from __future__ import annotations

import statistics
import sys
from datetime import datetime, timezone

from data import fetch_klines
from run import base_params
from strategy import DEFAULTS, PARAM_GRID, generate_signals
from walkforward import walk_forward

# The consistent subset from study_temporal.py + BTC as control.
SYMBOLS = [
    "SOLUSDT",
    "DOGEUSDT",
    "XRPUSDT",
    "LINKUSDT",
    "LTCUSDT",
    "DOTUSDT",
    "BTCUSDT",  # control — expected flat/negative
]
INTERVAL, TOTAL_BARS, BPY = "4h", 10000, 2190
VALIDATION_BARS = 5000  # earliest half: ~2021 -> ~2023


def main():
    # --hmm: gate entries with the causal HMM regime filter (share 0.30,
    # chosen before this run — not tuned on this window).
    use_hmm = "--hmm" in sys.argv
    if use_hmm:
        print("  [regime-gated: HMM filter, min_regime_share=0.30]")

    results = {}
    for sym in SYMBOLS:
        data = fetch_klines(sym, INTERVAL, TOTAL_BARS, market_type="futures")
        n = len(data["close"])
        if n < TOTAL_BARS * 0.9:
            print(f"  {sym}: only {n} bars of history — skipping")
            continue

        # Earliest VALIDATION_BARS bars only — disjoint from 2024-2026.
        val = {
            k: v[:VALIDATION_BARS]
            for k, v in data.items()
            if isinstance(v, list) and len(v) == n
        }
        start = datetime.fromtimestamp(val["time"][0], tz=timezone.utc)
        end = datetime.fromtimestamp(val["time"][-1], tz=timezone.utc)

        p = base_params(1.0, DEFAULTS)
        segs = walk_forward(
            val,
            p,
            generate_signals_fn=generate_signals,
            param_grid=PARAM_GRID,
            bars_per_year=BPY,
            use_hmm=use_hmm,
            min_regime_share=0.30,
        )
        comp = 1.0
        for s in segs:
            comp *= 1 + s["metrics"]["return_pct"] / 100
        rets = [s["metrics"]["return_pct"] for s in segs]
        pos = sum(1 for r in rets if r > 0)
        results[sym] = (comp - 1) * 100
        print(
            f"  {sym:>9} [{start:%Y-%m} .. {end:%Y-%m}]: "
            f"OOS {(comp - 1) * 100:+.1f}%  "
            f"segments {pos}/{len(segs)} positive  "
            f"trades {sum(s['metrics']['trades'] for s in segs)}"
        )

    subset = [v for k, v in results.items() if k != "BTCUSDT"]
    if subset:
        print(
            f"\n  Subset mean (ex-BTC) on the UNSEEN 2021-2023 window: "
            f"{statistics.mean(subset):+.2f}%  "
            f"({sum(1 for v in subset if v > 0)}/{len(subset)} symbols positive)"
        )


if __name__ == "__main__":
    main()
