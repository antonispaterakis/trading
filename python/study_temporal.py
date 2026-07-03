"""Temporal robustness study for the 4h alt mean-reversion edge (Phase 6.1).

An aggregate OOS return can hide an edge that existed for one lucky quarter
and never again. This study breaks every market's walk-forward result into
its individual test segments (~50 days each, time-aligned across symbols)
and asks two questions:

  1. Per symbol: what fraction of segments is positive?
  2. Per period: is the cross-symbol mean positive across *time*, or is all
     the profit concentrated in one window?

Run: .venv/bin/python python/study_temporal.py
"""

from __future__ import annotations

import statistics
from datetime import datetime, timezone

from data import fetch_klines
from run import base_params
from strategy import DEFAULTS, PARAM_GRID, generate_signals
from walkforward import walk_forward

SYMBOLS = [
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "DOGEUSDT",
    "XRPUSDT",
    "ADAUSDT",
    "AVAXUSDT",
    "LINKUSDT",
    "LTCUSDT",
    "BNBUSDT",
    "DOTUSDT",
    "NEARUSDT",
]
INTERVAL, BARS, BPY = "4h", 5000, 2190


def main():
    per_symbol: dict[str, list[float]] = {}
    seg_dates: list[str] = []

    for sym in SYMBOLS:
        data = fetch_klines(sym, INTERVAL, BARS, market_type="futures")
        p = base_params(1.0, DEFAULTS)
        segs = walk_forward(
            data,
            p,
            generate_signals_fn=generate_signals,
            param_grid=PARAM_GRID,
            bars_per_year=BPY,
        )
        per_symbol[sym] = [s["metrics"]["return_pct"] for s in segs]
        if not seg_dates:
            for s in segs:
                t = data["time"][s["test_range"][0]]
                seg_dates.append(
                    datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m")
                )
        print(f"  {sym}: {len(segs)} segments")

    n_segs = min(len(v) for v in per_symbol.values())

    # ---- per-period cross-symbol mean (the concentration question) ----
    print("\n=== Cross-symbol mean OOS return per test segment ===")
    print("(each segment ~50 days; positive spread across time = robust edge)")
    period_means = []
    for i in range(n_segs):
        rets = [per_symbol[s][i] for s in SYMBOLS]
        alts = [per_symbol[s][i] for s in SYMBOLS if s != "BTCUSDT"]
        m = statistics.mean(alts)
        period_means.append(m)
        bar = "#" * int(abs(m) * 4)
        sign = "+" if m >= 0 else "-"
        print(
            f"  {seg_dates[i]}  alts mean {m:+.2f}%  "
            f"(min {min(rets):+.1f} / max {max(rets):+.1f})  {sign}{bar}"
        )

    pos_periods = sum(1 for m in period_means if m > 0)
    print(
        f"\n  Positive periods: {pos_periods}/{n_segs}  "
        f"best {max(period_means):+.2f}%  worst {min(period_means):+.2f}%"
    )
    ex_best = [m for m in period_means if m != max(period_means)]
    print(
        f"  Alt-universe mean per period: {statistics.mean(period_means):+.2f}%  "
        f"| excluding the single best period: {statistics.mean(ex_best):+.2f}%"
    )

    # ---- per-symbol consistency ----
    print("\n=== Per-symbol segment consistency ===")
    for sym in SYMBOLS:
        rets = per_symbol[sym][:n_segs]
        pos = sum(1 for r in rets if r > 0)
        total = sum(rets)
        print(
            f"  {sym:>9}: {pos:>2}/{n_segs} segments positive  "
            f"sum {total:+6.1f}%  worst seg {min(rets):+.1f}%"
        )


if __name__ == "__main__":
    main()
