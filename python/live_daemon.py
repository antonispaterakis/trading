"""Live daemon: alt-data collector + paper trader. Run hourly via cron.

Two jobs, both idempotent (safe to run as often as you like):

1. COLLECTOR (the data moat). Binance only serves ~30 days of Open Interest
   and Long/Short history — every day the collector doesn't run is structural
   data lost forever. Each run merges the latest OI / LS / funding snapshots
   for the whole universe into ``data_store/alt_history/`` keyed by timestamp.
   In a few months this store makes the structural-signal hypotheses testable
   on real history (progress.md Phase 5, Study 2).

2. PAPER TRADER (the only uncontaminated validation left). Runs the HMM-gated
   baseline strategy (share 0.30 — frozen in progress.md Phase 6 BEFORE
   forward testing started; do not tune it now) on 4h bars, forward from a
   fixed anchor timestamp set on the first run. Design is *deterministic
   replay*: every run re-derives all segments from the anchor with exactly
   the walk-forward cadence (optimize on the trailing 1000 bars, trade the
   next 300, roll), so there is no incremental state to corrupt — the ledger
   is simply upserted by (symbol, entry_time). Trades appear when they CLOSE.

The strategy config is frozen at the values validated in progress.md Phase 6.
Changing them mid-experiment invalidates the forward test — don't.
"""

from __future__ import annotations

import json
import os
import sys
import time
from bisect import bisect_left
from datetime import datetime, timezone

import alt_data
from backtest import run
from data import fetch_klines
from hmm_filter import HMMRegimeFilter
from run import base_params
from strategy import DEFAULTS, PARAM_GRID, generate_signals
from walkforward import optimize

# ---- frozen experiment config (see module docstring) ----
UNIVERSE = [
    "BTCUSDT",  # control — backtest expectation is flat/negative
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
INTERVAL = "4h"
BAR_SEC = 4 * 3600
TRAIN, TEST, WARMUP = 1000, 300, 250
HMM_SHARE = 0.30
BARS_PER_YEAR = 2190

STORE = os.path.join(os.path.dirname(__file__), "..", "data_store")
ALT_DIR = os.path.join(STORE, "alt_history")
PAPER_DIR = os.path.join(STORE, "paper")
STATE_FILE = os.path.join(PAPER_DIR, "state.json")
LEDGER_FILE = os.path.join(PAPER_DIR, "ledger.json")
LOG_FILE = os.path.join(PAPER_DIR, "log.txt")


def _load_json(path, default):
    if not os.path.exists(path):
        return default
    with open(path) as f:
        return json.load(f)


def _save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


# --------------------------------------------------------------- collector


def collect() -> None:
    os.makedirs(ALT_DIR, exist_ok=True)
    for sym in UNIVERSE:
        for kind, key, rows in (
            ("funding", "funding_rate", alt_data.fetch_funding_rate(sym, limit=1000)),
            (
                "oi",
                "oi_value",
                alt_data.fetch_open_interest_hist(sym, period=INTERVAL, limit=1000),
            ),
            (
                "ls",
                "ls_ratio",
                alt_data.fetch_long_short_ratio(sym, period=INTERVAL, limit=1000),
            ),
        ):
            path = os.path.join(ALT_DIR, f"{sym}_{kind}.json")
            store = _load_json(path, {"time": [], key: []})
            merged = dict(zip(store["time"], store[key]))
            before = len(merged)
            merged.update(zip(rows["time"], rows[key]))
            times = sorted(merged)
            _save_json(path, {"time": times, key: [merged[t] for t in times]})
            added = len(times) - before
            if added:
                print(f"  [collector] {sym} {kind}: +{added} rows ({len(times)} total)")


# ------------------------------------------------------------ paper trader


def _drop_unclosed(data: dict, now: float) -> dict:
    n = len(data["time"])
    while n > 0 and data["time"][n - 1] + BAR_SEC > now:
        n -= 1
    return {k: (v[:n] if isinstance(v, list) else v) for k, v in data.items()}


def paper_trade(now: float) -> None:
    os.makedirs(PAPER_DIR, exist_ok=True)
    state = _load_json(STATE_FILE, {})

    if "anchor" not in state:
        # Bar-aligned so every future run derives identical segment boundaries.
        state["anchor"] = int(now // BAR_SEC) * BAR_SEC
        _save_json(STATE_FILE, state)
        print(
            f"  [paper] anchor set: "
            f"{datetime.fromtimestamp(state['anchor'], tz=timezone.utc):%Y-%m-%d %H:%M} UTC "
            f"— forward test begins now"
        )

    anchor = state["anchor"]
    history_start = anchor - (WARMUP + TRAIN) * BAR_SEC
    bars_needed = WARMUP + TRAIN + int((now - anchor) // BAR_SEC) + 5

    ledger = _load_json(LEDGER_FILE, {"trades": {}})
    trades = ledger["trades"]
    new_trades = 0

    for sym in UNIVERSE:
        try:
            data = fetch_klines(sym, INTERVAL, bars_needed, use_cache=False)
        except Exception as e:
            print(f"  [paper] {sym}: fetch failed, skipping this pass: {e}")
            continue
        data = _drop_unclosed(data, now)

        # Pin the series start to a fixed timestamp so indicator warmup —
        # and therefore every signal — is identical on every run.
        lo = bisect_left(data["time"], history_start)
        data = {k: (v[lo:] if isinstance(v, list) else v) for k, v in data.items()}

        n = len(data["close"])
        anchor_idx = bisect_left(data["time"], anchor)
        if anchor_idx >= n:
            continue  # no closed forward bars yet
        if anchor_idx < TRAIN:
            print(f"  [paper] {sym}: only {anchor_idx} bars before anchor — skipping")
            continue

        p = base_params(1.0, DEFAULTS)

        seg_lo = anchor_idx
        while seg_lo < n:
            seg_hi = min(n, seg_lo + TEST)
            tr_lo, tr_hi = seg_lo - TRAIN, seg_lo

            best = optimize(
                data, p, tr_lo, tr_hi, BARS_PER_YEAR, generate_signals, PARAM_GRID
            )
            if best is None:
                seg_lo += TEST
                continue  # mirrors walk_forward: no tradable params, sit out
            _, bp, _ = best
            sig = generate_signals(data, bp)

            # Causal HMM gate — identical semantics to walkforward.walk_forward.
            try:
                gate = HMMRegimeFilter(n_components=3)
                gate.fit(data["close"][tr_lo:tr_hi])
                regimes = gate.filter_regimes(data["close"][:seg_hi])
                from collections import Counter

                counts = Counter(regimes[tr_lo:tr_hi])
                allowed = {r for r, c in counts.items() if c / TRAIN >= HMM_SHARE}
                for i in range(seg_lo, seg_hi):
                    if regimes[i] not in allowed and sig["entry"][i]:
                        sig["entry"][i] = 0
            except Exception as e:
                print(f"  [paper] {sym}: HMM failed ({e}) — segment runs unfiltered")

            # Track 1: taker fills (Phase 6 config). Track 2: pessimistic
            # post-only maker fills (Phase 7 study) — same signals, different
            # execution. Both frozen from anchor; forward data judges both.
            p_maker = dict(bp)
            p_maker["maker_entry"] = True
            for track, params_t in (("taker", bp), ("maker", p_maker)):
                res = run(data, sig, params_t, seg_lo, seg_hi)
                for t in res["trades"]:
                    entry_time = data["time"][t["i_in"]]
                    if entry_time < anchor:
                        continue
                    key = f"{track}:{sym}:{entry_time}"
                    if key not in trades:
                        new_trades += 1
                    trades[key] = {
                        "track": track,
                        "symbol": sym,
                        "dir": t["dir"],
                        "entry_time": entry_time,
                        "exit_time": data["time"][t["i_out"]],
                        "entry": t["entry"],
                        "exit": t["exit"],
                        "pnl": round(t["pnl"], 2),
                        "stopped": t["stopped"],
                    }
            seg_lo += TEST

    _save_json(LEDGER_FILE, ledger)

    stamp = datetime.fromtimestamp(now, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
    parts = []
    for track in ("taker", "maker"):
        ts = [t for t in trades.values() if t.get("track", "taker") == track]
        wins = sum(1 for t in ts if t["pnl"] > 0)
        pnl = sum(t["pnl"] for t in ts)
        parts.append(f"{track}: {len(ts)} trades ({wins}W) pnl {pnl:+.2f}")
    line = f"{stamp} UTC | new: {new_trades} | " + " | ".join(parts)
    print(f"  [paper] {line}")
    with open(LOG_FILE, "a") as f:
        f.write(line + "\n")


def main():
    now = time.time()
    print(f"=== live_daemon @ {datetime.fromtimestamp(now, tz=timezone.utc)} ===")
    if "--paper-only" not in sys.argv:
        collect()
    if "--collect-only" not in sys.argv:
        paper_trade(now)


if __name__ == "__main__":
    main()
