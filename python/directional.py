"""Directional Random Forest track — Phase 7 roadmap item 1.

The hybrid RF predicts *volatility* regimes (its label is realized vol), which
Phase 5 Study 2 showed is why its feature importances never translated into
directional alpha. This module retargets the same machinery at DIRECTION:

  Label:    over the next ``horizon`` bars, did price move more than
            ``hurdle_pct`` up (1) or down (0)? Moves inside the hurdle are
            masked out — a wiggle smaller than several round-trips of friction
            teaches the model nothing tradeable.
  Features: the existing 14-feature set + the causal HMM regime probabilities
            (P(Bear), P(Sideways), P(Bull)) fit on each segment's train window.
  Signals:  long when P(up) >= min_confidence, short when P(up) <= 1 - it;
            exit into the neutral band; 2.5-ATR hard stop.

Design constants below were chosen ONCE, economically (hurdle ~6x round-trip
friction, 2-day horizon on 4h bars), on the 2024-2026 discovery window. This
window is exploratory by definition — a positive result here only earns the
model a frozen slot in the paper daemon, never a live allocation.

Run:  .venv/bin/python python/directional.py SOLUSDT [more symbols...]
"""

from __future__ import annotations

import statistics
import sys
from typing import Dict, List, Tuple

from ai_model import predict_regime, train_model
from backtest import metrics, run
from data import fetch_klines
from features import extract_features
from hmm_filter import HMMRegimeFilter
from hybrid_strategy import DEFAULTS as FEATURE_DEFAULTS
from indicators import atr
from run import base_params

# ---- design constants (chosen once — see module docstring) ----
HORIZON = 12  # 4h bars -> 2 days
HURDLE_PCT = 1.0  # ~6x round-trip friction on 4h
MIN_CONFIDENCE = 0.60
NEUTRAL_EXIT = 0.55  # exit position when confidence decays into this band
STOP_ATR = 2.5
TRAIN, TEST = 1000, 300
BPY = 2190


def compute_dir_labels(
    data: Dict, horizon: int = HORIZON, hurdle_pct: float = HURDLE_PCT
) -> Tuple[List[int], List[bool]]:
    """Binary direction labels with a dead zone.

    label[i]=1 if close moves > +hurdle_pct% within `horizon` bars' close,
    0 if < -hurdle_pct%; bars whose forward move stays inside the hurdle are
    marked invalid and excluded from training.
    """
    close = data["close"]
    n = len(close)
    labels = [0] * n
    valid = [False] * n
    for i in range(n - horizon):
        if close[i] <= 0:
            continue
        fwd = (close[i + horizon] / close[i] - 1.0) * 100.0
        if fwd > hurdle_pct:
            labels[i], valid[i] = 1, True
        elif fwd < -hurdle_pct:
            labels[i], valid[i] = 0, True
    return labels, valid


def _augment_with_hmm(
    feat_rows: List[List[float]], probs, upto: int
) -> List[List[float]]:
    """Append the 3 causal HMM state probabilities to each feature row."""
    out = []
    for i in range(upto):
        out.append(list(feat_rows[i]) + [float(x) for x in probs[i]])
    return out


def generate_dir_signals(
    data: Dict, p: Dict, predictions: List[Tuple[int, float]]
) -> Dict[str, List]:
    close, high, low = data["close"], data["high"], data["low"]
    n = len(close)
    a = atr(high, low, close, p.get("atr_len", 14))

    entry = [0] * n
    exit_ = [False] * n
    stop_dist: List = [None] * n

    for i in range(n):
        if i >= len(predictions) or a[i] is None:
            continue
        pred, conf = predictions[i]
        p_up = conf if pred == 1 else 1.0 - conf
        if p_up >= MIN_CONFIDENCE:
            entry[i] = 1
        elif p_up <= 1.0 - MIN_CONFIDENCE:
            entry[i] = -1
        elif 1.0 - NEUTRAL_EXIT < p_up < NEUTRAL_EXIT:
            exit_[i] = True  # conviction gone -> close whatever is open
        stop_dist[i] = a[i] * STOP_ATR
    return {"entry": entry, "exit": exit_, "stop_dist": stop_dist}


def walk_forward_directional(data: Dict, base: Dict) -> List[Dict]:
    """Walk-forward: per segment, train the RF on the trailing window with
    direction labels + HMM-prob features, then trade the unseen test window."""
    n = len(data["close"])
    feat_rows, feat_valid = extract_features(data, base)
    labels, label_valid = compute_dir_labels(data)

    segments: List[Dict] = []
    start = 0
    while start + TRAIN + TEST <= n:
        tr_lo, tr_hi = start, start + TRAIN
        te_lo, te_hi = tr_hi, tr_hi + TEST

        # Causal HMM probabilities, fit on train only.
        try:
            hmm = HMMRegimeFilter(n_components=3)
            hmm.fit(data["close"][tr_lo:tr_hi])
            probs = hmm.filter_probs(data["close"][:te_hi])
        except Exception:
            probs = [[1 / 3, 1 / 3, 1 / 3]] * te_hi

        aug = _augment_with_hmm(feat_rows, probs, te_hi)

        mask = [
            feat_valid[i] and label_valid[i] and i + HORIZON < tr_hi
            for i in range(tr_lo, tr_hi)
        ]
        model = train_model(aug[tr_lo:tr_hi], labels[tr_lo:tr_hi], mask)
        predictions = predict_regime(model, aug)

        sig = generate_dir_signals(data, base, predictions)
        res = run(data, sig, base, te_lo, te_hi)
        m = metrics(res, BPY)

        n_long = sum(1 for i in range(te_lo, te_hi) if sig["entry"][i] == 1)
        n_short = sum(1 for i in range(te_lo, te_hi) if sig["entry"][i] == -1)
        segments.append(
            {
                "test_range": (te_lo, te_hi),
                "metrics": m,
                "signals": {"long": n_long, "short": n_short},
            }
        )
        start += TEST
    return segments


def main():
    symbols = sys.argv[1:] or ["SOLUSDT"]
    means = []
    for sym in symbols:
        data = fetch_klines(sym, "4h", 5000, market_type="futures")
        p = base_params(1.0, FEATURE_DEFAULTS)
        segs = walk_forward_directional(data, p)
        comp = 1.0
        for s in segs:
            comp *= 1 + s["metrics"]["return_pct"] / 100
        trades = sum(s["metrics"]["trades"] for s in segs)
        sharpes = [s["metrics"]["sharpe"] for s in segs]
        total = (comp - 1) * 100
        means.append(total)
        print(
            f"  {sym:>9}: OOS {total:+.1f}%  trades {trades}  "
            f"avgSharpe {statistics.mean(sharpes):+.2f}  "
            f"segs+ {sum(1 for s in segs if s['metrics']['return_pct'] > 0)}"
            f"/{len(segs)}"
        )
    if len(means) > 1:
        print(f"\n  mean across {len(means)} symbols: {statistics.mean(means):+.2f}%")


if __name__ == "__main__":
    main()
