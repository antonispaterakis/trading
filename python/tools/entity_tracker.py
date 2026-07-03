"""The Accountability Ledger: tracks public predictions from politicians and
TV personalities, resolves them against real price data, and classifies each
entity as a Follower (copy them), Contrarian (inverse them), or Neutral.

The full lifecycle:
  1. log_prediction()      — a tracked entity makes a public call; log it with
                             the price at that moment.
  2. resolve_predictions() — after ``horizon_hours``, compare the price move
                             against the call and score it correct/incorrect/
                             flat. This is what updates the entity tallies —
                             without this step everyone stays Neutral forever.
  3. get_entity_status()   — Wilson-interval classification. Raw accuracy on
                             tiny samples flip-flops (4/5 = "genius"); we only
                             classify once the 95% confidence bound clears the
                             coin-flip line.
  4. get_override_signal() — the trading engine asks what to do with a fresh
                             statement from a tracked entity.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from datetime import datetime, timedelta, timezone
from typing import Callable, Dict, Literal

LEDGER_FILE = os.path.join(os.path.dirname(__file__), "accountability_ledger.json")

# Classification thresholds. total_resolved must reach MIN_RESOLVED before an
# entity can leave Neutral; the Wilson bound must then clear the coin flip
# with margin. |min_move_pct| moves are treated as noise, not a verdict.
MIN_RESOLVED = 10
FOLLOWER_LOWER_BOUND = 0.55  # 95% confident accuracy > 55%
CONTRARIAN_UPPER_BOUND = 0.45  # 95% confident accuracy < 45%


def _load_ledger() -> Dict:
    if not os.path.exists(LEDGER_FILE):
        return {"entities": {}, "predictions": []}
    with open(LEDGER_FILE, "r") as f:
        return json.load(f)


def _save_ledger(data: Dict) -> None:
    # Atomic write: a crash mid-dump must not corrupt the ledger.
    fd, tmp_path = tempfile.mkstemp(dir=os.path.dirname(LEDGER_FILE), suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp_path, LEDGER_FILE)
    except BaseException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def log_prediction(
    entity_name: str,
    asset: str,
    sentiment: Literal["Bull", "Bear"],
    current_price: float,
) -> None:
    """Log a new public prediction or trade by a tracked entity."""
    data = _load_ledger()

    data["predictions"].append(
        {
            "entity": entity_name,
            "asset": asset,
            "sentiment": sentiment,
            "date_logged": datetime.now(timezone.utc).isoformat(),
            "price_at_log": current_price,
            "resolved": False,
            "outcome": None,  # "correct" | "incorrect" | "flat"
        }
    )

    _save_ledger(data)
    print(
        f"[Accountability Ledger] Logged {sentiment} prediction "
        f"for {asset} by {entity_name}."
    )


def resolve_predictions(
    get_price: Callable[[str], float],
    horizon_hours: float = 72,
    min_move_pct: float = 1.0,
) -> int:
    """Resolve every prediction older than ``horizon_hours``.

    ``get_price(asset)`` must return the current price for an asset (wire it
    to fetch_klines or an exchange ticker). A call is correct when the price
    moved at least ``min_move_pct`` in the predicted direction, incorrect when
    it moved that far the other way, and flat otherwise. Flat outcomes are
    resolved but excluded from the accuracy tally — a 0.2% wiggle proves
    nothing about anyone.

    Returns the number of predictions resolved in this pass.
    """
    data = _load_ledger()
    now = datetime.now(timezone.utc)
    resolved_count = 0

    for pred in data["predictions"]:
        if pred["resolved"]:
            continue
        logged = datetime.fromisoformat(pred["date_logged"])
        if logged.tzinfo is None:  # legacy naive-UTC entries
            logged = logged.replace(tzinfo=timezone.utc)
        if now - logged < timedelta(hours=horizon_hours):
            continue

        try:
            price_now = get_price(pred["asset"])
        except Exception as e:
            print(
                f"[Accountability Ledger] Could not price {pred['asset']} "
                f"— skipping this pass: {e}"
            )
            continue

        change_pct = (price_now - pred["price_at_log"]) / pred["price_at_log"] * 100.0
        went_up = change_pct >= min_move_pct
        went_down = change_pct <= -min_move_pct

        if not went_up and not went_down:
            outcome = "flat"
        elif (pred["sentiment"] == "Bull") == went_up:
            outcome = "correct"
        else:
            outcome = "incorrect"

        pred["resolved"] = True
        pred["outcome"] = outcome
        pred["resolved_price"] = price_now
        pred["resolved_at"] = now.isoformat()
        resolved_count += 1

        if outcome != "flat":
            entity = data["entities"].setdefault(
                pred["entity"], {"total_resolved": 0, "correct": 0}
            )
            entity["total_resolved"] += 1
            if outcome == "correct":
                entity["correct"] += 1

        print(
            f"[Accountability Ledger] {pred['entity']} {pred['sentiment']} on "
            f"{pred['asset']}: {change_pct:+.1f}% -> {outcome}"
        )

    if resolved_count:
        _save_ledger(data)
    return resolved_count


def _wilson_bounds(correct: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion."""
    if total == 0:
        return 0.0, 1.0
    phat = correct / total
    denom = 1 + z * z / total
    centre = phat + z * z / (2 * total)
    margin = z * math.sqrt(phat * (1 - phat) / total + z * z / (4 * total * total))
    return (centre - margin) / denom, (centre + margin) / denom


def get_entity_status(
    entity_name: str,
) -> Literal["Contrarian", "Follower", "Neutral"]:
    """Classify an entity by resolved track record.

    Follower:   95% confident their accuracy beats 55% -> copy them.
    Contrarian: 95% confident their accuracy is under 45% -> inverse them.
                (Being reliably wrong is as much signal as being right.)
    Neutral:    not enough evidence either way -> ignore them.
    """
    data = _load_ledger()
    entity = data["entities"].get(entity_name, {"total_resolved": 0, "correct": 0})

    total = entity["total_resolved"]
    if total < MIN_RESOLVED:
        return "Neutral"

    lower, upper = _wilson_bounds(entity["correct"], total)
    if lower > FOLLOWER_LOWER_BOUND:
        return "Follower"
    if upper < CONTRARIAN_UPPER_BOUND:
        return "Contrarian"
    return "Neutral"


def get_override_signal(
    entity_name: str, their_sentiment: Literal["Bull", "Bear"]
) -> Literal["Buy", "Sell", "Ignore"]:
    """Called by the trading engine when a tracked entity makes a statement."""
    status = get_entity_status(entity_name)

    if status == "Contrarian":
        print(
            f"[Accountability Ledger] Inversing {entity_name}'s "
            f"{their_sentiment} statement due to poor track record!"
        )
        return "Sell" if their_sentiment == "Bull" else "Buy"

    if status == "Follower":
        print(
            f"[Accountability Ledger] Copying {entity_name}'s "
            f"{their_sentiment} statement due to high accuracy."
        )
        return "Buy" if their_sentiment == "Bull" else "Sell"

    return "Ignore"
