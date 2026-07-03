"""Offline validation for the live-execution tools (no network, no API key)."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import entity_tracker
import news_validator


def test_news_tiers():
    check = news_validator.check_news_confidence

    # Tier 1: trusted domain and subdomain
    assert check("https://www.bloomberg.com/x", "BTC ETF approval imminent") == 1.0
    assert check("https://news.bloomberg.com/x", "BTC ETF approval imminent") == 1.0

    # Lookalike domains must NOT ride the whitelist
    assert check("https://bloomberg.com.evil.xyz/x", "Fed pivots") != 1.0

    # Tier 3: unknown domain, boring headline -> medium
    assert check("https://randomblog.io/x", "BTC drifts sideways this week") == 0.5

    # Tier 4 fallback: unknown domain + massive claim, no API available -> conservative
    score = check("https://randomblog.io/x", "Exchange HACKED, bankruptcy imminent")
    assert score <= news_validator.FALLBACK_CONFIDENCE

    print("News validator tier routing passed.")


def test_entity_lifecycle(tmp_ledger):
    entity_tracker.LEDGER_FILE = tmp_ledger

    prices = {"BTC": 100.0}
    entity_tracker.log_prediction("Cramer", "BTC", "Bull", prices["BTC"])

    # Not yet resolvable (too recent)
    assert entity_tracker.resolve_predictions(lambda a: prices[a]) == 0

    # Backdate the prediction, move price down 10% -> Bull call is incorrect
    data = entity_tracker._load_ledger()
    data["predictions"][0]["date_logged"] = "2020-01-01T00:00:00+00:00"
    entity_tracker._save_ledger(data)
    prices["BTC"] = 90.0
    assert entity_tracker.resolve_predictions(lambda a: prices[a]) == 1

    data = entity_tracker._load_ledger()
    assert data["predictions"][0]["outcome"] == "incorrect"
    assert data["entities"]["Cramer"]["total_resolved"] == 1

    # 1 resolved prediction is nowhere near enough evidence to classify
    assert entity_tracker.get_entity_status("Cramer") == "Neutral"
    print("Entity tracker resolution loop passed.")


def test_wilson_classification(tmp_ledger):
    entity_tracker.LEDGER_FILE = tmp_ledger

    def set_record(correct, total):
        data = entity_tracker._load_ledger()
        data["entities"]["X"] = {"total_resolved": total, "correct": correct}
        entity_tracker._save_ledger(data)

    # 4/5 raw accuracy = 80%, but n=5 is noise -> must stay Neutral
    set_record(4, 5)
    assert entity_tracker.get_entity_status("X") == "Neutral"

    # 2/20 = 10% with n=20 -> statistically awful -> Contrarian
    set_record(2, 20)
    assert entity_tracker.get_entity_status("X") == "Contrarian"

    # 18/20 = 90% with n=20 -> statistically great -> Follower
    set_record(18, 20)
    assert entity_tracker.get_entity_status("X") == "Follower"

    # 11/20 = 55% -> coin flip territory -> Neutral
    set_record(11, 20)
    assert entity_tracker.get_entity_status("X") == "Neutral"

    print("Wilson-interval classification passed.")


if __name__ == "__main__":
    import tempfile

    test_news_tiers()
    with tempfile.TemporaryDirectory() as d:
        test_entity_lifecycle(os.path.join(d, "ledger1.json"))
        test_wilson_classification(os.path.join(d, "ledger2.json"))
