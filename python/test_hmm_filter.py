"""Validation for the HMM regime filter.

The critical property is CAUSALITY (prefix stability): the filtered regime at
bar t must depend only on bars 0..t, so extending the series with new bars can
never rewrite history. Viterbi decoding fails this test — that is exactly the
lookahead bug this suite exists to keep out of the backtester.
"""

from __future__ import annotations
import numpy as np

from hmm_filter import HMMNotFittedError, HMMRegimeFilter


def make_synthetic_prices(seed: int = 7) -> tuple[list[float], list[str]]:
    """Alternating regime blocks with very different dynamics.

    Bull:  strong positive drift, low vol.   Bear: strong negative drift,
    high vol.  Sideways: no drift, medium vol.  Deliberately separable so a
    3-state HMM has no excuse.
    """
    rng = np.random.default_rng(seed)
    blocks = [
        ("Bull", 400, 0.0030, 0.004),
        ("Bear", 400, -0.0030, 0.014),
        ("Sideways", 400, 0.0000, 0.008),
        ("Bull", 400, 0.0030, 0.004),
        ("Bear", 400, -0.0030, 0.014),
        ("Sideways", 400, 0.0000, 0.008),
    ]
    price = 100.0
    prices: list[float] = []
    truth: list[str] = []
    for name, n, drift, vol in blocks:
        rets = rng.normal(drift, vol, n)
        for r in rets:
            price *= 1 + r
            prices.append(price)
            truth.append(name)
    return prices, truth


def test_causality_prefix_stability():
    """Extending the series must never change already-emitted labels."""
    prices, _ = make_synthetic_prices()
    f = HMMRegimeFilter(n_components=3)
    f.fit(prices[:1200])

    full = f.filter_regimes(prices)
    for cut in (1300, 1700, 2000, len(prices) - 1):
        partial = f.filter_regimes(prices[:cut])
        assert partial == full[:cut], (
            f"filter_regimes is NOT causal: labels before bar {cut} changed "
            "when future bars were appended"
        )
    print("Causality (prefix stability) passed.")


def test_regime_recovery():
    """The filter should broadly recover the true regime blocks out of sample."""
    prices, truth = make_synthetic_prices()
    f = HMMRegimeFilter(n_components=3)
    f.fit(prices[:1200])  # first Bull/Bear/Sideways cycle

    labels = f.filter_regimes(prices)
    # Score only out-of-sample bars, skipping 30 bars after each block change
    # (a causal filter needs a few bars of evidence to switch state).
    correct = total = 0
    for i in range(1230, len(prices)):
        if truth[i] != truth[i - 1]:
            continue
        if i >= 30 and truth[i - 30] != truth[i]:
            continue
        total += 1
        if labels[i] == truth[i]:
            correct += 1
    acc = correct / total
    assert acc > 0.80, f"regime recovery too weak: {acc:.1%} on separable data"
    print(f"Regime recovery passed ({acc:.1%} out-of-sample accuracy).")


def test_unfitted_raises():
    f = HMMRegimeFilter(n_components=3)
    try:
        f.filter_regimes([100.0, 101.0, 102.0])
    except HMMNotFittedError:
        print("Unfitted-model guard passed.")
        return
    raise AssertionError("filter_regimes on an unfitted model must raise")


def test_too_little_data_raises():
    f = HMMRegimeFilter(n_components=3)
    try:
        f.fit([100.0, 101.0, 99.0])
    except ValueError:
        print("Insufficient-data guard passed.")
        return
    raise AssertionError("fit() on 3 bars must raise, not silently no-op")


if __name__ == "__main__":
    test_causality_prefix_stability()
    test_regime_recovery()
    test_unfitted_raises()
    test_too_little_data_raises()
