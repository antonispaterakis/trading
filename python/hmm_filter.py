"""Hidden Markov Model regime filter — causal by construction.

The trap with hmmlearn's ``predict()`` is that it runs Viterbi decoding: the
most likely state *sequence* given ALL observations. The state it assigns to
bar t is influenced by bars after t, so using it inside a walk-forward test
window is lookahead bias dressed up as a regime filter.

This module therefore exposes two decoders:

  - ``filter_regimes()``  — forward-algorithm filtering. The state at bar t is
    argmax P(state_t | observations[0..t]). Uses only past and current bars.
    This is the ONLY decoder the backtester is allowed to touch.
  - ``predict()``         — Viterbi smoothing over the full sequence. Kept for
    offline diagnostics/plots only. Never feed this into trade logic.

Failures raise instead of returning junk: a regime filter that silently
returns 'Unknown' for every bar blocks every trade and masquerades as a
cautious model.
"""

from __future__ import annotations
import logging
from typing import Dict, List, Sequence

import numpy as np

try:
    from hmmlearn import hmm as _hmmlearn

    # EM restarts routinely emit a benign "Model is not converging" warning
    # when the log-likelihood oscillates by ~1e-2 at the optimum. Real
    # failures surface as degenerate fits, which we catch and count.
    logging.getLogger("hmmlearn.base").setLevel(logging.ERROR)
except ImportError:
    _hmmlearn = None

try:
    from scipy.special import logsumexp
    from scipy.stats import multivariate_normal
except ImportError:
    logsumexp = None
    multivariate_normal = None


class HMMNotFittedError(RuntimeError):
    pass


class HMMRegimeFilter:
    """Classifies the market into regimes using a Gaussian HMM on returns
    and rolling volatility.

    Both features are causal: the return at bar t uses close[t-1] and
    close[t]; the volatility at bar t is the std-dev of returns over the
    trailing ``vol_window`` bars.
    """

    def __init__(
        self,
        n_components: int = 3,
        n_iter: int = 100,
        vol_window: int = 14,
        random_state: int = 42,
        n_restarts: int = 5,
    ):
        if _hmmlearn is None:
            raise ImportError(
                "hmmlearn is not installed. Install it with `pip install hmmlearn`"
            )
        if logsumexp is None:
            raise ImportError(
                "scipy is not installed. Install it with `pip install scipy`"
            )

        self.n_components = n_components
        self.vol_window = vol_window
        self.n_iter = n_iter
        self.random_state = random_state
        self.n_restarts = n_restarts
        self.model = self._make_model(random_state)
        self.state_map: Dict[int, str] = {}
        self._fitted = False

    def _make_model(self, seed: int):
        # Diagonal covariance + percent-scaled features: raw crypto returns
        # (~1e-3) sit below hmmlearn's covariance floor, which makes full
        # covariance fits collapse into non-positive-definite matrices.
        return _hmmlearn.GaussianHMM(
            n_components=self.n_components,
            covariance_type="diag",
            min_covar=1e-5,
            n_iter=self.n_iter,
            random_state=seed,
        )

    # ---------------------------------------------------------------- features

    def _extract_features(self, close_prices: Sequence[float]) -> np.ndarray:
        close = np.asarray(close_prices, dtype=float)
        n = len(close)
        if n < 2:
            return np.zeros((n, 2))

        returns = np.empty(n)
        returns[0] = 0.0
        returns[1:] = np.diff(close) / close[:-1] * 100.0  # percent scale

        # Trailing (causal) rolling std-dev of returns.
        volatility = np.zeros(n)
        w = self.vol_window
        for i in range(1, n):
            lo = max(0, i - w + 1)
            volatility[i] = np.std(returns[lo : i + 1])

        return np.column_stack([returns, volatility])

    # ---------------------------------------------------------------- fitting

    def fit(self, close_prices: Sequence[float]) -> "HMMRegimeFilter":
        """Fit the HMM on a (train-only) price window and map hidden states
        to Bear/Sideways/Bull by their mean return within that window."""
        features = self._extract_features(close_prices)

        # Drop the volatility warm-up so degenerate zeros don't distort a state.
        warmup = self.vol_window if len(features) > self.vol_window else 0
        train = features[warmup:]

        if len(train) < max(self.n_components * 10, 50):
            raise ValueError(
                f"Not enough bars to fit a {self.n_components}-state HMM: "
                f"got {len(train)} usable bars"
            )

        # EM is a local optimiser and regularly gets stuck (e.g. splitting one
        # regime by return sign instead of separating by volatility). Restart
        # from several seeds and keep the best train log-likelihood.
        best_model, best_score = None, -np.inf
        for k in range(self.n_restarts):
            candidate = self._make_model(self.random_state + k)
            try:
                candidate.fit(train)
                score = candidate.score(train)
            except (ValueError, np.linalg.LinAlgError):
                continue  # degenerate fit; try the next seed
            if score > best_score:
                best_model, best_score = candidate, score

        if best_model is None:
            raise ValueError(
                f"all {self.n_restarts} HMM fits degenerated on this window"
            )
        self.model = best_model

        # Viterbi within the train window is fine: at decision time the whole
        # train window is already in the past.
        hidden = self.model.predict(train)

        stats = []
        for s in range(self.n_components):
            mask = hidden == s
            mean_ret = float(np.mean(train[mask, 0])) if np.any(mask) else 0.0
            stats.append((s, mean_ret))

        by_ret = sorted(stats, key=lambda x: x[1])
        if self.n_components == 3:
            self.state_map = {
                by_ret[0][0]: "Bear",
                by_ret[1][0]: "Sideways",
                by_ret[2][0]: "Bull",
            }
        else:
            self.state_map = {s: f"Regime_{rank}" for rank, (s, _) in enumerate(by_ret)}

        self._fitted = True
        return self

    # ------------------------------------------------------------- decoding

    def _state_log_likelihood(self, features: np.ndarray) -> np.ndarray:
        """log P(observation_t | state) for every bar/state pair."""
        n = len(features)
        ll = np.empty((n, self.n_components))
        for s in range(self.n_components):
            ll[:, s] = multivariate_normal.logpdf(
                features,
                mean=self.model.means_[s],
                cov=self.model.covars_[s],
                allow_singular=True,
            )
        return ll

    def filter_probs(self, close_prices: Sequence[float]) -> np.ndarray:
        """Filtered state probabilities P(state_t | obs[0..t]) for each bar.

        This is the forward algorithm, normalised per step. The value at row t
        depends only on observations up to and including t, so extending the
        price series never changes earlier rows (prefix-stable == causal).
        """
        if not self._fitted:
            raise HMMNotFittedError("call fit() before filtering")

        features = self._extract_features(close_prices)
        if len(features) == 0:
            return np.zeros((0, self.n_components))

        framelog = self._state_log_likelihood(features)
        log_start = np.log(np.clip(self.model.startprob_, 1e-300, None))
        log_trans = np.log(np.clip(self.model.transmat_, 1e-300, None))

        n = len(features)
        alpha = np.empty((n, self.n_components))
        alpha[0] = log_start + framelog[0]
        for t in range(1, n):
            # logsumexp over previous states for each next state
            alpha[t] = (
                logsumexp(alpha[t - 1][:, None] + log_trans, axis=0) + framelog[t]
            )

        # Normalise each row into probabilities.
        probs = np.exp(alpha - logsumexp(alpha, axis=1, keepdims=True))
        return probs

    def filter_regimes(self, close_prices: Sequence[float]) -> List[str]:
        """Causal regime label per bar: argmax of the filtered probabilities.

        Safe to use inside walk-forward test windows.
        """
        probs = self.filter_probs(close_prices)
        return [self.state_map[int(s)] for s in np.argmax(probs, axis=1)]

    def predict(self, close_prices: Sequence[float]) -> List[str]:
        """NON-CAUSAL Viterbi decode over the whole series.

        The label at bar t uses future bars. Diagnostics and plotting only —
        never use this inside a backtest or live loop.
        """
        if not self._fitted:
            raise HMMNotFittedError("call fit() before predicting")

        features = self._extract_features(close_prices)
        if len(features) == 0:
            return []
        hidden = self.model.predict(features)
        return [self.state_map[int(s)] for s in hidden]
