"""Causal debiasing of engagement signals.

Observed clicks are confounded by exposure: content shown at rank 1 gets
clicked more regardless of quality. Inverse propensity scoring (IPS)
reweights each observed interaction by 1/P(shown), recovering an unbiased
estimate of true preference from logged feedback.
"""

import numpy as np

# ranks beyond ~200 underflow decay**rank to exactly 0.0; flooring the
# propensity keeps the reciprocal finite (the clip then bounds it) instead
# of emitting divide-by-zero warnings on every such impression
_MIN_PROPENSITY = 1e-12


class IPSDebiaser:
    def __init__(self, position_decay: float = 0.7, clip: float = 20.0):
        """position_decay: P(examined at rank k) ~ decay^k; clip caps weights
        to bound variance (clipped IPS)."""
        if not 0 < position_decay <= 1:
            raise ValueError("position_decay must be in (0, 1]")
        self.position_decay = position_decay
        self.clip = clip

    def propensity(self, rank: np.ndarray) -> np.ndarray:
        """Examination probability for 0-indexed ranks.

        Computed in log space and floored at 1e-12: `decay ** 10_000` would
        underflow to exactly zero, and a zero propensity turns every
        downstream reciprocal into an infinity (plus a warning per row).
        Ranks that deep are always a logging bug rather than a real
        impression, so the floor costs nothing and keeps the pipeline finite.
        """
        rank = np.asarray(rank, dtype=float)
        log_p = rank * np.log(self.position_decay)
        return np.exp(np.maximum(log_p, np.log(_MIN_PROPENSITY)))

    def weights(self, ranks: np.ndarray) -> np.ndarray:
        """Clipped inverse-propensity weights, finite for any rank.

        A logging bug reporting rank 10_000 underflows the propensity to
        zero; flooring it keeps the weight at the clip rather than inf.
        """
        propensity = np.maximum(self.propensity(ranks), _MIN_PROPENSITY)
        return np.minimum(1.0 / propensity, self.clip)

    def debias(self, clicks: np.ndarray, ranks: np.ndarray) -> np.ndarray:
        """Unbiased per-item preference estimates from logged (click, rank) pairs.

        Returns click / propensity, clipped: an estimate of how often the item
        would be clicked if every item were examined equally.
        """
        clicks = np.asarray(clicks, dtype=float)
        weights = self.weights(ranks)
        return clicks * weights

    def estimate_ctr(self, clicks: np.ndarray, ranks: np.ndarray) -> float:
        """IPS mean estimate of the true click-through rate.

        (1/n) * sum(click_i / propensity_i): unbiased for the CTR users would
        show if every item were examined, up to the variance-reducing clip.
        """
        clicks = np.asarray(clicks, dtype=float)
        return float(np.mean(clicks * self.weights(ranks)))
