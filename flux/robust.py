"""Robust off-policy estimators with variance diagnostics.

Plain IPS is unbiased in theory and treacherous in practice: a handful of
rare-propensity impressions can dominate the estimate, and the resulting
number looks perfectly reasonable while resting on three log lines. These
estimators come with the diagnostics that tell you when that has happened —
effective sample size, clipped mass, and the share of the estimate carried
by its single largest term.

Estimators here take explicit logging propensities rather than assuming the
position-decay model in `flux.causal`, so they work against logs from any
production policy. Every estimator forms its importance weight as

    w_i = target_propensity_i / logging_propensity_i

and `target_propensities=None` means 1.0 — the "if every item had been
examined" counterfactual that `flux.causal` estimates. Pass the target
policy's own probabilities to evaluate a specific candidate policy instead;
when the two policies coincide the weights become 1 and every estimator
collapses to the naive mean, which is the cheapest sanity check available.
"""

from dataclasses import dataclass, field

import numpy as np

from .validation import FluxValidationError, as_finite_array

_MIN_PROPENSITY = 1e-12


@dataclass
class EstimateDiagnostics:
    """Trustworthiness report for a single off-policy estimate."""

    estimate: float
    effective_sample_size: float
    n: int
    clipped_fraction: float      # share of impressions whose weight was capped
    max_weight_share: float      # share of the estimate from its largest term
    warnings: list = field(default_factory=list)

    @property
    def ess_ratio(self) -> float:
        return self.effective_sample_size / self.n if self.n else 0.0

    @property
    def is_reliable(self) -> bool:
        return not self.warnings

    def as_dict(self) -> dict:
        return {
            "estimate": self.estimate,
            "effective_sample_size": self.effective_sample_size,
            "ess_ratio": self.ess_ratio,
            "n": self.n,
            "clipped_fraction": self.clipped_fraction,
            "max_weight_share": self.max_weight_share,
            "warnings": list(self.warnings),
            "is_reliable": self.is_reliable,
        }


def effective_sample_size(weights: np.ndarray) -> float:
    """Kish ESS = (sum w)^2 / sum(w^2).

    How many equally-weighted samples the weighted set is worth. An ESS of 12
    from a million impressions means the estimate rests on ~12 of them.
    """
    w = as_finite_array(weights, "weights", ndim=1, allow_empty=True)
    if w.size == 0:
        return 0.0
    denom = float(np.sum(w ** 2))
    return float(np.sum(w) ** 2 / denom) if denom > 0 else 0.0


def _weights(propensities, clip: float, target_propensities=None,
             name: str = "propensities"):
    p = as_finite_array(propensities, name, ndim=1)
    if np.any(p <= 0):
        raise FluxValidationError(
            f"{name} must be strictly positive (an impression that could not "
            "have been logged cannot be reweighted)")
    if np.any(p > 1):
        raise FluxValidationError(f"{name} must be <= 1")
    if target_propensities is None:
        numerator = np.ones_like(p)
    else:
        numerator = as_finite_array(target_propensities, "target_propensities",
                                    ndim=1)
        if numerator.shape != p.shape:
            raise FluxValidationError(
                f"target_propensities ({numerator.shape[0]}) must align with "
                f"{name} ({p.shape[0]})")
        if np.any(numerator < 0):
            raise FluxValidationError("target_propensities must be non-negative")
    raw = numerator / np.maximum(p, _MIN_PROPENSITY)
    return np.minimum(raw, clip), raw


def _diagnose(estimate: float, weights: np.ndarray, raw: np.ndarray,
              contributions: np.ndarray, clip: float,
              min_ess_ratio: float) -> EstimateDiagnostics:
    n = len(weights)
    ess = effective_sample_size(weights)
    clipped = float(np.mean(raw > clip)) if n else 0.0
    total = float(np.abs(contributions).sum())
    max_share = float(np.abs(contributions).max() / total) if total > 0 else 0.0

    warnings = []
    if n and ess / n < min_ess_ratio:
        warnings.append(
            f"effective sample size {ess:.1f} is {ess / n:.1%} of {n} impressions; "
            "the estimate rests on a small subset of logs")
    if clipped > 0.05:
        warnings.append(
            f"{clipped:.1%} of weights hit the clip at {clip:g}; "
            "the estimate is biased toward the logging policy")
    if max_share > 0.1:
        warnings.append(
            f"a single impression carries {max_share:.1%} of the estimate")
    return EstimateDiagnostics(estimate, ess, n, clipped, max_share, warnings)


def ips(rewards, propensities, clip: float = 100.0,
        min_ess_ratio: float = 0.1,
        target_propensities=None) -> EstimateDiagnostics:
    """Clipped inverse propensity estimate, with diagnostics.

    Estimates the mean reward under the target policy (default: every item
    examined). Unbiased before clipping, but its variance is unbounded when
    logging propensities get small — read the diagnostics, not just the value.
    """
    r = as_finite_array(rewards, "rewards", ndim=1)
    w, raw = _weights(propensities, clip, target_propensities)
    if len(r) != len(w):
        raise FluxValidationError(
            f"rewards ({len(r)}) and propensities ({len(w)}) must align")
    contributions = r * w
    return _diagnose(float(np.mean(contributions)), w, raw, contributions,
                     clip, min_ess_ratio)


def snips(rewards, propensities, clip: float = 100.0,
          min_ess_ratio: float = 0.1,
          target_propensities=None) -> EstimateDiagnostics:
    """Self-normalized IPS: divides by the total weight instead of n.

    Slightly biased but far lower variance than plain IPS, and — unlike IPS —
    it cannot return a value outside the range of the observed rewards, which
    is why production A/B pipelines usually prefer it.
    """
    r = as_finite_array(rewards, "rewards", ndim=1)
    w, raw = _weights(propensities, clip, target_propensities)
    if len(r) != len(w):
        raise FluxValidationError(
            f"rewards ({len(r)}) and propensities ({len(w)}) must align")
    total = float(w.sum())
    estimate = float(np.sum(r * w) / total) if total > 0 else 0.0
    return _diagnose(estimate, w, raw, r * w, clip, min_ess_ratio)


class DoublyRobustEstimator:
    """Doubly robust off-policy evaluation.

    DR = mean( V_hat(x) + w * (reward - q_hat(x, a)) )

    where the first term is the reward model's expectation **under the target
    policy** and the second reweights only the model's residual on the action
    that was actually logged. It is consistent if *either* the reward model or
    the propensities are right — the practical reason to prefer it when
    neither can be fully trusted. When the model is good, the reweighted
    residual is small, so the variance blowup that plagues IPS is contained.

    The two reward-model quantities are genuinely different and mixing them up
    silently biases the estimate toward the logging policy, so
    `direct_value` must be supplied whenever a target policy is given:

    * `predicted_rewards[i]` = q_hat(x_i, a_i), the model on the logged action;
    * `direct_value[i]` = sum_a pi_target(a | x_i) q_hat(x_i, a).
    """

    def __init__(self, clip: float = 100.0, min_ess_ratio: float = 0.1):
        if clip <= 0:
            raise FluxValidationError(f"clip must be positive, got {clip}")
        self.clip = clip
        self.min_ess_ratio = min_ess_ratio

    def estimate(self, rewards, propensities, predicted_rewards,
                 target_propensities=None,
                 direct_value=None) -> EstimateDiagnostics:
        r = as_finite_array(rewards, "rewards", ndim=1)
        q = as_finite_array(predicted_rewards, "predicted_rewards", ndim=1)
        w, raw = _weights(propensities, self.clip, target_propensities)
        if not (len(r) == len(q) == len(w)):
            raise FluxValidationError(
                f"rewards ({len(r)}), predicted_rewards ({len(q)}) and "
                f"propensities ({len(w)}) must align")

        if direct_value is None:
            if target_propensities is not None:
                raise FluxValidationError(
                    "direct_value is required when target_propensities is given: "
                    "the direct-method term must be the reward model's "
                    "expectation under the target policy, "
                    "sum_a pi_target(a|x) q_hat(x, a), not its prediction on the "
                    "logged action. Substituting predicted_rewards biases the "
                    "estimate toward the logging policy.")
            v = q  # all-examined counterfactual: the item's own prediction
        else:
            v = as_finite_array(direct_value, "direct_value", ndim=1)
            if len(v) != len(r):
                raise FluxValidationError(
                    f"direct_value ({len(v)}) must align with rewards ({len(r)})")

        contributions = v + w * (r - q)
        return _diagnose(float(np.mean(contributions)), w, raw,
                         contributions, self.clip, self.min_ess_ratio)

    def compare(self, rewards, propensities, predicted_rewards,
                target_propensities=None, direct_value=None) -> dict:
        """DR alongside IPS and SNIPS — disagreement is itself a warning sign."""
        return {
            "dr": self.estimate(rewards, propensities, predicted_rewards,
                                target_propensities, direct_value),
            "ips": ips(rewards, propensities, self.clip, self.min_ess_ratio,
                       target_propensities),
            "snips": snips(rewards, propensities, self.clip, self.min_ess_ratio,
                           target_propensities),
        }
