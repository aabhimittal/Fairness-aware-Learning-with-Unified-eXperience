"""FluxEngine: the unified ranking pipeline.

score = quantum-context-weighted hyperbolic relevance
      -> causally debiased by historical exposure
      -> fairness-aware re-ranked slate
"""

from dataclasses import dataclass, field

import numpy as np

from .attention import QuantumAttention
from .causal import IPSDebiaser
from .fairness import FairReranker
from .hyperbolic import PoincareBall
from .validation import FluxValidationError, as_finite_array, validate_k


@dataclass
class Content:
    id: str
    creator_group: str  # e.g. "emerging" | "established"
    embedding: np.ndarray  # point on the Poincare ball
    interest_affinity: np.ndarray  # affinity to each interest dimension
    logged_clicks: float = 0.0
    logged_rank: int = 0
    metadata: dict = field(default_factory=dict)


class FluxEngine:
    def __init__(self, n_interests: int, target_shares: dict,
                 curvature: float = 1.0, fairness_weight: float = 1.0,
                 seed: int = 0, strict_groups: bool = False):
        if not isinstance(n_interests, (int, np.integer)) or n_interests < 1:
            raise FluxValidationError(
                f"n_interests must be a positive integer, got {n_interests!r}")
        self.n_interests = int(n_interests)
        self.ball = PoincareBall(curvature)
        self.attention = QuantumAttention(n_interests, seed=seed)
        self.debiaser = IPSDebiaser()
        self.reranker = FairReranker(target_shares, fairness_weight, strict_groups)

    def relevance(self, user_point: np.ndarray, item: Content,
                  interest_weights: np.ndarray) -> float:
        """Blend geometric proximity with context-collapsed interest match."""
        geo = float(np.exp(-self.ball.dist(user_point, item.embedding)))
        interest = float(interest_weights @ item.interest_affinity)
        return geo * (0.5 + 0.5 * interest)

    def rank(self, user_point: np.ndarray, items: list, context: np.ndarray,
             k: int | None = None) -> list:
        """Produce a fair slate of Content for one user and context.

        Returns items in serving order. An empty catalog yields an empty
        slate rather than an error: a depleted candidate pool is an ordinary
        production condition, not a bug.
        """
        items = list(items)
        k = validate_k(k, len(items))
        if not items or k == 0:
            return []

        user_point = as_finite_array(user_point, "user_point", ndim=1)
        weights = self.attention.collapse(context)
        for pos, it in enumerate(items):
            affinity = as_finite_array(
                it.interest_affinity,
                f"items[{pos}] ({it.id!r}).interest_affinity", ndim=1)
            if affinity.shape != weights.shape:
                raise FluxValidationError(
                    f"items[{pos}] ({it.id!r}) has {affinity.shape[0]} interest "
                    f"affinities, engine expects {len(weights)}")
            embedding = as_finite_array(
                it.embedding, f"items[{pos}] ({it.id!r}).embedding", ndim=1)
            if embedding.shape != user_point.shape:
                raise FluxValidationError(
                    f"items[{pos}] ({it.id!r}) embedding has dimension "
                    f"{embedding.shape[0]}, user_point has {user_point.shape[0]}")

        raw = np.array([self.relevance(user_point, it, weights) for it in items])
        # correct raw scores by debiased engagement: items whose true (IPS)
        # appeal exceeds their logged appeal get boosted, and vice versa
        clicks = as_finite_array([it.logged_clicks for it in items],
                                 "logged_clicks", ndim=1)
        ranks = as_finite_array([it.logged_rank for it in items],
                                "logged_rank", ndim=1)
        if np.any(clicks < 0):
            raise FluxValidationError("logged_clicks must be non-negative")
        if np.any(ranks < 0):
            raise FluxValidationError("logged_rank must be non-negative")
        debiased = self.debiaser.debias(clicks, ranks)
        appeal = debiased / (debiased.max() + 1e-9) if debiased.max() > 0 else debiased
        scores = raw * (1.0 + appeal)
        order = self.reranker.rerank(scores, [it.creator_group for it in items], k=k)
        return [items[i] for i in order]

    def health(self) -> dict:
        """Servable snapshot of engine state for dashboards and alerting."""
        return {
            "parity_gap": self.reranker.parity_gap(),
            "exposure_shares": self.reranker.exposure_shares(),
            "target_shares": dict(self.reranker.target_shares),
            "interest_probabilities": self.attention.probabilities.tolist(),
        }

    def to_dict(self) -> dict:
        """Serialize engine state — attention *and* the amortized exposure
        ledger, so a restart does not silently reset fairness debts."""
        return {
            "n_interests": self.n_interests,
            "curvature": self.ball.c,
            "attention": self.attention.to_dict(),
            "reranker": self.reranker.to_dict(),
            "debiaser": {"position_decay": self.debiaser.position_decay,
                         "clip": self.debiaser.clip},
        }

    @classmethod
    def from_dict(cls, data: dict) -> "FluxEngine":
        engine = cls(data["n_interests"], data["reranker"]["target_shares"],
                     curvature=data["curvature"],
                     fairness_weight=data["reranker"]["fairness_weight"])
        engine.attention = QuantumAttention.from_dict(data["attention"])
        engine.reranker = FairReranker.from_dict(data["reranker"])
        engine.debiaser = IPSDebiaser(**data["debiaser"])
        return engine

    def feedback(self, engagement: np.ndarray):
        """Fold a per-interest engagement signal back into the user state."""
        self.attention.evolve(engagement)
