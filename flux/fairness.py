"""Fairness-aware exposure re-ranking.

Pure relevance ranking concentrates exposure on already-popular creators
(rich-get-richer). `FairReranker` greedily rebuilds the slate so that each
creator group's cumulative exposure tracks its target share (amortized
exposure parity), trading at most a bounded amount of relevance per slot.

`MultiAxisReranker` extends this to *intersectional* fairness: real
platforms owe parity along several axes at once (creator tenure, language,
region), and a slate that balances one axis can quietly wreck another.
"""

from collections import defaultdict

import numpy as np

from .validation import (FluxValidationError, as_finite_array, validate_k,
                         validate_target_shares)


# position-discounted exposure, as in DCG
def _exposure(rank: int) -> float:
    return 1.0 / np.log2(rank + 2.0)


def _check_groups(groups, n: int, known: set, strict: bool) -> list:
    groups = list(groups)
    if len(groups) != n:
        raise FluxValidationError(
            f"scores ({n}) and groups ({len(groups)}) must align")
    if strict:
        unknown = {g for g in groups if g not in known}
        if unknown:
            raise FluxValidationError(
                f"groups {sorted(map(str, unknown))} have no target share; pass "
                "strict_groups=False to serve them with a zero target")
    return groups


class FairReranker:
    def __init__(self, target_shares: dict, fairness_weight: float = 1.0,
                 strict_groups: bool = False):
        """target_shares: {group: desired fraction of total exposure}, summing to 1.
        fairness_weight: 0 = pure relevance, larger = stricter parity.
        strict_groups: reject items whose group has no declared target (by
        default such groups are served but treated as owed nothing, which is
        usually what you want when a new creator tier appears mid-deploy)."""
        self.target_shares = validate_target_shares(target_shares)
        if not np.isfinite(fairness_weight) or fairness_weight < 0:
            raise FluxValidationError(
                f"fairness_weight must be non-negative and finite, got {fairness_weight}")
        self.fairness_weight = float(fairness_weight)
        self.strict_groups = strict_groups
        self.cum_exposure = defaultdict(float)  # amortized across calls

    def _deficit(self, group: str) -> float:
        """How under-exposed a group is vs. its target (positive = owed)."""
        total = sum(self.cum_exposure.values())
        if total == 0:
            return self.target_shares.get(group, 0.0)
        share = self.cum_exposure[group] / total
        return self.target_shares.get(group, 0.0) - share

    def rerank(self, scores: np.ndarray, groups: list, k: int | None = None) -> list:
        """Return item indices ordered fairly.

        Greedy: at each slot pick argmax(relevance + weight * group deficit),
        updating cumulative exposure as slots fill. Deficits are recomputed
        once per slot over the distinct groups (few) rather than per candidate
        item (many), so the cost is O(k * n) rather than O(k * n * |groups|).
        """
        scores = as_finite_array(scores, "scores", ndim=1, allow_empty=True)
        groups = _check_groups(groups, len(scores), set(self.target_shares),
                               self.strict_groups)
        k = validate_k(k, len(scores))
        if k == 0:
            return []

        distinct = list(dict.fromkeys(groups))
        index_of = {g: i for i, g in enumerate(distinct)}
        group_idx = np.fromiter((index_of[g] for g in groups), dtype=int,
                                count=len(groups))
        available = np.ones(len(scores), dtype=bool)

        slate = []
        for slot in range(k):
            deficits = np.array([self._deficit(g) for g in distinct])
            values = scores + self.fairness_weight * deficits[group_idx]
            values = np.where(available, values, -np.inf)
            best = int(np.argmax(values))
            slate.append(best)
            available[best] = False
            self.cum_exposure[groups[best]] += _exposure(slot)
        return slate

    def exposure_shares(self) -> dict:
        """Realized cumulative exposure share per group."""
        total = sum(self.cum_exposure.values())
        if total == 0:
            return {}
        return {g: e / total for g, e in self.cum_exposure.items()}

    def parity_gap(self) -> float:
        """Largest absolute gap between realized and target share.

        The single number to alert on: 0 is perfect parity, and it accounts
        for groups that have received no exposure at all.
        """
        shares = self.exposure_shares()
        if not shares:
            return max(self.target_shares.values(), default=0.0)
        groups = set(shares) | set(self.target_shares)
        return max(abs(shares.get(g, 0.0) - self.target_shares.get(g, 0.0))
                   for g in groups)

    def reset(self):
        """Forget accumulated exposure (e.g. at the start of a new epoch)."""
        self.cum_exposure = defaultdict(float)

    def to_dict(self) -> dict:
        return {
            "target_shares": dict(self.target_shares),
            "fairness_weight": self.fairness_weight,
            "strict_groups": self.strict_groups,
            "cum_exposure": dict(self.cum_exposure),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "FairReranker":
        obj = cls(data["target_shares"], data["fairness_weight"],
                  data.get("strict_groups", False))
        obj.cum_exposure = defaultdict(float, data.get("cum_exposure", {}))
        return obj


class MultiAxisReranker:
    """Intersectional exposure parity across several protected axes at once.

    Each axis carries its own target shares and its own cumulative exposure
    ledger. At every slot an item's fairness bonus is the *weighted mean* of
    its per-axis deficits, so an item that is under-exposed on two axes
    outranks one that is under-exposed on a single axis — and balancing
    creator tenure can no longer be achieved by quietly starving a language.
    """

    def __init__(self, axis_targets: dict, fairness_weight: float = 1.0,
                 axis_weights: dict | None = None, strict_groups: bool = False):
        if not isinstance(axis_targets, dict) or not axis_targets:
            raise FluxValidationError("axis_targets must be a non-empty dict")
        self.axes = {
            axis: FairReranker(targets, fairness_weight, strict_groups)
            for axis, targets in axis_targets.items()
        }
        if not np.isfinite(fairness_weight) or fairness_weight < 0:
            raise FluxValidationError(
                f"fairness_weight must be non-negative and finite, got {fairness_weight}")
        self.fairness_weight = float(fairness_weight)

        weights = {axis: 1.0 for axis in self.axes} if axis_weights is None \
            else dict(axis_weights)
        unknown = set(weights) - set(self.axes)
        if unknown:
            raise FluxValidationError(
                f"axis_weights names unknown axes: {sorted(map(str, unknown))}")
        missing = set(self.axes) - set(weights)
        if missing:
            raise FluxValidationError(
                f"axis_weights missing axes: {sorted(map(str, missing))}")
        total = float(sum(weights.values()))
        if total <= 0 or not np.isfinite(total):
            raise FluxValidationError("axis_weights must sum to a positive finite value")
        self.axis_weights = {a: w / total for a, w in weights.items()}

    def rerank(self, scores: np.ndarray, item_groups: dict,
               k: int | None = None) -> list:
        """item_groups: {axis: [group label per item]} for every configured axis."""
        scores = as_finite_array(scores, "scores", ndim=1, allow_empty=True)
        if set(item_groups) != set(self.axes):
            raise FluxValidationError(
                f"item_groups must cover exactly the axes {sorted(self.axes)}, "
                f"got {sorted(map(str, item_groups))}")
        n = len(scores)
        labels = {
            axis: _check_groups(item_groups[axis], n,
                                set(self.axes[axis].target_shares),
                                self.axes[axis].strict_groups)
            for axis in self.axes
        }
        k = validate_k(k, n)
        if k == 0:
            return []

        distinct, index_of, group_idx = {}, {}, {}
        for axis, labs in labels.items():
            distinct[axis] = list(dict.fromkeys(labs))
            index_of[axis] = {g: i for i, g in enumerate(distinct[axis])}
            group_idx[axis] = np.fromiter((index_of[axis][g] for g in labs),
                                          dtype=int, count=n)

        available = np.ones(n, dtype=bool)
        slate = []
        for slot in range(k):
            bonus = np.zeros(n)
            for axis, reranker in self.axes.items():
                deficits = np.array([reranker._deficit(g) for g in distinct[axis]])
                bonus += self.axis_weights[axis] * deficits[group_idx[axis]]
            values = np.where(available, scores + self.fairness_weight * bonus,
                              -np.inf)
            best = int(np.argmax(values))
            slate.append(best)
            available[best] = False
            for axis, reranker in self.axes.items():
                reranker.cum_exposure[labels[axis][best]] += _exposure(slot)
        return slate

    def exposure_shares(self) -> dict:
        """{axis: {group: realized share}}."""
        return {axis: r.exposure_shares() for axis, r in self.axes.items()}

    def parity_gaps(self) -> dict:
        """{axis: largest gap from target} — alert on the worst axis, not the mean."""
        return {axis: r.parity_gap() for axis, r in self.axes.items()}

    def worst_axis(self) -> tuple:
        """(axis, gap) for the axis furthest from its target."""
        gaps = self.parity_gaps()
        axis = max(gaps, key=gaps.get)
        return axis, gaps[axis]

    def reset(self):
        for reranker in self.axes.values():
            reranker.reset()
