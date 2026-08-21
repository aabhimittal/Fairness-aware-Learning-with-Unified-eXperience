# Advanced features

Beyond the core ranking pipeline, FLUX 0.4 adds four capabilities aimed at
what actually goes wrong once a feed is live: interests that move, interests
that harden, evaluations that lie, and fairness that leaks between axes.

## Temporal drift and filter-bubble detection

`InterestTrajectory` tracks a user's position on the Poincaré ball over
time, pulling the tracked point along the *geodesic* toward each new
observation. The pull is time-aware: after one `half_life` of silence the
old position has lost half its weight, so a user returning from a long
absence is not pinned to a stale profile.

The payoff is that hyperbolic movement decomposes into two components that
mean different things:

| Component | Meaning |
|---|---|
| **tangential** | sideways travel — a new topic at similar specificity |
| **radial** | outward travel — *narrowing* into an ever-finer niche |

Sustained outward drift is the geometric signature of a filter bubble, and
`bubble_score` is the fraction of movement that is outward. A Euclidean
embedding cannot express this: there is no boundary to move toward.

```python
from flux import InterestTrajectory

traj = InterestTrajectory([0.05, 0.0], half_life=3.0, timestamp=0.0)
for day, radius in enumerate([0.2, 0.4, 0.6, 0.75, 0.85], start=1):
    traj.observe([radius, 0.0], timestamp=day * 3.0)

report = traj.drift()
report.bubble_score   # +1.00 — all movement is outward
report.is_bubbling    # True
traj.predict(horizon=7.0)   # geodesic extrapolation, always inside the ball
```

A user moving the *same distance* sideways at constant radius scores near
zero and is not flagged — healthy exploration, not a bubble.

## Decoherence: interests crystallizing into habits

`MixedInterestState` generalizes the pure superposition to a density matrix,
which separates two things a pure state conflates: being genuinely torn
between interests (coherent, capable of interference) versus being uncertain
which interest a user has (a classical mixture).

`decohere(rate, dt)` damps the off-diagonal terms. Crucially the diagonal —
the user's actual interest probabilities — is untouched: what decays is the
*capacity to interfere*, which is what makes long-tenured accounts
predictable.

```python
from flux import MixedInterestState, QuantumAttention

state = MixedInterestState.from_attention(QuantumAttention(4, seed=1))
state.purity      # 1.000 — a pure superposition
state.decohere(rate=0.3, dt=10)
state.purity      # 0.332 — settled into a near-classical mixture
state.entropy()   # von Neumann entropy, in nats
```

## Social entanglement

`social_entanglement(alice, bob, strength)` builds a correlated joint state
and traces out each partner. The marginals come back *mixed*: the stronger
the coupling, the less definite either user's interests are on their own.
The returned entanglement entropy — provably identical for both marginals,
which the test suite asserts — quantifies how much of a user's profile is
explained by their community rather than themselves.

```python
marginal, _, entropy = social_entanglement(alice_state, bob_state, strength=0.6)
marginal.purity   # < 1.0: Alice is no longer a pure state
entropy           # nats of Alice's profile attributable to the coupling
```

## Robust off-policy estimation

`flux.robust` provides IPS, self-normalized IPS, and a doubly robust
estimator — each returning an `EstimateDiagnostics` rather than a bare
float, because the number alone cannot tell you whether it is trustworthy.

```python
from flux import DoublyRobustEstimator, ips

d = ips(rewards, logging_propensities)
d.estimate            # the value
d.ess_ratio           # what fraction of your logs it actually rests on
d.is_reliable         # False if any diagnostic tripped
d.warnings            # human-readable reasons
```

On logs where a single rare-propensity impression dominates, the estimate
looks plausible and is wildly wrong; the diagnostics say so:

```
estimate=10.000 (true value is 0.0)
WARNING: effective sample size 1.2 is 0.1% of 1000 impressions
WARNING: a single impression carries 100.0% of the estimate
```

!!! warning "Doubly robust needs two different reward-model quantities"
    DR is `mean( V_hat(x) + w * (reward − q_hat(x, a)) )`. The first term is
    the reward model's expectation **under the target policy**; the second
    reweights its residual on the **logged** action. Substituting `q_hat`
    for `V_hat` — the classic implementation bug — silently biases the
    estimate toward the logging policy. FLUX therefore requires
    `direct_value` whenever `target_propensities` is supplied, rather than
    guessing.

Weights are always `target_propensity / logging_propensity`, so passing the
logging policy as the target makes every estimator collapse to the naive
mean — the cheapest sanity check available, and one the suite asserts.

## Intersectional fairness

Real platforms owe parity along several axes at once, and balancing one axis
can quietly wreck another. `MultiAxisReranker` keeps a separate exposure
ledger per axis and scores each item by the weighted mean of its per-axis
deficits.

```python
from flux import MultiAxisReranker

reranker = MultiAxisReranker(
    {"tier": {"established": 0.5, "emerging": 0.5},
     "lang": {"en": 0.5, "es": 0.5}},
    fairness_weight=3.0,
)
reranker.rerank(scores, {"tier": tier_labels, "lang": lang_labels}, k=10)
reranker.parity_gaps()   # {'tier': 0.16, 'lang': 0.15}
reranker.worst_axis()    # alert on the worst axis, not the mean
```

Under a popularity bias favouring established *and* English content, pure
relevance gives both axes a 100/0 split; the intersectional re-ranker brings
both to roughly 65/35 simultaneously.

## Operational concerns

**State persistence.** A pod restart must not forget accumulated fairness
debts. `FluxEngine.to_dict()` / `from_dict()` round-trip the attention state
*and* the exposure ledger through plain JSON; `FairReranker`,
`QuantumAttention`, and `InterestTrajectory` each support the same.

**Health snapshots.** `FluxEngine.health()` returns the current parity gap,
realized exposure shares, targets, and interest distribution — JSON-ready
for a dashboard or alert rule.

**Validation.** Every entry point coerces lists and float32 alike, and
raises `FluxValidationError` with an actionable message (naming the
offending content id) on NaN, infinities, dimension mismatches, negative
slate sizes, or targets that do not sum to one. See
[`tests/test_edge_cases.py`](https://github.com/aabhimittal/Fairness-aware-Learning-with-Unified-eXperience/blob/main/tests/test_edge_cases.py)
for the full contract.

## Running the demo

```bash
python examples/advanced_features.py
```
