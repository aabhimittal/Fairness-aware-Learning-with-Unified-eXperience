"""Demo of the FLUX 0.4 features: drift detection, decoherence, entanglement,
robust off-policy estimation, and intersectional fairness.

    python examples/advanced_features.py
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np

from flux import (DoublyRobustEstimator, InterestTrajectory, MixedInterestState,
                  MultiAxisReranker, QuantumAttention, ips, snips,
                  social_entanglement)


def rule(title):
    print(f"\n{title}\n" + "-" * len(title))


rule("1. Temporal drift: filter bubble vs. healthy exploration")
narrowing = InterestTrajectory([0.05, 0.0], half_life=3.0, timestamp=0.0)
for day, radius in enumerate([0.2, 0.4, 0.6, 0.75, 0.85], start=1):
    narrowing.observe([radius, 0.0], timestamp=day * 3.0)

exploring = InterestTrajectory([0.5, 0.0], half_life=3.0, timestamp=0.0)
for day, angle in enumerate([0.3, 0.6, 0.9, 1.2, 1.5], start=1):
    exploring.observe([0.5 * np.cos(angle), 0.5 * np.sin(angle)],
                      timestamp=day * 3.0)

for name, traj in (("narrowing user", narrowing), ("exploring user", exploring)):
    d = traj.drift()
    print(f"{name:15s} velocity={d.velocity:.3f}  radial={d.radial_rate:+.3f}  "
          f"bubble={d.bubble_score:+.2f}  bubbling={d.is_bubbling}")
print("Both travelled a similar distance; only one moved *outward* into a niche.")

rule("2. Decoherence: interests crystallize into habits")
state = MixedInterestState.from_attention(QuantumAttention(4, seed=1))
print(f"day 0   purity={state.purity:.3f}  coherence={state.coherence:.3f}  "
      f"entropy={state.entropy():.3f}")
for day in (1, 3, 10):
    snapshot = MixedInterestState.from_attention(QuantumAttention(4, seed=1))
    snapshot.decohere(rate=0.3, dt=day)
    print(f"day {day:<3d} purity={snapshot.purity:.3f}  "
          f"coherence={snapshot.coherence:.3f}  entropy={snapshot.entropy():.3f}")
print("Interest *probabilities* are unchanged; what decays is the capacity to interfere.")

rule("3. Social entanglement: how much of you is your community?")
alice = QuantumAttention(4, seed=1).state
bob = QuantumAttention(4, seed=2).state
for strength in (0.0, 0.3, 0.6, 0.9):
    marginal, _, entropy = social_entanglement(alice, bob, strength)
    print(f"coupling={strength:.1f}  alice purity={marginal.purity:.3f}  "
          f"entanglement entropy={entropy:.3f} nats")
print("At zero coupling Alice is a pure state; coupling makes her interests")
print("undefined without reference to Bob's.")

rule("4. Robust off-policy estimation with honest diagnostics")
# A well-specified off-policy problem: 3 arms with known CTRs, a logging
# policy that mostly served the worst arm, and a candidate policy that
# prefers the best one. The ground truth is therefore known exactly.
rng = np.random.default_rng(0)
n = 50_000
true_ctr = np.array([0.50, 0.30, 0.10])
logging_policy = np.array([0.10, 0.30, 0.60])
target_policy = np.array([0.60, 0.30, 0.10])
truth = float(target_policy @ true_ctr)

arms = rng.choice(3, size=n, p=logging_policy)
rewards = (rng.random(n) < true_ctr[arms]).astype(float)
# a biased-but-useful reward model, evaluated two ways: on the logged action
# (for the residual) and in expectation under the candidate policy (the
# direct-method term). Conflating the two is the classic DR implementation bug.
q_hat = true_ctr + 0.05
reward_model = q_hat[arms]
direct_value = np.full(n, float(target_policy @ q_hat))

dr = DoublyRobustEstimator(clip=50.0)
print(f"true value of the candidate policy: {truth:.4f}")
for name, d in dr.compare(rewards, logging_policy[arms], reward_model,
                          target_propensities=target_policy[arms],
                          direct_value=direct_value).items():
    print(f"{name:6s} estimate={d.estimate:.4f}  error={abs(d.estimate - truth):.4f}  "
          f"ESS={d.effective_sample_size:8.1f} ({d.ess_ratio:.1%})  "
          f"reliable={d.is_reliable}")
print("The naive (unweighted) average would say "
      f"{rewards.mean():.4f} — it measures the logging policy, not the candidate.")

print("\nNow the same estimator on logs where one impression dominates:")
bad_p = np.concatenate([np.full(999, 0.9), [1e-4]])
bad_r = np.concatenate([np.zeros(999), [1.0]])
diag = ips(bad_r, bad_p, clip=1e6)
print(f"  estimate={diag.estimate:.3f} (true value is 0.0)")
for warning in diag.warnings:
    print(f"  WARNING: {warning}")

rule("5. Intersectional fairness: two axes at once")
n = 300
tier = list(rng.choice(["established", "emerging"], n))
lang = list(rng.choice(["en", "es"], n))
# popularity bias favours established AND English content
scores = rng.random(n) + np.array([0.5 * (t == "established") + 0.5 * (l == "en")
                                   for t, l in zip(tier, lang)])

axes = {"tier": {"established": 0.5, "emerging": 0.5},
        "lang": {"en": 0.5, "es": 0.5}}


def serve(weight, rounds=40):
    reranker = MultiAxisReranker(axes, fairness_weight=weight)
    for _ in range(rounds):
        reranker.rerank(scores, {"tier": tier, "lang": lang}, k=10)
    return reranker


for label, weight in (("pure relevance", 0.0), ("intersectional", 3.0)):
    reranker = serve(weight)
    print(f"{label}:")
    for axis, shares in sorted(reranker.exposure_shares().items()):
        rendered = ", ".join(f"{g}={v:.2f}" for g, v in sorted(shares.items()))
        print(f"  {axis:5s} {rendered}   gap={reranker.parity_gaps()[axis]:.3f}")
print("Balancing one axis alone would have let the other drift; both move together.")
