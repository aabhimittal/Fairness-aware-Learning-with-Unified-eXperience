"""Industrial edge cases.

Every case here is something a production ranking service actually meets:
an emptied candidate pool, a model server emitting NaN, an embedding that
has drifted onto the boundary of the ball, a creator tier that appeared
mid-deploy, a logging bug that reports rank 10_000. The contract under test
is that FLUX either handles it correctly or fails loudly — never that it
quietly serves a corrupt slate.
"""

import json
import unittest

import numpy as np

from flux import (Content, FairReranker, FluxEngine, FluxValidationError,
                  IPSDebiaser, MixedInterestState, MultiAxisReranker,
                  PoincareBall, QuantumAttention, effective_sample_size, ips,
                  snips, social_entanglement)
from flux.robust import DoublyRobustEstimator
from flux.temporal import InterestTrajectory


def make_items(n, dim=2, n_interests=3, groups=("a", "b")):
    rng = np.random.default_rng(0)
    return [Content(id=f"c{i}", creator_group=groups[i % len(groups)],
                    embedding=rng.normal(0, 0.1, size=dim),
                    interest_affinity=np.abs(rng.normal(size=n_interests)),
                    logged_clicks=float(i % 4), logged_rank=i % 5)
            for i in range(n)]


class TestDegenerateCatalogs(unittest.TestCase):
    """Empty pools, single items, and slate sizes that do not fit."""

    def setUp(self):
        self.engine = FluxEngine(3, {"a": 0.5, "b": 0.5}, seed=0)
        self.user = np.array([0.05, 0.0])
        self.context = np.array([1.0, 1.0, 1.0])

    def test_empty_catalog_returns_empty_slate(self):
        self.assertEqual(self.engine.rank(self.user, [], self.context), [])

    def test_k_zero_returns_empty_slate(self):
        items = make_items(5)
        self.assertEqual(self.engine.rank(self.user, items, self.context, k=0), [])

    def test_k_larger_than_catalog_is_clamped(self):
        items = make_items(5)
        self.assertEqual(len(self.engine.rank(self.user, items, self.context, k=99)), 5)

    def test_single_item_catalog(self):
        slate = self.engine.rank(self.user, make_items(1), self.context)
        self.assertEqual(len(slate), 1)

    def test_negative_k_is_rejected(self):
        with self.assertRaises(FluxValidationError):
            self.engine.rank(self.user, make_items(3), self.context, k=-1)

    def test_non_integer_k_is_rejected(self):
        for bad in (2.5, "3", True):
            with self.assertRaises(FluxValidationError):
                self.engine.rank(self.user, make_items(3), self.context, k=bad)

    def test_slate_never_repeats_an_item(self):
        items = make_items(30)
        slate = self.engine.rank(self.user, items, self.context, k=30)
        self.assertEqual(len({c.id for c in slate}), 30)


class TestCorruptUpstreamData(unittest.TestCase):
    """NaN and infinity from a misbehaving feature store or model server."""

    def setUp(self):
        self.engine = FluxEngine(3, {"a": 0.5, "b": 0.5}, seed=0)
        self.context = np.array([1.0, 1.0, 1.0])

    def test_nan_user_point_is_rejected(self):
        with self.assertRaises(FluxValidationError):
            self.engine.rank(np.array([np.nan, 0.0]), make_items(3), self.context)

    def test_infinite_user_point_is_rejected(self):
        with self.assertRaises(FluxValidationError):
            self.engine.rank(np.array([np.inf, 0.0]), make_items(3), self.context)

    def test_nan_item_embedding_is_rejected_with_item_id(self):
        items = make_items(3)
        items[1].embedding = np.array([np.nan, 0.0])
        with self.assertRaises(FluxValidationError) as ctx:
            self.engine.rank(np.array([0.05, 0.0]), items, self.context)
        self.assertIn("c1", str(ctx.exception))  # names the offending item

    def test_nan_context_is_rejected(self):
        with self.assertRaises(FluxValidationError):
            self.engine.rank(np.array([0.05, 0.0]), make_items(3),
                             np.array([1.0, np.nan, 1.0]))

    def test_nan_scores_rejected_by_reranker(self):
        r = FairReranker({"a": 1.0})
        with self.assertRaises(FluxValidationError):
            r.rerank(np.array([1.0, np.nan]), ["a", "a"])

    def test_mismatched_embedding_dimension_is_rejected(self):
        items = make_items(3, dim=2)
        items[2].embedding = np.array([0.1, 0.2, 0.3])
        with self.assertRaises(FluxValidationError):
            self.engine.rank(np.array([0.05, 0.0]), items, self.context)

    def test_mismatched_interest_dimension_is_rejected(self):
        items = make_items(3, n_interests=3)
        items[0].interest_affinity = np.array([0.5, 0.5])
        with self.assertRaises(FluxValidationError):
            self.engine.rank(np.array([0.05, 0.0]), items, self.context)

    def test_negative_logged_clicks_rejected(self):
        items = make_items(3)
        items[0].logged_clicks = -5.0
        with self.assertRaises(FluxValidationError):
            self.engine.rank(np.array([0.05, 0.0]), items, self.context)

    def test_list_inputs_are_accepted(self):
        """Callers deserializing JSON pass lists, not arrays."""
        slate = self.engine.rank([0.05, 0.0], make_items(3), [1.0, 1.0, 1.0])
        self.assertEqual(len(slate), 3)

    def test_float32_inputs_are_accepted(self):
        slate = self.engine.rank(np.array([0.05, 0.0], dtype=np.float32),
                                 make_items(3),
                                 np.array([1.0, 1.0, 1.0], dtype=np.float32))
        self.assertEqual(len(slate), 3)


class TestGeometryBoundaries(unittest.TestCase):
    """Points on or beyond the boundary of the Poincare ball."""

    def setUp(self):
        self.ball = PoincareBall()

    def test_point_outside_ball_is_projected_inside(self):
        p = self.ball.project(np.array([5.0, 5.0]))
        self.assertLess(np.linalg.norm(p), 1.0)

    def test_distance_at_boundary_is_finite(self):
        near = self.ball.project(np.array([0.9999999, 0.0]))
        d = self.ball.dist(np.zeros(2), near)
        self.assertTrue(np.isfinite(d))

    def test_distance_between_two_boundary_points_is_finite(self):
        a = self.ball.project(np.array([1.0 - 1e-12, 0.0]))
        b = self.ball.project(np.array([-1.0 + 1e-12, 0.0]))
        self.assertTrue(np.isfinite(self.ball.dist(a, b)))

    def test_distance_to_self_is_zero(self):
        x = np.array([0.3, -0.2])
        self.assertAlmostEqual(float(self.ball.dist(x, x)), 0.0, places=9)

    def test_distance_is_symmetric(self):
        x, y = np.array([0.3, -0.2]), np.array([-0.1, 0.5])
        self.assertAlmostEqual(float(self.ball.dist(x, y)),
                               float(self.ball.dist(y, x)), places=9)

    def test_triangle_inequality_holds(self):
        rng = np.random.default_rng(0)
        for _ in range(50):
            x, y, z = (self.ball.project(rng.normal(0, 0.4, size=3))
                       for _ in range(3))
            self.assertLessEqual(float(self.ball.dist(x, z)),
                                 float(self.ball.dist(x, y))
                                 + float(self.ball.dist(y, z)) + 1e-6)

    def test_zero_vector_operations_are_stable(self):
        z = np.zeros(3)
        self.assertTrue(np.all(np.isfinite(self.ball.logmap0(z))))
        self.assertTrue(np.all(np.isfinite(self.ball.expmap0(z))))
        self.assertAlmostEqual(float(self.ball.hierarchy_level(z)), 0.0, places=9)

    def test_geodesic_endpoints_and_midpoint(self):
        x, y = np.array([0.1, 0.0]), np.array([0.0, 0.4])
        np.testing.assert_allclose(self.ball.geodesic(x, y, 0.0), x, atol=1e-6)
        np.testing.assert_allclose(self.ball.geodesic(x, y, 1.0), y, atol=1e-6)
        mid = self.ball.geodesic(x, y, 0.5)
        self.assertAlmostEqual(float(self.ball.dist(x, mid)),
                               float(self.ball.dist(mid, y)), places=6)

    def test_geodesic_extrapolation_stays_inside_ball(self):
        x, y = np.array([0.1, 0.0]), np.array([0.5, 0.0])
        far = self.ball.geodesic(x, y, 500.0)
        self.assertLess(np.linalg.norm(far), 1.0)

    def test_expmap_logmap_are_inverse(self):
        x, y = np.array([0.2, -0.1]), np.array([-0.3, 0.4])
        np.testing.assert_allclose(self.ball.expmap(x, self.ball.logmap(x, y)),
                                   y, atol=1e-6)

    def test_invalid_curvature_rejected(self):
        for bad in (0.0, -1.0):
            with self.assertRaises(ValueError):
                PoincareBall(bad)


class TestFairnessEdgeCases(unittest.TestCase):
    def test_targets_must_sum_to_one(self):
        with self.assertRaises(FluxValidationError):
            FairReranker({"a": 0.5, "b": 0.2})

    def test_negative_target_rejected(self):
        with self.assertRaises(FluxValidationError):
            FairReranker({"a": 1.5, "b": -0.5})

    def test_empty_targets_rejected(self):
        with self.assertRaises(FluxValidationError):
            FairReranker({})

    def test_unknown_group_served_with_zero_target_by_default(self):
        r = FairReranker({"a": 1.0})
        slate = r.rerank(np.array([0.1, 0.9]), ["a", "surprise"], k=2)
        self.assertEqual(sorted(slate), [0, 1])

    def test_unknown_group_rejected_in_strict_mode(self):
        r = FairReranker({"a": 1.0}, strict_groups=True)
        with self.assertRaises(FluxValidationError) as ctx:
            r.rerank(np.array([0.1, 0.9]), ["a", "surprise"])
        self.assertIn("surprise", str(ctx.exception))

    def test_all_items_in_one_group_does_not_hang(self):
        r = FairReranker({"a": 0.5, "b": 0.5}, fairness_weight=10.0)
        slate = r.rerank(np.arange(5.0), ["a"] * 5, k=5)
        self.assertEqual(sorted(slate), list(range(5)))
        # a group with no items cannot be compensated; the gap must be visible
        self.assertAlmostEqual(r.parity_gap(), 0.5, places=6)

    def test_scores_and_groups_must_align(self):
        r = FairReranker({"a": 1.0})
        with self.assertRaises(FluxValidationError):
            r.rerank(np.array([1.0, 2.0]), ["a"])

    def test_zero_fairness_weight_is_pure_relevance(self):
        r = FairReranker({"a": 0.5, "b": 0.5}, fairness_weight=0.0)
        scores = np.array([0.1, 0.9, 0.5])
        self.assertEqual(r.rerank(scores, ["a", "b", "b"], k=3), [1, 2, 0])

    def test_negative_fairness_weight_rejected(self):
        with self.assertRaises(FluxValidationError):
            FairReranker({"a": 1.0}, fairness_weight=-1.0)

    def test_identical_scores_produce_a_valid_permutation(self):
        r = FairReranker({"a": 0.5, "b": 0.5}, fairness_weight=1.0)
        slate = r.rerank(np.zeros(6), ["a", "b"] * 3, k=6)
        self.assertEqual(sorted(slate), list(range(6)))

    def test_exposure_accumulates_across_calls(self):
        r = FairReranker({"a": 0.5, "b": 0.5})
        r.rerank(np.array([1.0, 0.0]), ["a", "b"], k=1)
        first = dict(r.cum_exposure)
        r.rerank(np.array([1.0, 0.0]), ["a", "b"], k=1)
        self.assertGreater(r.cum_exposure["a"], first["a"])

    def test_reset_clears_the_ledger(self):
        r = FairReranker({"a": 0.5, "b": 0.5})
        r.rerank(np.array([1.0, 0.0]), ["a", "b"], k=2)
        r.reset()
        self.assertEqual(r.exposure_shares(), {})

    def test_state_survives_a_json_round_trip(self):
        r = FairReranker({"a": 0.5, "b": 0.5}, fairness_weight=2.0)
        r.rerank(np.array([1.0, 0.0, 0.5]), ["a", "b", "a"], k=3)
        restored = FairReranker.from_dict(json.loads(json.dumps(r.to_dict())))
        self.assertEqual(restored.exposure_shares(), r.exposure_shares())
        self.assertEqual(restored.fairness_weight, r.fairness_weight)

    def test_parity_gap_before_any_traffic(self):
        self.assertAlmostEqual(FairReranker({"a": 0.7, "b": 0.3}).parity_gap(), 0.7)


class TestIntersectionalFairness(unittest.TestCase):
    def setUp(self):
        self.axes = {"tier": {"established": 0.5, "emerging": 0.5},
                     "lang": {"en": 0.5, "es": 0.5}}

    def test_missing_axis_in_item_groups_rejected(self):
        m = MultiAxisReranker(self.axes)
        with self.assertRaises(FluxValidationError):
            m.rerank(np.array([1.0, 2.0]), {"tier": ["established", "emerging"]})

    def test_unknown_axis_weight_rejected(self):
        with self.assertRaises(FluxValidationError):
            MultiAxisReranker(self.axes, axis_weights={"tier": 1.0, "ghost": 1.0})

    def test_missing_axis_weight_rejected(self):
        with self.assertRaises(FluxValidationError):
            MultiAxisReranker(self.axes, axis_weights={"tier": 1.0})

    def test_balances_both_axes_better_than_single_axis_reranking(self):
        """The point of intersectionality: fixing one axis must not wreck another."""
        rng = np.random.default_rng(0)
        n = 200
        tier = list(rng.choice(["established", "emerging"], n))
        lang = list(rng.choice(["en", "es"], n))
        # popularity bias favours established *and* English content
        scores = rng.random(n) + np.array(
            [0.5 * (t == "established") + 0.5 * (l == "en")
             for t, l in zip(tier, lang)])

        multi = MultiAxisReranker(self.axes, fairness_weight=3.0)
        for _ in range(40):
            multi.rerank(scores, {"tier": tier, "lang": lang}, k=10)

        single = FairReranker({"established": 0.5, "emerging": 0.5},
                              fairness_weight=3.0)
        lang_ledger = FairReranker({"en": 0.5, "es": 0.5}, fairness_weight=0.0)
        for _ in range(40):
            slate = single.rerank(scores, tier, k=10)
            for slot, i in enumerate(slate):
                lang_ledger.cum_exposure[lang[i]] += 1.0 / np.log2(slot + 2.0)

        multi_lang_gap = multi.parity_gaps()["lang"]
        self.assertLess(multi_lang_gap, lang_ledger.parity_gap())
        self.assertLess(max(multi.parity_gaps().values()), 0.35)

    def test_worst_axis_reports_the_largest_gap(self):
        m = MultiAxisReranker(self.axes)
        m.rerank(np.array([1.0, 0.5]), {"tier": ["established", "established"],
                                        "lang": ["en", "es"]}, k=2)
        axis, gap = m.worst_axis()
        self.assertEqual(axis, "tier")  # lang is balanced, tier is not
        self.assertGreater(gap, 0.0)

    def test_empty_and_zero_k_slates(self):
        m = MultiAxisReranker(self.axes)
        self.assertEqual(m.rerank(np.array([]), {"tier": [], "lang": []}), [])
        self.assertEqual(m.rerank(np.array([1.0]), {"tier": ["established"],
                                                    "lang": ["en"]}, k=0), [])


class TestCausalEdgeCases(unittest.TestCase):
    def test_empty_logs_produce_zero_not_nan(self):
        d = IPSDebiaser()
        self.assertEqual(len(d.debias(np.array([]), np.array([]))), 0)

    def test_extreme_rank_from_a_logging_bug_is_clipped(self):
        """A rank of 10_000 implies propensity ~0; the clip must bound it."""
        d = IPSDebiaser(position_decay=0.7, clip=20.0)
        w = d.debias(np.array([1.0]), np.array([10_000]))
        self.assertLessEqual(float(w[0]), 20.0)
        self.assertTrue(np.isfinite(w[0]))

    def test_rank_zero_has_unit_propensity(self):
        self.assertAlmostEqual(float(IPSDebiaser().propensity(np.array([0]))[0]), 1.0)

    def test_decay_of_one_means_no_position_bias(self):
        d = IPSDebiaser(position_decay=1.0)
        np.testing.assert_allclose(d.propensity(np.array([0, 5, 50])), 1.0)

    def test_invalid_decay_rejected(self):
        for bad in (0.0, -0.1, 1.5):
            with self.assertRaises(ValueError):
                IPSDebiaser(position_decay=bad)

    def test_all_zero_clicks_estimate_zero_ctr(self):
        d = IPSDebiaser()
        self.assertEqual(d.estimate_ctr(np.zeros(10), np.arange(10)), 0.0)


class TestRobustEstimators(unittest.TestCase):
    def test_target_equal_to_logging_recovers_the_naive_mean(self):
        """The cheapest correctness check: identical policies => weights of 1."""
        rng = np.random.default_rng(0)
        p = rng.uniform(0.05, 1.0, 500)
        r = rng.random(500)
        self.assertAlmostEqual(ips(r, p, target_propensities=p).estimate,
                               float(r.mean()), places=9)
        self.assertAlmostEqual(snips(r, p, target_propensities=p).estimate,
                               float(r.mean()), places=9)

    def test_snips_stays_within_the_reward_range(self):
        rng = np.random.default_rng(1)
        p = rng.choice([0.9, 0.01], 1000)
        r = (rng.random(1000) < 0.3).astype(float)
        est = snips(r, p, clip=1e9).estimate
        self.assertGreaterEqual(est, r.min())
        self.assertLessEqual(est, r.max())

    def test_doubly_robust_recovers_a_known_policy_value(self):
        """A fully specified off-policy problem where the truth is computable."""
        rng = np.random.default_rng(2)
        n = 40_000
        true_ctr = np.array([0.5, 0.3, 0.1])
        logging_policy = np.array([0.1, 0.3, 0.6])
        target_policy = np.array([0.6, 0.3, 0.1])
        truth = float(target_policy @ true_ctr)

        arms = rng.choice(3, size=n, p=logging_policy)
        rewards = (rng.random(n) < true_ctr[arms]).astype(float)
        q_hat = true_ctr + 0.05  # biased but informative reward model
        dr = DoublyRobustEstimator(clip=50.0)
        estimate = dr.estimate(
            rewards, logging_policy[arms], q_hat[arms],
            target_propensities=target_policy[arms],
            direct_value=np.full(n, float(target_policy @ q_hat))).estimate
        self.assertLess(abs(estimate - truth), 0.02)
        # and it beats the naive average, which measures the logging policy
        self.assertLess(abs(estimate - truth), abs(float(rewards.mean()) - truth))

    def test_direct_value_is_required_for_a_target_policy(self):
        """Passing q_hat as the direct term is the classic DR bug — reject it."""
        dr = DoublyRobustEstimator()
        with self.assertRaises(FluxValidationError) as ctx:
            dr.estimate(np.array([1.0, 0.0]), np.array([0.5, 0.5]),
                        np.array([0.4, 0.4]),
                        target_propensities=np.array([0.8, 0.2]))
        self.assertIn("direct_value", str(ctx.exception))

    def test_direct_value_optional_for_the_all_examined_counterfactual(self):
        dr = DoublyRobustEstimator()
        d = dr.estimate(np.array([1.0, 0.0]), np.array([0.5, 0.5]),
                        np.array([0.4, 0.4]))
        self.assertTrue(np.isfinite(d.estimate))

    def test_misaligned_direct_value_rejected(self):
        dr = DoublyRobustEstimator()
        with self.assertRaises(FluxValidationError):
            dr.estimate(np.array([1.0, 0.0]), np.array([0.5, 0.5]),
                        np.array([0.4, 0.4]),
                        target_propensities=np.array([0.5, 0.5]),
                        direct_value=np.array([0.4]))

    def test_zero_propensity_is_rejected(self):
        with self.assertRaises(FluxValidationError):
            ips(np.array([1.0]), np.array([0.0]))

    def test_propensity_above_one_is_rejected(self):
        with self.assertRaises(FluxValidationError):
            ips(np.array([1.0]), np.array([1.5]))

    def test_misaligned_lengths_rejected(self):
        with self.assertRaises(FluxValidationError):
            ips(np.array([1.0, 2.0]), np.array([0.5]))

    def test_effective_sample_size_of_uniform_weights_is_n(self):
        self.assertAlmostEqual(effective_sample_size(np.ones(64)), 64.0)

    def test_effective_sample_size_of_empty_is_zero(self):
        self.assertEqual(effective_sample_size(np.array([])), 0.0)

    def test_single_dominant_impression_is_flagged_unreliable(self):
        """The failure mode that silently breaks production A/B readouts."""
        p = np.concatenate([np.full(999, 0.9), [1e-4]])
        r = np.concatenate([np.zeros(999), [1.0]])
        d = ips(r, p, clip=1e6)
        self.assertFalse(d.is_reliable)
        self.assertLess(d.ess_ratio, 0.01)
        self.assertGreater(d.max_weight_share, 0.9)

    def test_healthy_logs_are_reported_reliable(self):
        rng = np.random.default_rng(3)
        p = rng.uniform(0.4, 0.9, 2000)
        d = ips((rng.random(2000) < 0.3).astype(float), p, target_propensities=p)
        self.assertTrue(d.is_reliable)
        self.assertGreater(d.ess_ratio, 0.9)

    def test_diagnostics_serialize(self):
        d = ips(np.array([1.0, 0.0]), np.array([0.5, 0.5]))
        self.assertIn("ess_ratio", json.loads(json.dumps(d.as_dict())))


class TestQuantumStateEdgeCases(unittest.TestCase):
    def setUp(self):
        self.att = QuantumAttention(4, seed=0)

    def test_zero_context_falls_back_to_uniform(self):
        p = self.att.collapse(np.zeros(4))
        np.testing.assert_allclose(p, 0.25, atol=1e-9)

    def test_negative_context_rejected(self):
        with self.assertRaises(FluxValidationError):
            self.att.collapse(np.array([1.0, -1.0, 1.0, 1.0]))

    def test_wrong_context_length_rejected(self):
        with self.assertRaises(FluxValidationError):
            self.att.collapse(np.array([1.0, 1.0]))

    def test_collapse_always_returns_a_distribution(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            p = self.att.collapse(np.abs(rng.normal(size=4)) * 1e-9)
            self.assertAlmostEqual(float(p.sum()), 1.0, places=9)
            self.assertTrue(np.all(p >= 0))

    def test_state_stays_normalized_under_repeated_feedback(self):
        rng = np.random.default_rng(0)
        for _ in range(200):
            self.att.evolve(rng.normal(size=4))
            self.assertAlmostEqual(float(np.linalg.norm(self.att.state)), 1.0,
                                   places=9)

    def test_extreme_engagement_does_not_produce_nan(self):
        self.att.evolve(np.array([1e6, -1e6, 0.0, 0.0]))
        self.assertTrue(np.all(np.isfinite(self.att.state)))
        self.assertAlmostEqual(float(np.linalg.norm(self.att.state)), 1.0, places=9)

    def test_annihilating_engagement_fails_loudly(self):
        """engagement of exactly -10 zeroes every amplitude."""
        with self.assertRaises(FluxValidationError):
            self.att.evolve(np.full(4, -10.0))

    def test_state_survives_json_round_trip(self):
        self.att.evolve(np.array([0.5, -0.2, 0.1, 0.0]))
        restored = QuantumAttention.from_dict(
            json.loads(json.dumps(self.att.to_dict())))
        np.testing.assert_allclose(restored.state, self.att.state, atol=1e-12)


class TestMixedStateInvariants(unittest.TestCase):
    """A density matrix that stops being a density matrix is a silent disaster."""

    def setUp(self):
        self.rho = MixedInterestState.from_attention(QuantumAttention(4, seed=1))

    def assert_valid_density_matrix(self, state):
        rho = state.rho
        self.assertAlmostEqual(float(np.trace(rho).real), 1.0, places=9)
        np.testing.assert_allclose(rho, rho.conj().T, atol=1e-9)  # Hermitian
        self.assertGreaterEqual(float(np.linalg.eigvalsh(rho).min()), -1e-9)  # PSD
        self.assertLessEqual(state.purity, 1.0 + 1e-9)

    def test_pure_state_has_unit_purity_and_zero_entropy(self):
        self.assertAlmostEqual(self.rho.purity, 1.0, places=9)
        self.assertAlmostEqual(self.rho.entropy(), 0.0, places=7)
        self.assert_valid_density_matrix(self.rho)

    def test_decoherence_reduces_purity_but_preserves_probabilities(self):
        before = self.rho.probabilities.copy()
        self.rho.decohere(rate=1.0, dt=2.0)
        np.testing.assert_allclose(self.rho.probabilities, before, atol=1e-9)
        self.assertLess(self.rho.purity, 1.0)
        self.assert_valid_density_matrix(self.rho)

    def test_full_decoherence_reaches_the_classical_limit(self):
        self.rho.decohere(rate=1e6, dt=1.0)
        self.assertAlmostEqual(self.rho.coherence, 0.0, places=9)
        self.assert_valid_density_matrix(self.rho)

    def test_zero_rate_decoherence_is_a_no_op(self):
        before = self.rho.rho.copy()
        self.rho.decohere(rate=0.0, dt=100.0)
        np.testing.assert_allclose(self.rho.rho, before, atol=1e-12)

    def test_negative_decoherence_rejected(self):
        with self.assertRaises(FluxValidationError):
            self.rho.decohere(rate=-1.0)

    def test_zero_state_rejected(self):
        with self.assertRaises(FluxValidationError):
            MixedInterestState.from_pure(np.zeros(4))

    def test_non_square_rho_rejected(self):
        with self.assertRaises(FluxValidationError):
            MixedInterestState(np.ones((2, 3)))


class TestEntanglement(unittest.TestCase):
    def setUp(self):
        self.a = QuantumAttention(4, seed=1).state
        self.b = QuantumAttention(4, seed=2).state

    def test_zero_strength_leaves_both_users_pure(self):
        ra, rb, entropy = social_entanglement(self.a, self.b, strength=0.0)
        self.assertAlmostEqual(ra.purity, 1.0, places=9)
        self.assertAlmostEqual(rb.purity, 1.0, places=9)
        self.assertAlmostEqual(entropy, 0.0, places=7)

    def test_coupling_mixes_the_marginals(self):
        _, _, weak = social_entanglement(self.a, self.b, strength=0.2)
        ra, _, strong = social_entanglement(self.a, self.b, strength=0.7)
        self.assertGreater(strong, weak)      # more coupling, more entropy
        self.assertLess(ra.purity, 1.0)

    def test_marginal_entropies_are_equal(self):
        """Required for a pure joint state — a strong invariant on the math."""
        ra, rb, _ = social_entanglement(self.a, self.b, strength=0.5)
        self.assertAlmostEqual(ra.entropy(), rb.entropy(), places=9)

    def test_marginals_are_valid_density_matrices(self):
        for strength in (0.0, 0.25, 0.5, 0.99, 1.0):
            for rho in social_entanglement(self.a, self.b, strength)[:2]:
                self.assertAlmostEqual(float(np.trace(rho.rho).real), 1.0, places=9)
                self.assertGreaterEqual(float(np.linalg.eigvalsh(rho.rho).min()),
                                        -1e-9)

    def test_disjoint_interests_do_not_divide_by_zero(self):
        """Two users with no overlapping interest mass at all."""
        a = np.array([1.0, 0.0, 0.0, 0.0], dtype=complex)
        b = np.array([0.0, 0.0, 0.0, 1.0], dtype=complex)
        ra, rb, entropy = social_entanglement(a, b, strength=0.5)
        self.assertTrue(np.all(np.isfinite(ra.rho)))
        self.assertTrue(np.isfinite(entropy))

    def test_strength_outside_unit_interval_rejected(self):
        for bad in (-0.1, 1.1):
            with self.assertRaises(FluxValidationError):
                social_entanglement(self.a, self.b, strength=bad)

    def test_mismatched_state_sizes_rejected(self):
        with self.assertRaises(FluxValidationError):
            social_entanglement(self.a, np.ones(3, dtype=complex))


class TestTemporalDrift(unittest.TestCase):
    def test_narrowing_user_is_flagged_as_bubbling(self):
        """Radial outward drift = the feed is pushing into an ever-narrower niche."""
        traj = InterestTrajectory([0.05, 0.0], half_life=3.0, timestamp=0.0)
        for i, radius in enumerate([0.2, 0.4, 0.6, 0.75, 0.85], start=1):
            traj.observe([radius, 0.0], timestamp=i * 3.0)
        report = traj.drift()
        self.assertGreater(report.bubble_score, 0.9)
        self.assertTrue(report.is_bubbling)
        self.assertGreater(report.radial_rate, 0.0)

    def test_sideways_explorer_is_not_flagged(self):
        """Same travel distance, but at constant specificity — healthy discovery."""
        traj = InterestTrajectory([0.5, 0.0], half_life=3.0, timestamp=0.0)
        for i, angle in enumerate([0.3, 0.6, 0.9, 1.2, 1.5], start=1):
            traj.observe([0.5 * np.cos(angle), 0.5 * np.sin(angle)],
                         timestamp=i * 3.0)
        report = traj.drift()
        self.assertLess(report.bubble_score, 0.5)
        self.assertFalse(report.is_bubbling)
        self.assertGreater(report.tangential_rate, 0.0)

    def test_static_user_has_zero_velocity(self):
        traj = InterestTrajectory([0.3, 0.0], timestamp=0.0)
        for i in range(1, 4):
            traj.observe([0.3, 0.0], timestamp=float(i))
        self.assertAlmostEqual(traj.drift().velocity, 0.0, places=6)

    def test_single_observation_reports_no_drift(self):
        report = InterestTrajectory([0.1, 0.0], timestamp=5.0).drift(now=9.0)
        self.assertEqual(report.velocity, 0.0)
        self.assertEqual(report.staleness, 4.0)
        self.assertFalse(report.is_bubbling)

    def test_long_absence_lets_the_new_observation_dominate(self):
        """A user returning after months must not stay pinned to a stale profile."""
        traj = InterestTrajectory([0.6, 0.0], half_life=7.0, timestamp=0.0)
        traj.observe([-0.6, 0.0], timestamp=700.0)
        self.assertLess(traj.position[0], -0.5)

    def test_burst_of_same_timestamp_events_still_moves_state(self):
        traj = InterestTrajectory([0.0, 0.0], half_life=7.0, timestamp=100.0)
        before = traj.position.copy()
        for _ in range(5):
            traj.observe([0.5, 0.0], timestamp=100.0)
        self.assertGreater(traj.position[0], before[0])

    def test_out_of_order_timestamp_rejected(self):
        traj = InterestTrajectory([0.1, 0.0], timestamp=10.0)
        with self.assertRaises(FluxValidationError):
            traj.observe([0.2, 0.0], timestamp=5.0)

    def test_dimension_mismatch_rejected(self):
        traj = InterestTrajectory([0.1, 0.0], timestamp=0.0)
        with self.assertRaises(FluxValidationError):
            traj.observe([0.1, 0.2, 0.3], timestamp=1.0)

    def test_nan_observation_rejected(self):
        traj = InterestTrajectory([0.1, 0.0], timestamp=0.0)
        with self.assertRaises(FluxValidationError):
            traj.observe([np.nan, 0.0], timestamp=1.0)

    def test_non_positive_half_life_rejected(self):
        with self.assertRaises(FluxValidationError):
            InterestTrajectory([0.1, 0.0], half_life=0.0)

    def test_observations_outside_the_ball_are_projected(self):
        traj = InterestTrajectory([0.0, 0.0], timestamp=0.0)
        traj.observe([50.0, 50.0], timestamp=1.0)
        self.assertLess(float(np.linalg.norm(traj.position)), 1.0)

    def test_prediction_stays_inside_the_ball(self):
        traj = InterestTrajectory([0.1, 0.0], timestamp=0.0)
        traj.observe([0.4, 0.0], timestamp=1.0)
        for horizon in (0.0, 1.0, 1e6):
            self.assertLess(float(np.linalg.norm(traj.predict(horizon))), 1.0)

    def test_negative_horizon_rejected(self):
        traj = InterestTrajectory([0.1, 0.0], timestamp=0.0)
        with self.assertRaises(FluxValidationError):
            traj.predict(-1.0)

    def test_trajectory_survives_json_round_trip(self):
        traj = InterestTrajectory([0.1, 0.0], half_life=5.0, timestamp=0.0)
        traj.observe([0.4, 0.1], timestamp=3.0)
        restored = InterestTrajectory.from_dict(
            json.loads(json.dumps(traj.to_dict())))
        np.testing.assert_allclose(restored.position, traj.position, atol=1e-12)
        self.assertEqual(restored.observations, traj.observations)


class TestEnginePersistenceAndHealth(unittest.TestCase):
    def test_engine_state_survives_a_restart(self):
        """Fairness debts must not be forgotten when a pod restarts."""
        engine = FluxEngine(3, {"a": 0.6, "b": 0.4}, fairness_weight=2.0, seed=0)
        items = make_items(6)
        engine.rank(np.array([0.05, 0.0]), items, np.array([1.0, 2.0, 0.5]), k=4)
        engine.feedback(np.array([0.2, 1.0, -0.3]))

        restored = FluxEngine.from_dict(json.loads(json.dumps(engine.to_dict())))
        np.testing.assert_allclose(restored.attention.state, engine.attention.state)
        self.assertEqual(restored.reranker.exposure_shares(),
                         engine.reranker.exposure_shares())
        # and it keeps ranking identically afterwards
        self.assertEqual(
            [c.id for c in restored.rank(np.array([0.05, 0.0]), items,
                                         np.array([1.0, 2.0, 0.5]), k=3)],
            [c.id for c in engine.rank(np.array([0.05, 0.0]), items,
                                       np.array([1.0, 2.0, 0.5]), k=3)])

    def test_health_snapshot_is_json_serializable(self):
        engine = FluxEngine(3, {"a": 0.5, "b": 0.5}, seed=0)
        engine.rank(np.array([0.05, 0.0]), make_items(4), np.array([1.0, 1.0, 1.0]))
        health = json.loads(json.dumps(engine.health()))
        self.assertIn("parity_gap", health)
        self.assertAlmostEqual(sum(health["exposure_shares"].values()), 1.0, places=6)

    def test_invalid_n_interests_rejected(self):
        for bad in (0, -3, 2.5):
            with self.assertRaises(FluxValidationError):
                FluxEngine(bad, {"a": 1.0})

    def test_determinism_under_a_fixed_seed(self):
        def run():
            e = FluxEngine(3, {"a": 0.5, "b": 0.5}, seed=42)
            return [c.id for c in e.rank(np.array([0.05, 0.0]), make_items(10),
                                         np.array([1.0, 2.0, 0.5]), k=5)]
        self.assertEqual(run(), run())


class TestScale(unittest.TestCase):
    """Catalog sizes where an O(k*n*|groups|) inner loop would fall over."""

    def test_large_catalog_reranks_quickly(self):
        import time
        rng = np.random.default_rng(0)
        n = 50_000
        scores = rng.random(n)
        groups = list(rng.choice(["a", "b", "c"], n))
        r = FairReranker({"a": 0.4, "b": 0.4, "c": 0.2}, fairness_weight=1.0)
        start = time.perf_counter()
        slate = r.rerank(scores, groups, k=50)
        elapsed = time.perf_counter() - start
        self.assertEqual(len(slate), 50)
        self.assertLess(elapsed, 5.0)

    def test_many_distinct_groups(self):
        n_groups = 500
        targets = {f"g{i}": 1.0 / n_groups for i in range(n_groups)}
        r = FairReranker(targets, fairness_weight=1.0)
        groups = [f"g{i % n_groups}" for i in range(n_groups * 2)]
        slate = r.rerank(np.random.default_rng(0).random(n_groups * 2), groups, k=20)
        self.assertEqual(len(set(slate)), 20)


if __name__ == "__main__":
    unittest.main()


class TestNoSpuriousWarnings(unittest.TestCase):
    """Warning spam in production logs masks the failures that matter."""

    def test_extreme_ranks_do_not_emit_numpy_warnings(self):
        import warnings
        d = IPSDebiaser(position_decay=0.7, clip=20.0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # any RuntimeWarning fails the test
            with np.errstate(all="raise"):
                w = d.debias(np.ones(3), np.array([0, 500, 10_000]))
        self.assertTrue(np.all(np.isfinite(w)))
        self.assertLessEqual(float(w.max()), 20.0)

    def test_ranking_a_full_catalog_emits_no_warnings(self):
        import warnings
        engine = FluxEngine(3, {"a": 0.5, "b": 0.5}, seed=0)
        items = make_items(20)
        items[0].logged_rank = 5000  # a logging bug in the candidate pool
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            engine.rank(np.array([0.05, 0.0]), items, np.array([1.0, 1.0, 1.0]), k=10)
