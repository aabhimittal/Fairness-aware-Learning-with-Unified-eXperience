# Changelog

## 0.4.0 (2026-08-21)

Novel features:

- `flux.temporal.InterestTrajectory`: time-aware geodesic tracking of user
  interests, decomposing drift into tangential (exploration) and radial
  (narrowing) components. `DriftReport.bubble_score` detects filter bubbles
  geometrically — a signal Euclidean embeddings cannot express
- `flux.attention.MixedInterestState`: density-matrix interest states with
  decoherence (interests crystallizing into habits), purity, coherence, and
  von Neumann entropy
- `flux.attention.social_entanglement`: entangles two users' interest states
  and returns both marginals plus the entanglement entropy
- `flux.robust`: IPS, SNIPS, and a doubly robust estimator that return
  `EstimateDiagnostics` (effective sample size, clipped mass, largest-term
  share, human-readable warnings) instead of an unaccountable float
- `flux.fairness.MultiAxisReranker`: intersectional exposure parity across
  several protected axes at once, with per-axis gaps and `worst_axis()`
- Poincaré ball gains `geodesic`, `mobius_scalar_mul`, `expmap`, and
  `logmap` (Riemannian operations at arbitrary base points)

Industrial hardening:

- `flux.validation` with `FluxValidationError`: every entry point now
  rejects NaN/infinite values, dimension mismatches, negative slate sizes,
  and malformed fairness targets, naming the offending content id
- Empty catalogs and `k=0` return empty slates instead of raising; `k > n`
  clamps; lists and float32 inputs are accepted
- `FairReranker.rerank` vectorized: deficits are computed per distinct group
  per slot rather than per candidate item, taking a 50k-item catalog from
  quadratic-ish to ~16 ms at k=100
- State persistence: `FluxEngine`, `FairReranker`, `QuantumAttention`, and
  `InterestTrajectory` round-trip through JSON, so a restart does not reset
  accumulated fairness debts. `FluxEngine.health()` exposes a dashboard-ready
  snapshot
- `IPSDebiaser.propensity` computed in log space and floored, so a logging
  bug reporting rank 10_000 no longer underflows to zero and emits a
  divide-by-zero warning per row
- 62 new tests (150 total), covering degenerate catalogs, corrupt upstream
  data, ball boundaries, density-matrix invariants (trace, Hermiticity,
  positive semi-definiteness), estimator self-consistency, and scale

Fixes:

- `DoublyRobustEstimator` used the reward model's prediction on the *logged*
  action as its direct-method term. For a general target policy the direct
  term must be the model's expectation under the target policy; the old form
  biased estimates toward the logging policy. `direct_value` is now required
  whenever `target_propensities` is given, rather than silently guessing

## 0.3.0 (2026-07-18)

- Evaluation pipeline moved into the package (`flux.evaluation`) with a
  `flux-eval` CLI — notebooks are now demos only, nothing requires them
- MovieLens 1M support (`load_ml1m`, sparse-id re-indexing, named genres)
- FastAPI serving layer (`flux.serving.create_app`) with `[api]` extra and
  a runnable example (`examples/serve_api.py`)
- MkDocs documentation site (`docs/`, mkdocs-material) with auto-deploy to
  GitHub Pages on pushes to main
- Tag-triggered PyPI release workflow using trusted publishing (OIDC) —
  see docs/releasing.md for the one-time PyPI setup

## 0.2.0 (2026-07-18)

- MovieLens 100K loader (`flux.datasets`): cached download, offline-testable
  parser, leave-latest-out implicit-feedback split, genre labels, and a
  head/tail popularity split for fairness experiments
- Real-dataset evaluation notebook (`notebooks/movielens_evaluation.ipynb`,
  executed): hyperbolic vs Euclidean ranking on ML-100K, tail-item exposure
  before/after fair re-ranking
- PyPI packaging via `pyproject.toml` (`pip install flux-ranking`), with
  `torch`, `eval`, and `dev` extras
- GitHub Actions CI: unit tests (core + torch) and package build check
- Fixed `IPSDebiaser.estimate_ctr` to use the IPS mean estimator (0.1.x
  releases used self-normalized weighting, which underestimates CTR under
  position bias)

## 0.1.0 (2026-07-18)

- Initial release: NumPy core (hyperbolic embeddings, quantum-inspired
  attention, IPS debiasing, fair exposure re-ranking, `FluxEngine`),
  PyTorch training backend, synthetic-data evaluation notebook
