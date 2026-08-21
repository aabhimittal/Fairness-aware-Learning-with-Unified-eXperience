"""FLUX: Fairness-aware Learning with Unified eXperience.

A social-media ranking system combining:
- Hyperbolic (Poincare ball) interest embeddings for hierarchical interests
- Quantum-inspired attention (superposed interests collapsing on context)
- Temporal interest drift with geometric filter-bubble detection
- Causal debiasing via inverse propensity scoring, with robust estimators
- Fairness-aware exposure re-ranking, single-axis and intersectional
"""

from .hyperbolic import PoincareBall, HyperbolicEmbedding
from .attention import QuantumAttention, MixedInterestState, social_entanglement
from .temporal import InterestTrajectory, DriftReport
from .causal import IPSDebiaser
from .robust import (DoublyRobustEstimator, EstimateDiagnostics,
                     effective_sample_size, ips, snips)
from .fairness import FairReranker, MultiAxisReranker
from .engine import FluxEngine, Content
from .datasets import MovieLens, load_ml100k, load_ml1m, parse_ml100k, parse_ml1m
from .validation import FluxValidationError

__version__ = "0.4.0"
__all__ = [
    "MovieLens",
    "load_ml100k",
    "load_ml1m",
    "parse_ml100k",
    "parse_ml1m",
    "PoincareBall",
    "HyperbolicEmbedding",
    "QuantumAttention",
    "MixedInterestState",
    "social_entanglement",
    "InterestTrajectory",
    "DriftReport",
    "IPSDebiaser",
    "DoublyRobustEstimator",
    "EstimateDiagnostics",
    "effective_sample_size",
    "ips",
    "snips",
    "FairReranker",
    "MultiAxisReranker",
    "FluxEngine",
    "Content",
    "FluxValidationError",
]
