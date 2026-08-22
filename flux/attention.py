"""Quantum-inspired attention over user interests.

A user's interests are held as a superposition: complex amplitudes over
interest dimensions. Context (time of day, social signals, current session)
acts as a measurement operator that collapses the state into a probability
distribution used to weight content scores. Complex phases let interests
interfere -- constructively (related interests reinforce) or destructively
(conflicting interests suppress each other) -- which a plain softmax over
real weights cannot express.
"""

import numpy as np

from .validation import FluxValidationError, as_finite_array


class QuantumAttention:
    def __init__(self, n_interests: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        amp = rng.normal(size=n_interests) + 1j * rng.normal(size=n_interests)
        self.state = amp / np.linalg.norm(amp)  # unit-norm complex state |psi>

    @property
    def probabilities(self) -> np.ndarray:
        """Born rule: p_i = |amplitude_i|^2."""
        return np.abs(self.state) ** 2

    def evolve(self, engagement: np.ndarray, phase_rate: float = 0.5):
        """Unitary-style update from an engagement signal per interest.

        Positive engagement rotates phase forward and grows amplitude;
        the state is renormalized to stay a valid superposition.
        """
        engagement = as_finite_array(engagement, "engagement", ndim=1)
        if engagement.shape != self.state.shape:
            raise FluxValidationError(
                f"engagement must have {len(self.state)} entries, "
                f"got {engagement.shape[0]}")
        rotation = np.exp(1j * phase_rate * engagement)
        amp = self.state * rotation * (1.0 + 0.1 * engagement)
        norm = np.linalg.norm(amp)
        if norm < 1e-12:  # engagement of exactly -10 annihilates the state
            raise FluxValidationError(
                "engagement collapsed the interest state to zero norm")
        self.state = amp / norm

    def collapse(self, context: np.ndarray, temperature: float = 1.0) -> np.ndarray:
        """Measure the state in a context basis; returns interest weights.

        `context` is a real non-negative relevance vector per interest
        (e.g. time-of-day or session affinity). The measurement reweights
        amplitudes before applying the Born rule, so the same user state
        yields different interest profiles in different contexts.
        """
        context = as_finite_array(context, "context", ndim=1)
        if context.shape != self.state.shape:
            raise FluxValidationError(
                f"context must have {len(self.state)} entries, got {context.shape[0]}")
        if np.any(context < 0):
            raise FluxValidationError("context weights must be non-negative")
        measured = self.state * np.sqrt(context + 1e-12)
        p = np.abs(measured) ** 2
        p = p ** (1.0 / max(temperature, 1e-6))
        total = p.sum()
        if total < 1e-12:
            return np.full_like(p, 1.0 / len(p))
        return p / total

    def interference(self, i: int, j: int) -> float:
        """Signed interference between two interests in [-1, 1].

        cos(phase difference): +1 reinforcing, -1 conflicting.
        """
        return float(np.cos(np.angle(self.state[i]) - np.angle(self.state[j])))

    def to_dict(self) -> dict:
        return {"real": self.state.real.tolist(), "imag": self.state.imag.tolist()}

    @classmethod
    def from_dict(cls, data: dict) -> "QuantumAttention":
        obj = cls(len(data["real"]))
        state = np.asarray(data["real"], dtype=float) + 1j * np.asarray(
            data["imag"], dtype=float)
        norm = np.linalg.norm(state)
        if norm < 1e-12:
            raise FluxValidationError("cannot restore a zero-norm interest state")
        obj.state = state / norm
        return obj


class MixedInterestState:
    """Density-matrix interest state: superposition *and* classical uncertainty.

    A pure state cannot distinguish "genuinely torn between two interests"
    (a coherent superposition, capable of interference) from "we are unsure
    which of two interests this user has" (a classical mixture). The density
    matrix rho separates them: off-diagonal terms carry the coherence, and
    `purity` reports how much of it survives.

    Two processes act on it:

    * **decoherence** — habits crystallize. Coherence decays with time, and a
      user's interests settle from a fluid superposition into a stable
      classical mixture. This is what makes long-tenured accounts predictable.
    * **entanglement** — social influence. Two users' interest states become
      correlated, and neither marginal state stays pure: your interests are
      no longer fully defined without reference to your community.
    """

    def __init__(self, rho: np.ndarray):
        rho = np.asarray(rho, dtype=complex)
        if rho.ndim != 2 or rho.shape[0] != rho.shape[1]:
            raise FluxValidationError(f"rho must be square, got shape {rho.shape}")
        if not np.all(np.isfinite(rho)):
            raise FluxValidationError("rho contains non-finite values")
        trace = np.trace(rho).real
        if trace <= 1e-12:
            raise FluxValidationError("rho must have positive trace")
        self.rho = rho / trace

    @classmethod
    def from_pure(cls, state: np.ndarray) -> "MixedInterestState":
        """rho = |psi><psi| for a pure superposition."""
        psi = np.asarray(state, dtype=complex)
        norm = np.linalg.norm(psi)
        if norm < 1e-12:
            raise FluxValidationError("cannot build a state from a zero vector")
        psi = psi / norm
        return cls(np.outer(psi, psi.conj()))

    @classmethod
    def from_attention(cls, attention: QuantumAttention) -> "MixedInterestState":
        return cls.from_pure(attention.state)

    @property
    def n_interests(self) -> int:
        return self.rho.shape[0]

    @property
    def probabilities(self) -> np.ndarray:
        """Born rule for a mixed state: p_i = rho_ii (always real)."""
        p = np.clip(np.diag(self.rho).real, 0.0, None)
        total = p.sum()
        return p / total if total > 1e-12 else np.full(len(p), 1.0 / len(p))

    @property
    def purity(self) -> float:
        """Tr(rho^2): 1.0 = pure superposition, 1/n = fully classical."""
        return float(np.trace(self.rho @ self.rho).real)

    @property
    def coherence(self) -> float:
        """Total off-diagonal magnitude — how much interference is available."""
        off = self.rho - np.diag(np.diag(self.rho))
        return float(np.abs(off).sum())

    def entropy(self) -> float:
        """Von Neumann entropy -Tr(rho log rho), in nats.

        0 for a pure state; log(n) for maximal classical uncertainty. Rising
        entropy on a marginal state is the fingerprint of entanglement.
        """
        eigs = np.linalg.eigvalsh(self.rho).real
        eigs = eigs[eigs > 1e-12]
        return float(-np.sum(eigs * np.log(eigs))) if len(eigs) else 0.0

    def decohere(self, rate: float, dt: float = 1.0) -> "MixedInterestState":
        """Damp coherence by exp(-rate*dt): interests crystallize into habits.

        Diagonal probabilities are untouched, so the user's interest *profile*
        is preserved while its capacity for interference decays.
        """
        if rate < 0 or dt < 0:
            raise FluxValidationError("decoherence rate and dt must be non-negative")
        damping = float(np.exp(-rate * dt))
        diag = np.diag(np.diag(self.rho))
        self.rho = diag + damping * (self.rho - diag)
        return self

    def collapse(self, context: np.ndarray, temperature: float = 1.0) -> np.ndarray:
        """Measure in a context basis: p_i ∝ context_i * rho_ii."""
        context = np.asarray(context, dtype=float)
        if context.shape != (self.n_interests,):
            raise FluxValidationError(
                f"context must have {self.n_interests} entries, got {context.shape}")
        if np.any(context < 0):
            raise FluxValidationError("context weights must be non-negative")
        p = context * np.clip(np.diag(self.rho).real, 0.0, None)
        p = p ** (1.0 / max(temperature, 1e-6))
        total = p.sum()
        if total < 1e-12:
            return np.full(self.n_interests, 1.0 / self.n_interests)
        return p / total


def social_entanglement(state_a: np.ndarray, state_b: np.ndarray,
                        strength: float = 0.5
                        ) -> tuple[MixedInterestState, MixedInterestState, float]:
    """Entangle two users' interest states; return both marginals and entropy.

    Builds the joint state

        |Phi> ∝ (1 - s) |psi_A> ⊗ |psi_B>  +  s * sum_i sqrt(p_i) |i> |i>

    where the second term is a correlated (Bell-like) component weighted by
    the users' shared interest mass. Tracing out the partner leaves each user
    with a *mixed* marginal: the stronger the social coupling, the less
    definite either user's interests are on their own. The returned entropy
    (equal for both marginals, as it must be for a pure joint state) is the
    entanglement entropy — a principled measure of how much of a user's
    interest profile is explained by their community rather than themselves.
    """
    psi_a = np.asarray(state_a, dtype=complex)
    psi_b = np.asarray(state_b, dtype=complex)
    if psi_a.shape != psi_b.shape or psi_a.ndim != 1:
        raise FluxValidationError(
            f"states must be 1-D and equally sized, got {psi_a.shape} and {psi_b.shape}")
    if not 0.0 <= strength <= 1.0:
        raise FluxValidationError(f"strength must be in [0, 1], got {strength}")
    for name, psi in (("state_a", psi_a), ("state_b", psi_b)):
        if not np.all(np.isfinite(psi)) or np.linalg.norm(psi) < 1e-12:
            raise FluxValidationError(f"{name} must be finite and non-zero")

    n = len(psi_a)
    psi_a = psi_a / np.linalg.norm(psi_a)
    psi_b = psi_b / np.linalg.norm(psi_b)

    product = np.kron(psi_a, psi_b)
    shared = np.sqrt(np.abs(psi_a) ** 2 * np.abs(psi_b) ** 2)
    if shared.sum() < 1e-12:  # disjoint interests: fall back to uniform pairing
        shared = np.full(n, 1.0 / np.sqrt(n))
    correlated = np.zeros(n * n, dtype=complex)
    for i in range(n):
        correlated[i * n + i] = shared[i]

    joint = (1.0 - strength) * product + strength * correlated
    norm = np.linalg.norm(joint)
    if norm < 1e-12:  # the two components cancelled; keep the product state
        joint, norm = product, 1.0
    joint = (joint / norm).reshape(n, n)

    rho_a = joint @ joint.conj().T          # trace out B
    rho_b = joint.conj().T @ joint          # trace out A
    marginal_a = MixedInterestState(rho_a)
    return marginal_a, MixedInterestState(rho_b), marginal_a.entropy()
