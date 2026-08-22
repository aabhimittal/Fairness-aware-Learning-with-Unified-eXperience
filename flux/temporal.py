"""Temporal interest drift on the Poincare ball.

Interests move. A user who spent a year on general cooking content and then
falls into sourdough baking has *travelled* through interest space, and the
direction of travel carries signal that a static embedding throws away.

Because interest space here is hyperbolic, movement decomposes into two
independent components:

* **tangential** drift — sideways, into a neighbouring topic at a similar
  level of specificity ("cooking" -> "gardening");
* **radial** drift — outward toward the boundary, i.e. *narrowing* from a
  broad interest into an ever more specific niche.

Sustained outward radial drift is the geometric signature of a filter
bubble: the feed keeps pushing the user deeper into one branch of the
interest tree. `DriftReport.bubble_score` measures exactly that, which a
Euclidean embedding cannot express — there is no "boundary" to move toward.
"""

from dataclasses import dataclass

import numpy as np

from .hyperbolic import PoincareBall
from .validation import FluxValidationError, as_finite_array


@dataclass
class DriftReport:
    """Diagnosis of how a user's interests are moving."""

    velocity: float          # geodesic distance travelled per unit time
    radial_rate: float       # hierarchy-level change per unit time (+ = narrowing)
    tangential_rate: float   # sideways movement per unit time
    bubble_score: float      # fraction of movement that is outward narrowing
    staleness: float         # time since the last observation
    observations: int

    @property
    def is_bubbling(self) -> bool:
        """Sustained, predominantly-outward drift — the feed is narrowing."""
        return self.observations >= 3 and self.bubble_score > 0.5 and self.velocity > 0

    def as_dict(self) -> dict:
        return {
            "velocity": self.velocity,
            "radial_rate": self.radial_rate,
            "tangential_rate": self.tangential_rate,
            "bubble_score": self.bubble_score,
            "staleness": self.staleness,
            "observations": self.observations,
            "is_bubbling": self.is_bubbling,
        }


class InterestTrajectory:
    """Time-aware smoothing of a user's position on the ball.

    Each observation pulls the tracked position along the *geodesic* toward
    the newly observed point (a Riemannian exponential moving average). The
    pull strength is time-aware: after one `half_life` of silence the old
    position has lost half its weight, so a user returning after a long
    absence is not anchored to a stale profile.
    """

    def __init__(self, initial_point, half_life: float = 7.0,
                 curvature: float = 1.0, timestamp: float = 0.0):
        if half_life <= 0:
            raise FluxValidationError(f"half_life must be positive, got {half_life}")
        self.ball = PoincareBall(curvature)
        self.half_life = float(half_life)
        point = as_finite_array(initial_point, "initial_point", ndim=1)
        self.position = self.ball.project(point)
        self.last_time = float(timestamp)
        self._history: list[tuple[float, np.ndarray]] = [
            (float(timestamp), self.position.copy())]

    @property
    def observations(self) -> int:
        return len(self._history)

    def observe(self, point, timestamp: float, min_weight: float = 0.05) -> np.ndarray:
        """Fold a newly observed interest position into the trajectory.

        `min_weight` floors the pull so that rapid-fire observations (dt ~ 0)
        still move the state — otherwise a burst of events inside one second
        would be silently ignored.
        """
        point = as_finite_array(point, "point", ndim=1)
        if point.shape != self.position.shape:
            raise FluxValidationError(
                f"point has dimension {point.shape[0]}, "
                f"trajectory tracks {self.position.shape[0]}")
        timestamp = float(timestamp)
        if timestamp < self.last_time:
            raise FluxValidationError(
                f"timestamp {timestamp} precedes last observation {self.last_time}")

        dt = timestamp - self.last_time
        # weight of the new observation: 1 - 2^(-dt/half_life), floored so a
        # zero-dt burst still registers, capped below 1 to retain some history
        weight = float(np.clip(1.0 - 2.0 ** (-dt / self.half_life),
                               min_weight, 0.99))
        self.position = self.ball.geodesic(self.position,
                                           self.ball.project(point), weight)
        self.last_time = timestamp
        self._history.append((timestamp, self.position.copy()))
        return self.position

    def drift(self, now: float | None = None, window: int = 5) -> DriftReport:
        """Summarize movement over the last `window` observations."""
        now = self.last_time if now is None else float(now)
        recent = self._history[-max(window, 2):]
        if len(recent) < 2:
            return DriftReport(0.0, 0.0, 0.0, 0.0,
                               max(0.0, now - self.last_time), self.observations)

        (t0, p0), (t1, p1) = recent[0], recent[-1]
        span = max(t1 - t0, 1e-9)
        total = float(self.ball.dist(p0, p1))
        radial = float(self.ball.hierarchy_level(p1) - self.ball.hierarchy_level(p0))
        # geodesic travel splits into radial (narrowing) and tangential parts;
        # clamp under the triangle inequality before taking the square root
        tangential = float(np.sqrt(max(total**2 - radial**2, 0.0)))
        bubble = radial / total if total > 1e-12 else 0.0

        return DriftReport(
            velocity=total / span,
            radial_rate=radial / span,
            tangential_rate=tangential / span,
            bubble_score=float(np.clip(bubble, -1.0, 1.0)),
            staleness=max(0.0, now - self.last_time),
            observations=self.observations,
        )

    def predict(self, horizon: float) -> np.ndarray:
        """Extrapolate the position `horizon` time units ahead.

        Continues along the same geodesic the user is already travelling —
        the hyperbolic analogue of linear extrapolation. Projection keeps the
        result inside the ball however far ahead the caller looks.
        """
        if horizon < 0:
            raise FluxValidationError(f"horizon must be non-negative, got {horizon}")
        if len(self._history) < 2:
            return self.position.copy()
        (t0, p0), (t1, p1) = self._history[-2], self._history[-1]
        span = max(t1 - t0, 1e-9)
        return self.ball.geodesic(p0, p1, 1.0 + horizon / span)

    def to_dict(self) -> dict:
        """Serializable snapshot (for persisting user state between sessions)."""
        return {
            "position": self.position.tolist(),
            "half_life": self.half_life,
            "curvature": self.ball.c,
            "last_time": self.last_time,
            "history": [(t, p.tolist()) for t, p in self._history],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "InterestTrajectory":
        traj = cls(data["position"], half_life=data["half_life"],
                   curvature=data["curvature"], timestamp=data["last_time"])
        traj._history = [(float(t), np.asarray(p, dtype=float))
                         for t, p in data["history"]]
        return traj
