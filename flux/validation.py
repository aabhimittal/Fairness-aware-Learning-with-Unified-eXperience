"""Input validation shared across FLUX modules.

Production ranking services ingest embeddings from upstream model servers,
group labels from content databases, and context vectors from feature
stores — any of which can deliver NaN, infinities, wrong shapes, or empty
payloads during an incident. These helpers fail loudly with an actionable
message instead of silently producing a corrupt slate.
"""

import numpy as np


class FluxValidationError(ValueError):
    """Raised when an input cannot produce a well-defined ranking."""


def as_finite_array(value, name: str, *, ndim: int | None = None,
                    dtype=float, allow_empty: bool = False) -> np.ndarray:
    """Coerce to a float array, rejecting NaN/inf and (by default) emptiness.

    Accepts lists, tuples, scalars, and arrays of any float/int dtype so
    callers do not have to normalize upstream payloads themselves.
    """
    try:
        arr = np.asarray(value, dtype=dtype)
    except (TypeError, ValueError) as e:
        raise FluxValidationError(f"{name} must be numeric, got {value!r}") from e
    if ndim is not None and arr.ndim != ndim:
        raise FluxValidationError(
            f"{name} must be {ndim}-dimensional, got shape {arr.shape}")
    if not allow_empty and arr.size == 0:
        raise FluxValidationError(f"{name} must not be empty")
    if arr.size and not np.all(np.isfinite(arr)):
        bad = "NaN" if np.any(np.isnan(arr)) else "infinite"
        raise FluxValidationError(f"{name} contains {bad} values")
    return arr


def validate_target_shares(target_shares: dict) -> dict:
    """Check a fairness target: non-empty, non-negative, summing to 1."""
    if not isinstance(target_shares, dict) or not target_shares:
        raise FluxValidationError("target_shares must be a non-empty dict")
    for group, share in target_shares.items():
        if not np.isfinite(share):
            raise FluxValidationError(f"target share for {group!r} is not finite")
        if share < 0:
            raise FluxValidationError(
                f"target share for {group!r} is negative ({share})")
    total = float(sum(target_shares.values()))
    if not np.isclose(total, 1.0, atol=1e-6):
        raise FluxValidationError(f"target shares must sum to 1, got {total}")
    return dict(target_shares)


def validate_k(k: int | None, n: int) -> int:
    """Clamp a slate size to the catalog, rejecting negatives and non-integers."""
    if k is None:
        return n
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise FluxValidationError(f"k must be an integer or None, got {k!r}")
    if k < 0:
        raise FluxValidationError(f"k must be non-negative, got {k}")
    return min(int(k), n)
