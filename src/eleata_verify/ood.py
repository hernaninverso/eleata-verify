"""Out-of-distribution preflight (P2). The SLA is bounded to the calibration domain; an input far from it
must NOT silently inherit the guarantee. `domain_similarity` is the cosine between a caller-provided input
embedding and the calibration-set centroid; below the threshold => `ood: True` (route to human / warn).

Vectors are CALLER-provided (any embedder). EVERY vector is validated (None/empty/dim-mismatch/NaN/Inf/
zero-norm) BEFORE the cosine — a bad vector returns `ood: True` with a `reason` so the caller can tell a
data-integrity failure apart from genuine OOD (it is fail-SAFE, never raising into the caller's hot path).
Pure-numpy, no embedding-model dependency.
"""
from __future__ import annotations

import numpy as np


def calibration_centroid(vectors) -> list:
    """Mean of the calibration-set embedding vectors (the domain centroid). Raises on empty / ragged input
    (this runs OFFLINE when building a bundle, so a hard error is appropriate here, unlike the hot path)."""
    arr = np.asarray(vectors, dtype=float)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError("vectors must be a non-empty 2-D array (n_samples, dim)")
    if not np.all(np.isfinite(arr)):
        raise ValueError("vectors contain NaN/Inf")
    return arr.mean(axis=0).tolist()


def _bad(vec):
    """None / empty / non-finite / zero-norm => a reason string; else None (good)."""
    if vec is None:
        return "missing"
    a = np.asarray(vec, dtype=float).ravel()
    if a.size == 0:
        return "empty"
    if not np.all(np.isfinite(a)):
        return "nan_or_inf"
    if float(np.linalg.norm(a)) == 0.0:
        return "zero_norm"
    return None


def domain_similarity(input_vec, centroid_vec, *, threshold: float = 0.75) -> dict:
    """Cosine(input, centroid). Returns {score, ood, threshold, reason}. Fail-SAFE: any bad/incompatible
    vector => ood True with a reason (NOT a raised exception)."""
    bi, bc = _bad(input_vec), _bad(centroid_vec)
    if bi:
        return {"score": None, "ood": True, "threshold": threshold, "reason": f"bad_input_vector:{bi}"}
    if bc:
        return {"score": None, "ood": True, "threshold": threshold, "reason": f"bad_centroid:{bc}"}
    a = np.asarray(input_vec, dtype=float).ravel()
    b = np.asarray(centroid_vec, dtype=float).ravel()
    if a.shape != b.shape:
        return {"score": None, "ood": True, "threshold": threshold,
                "reason": f"dim_mismatch:{a.shape[0]}!={b.shape[0]}"}
    score = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    score = max(-1.0, min(1.0, score))                      # clamp FP noise to [-1,1]
    return {"score": round(score, 6), "ood": bool(score < threshold), "threshold": threshold,
            "reason": None if score >= threshold else "below_threshold"}
