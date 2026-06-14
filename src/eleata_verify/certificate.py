"""3-tier certification gate for the eleata umbrella (P0).

`certificate_level(N, k, alpha)` maps an observed (N independent units, k errors) to a sellable tier with a
finite-sample Clopper-Pearson upper bound on the error rate. It REUSES the exact one-sided CP bound already
used by `fit()` (`calibration._risk_upper_cp`, scipy `beta.ppf` with a binary-search fallback) — so the
number a buyer sees is the same one the SLA engine certifies. No I/O, pure function.

Convention (verified numerically vs scipy.stats.beta.ppf): the bound is the ONE-SIDED (1-alpha) upper bound
= beta.ppf(1-alpha, k+1, N-k). For a one-sided risk SLA ("risk <= X with 95% confidence") this is the
correct convention. (The max-council v6 doc's table was wrong: it used the two-sided alpha/2 number for k=0
and was simply incorrect for k>=1; see docs/specs/p0-umbrella-mvp.md. Trust the test table here, not the doc.)

CRITICAL ASSUMPTION: N must be the count of INDEPENDENT units (distinct advisories / fallos / norms /
documents), NOT raw correlated pairs. Passing correlated rows makes the bound optimistic — i.e. it would
under-state the risk, which is the exact thing this product exists to prevent. The CLI computes N from the
count of distinct unit_ids; callers of this function are responsible for the same. `reliable` flags a sample
too small for a meaningful bound.
"""
from __future__ import annotations

from .calibration import _risk_upper_cp

# Tier thresholds (auditable constants, not magic numbers inline).
N_MIN_PROVISIONAL = 300      # below this, never more than "diagnostic"
N_MIN_ACCEPTANCE = 1000      # acceptance also requires this many independent units
N_MIN_RELIABLE = 30          # below this, the bound is too wide to act on (CLI must not claim a "signal")
BOUND_DIAGNOSTIC = 0.10      # bound strictly above this => diagnostic regardless of N
BOUND_ACCEPTANCE = 0.08      # bound at/below this (+ N>=N_MIN_ACCEPTANCE) => acceptance

LEVELS = ("diagnostic", "provisional", "acceptance")


def certificate_level(N: int, k: int, alpha: float = 0.05) -> dict:
    """Classify (N independent units, k errors) into a certification tier.

    Returns dict(level, bound, reliable, N, k, alpha, message). `bound` = one-sided (1-alpha) Clopper-Pearson
    upper bound on the error rate. The 3-tier ladder is TOTAL (every (N, bound) maps to exactly one level;
    the 0.08 < bound <= 0.10 band is the provisional tier by design — acceptance is the strict <=8% claim):
        bound > BOUND_DIAGNOSTIC  OR  N < N_MIN_PROVISIONAL                       -> "diagnostic"
        bound <= BOUND_ACCEPTANCE AND N >= N_MIN_ACCEPTANCE                       -> "acceptance"
        otherwise                                                                -> "provisional"
    """
    if not isinstance(N, int) or not isinstance(k, int):
        raise ValueError("N and k must be ints")
    if N < 1:
        raise ValueError(f"N must be >= 1, got {N}")
    if not (0 <= k <= N):
        raise ValueError(f"k must satisfy 0 <= k <= N, got k={k}, N={N}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0,1), got {alpha}")

    bound = float(_risk_upper_cp(k, N, alpha))
    reliable = N >= N_MIN_RELIABLE

    # The tier decision uses the UNROUNDED bound (conservative): a true bound of 0.0800003 stays
    # "provisional", never rounds up into "acceptance". Only the RETURNED `bound` is rounded for display.
    if bound > BOUND_DIAGNOSTIC or N < N_MIN_PROVISIONAL:
        level = "diagnostic"
    elif bound <= BOUND_ACCEPTANCE and N >= N_MIN_ACCEPTANCE:
        level = "acceptance"
    else:
        level = "provisional"

    conf = 1.0 - alpha
    if level == "diagnostic":
        if N < N_MIN_PROVISIONAL:
            need = N_MIN_PROVISIONAL - N
            message = (f"Diagnostic only: N={N} independent units < {N_MIN_PROVISIONAL}. "
                       f"Empirical error rate {k}/{N}; {conf:.0%} upper bound {bound:.2%}. "
                       f"Need ~{need} more independent units for a Provisional certificate.")
        else:
            message = (f"Diagnostic only: {conf:.0%} risk upper bound {bound:.2%} exceeds "
                       f"{BOUND_DIAGNOSTIC:.0%}. Reduce errors (k={k}) or add independent units.")
    elif level == "acceptance":
        message = (f"Acceptance: risk <= {bound:.2%} with {conf:.0%} confidence over N={N} "
                   f"independent units (k={k} errors).")
    else:
        message = (f"Provisional: risk <= {bound:.2%} with {conf:.0%} confidence over N={N} "
                   f"independent units (k={k}). Acceptance needs bound <= {BOUND_ACCEPTANCE:.0%} "
                   f"and N >= {N_MIN_ACCEPTANCE}.")
    if not reliable:
        message = f"[N<{N_MIN_RELIABLE}: indicative only, not a reliable bound] " + message

    return {"level": level, "bound": round(bound, 6), "reliable": bool(reliable),
            "N": N, "k": k, "alpha": alpha, "message": message}
