"""epsilon.py — estimate ε (the cap-binding mass) for the non-interference bound.

The non-interference theorem (gasket docs/non-interference/THEOREM.md, part ii) gives a usable bound on
how a budget cap degrades a selective-risk SLA:

    risk ≤ min(1, α + ε(1+α)/(c − ε)),    c = coverage,    ε = P(spend > b),

but it is inert until someone measures ε. gasket gives the WORST CASE of spend (≤ b), NOT its
distribution; eleata-verify calibrates the risk but knows nothing about the cap. This module fills in ε.

ε is a DISTRIBUTIONAL quantity — the fraction of runs of the agent WITHOUT the cap whose spend would
exceed b — so it needs independent statistical estimation with a finite-sample confidence bound. We use
a one-sided Clopper-Pearson upper bound on the Bernoulli event `1[spend > b]` (exact for any k, including
k=0 via 1−η^(1/m)). Downstream uses the UPPER bound `eps_upper` (conservative). Substituting `eps_upper`
for ε preserves the bound because `inflate_alpha` is increasing in ε.

HONESTY (council 2026-06-13, codex-led): this only substitutes an upper bound on ε into the (ii) bound.
It does NOT compose certificates and is NOT an end-to-end SLA guarantee. See DISCLAIMER. Pure-numpy,
additive: reuses the Clopper-Pearson helper from `calibration`, never touches the core.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

from .calibration import _risk_upper_cp  # one-sided CP upper bound (same finite-sample machinery as the SLA)

DISCLAIMER = (
    "This only substitutes an UPPER bound on ε into the quantitative non-interference bound "
    "(risk ≤ min(1, α + ε(1+α)/(c−ε))). It does NOT compose certificates and is NOT an end-to-end SLA "
    "guarantee. It assumes runs taken WITHOUT the cap, representative of a FIXED policy and target "
    "distribution, with the cap chosen INDEPENDENTLY of this sample. It does NOT cover retries, "
    "selection / optional-stopping, a verifier sharing the budget, drift, or any other interference "
    "channel (see the non-interference theorem).")

_LOW_JOINT_CONF = 0.2   # avisar si delta+delta_eps supera esto (la confianza conjunta 1−δ−η cae bajo 0.8)


@dataclass
class EpsilonEstimate:
    eps_hat: float          # k/m point estimate of P(spend > cap)
    eps_upper: float        # Clopper-Pearson upper (1−delta_eps) bound — USE THIS downstream (conservative)
    k: int                  # number of sampled runs with spend > cap
    m: int                  # sample size
    delta_eps: float        # 1 − confidence of eps_upper (the η)
    cap: float
    spend_unit: str = "unit"
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def estimate_epsilon(spends, cap, *, delta_eps: float = 0.05, spend_unit: str = "unit") -> EpsilonEstimate:
    """Estimate ε = P(spend > cap) from a sample of per-run spends of the agent WITHOUT the cap.

    `spends`: 1-D, finite, non-negative (NaN/Inf/negative ⇒ ValueError — never cleaned silently). `cap`:
    finite ≥ 0. `delta_eps` ∈ (0,1): the upper bound holds with confidence 1−delta_eps. Empty sample
    (m=0) ⇒ eps_upper=1.0 (fail-safe: no evidence ⇒ worst case). Use `eps_upper`, not `eps_hat`.
    """
    if not (isinstance(cap, (int, float)) and math.isfinite(cap) and cap >= 0):
        raise ValueError("cap must be a finite number >= 0")
    if not (0.0 < delta_eps < 1.0):
        raise ValueError("delta_eps must be in (0,1)")
    a = np.asarray(spends, dtype=float)
    if a.ndim != 1:
        raise ValueError("spends must be a 1-D array")
    m = int(a.size)
    if m == 0:
        return EpsilonEstimate(0.0, 1.0, 0, 0, delta_eps, float(cap), spend_unit,
                               ["empty sample (m=0): no evidence ⇒ eps_upper=1.0 (fail-safe)"])
    if not np.all(np.isfinite(a)):
        raise ValueError("spends must be finite (no NaN/Infinity) — fix the data, do not clean silently")
    if np.any(a < 0):
        raise ValueError("spends must be non-negative")
    k = int(np.count_nonzero(a > cap))
    eps_hat = k / m
    eps_upper = float(_risk_upper_cp(k, m, delta_eps))
    warnings: list[str] = []
    if eps_hat < 0.5 <= eps_upper:                  # wide CI (no arbitrary min-m — goal-oriented instead)
        warnings.append(
            f"wide CI: eps_upper={eps_upper:.3f} from only m={m} runs — use sample_size_for_target() "
            f"to plan how many uncapped runs you need for a tighter bound")
    return EpsilonEstimate(eps_hat, eps_upper, k, m, delta_eps, float(cap), spend_unit, warnings)


def inflate_alpha(alpha: float, eps: float, coverage: float) -> float:
    """The (ii) bound: degrade a base selective-risk level α given cap-binding mass ε and coverage c.

    Returns min(1, α + ε(1+α)/(c−ε)) if ε < c, else 1.0 (the bound SATURATES — it says nothing). Strictly
    increasing in ε, so passing `eps_upper` keeps the result an upper bound. Pass `eps_upper`, not `eps_hat`.
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be in [0,1]")
    if not (0.0 <= eps <= 1.0):
        raise ValueError("eps must be in [0,1]")
    if not (0.0 < coverage <= 1.0):
        raise ValueError("coverage must be in (0,1]")
    if eps >= coverage:
        return 1.0
    return min(1.0, alpha + eps * (1.0 + alpha) / (coverage - eps))


def sample_size_for_target(target_eps_upper: float, delta_eps: float = 0.05) -> int:
    """Goal-oriented sample planning (codex): the m needed so that, observing ZERO exceedances (k=0),
    eps_upper ≤ target. From eps_upper(k=0) = 1 − delta_eps^(1/m) ≤ t  ⇒  m ≥ log(delta_eps)/log(1−t).
    (No arbitrary minimum sample size — plan against the precision you actually need.)"""
    if not (0.0 < target_eps_upper < 1.0):
        raise ValueError("target_eps_upper must be in (0,1)")
    if not (0.0 < delta_eps < 1.0):
        raise ValueError("delta_eps must be in (0,1)")
    # log1p(-t) = log(1-t) sin cancelación catastrófica cuando t≈1 (audit codex); max(1,·) ⇒ m≥1.
    return max(1, int(math.ceil(math.log(delta_eps) / math.log1p(-target_eps_upper))))


def interference_risk_bound(alpha: float, delta: float, spends, cap, coverage: float, *,
                            delta_eps: float = 0.05, spend_unit: str = "unit") -> dict:
    """End-to-end: estimate eps_upper from `spends`, inflate α to the non-interference risk bound, and
    report the JOINT confidence 1−delta−delta_eps (a union bound over the SLA's δ and the ε estimate's η;
    no independence needed). NOT an SLA guarantee — see DISCLAIMER. `coverage` is the SLA's coverage c; if
    it was itself ESTIMATED, pass a conservative LOWER bound and widen `delta` accordingly (the union
    bound then also covers coverage's error). `non_vacuous=False` ⇒ alpha_effective saturated to 1.0 (the
    bound says nothing here — collect more uncapped runs or relax the cap).
    """
    if not (0.0 < delta < 1.0) or not (0.0 < delta_eps < 1.0):
        raise ValueError("delta and delta_eps must be in (0,1)")
    if delta + delta_eps >= 1.0:
        raise ValueError("delta + delta_eps must be < 1 (else the joint confidence is non-positive)")
    if not (0.0 < coverage <= 1.0):
        raise ValueError("coverage must be in (0,1]")
    est = estimate_epsilon(spends, cap, delta_eps=delta_eps, spend_unit=spend_unit)
    alpha_eff = inflate_alpha(alpha, est.eps_upper, coverage)
    non_vacuous = (est.eps_upper < coverage) and (alpha_eff < 1.0)
    warnings = list(est.warnings)
    if not non_vacuous:                              # distinguir las DOS causas de vacuidad (audit codex)
        if est.eps_upper >= coverage:
            warnings.append(
                f"VACUOUS: eps_upper={est.eps_upper:.4f} >= coverage={coverage:.4f} ⇒ alpha_effective=1.0 "
                f"(collect more uncapped runs or relax the cap)")
        else:
            warnings.append(
                f"VACUOUS: the inflated risk bound saturated to 1.0 — eps_upper={est.eps_upper:.4f} < "
                f"coverage={coverage:.4f}, but α + ε(1+α)/(c−ε) ≥ 1, so the cap degrades the SLA to no guarantee")
    if delta + delta_eps > _LOW_JOINT_CONF:
        warnings.append(f"low joint confidence: 1-delta-delta_eps = {1.0 - delta - delta_eps:.4f}")
    # Las COTAS (alpha_effective, eps_upper) se devuelven SIN redondear: redondear hacia abajo dejaría de
    # ser una cota superior conservadora (audit codex BLOCKER).
    return {
        "alpha_base": alpha,
        "alpha_effective": alpha_eff,
        "joint_confidence": 1.0 - delta - delta_eps,
        "eps_hat": est.eps_hat,
        "eps_upper": est.eps_upper,
        "coverage_used": coverage,
        "cap": float(cap),
        "m": est.m,
        "k": est.k,
        "delta": delta,
        "delta_eps": delta_eps,
        "spend_unit": spend_unit,
        "non_vacuous": non_vacuous,
        "warnings": warnings,
        "disclaimer": DISCLAIMER,
    }
