"""The verify() contract — eleata-verify's public API. Wraps ANY base verifier with the calibration +
selective-risk-abstention LAYER (the product differential). Evidence-provided mode (the MVP): the
caller supplies the claim + the evidence text; we return a calibrated, abstaining verdict.

Design invariants (legal beachhead, from the Toga concordancia doctrine):
  - Conservative: bias toward abstaining. We SIGNAL problems, we never bless ("revisá igual").
  - Evidence always visible: the cited evidence rides in the response.
  - Diagnostic, NON-causal abstain_reason (score_outlier | low_confidence).
  - The selective-risk SLA is BOUNDED to the calibration domain. score_outlier_warning is a WEAK
    heuristic (the model's own score is an outlier) — NOT a distributional shift guarantee; downstream
    should treat a flagged call as out-of-SLA and route to human review.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional

from .base import BaseVerifier, RawVerdict
from .calibration import Calibrator


@dataclass
class VerifyResult:
    verdict: str                       # Supported | Refuted | Not Enough Evidence
    calibrated_confidence: float       # P(verdict correct), temperature-scaled, in [0,1]
    abstain: bool                      # True => do not rely on the verdict; route to human review
    abstain_reason: Optional[str]      # None if not abstaining; else a diagnostic, non-causal reason
    sla_mode: str                      # "strict" (risk<=alpha_strict) | "balanced" (risk<=alpha_balanced)
    sla_alpha: float                   # the selective-risk bound for this mode
    sla_certified: bool                # True iff the calibrator carries the SGR guarantee (else abstain-all)
    evidence_cited: str                # the evidence the verdict rests on (always surfaced)
    score_outlier_warning: bool        # model score is an outlier vs calibration => treat as out-of-SLA
    raw_support_prob: float            # the base verifier's uncalibrated confidence (audit/debug)
    sufficiency: Optional[float]       # ADVISORY independent evidence-sufficiency signal (does NOT gate)
    base_name: str
    domain: str
    relevance: Optional[float] = None  # relevance score (if a relevance_scorer was used); else None
    gated: bool = False                # True => answered "Not Enough Evidence" by the relevance gate

    def to_dict(self) -> dict:
        return asdict(self)


def verify(claim: str, evidence: str, base: BaseVerifier, calibrator: Calibrator,
           mode: str = "balanced", relevance_scorer=None) -> VerifyResult:
    """Verify `claim` against provided `evidence`, returning a calibrated + abstaining verdict.

    mode: "strict" (selective risk <= alpha_strict, e.g. 1%) or "balanced" (<= alpha_balanced, e.g. 5%).
    Abstains iff the calibrated confidence is below the risk-controlled threshold OR the score is an
    outlier vs the calibration domain. Both gates match the SGR certification ({not-outlier AND
    conf>=tau}), so the ANSWERED set equals the CERTIFIED set — the SLA holds on what we answer.
    `sufficiency` (if the base provides an independent signal) is SURFACED but ADVISORY: it does NOT
    change the abstain decision, because an extra post-certification filter could shift the conditional
    risk off the certified set. A base whose sufficiency should gate answers must fold it into the
    calibration eligibility (recalibration), not bolt it on here.
    """
    if mode not in ("strict", "balanced"):
        raise ValueError("mode must be 'strict' or 'balanced'")
    import math
    alpha = calibrator.alpha_strict if mode == "strict" else calibrator.alpha_balanced
    tau = calibrator.tau_raw_strict if mode == "strict" else calibrator.tau_raw_balanced
    requires_gate = getattr(calibrator, "tau_rel", -1.0) >= 0.0   # calibrator was fit_gated
    gate_on = relevance_scorer is not None and requires_gate

    def _fail_closed(reason):
        # the calibrator's SLA only holds under the gated policy; without a usable relevance signal we
        # MUST NOT answer with that certificate -> abstain (no base trust).
        return VerifyResult(
            verdict="Not Enough Evidence", calibrated_confidence=0.0, abstain=True, abstain_reason=reason,
            sla_mode=mode, sla_alpha=alpha, sla_certified=bool(getattr(calibrator, "certified", False)),
            evidence_cited=evidence, score_outlier_warning=False, raw_support_prob=0.0, sufficiency=None,
            base_name=base.name, domain=calibrator.domain, relevance=None, gated=False)

    # A fit_gated calibrator REQUIRES a relevance scorer; without it the gated SLA does not hold -> fail-closed.
    if requires_gate and relevance_scorer is None:
        return _fail_closed("relevance_scorer_required")

    # RELEVANCE GATE path (exp #1d): clearly-irrelevant evidence => answer NEI (gated). Additive: only
    # active when a relevance_scorer is passed AND the calibrator was fit_gated (tau_rel>=0). For a
    # NON-gated calibrator the decision is preserved exactly; the dict only gains relevance=None,
    # gated=False (additive fields the C bundler tolerates).
    if gate_on:
        rel = float(relevance_scorer.score(claim, evidence))
        if not math.isfinite(rel) or rel < 0.0 or rel > 1.0:
            return _fail_closed("invalid_relevance")          # fail-closed on a broken relevance signal
        if rel <= calibrator.tau_rel:
            s = 2.0                                            # gated => Not Enough Evidence (sentinel)
            abstain = s < tau                                 # only if even the gated path didn't certify
            return VerifyResult(
                verdict="Not Enough Evidence",
                calibrated_confidence=round(float(getattr(calibrator, "gate_confidence", 1.0)), 4),
                abstain=bool(abstain), abstain_reason=("low_confidence" if abstain else None),
                sla_mode=mode, sla_alpha=alpha, sla_certified=bool(getattr(calibrator, "certified", False)),
                evidence_cited=evidence, score_outlier_warning=False,
                raw_support_prob=0.0,                          # no base verification ran on a gated row
                sufficiency=None, base_name=base.name, domain=calibrator.domain,
                relevance=round(rel, 4), gated=True)
    else:
        rel = None

    raw = base.verify_raw(claim, evidence)
    conf = calibrator.confidence(raw.support_prob)
    outlier = calibrator.score_outlier(raw.support_prob)
    low_conf = (float(raw.support_prob) < tau) if gate_on else calibrator.abstain(raw.support_prob, mode)
    abstain = low_conf or outlier
    reason = None if not abstain else "score_outlier" if outlier else "low_confidence"
    return VerifyResult(
        verdict=raw.verdict,
        calibrated_confidence=round(conf, 4),
        abstain=bool(abstain),
        abstain_reason=reason,
        sla_mode=mode,
        sla_alpha=alpha,
        sla_certified=bool(getattr(calibrator, "certified", False)),
        evidence_cited=evidence,
        score_outlier_warning=bool(outlier),
        raw_support_prob=round(float(raw.support_prob), 4),
        sufficiency=(round(float(raw.sufficiency), 4) if raw.sufficiency is not None else None),
        base_name=base.name,
        domain=calibrator.domain,
        relevance=(round(rel, 4) if rel is not None else None),
        gated=False,
    )
