"""Production runtime Guard (P2). Deploys a certificate at inference time: it COMPOSES the existing
`verify()` (calibrated confidence + relevance gate + abstain) and adds a per-decision audit token (P0)
bound to BOTH the certificate (bundle_hash) AND the specific input (input_hash) — so an auditor can prove a
logged decision belongs to the certificate and was made on that exact claim+evidence (no replay).

The Guard NEVER weakens verify()'s decision. Two hard rules (council-v2 P2 resolution):
  - decision = "pass" iff verify() did NOT abstain; "abstain" otherwise.
  - if the calibrator is NOT certified (no SLA), the Guard FORCES decision="abstain" and risk_bound=None —
    it never signs a "pass" carrying an SLA that does not hold.

Pure-ish: the only effects are the RNG (nonce) and the clock (ts); no I/O. The caller logs the GuardResult
(token + input_hash) into their own observability; `eleata verify-audit` checks it later.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass

from . import audit_token as at
from .base import BaseVerifier
from .calibration import Calibrator
from .verify import verify

_UNCERTIFIED_RISK = 1.0   # signed risk_bound sentinel for an uncertified decision = "no bound / max risk"


@dataclass
class GuardResult:
    decision: str                      # "pass" (rely on the verdict) | "abstain" (route to human)
    verdict: str                       # Supported | Refuted | Not Enough Evidence
    calibrated_confidence: float
    risk_bound: float | None        # the certified SLA alpha for this decision; None if uncertified
    certified: bool                    # the calibrator carries the SGR guarantee
    abstain_reason: str | None
    relevance: float | None
    gated: bool
    score_outlier_warning: bool
    certificate_id: str
    input_hash: str                    # sha256(claim+evidence) — bound into the token
    audit_token: str
    nonce: str
    ts: int

    def to_dict(self) -> dict:
        return asdict(self)


class Guard:
    def __init__(self, base: BaseVerifier, calibrator: Calibrator, *, bundle: dict, signing_key_b64: str,
                 relevance_scorer=None):
        if not bundle.get("public_key_b64"):
            raise ValueError("bundle must carry public_key_b64 (the decision-token verification key)")
        self.base = base
        self.calibrator = calibrator
        self.bundle = bundle
        self.signing_key_b64 = signing_key_b64
        self.relevance_scorer = relevance_scorer
        self._bundle_hash = at.bundle_hash(bundle)
        self._cert_id = str(bundle.get("certificate_id", ""))

    def decide(self, claim: str, evidence: str, mode: str = "balanced") -> GuardResult:
        r = verify(claim, evidence, self.base, self.calibrator, mode=mode,
                   relevance_scorer=self.relevance_scorer)
        certified = bool(r.sla_certified)
        abstain_reason: str | None
        # HARD RULE: an uncertified calibrator can never produce a signed "pass" carrying an SLA.
        if not certified:
            decision = "abstain"
            risk_bound = None
            abstain_reason = r.abstain_reason or "uncertified"
        else:
            decision = "abstain" if r.abstain else "pass"
            risk_bound = float(r.sla_alpha)
            abstain_reason = r.abstain_reason
        ih = at.input_hash(claim, evidence)
        nonce = at.new_nonce()
        ts = time.time_ns()
        # Sentinel for an uncertified decision = 1.0 (= "no bound / max risk"), NEVER 0.0: a signed 0.0 could
        # be misread by a consumer that ignores `decision` as "zero risk" (the BEST), when uncertified is the
        # WORST. 1.0 reads as "risk <= 100% = no guarantee" — honest. GuardResult.risk_bound stays None.
        signed_risk = risk_bound if risk_bound is not None else _UNCERTIFIED_RISK
        token = at.sign_token(certificate_id=self._cert_id, decision=decision, risk_bound=signed_risk,
                              nonce=nonce, ts=ts, bundle_hash_hex=self._bundle_hash, input_hash_hex=ih,
                              private_key_b64=self.signing_key_b64)
        return GuardResult(
            decision=decision, verdict=r.verdict, calibrated_confidence=r.calibrated_confidence,
            risk_bound=risk_bound, certified=certified, abstain_reason=abstain_reason,
            relevance=r.relevance, gated=r.gated, score_outlier_warning=r.score_outlier_warning,
            certificate_id=self._cert_id, input_hash=ih, audit_token=token, nonce=nonce, ts=ts)

    def verify_decision(self, gr: GuardResult) -> bool:
        """Self-check: the GuardResult's token verifies against the bundle's public key (the same check an
        external auditor runs). The signed risk_bound is 1.0 when uncertified (risk_bound=None display)."""
        return at.verify_token(gr.audit_token, certificate_id=gr.certificate_id, decision=gr.decision,
                               risk_bound=(gr.risk_bound if gr.risk_bound is not None else _UNCERTIFIED_RISK),
                               nonce=gr.nonce, ts=gr.ts, bundle_hash_hex=self._bundle_hash,
                               input_hash_hex=gr.input_hash, public_key_b64=self.bundle["public_key_b64"])
