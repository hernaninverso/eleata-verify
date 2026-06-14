"""eleata-verify HTTP API. Evidence-provided mode. The base verifier + fitted calibrator are wired at
startup (legal beachhead: Toga NLI + a legal-domain calibrator). Hardened per ecosystem gotchas +
the F2a audit-3:
  - catch-all route mounted LAST (never shadow /verify, /health),
  - FAIL-CLOSED bearer auth: requires EVERIFY_API_TOKEN; running open needs an EXPLICIT
    EVERIFY_ALLOW_NO_AUTH=1 opt-in (dev only) — a missing token does NOT silently open the API,
  - kill-switch env (EVERIFY_KILL_SWITCH=1 => 503),
  - append-only audit log; EVERIFY_AUDIT_REQUIRED=1 makes a failed audit FAIL THE CALL (503) instead
    of silently dropping the record; failures are always counted and surfaced (no silent loss),
  - score_outlier_warning surfaced => caller knows the call is out-of-SLA.

Run: uvicorn eleata_verify.api:app  (wire via env: EVERIFY_CALIBRATOR_JSON, EVERIFY_BASE=...)
"""
from __future__ import annotations

import os
from typing import Optional

from fastapi import FastAPI, Header, HTTPException, Request
from pydantic import BaseModel

from .audit import AuditLog
from .base import BaseVerifier
from .calibration import Calibrator
from .verify import verify

app = FastAPI(title="eleata-verify", version="0.1.0")

_STATE: dict = {"base": None, "calibrator": None, "audit": None, "audit_failures": 0}


def _kill() -> bool:
    return os.environ.get("EVERIFY_KILL_SWITCH", "0") == "1"


def _allow_no_auth() -> bool:
    return os.environ.get("EVERIFY_ALLOW_NO_AUTH", "0") == "1"


def _check_auth(authorization: Optional[str]):
    """FAIL-CLOSED. Token required unless EVERIFY_ALLOW_NO_AUTH=1 is explicitly set (dev)."""
    token = os.environ.get("EVERIFY_API_TOKEN")
    if not token:
        if _allow_no_auth():
            return  # explicit dev opt-in
        raise HTTPException(status_code=503,
                            detail="auth not configured: set EVERIFY_API_TOKEN (or EVERIFY_ALLOW_NO_AUTH=1 for dev)")
    if authorization != f"Bearer {token}":
        raise HTTPException(status_code=401, detail="invalid or missing bearer token")


def configure(base: BaseVerifier, calibrator: Calibrator, audit_db: Optional[str] = None):
    """Wire the base verifier + fitted calibrator (+ optional audit db path). Call before serving."""
    _STATE["base"] = base
    _STATE["calibrator"] = calibrator
    _STATE["audit"] = AuditLog(audit_db) if audit_db else None
    _STATE["audit_failures"] = 0


def _ensure_wired():
    if _STATE["base"] is None or _STATE["calibrator"] is None:
        cal_json = os.environ.get("EVERIFY_CALIBRATOR_JSON")
        if cal_json and os.path.exists(cal_json):
            _STATE["calibrator"] = Calibrator.from_json(cal_json)
        if os.environ.get("EVERIFY_BASE", "") == "toga-nli":
            from .base import toga_nli_verifier
            _STATE["base"] = toga_nli_verifier(os.environ["EVERIFY_TOGA_MODEL_DIR"])
        if _STATE["audit"] is None and os.environ.get("EVERIFY_AUDIT_DB"):
            _STATE["audit"] = AuditLog(os.environ["EVERIFY_AUDIT_DB"])
    if _STATE["base"] is None or _STATE["calibrator"] is None:
        raise HTTPException(status_code=503, detail="verifier not configured")


class VerifyRequest(BaseModel):
    claim: str
    evidence: str
    mode: str = "balanced"  # strict | balanced


@app.get("/health")
def health():
    return {"status": "ok" if not _kill() else "killed",
            "wired": _STATE["base"] is not None and _STATE["calibrator"] is not None,
            "auth": "open(dev)" if (not os.environ.get("EVERIFY_API_TOKEN") and _allow_no_auth()) else "enforced",
            "audit_failures": _STATE["audit_failures"],
            "sla_certified": getattr(_STATE["calibrator"], "certified", False),
            "domain": getattr(_STATE["calibrator"], "domain", None)}


@app.post("/verify")
def verify_endpoint(req: VerifyRequest, request: Request, authorization: Optional[str] = Header(None)):
    if _kill():
        raise HTTPException(status_code=503, detail="service disabled (kill switch)")
    _check_auth(authorization)
    _ensure_wired()
    if req.mode not in ("strict", "balanced"):
        raise HTTPException(status_code=422, detail="mode must be 'strict' or 'balanced'")
    res = verify(req.claim, req.evidence, _STATE["base"], _STATE["calibrator"], mode=req.mode)
    if _STATE["audit"] is not None:
        try:
            _STATE["audit"].record(res, req.claim)
        except Exception as e:
            _STATE["audit_failures"] += 1
            if os.environ.get("EVERIFY_AUDIT_REQUIRED", "0") == "1":
                raise HTTPException(status_code=503, detail="audit log write failed (fail-closed)") from e
            # else: best-effort, but the failure is COUNTED and surfaced via /health + /audit-stats
    return res.to_dict()


@app.get("/audit-stats")
def audit_stats(authorization: Optional[str] = Header(None)):
    _check_auth(authorization)
    if _STATE["audit"] is None:
        return {"audit": "disabled", "audit_failures": _STATE["audit_failures"]}
    s = _STATE["audit"].stats()
    s["audit_failures"] = _STATE["audit_failures"]
    return s


# Catch-all MUST be the last route (ecosystem gotcha: it shadows everything mounted after it).
@app.get("/{full_path:path}")
def catch_all(full_path: str):
    raise HTTPException(status_code=404, detail="not found")
