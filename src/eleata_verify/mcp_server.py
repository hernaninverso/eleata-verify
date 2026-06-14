"""MCP server exposing eleata-verify as a `verify` tool for ecosystem clients (Toga, Claude Code, etc.).
Stdio transport. Wires the base verifier + calibrator from env (same vars as the HTTP API):
  EVERIFY_BASE=toga-nli  EVERIFY_TOGA_MODEL_DIR=...  EVERIFY_CALIBRATOR_JSON=...  EVERIFY_AUDIT_DB=...

Falls back gracefully if `mcp` isn't installed (the HTTP API is the primary surface).
"""
from __future__ import annotations

import os

from .audit import AuditLog
from .base import toga_nli_verifier
from .calibration import Calibrator
from .verify import verify

_STATE: dict = {"base": None, "cal": None, "audit": None}


def _wire():
    if _STATE["base"] is not None:
        return
    cal_json = os.environ.get("EVERIFY_CALIBRATOR_JSON")
    _STATE["cal"] = Calibrator.from_json(cal_json) if cal_json and os.path.exists(cal_json) else Calibrator()
    if os.environ.get("EVERIFY_BASE", "") == "toga-nli":
        _STATE["base"] = toga_nli_verifier(os.environ["EVERIFY_TOGA_MODEL_DIR"])
    if os.environ.get("EVERIFY_AUDIT_DB"):
        _STATE["audit"] = AuditLog(os.environ["EVERIFY_AUDIT_DB"])


def run_verify(claim: str, evidence: str, mode: str = "balanced") -> dict:
    """Programmatic entrypoint (also used by tests). Verify a claim against provided evidence."""
    _wire()
    if _STATE["base"] is None:
        return {"error": "no base verifier configured (set EVERIFY_BASE)"}
    res = verify(claim, evidence, _STATE["base"], _STATE["cal"], mode=mode)
    if _STATE["audit"] is not None:
        try:
            _STATE["audit"].record(res, claim)
        except Exception:
            pass
    return res.to_dict()


def main():  # pragma: no cover
    try:
        from mcp.server.fastmcp import FastMCP
    except Exception as e:
        raise SystemExit(f"mcp package not installed: {e}. Use the HTTP API (eleata_verify.api:app).")

    mcp = FastMCP("eleata-verify")

    @mcp.tool()
    def verify_claim(claim: str, evidence: str, mode: str = "balanced") -> dict:
        """Verify `claim` against provided `evidence`. Returns a CALIBRATED verdict with an abstention
        SLA: {verdict, calibrated_confidence, abstain, abstain_reason, shift_warning, evidence_cited}.
        mode='strict' bounds selective risk to ~1%, 'balanced' to ~5%. Conservative: abstains rather
        than guess; shift_warning=true means the input is outside the validated domain (out-of-SLA)."""
        return run_verify(claim, evidence, mode)

    mcp.run()


if __name__ == "__main__":  # pragma: no cover
    main()
