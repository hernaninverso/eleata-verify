"""Acceptance run -> reproducible certificate bundle -> verify (P1).

Turns the diagnostic into a CERTIFICATE ARTIFACT whose integrity rests on REPRODUCIBILITY, not on a
signature we control. Design FROZEN by the council-v2 resolution (docs/specs/p1-acceptance-bundle.md):

- NO fit/holdout split and NO seed. P1 selects nothing (no threshold tuning), so certifying on ALL
  independent units is statistically valid (a binomial proportion CI on a fixed verifier — no selection
  bias) AND it removes the seed-shopping vector entirely.
- `manifest_hash` binds the RAW content: per row it hashes (unit_id, label, predicted, sha256(claim),
  sha256(evidence)). A content-swap (change the evidence, keep the label) flips the hash, so `verify`
  catches it.
- `verify_bundle(bundle, units)` recomputes the manifest hash AND the certificate from the data and asserts
  both equal the bundle's claim — so an auditor with the REAL data proves the certificate was not fudged,
  WITHOUT trusting eleata.
- The eleata provenance signature (optional) proves "eleata issued this bundle" — NOT that the input data is
  authentic (signing client-supplied data cannot authenticate it; that is the auditor's job).
- The labels (which rows are irrelevant) are CLIENT-SUPPLIED, so the certificate is conditional on their
  integrity — stated loudly in the bundle and the report.
"""
from __future__ import annotations

import hashlib
import json

from . import audit_token as at
from .certificate import certificate_level

SCHEMA = "eleata.bundle/1"
_ASSERTIVE = {"supported", "refuted", "support", "refute", "pass-assert"}
_IRRELEVANT_LABELS = {"not_enough_evidence", "nei", "irrelevant", "unrelated", "neutral"}
MAX_UNITS = 5_000_000          # hard cap; above this, require paginated/streamed certification (P2)


def is_assert(verdict) -> bool:
    return isinstance(verdict, str) and verdict.strip().lower() in _ASSERTIVE


def is_irrelevant(row: dict) -> bool:
    if isinstance(row.get("irrelevant"), bool):
        return row["irrelevant"]
    g = row.get("label") or row.get("gold")
    return isinstance(g, str) and g.strip().lower() in _IRRELEVANT_LABELS


def _pred(row: dict):
    return row.get("predicted") or row.get("pred") or row.get("verdict")


def tally_units(rows) -> tuple[dict, int, int, bool]:
    """From rows, build {unit_id: any-pair-over-asserted} over the IRRELEVANT stratum + pair counts +
    whether every irrelevant row carried a unit_id (independence). Mirrors the diagnose logic; never
    fabricates a per-row unit (that would inflate N — a lie)."""
    units: dict = {}
    n_irr = n_assert = 0
    independent = True
    for idx, row in enumerate(rows):
        if not isinstance(row, dict) or not is_irrelevant(row):
            continue
        n_irr += 1
        asserted = is_assert(_pred(row))
        if asserted:
            n_assert += 1
        raw_uid = row.get("unit_id") or row.get("unit")
        if raw_uid is None:
            independent = False
        uid = str(raw_uid) if raw_uid is not None else f"_row{idx}"
        units[uid] = units.get(uid, False) or asserted
    return units, n_irr, n_assert, independent


def _sha(s) -> str:
    return hashlib.sha256(("" if s is None else str(s)).encode("utf-8")).hexdigest()


def manifest_hash(units) -> str:
    """SHA-256 over the canonical, sorted list of (unit_id, label, predicted, sha256(claim), sha256(evidence))
    of EVERY row. Binds the raw content (claim/evidence hashed) so a content-swap is detected by `verify`."""
    rows = sorted(
        (str(u.get("unit_id") or u.get("unit") or ""),
         str(u.get("label") or u.get("gold") or ""),
         str(_pred(u) or ""),
         _sha(u.get("claim")), _sha(u.get("evidence")))
        for u in units)
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode("utf-8")).hexdigest()


def _certificate_id(mh: str, domain: str, alpha: float) -> str:
    """Identifier bound to ALL inputs that change the certificate: the manifest, the domain, AND alpha
    (omitting alpha let two runs at different alpha share an id — audit fix). Hash a STRUCTURED list (not an
    f-string) so a ':' inside `domain` can't be confused with a delimiter, and a canonical, round-trippable
    alpha string (not repr) so a float vs Decimal can never diverge."""
    payload = json.dumps([str(mh), str(domain), f"{float(alpha):.12g}"], separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _certificate(units_escapes: dict, independent: bool, alpha: float) -> dict:
    N = len(units_escapes)
    k = sum(1 for v in units_escapes.values() if v)
    if not independent:
        return {"level": "diagnostic", "reliable": False, "bound": None, "N": N, "k": k, "alpha": alpha,
                "message": "No unit_id: rows may be correlated, N is NOT independent units, no CP bound "
                           "emitted; over-assertion is an indicative point estimate only."}
    return certificate_level(N, k, alpha)


def acceptance_run(units, *, domain: str, alpha: float = 0.05, eleata_signing_key: str | None = None,
                   created_at: str | None = None) -> tuple[dict, str]:
    """Certify over ALL independent units. Returns (bundle, decision_token_private_key_b64). The private key
    is the CLIENT's secret for signing per-inference decision tokens (P0) — never put it in the bundle."""
    units = list(units)
    if not units:
        raise ValueError("units must be non-empty")
    if len(units) > MAX_UNITS:
        raise ValueError(f"too many units ({len(units)} > {MAX_UNITS}); paginate (P2)")
    if not (isinstance(alpha, float) and 0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be a float in (0,1), got {alpha!r}")
    mh = manifest_hash(units)
    ue, n_irr, n_assert, independent = tally_units(units)
    if len(ue) == 0:
        raise ValueError("no irrelevant-evidence rows found (need rows with a label / irrelevant flag)")
    cert = _certificate(ue, independent, alpha)
    priv, pub = at.generate_keypair()
    core = {"schema": SCHEMA, "dev": False,
            "certificate_id": _certificate_id(mh, str(domain), alpha),
            "domain": str(domain), "alpha": alpha, "manifest_hash": mh,
            "n_units": cert["N"], "k_over_assertions": cert["k"], "n_irrelevant_pairs": n_irr,
            "independent_units": bool(independent), "certificate": cert, "public_key_b64": pub,
            "labeling": "client-supplied labels — the certificate is CONDITIONAL on their integrity"}
    if created_at is not None:
        core["created_at"] = str(created_at)
    bundle = dict(core)
    if eleata_signing_key:
        bundle["eleata_provenance"] = {
            "alg": "ed25519", "signature": at.sign_bundle_core(core, eleata_signing_key),
            "note": "proves eleata ISSUED this bundle (provenance); does NOT prove the input data is authentic"}
    return bundle, priv


def _core(bundle: dict) -> dict:
    """The signed/hashed core = the bundle without the provenance block (which contains the signature)."""
    return {k: v for k, v in bundle.items() if k != "eleata_provenance"}


def verify_bundle(bundle: dict, units, *, eleata_pubkey_b64: str | None = None) -> dict:
    """Reproducibility check: recompute manifest_hash + certificate from `units` and assert they equal the
    bundle's claim. Optionally verify eleata provenance. FAIL-CLOSED: any error => valid False. Returns a
    dict {valid, reasons, recomputed, provenance}."""
    reasons = []
    try:
        units = list(units)
        mh = manifest_hash(units)
        if mh != bundle.get("manifest_hash"):
            reasons.append("manifest_hash mismatch (the data differs from what was certified)")
        alpha = float(bundle.get("alpha", 0.05))
        if not (0.0 < alpha < 1.0):
            raise ValueError("bundle alpha out of (0,1)")
        # internal consistency: certificate_id must equal sha256(manifest_hash:domain:alpha) — catches a
        # tampered domain / alpha / id that the data re-derivation alone would not (the certificate doesn't
        # depend on domain). Recompute from the BUNDLE's own manifest_hash so it checks the bundle's claim.
        cid = _certificate_id(str(bundle.get("manifest_hash")), str(bundle.get("domain")), alpha)
        if cid != bundle.get("certificate_id"):
            reasons.append("certificate_id inconsistent with (manifest_hash, domain, alpha)")
        ue, _n_irr, _n_assert, independent = tally_units(units)
        recomputed = _certificate(ue, independent, alpha)
        claimed = bundle.get("certificate", {})
        for f in ("level", "N", "k"):
            if recomputed.get(f) != claimed.get(f):
                reasons.append(f"certificate.{f} mismatch (recomputed {recomputed.get(f)} != "
                               f"bundle {claimed.get(f)})")
        rb, cb = recomputed.get("bound"), claimed.get("bound")
        if (rb is None) != (cb is None) or (rb is not None and cb is not None and abs(rb - cb) > 1e-9):
            reasons.append(f"certificate.bound mismatch (recomputed {rb} != bundle {cb})")
    except Exception as e:                       # fail-closed
        return {"valid": False, "reasons": [f"error: {type(e).__name__}"], "recomputed": None,
                "provenance": "error"}

    provenance = "absent"
    prov = bundle.get("eleata_provenance")
    if prov:
        if eleata_pubkey_b64:
            ok = at.verify_bundle_signature(_core(bundle), prov.get("signature", ""), eleata_pubkey_b64)
            provenance = "verified" if ok else "INVALID"
            if not ok:
                reasons.append("eleata provenance signature INVALID for the given public key")
        else:
            provenance = "unverified (no --eleata-pubkey; reproducibility is the load-bearing check)"
    return {"valid": len(reasons) == 0, "reasons": reasons,
            "recomputed": {k: recomputed.get(k) for k in ("level", "bound", "N", "k", "reliable")},
            "provenance": provenance}
