"""Per-decision audit token (Ed25519, ASYMMETRIC) — external verifiability of a logged decision (P0).

An auditor must be able to verify that a logged decision genuinely belongs to a certificate WITHOUT holding
any secret. Design (council-v2 hardened):

- ONE Ed25519 keypair per AcceptanceRun. The PRIVATE key is the CLIENT's (passed as `ELEATA_SIGNING_KEY`,
  base64; NEVER written to the bundle, NEVER logged). The PUBLIC key lives in the bundle. The signing key is
  independent random (Ed25519 keygen) — NEVER derived from the public `certificate_id` (that derivation, in
  an earlier draft, made the token forgeable).
- The signed message is `DOMAIN_SEP + canonical_json(payload)`, where the payload BINDS the `bundle_hash`
  (SHA-256 of the bundle's canonical core). This kills the bundle-confusion attack: a token minted for a
  weak bundle cannot be replayed as proof for a different (e.g. stronger) bundle — the recomputed
  `bundle_hash` won't match, and the bundle's own public key won't verify it either.
- `verify_token` is FAIL-CLOSED: returns False on ANY failure (bad signature, malformed input, wrong key),
  never raises to the caller.

Replay of a *valid* token as itself is out of P0 scope: the (nonce, ts) bind it to one decision; dedup of
identical tokens is the client's logging concern (documented, not silently assumed). `cryptography` is a
lazy/optional dependency (the `crypto` extra) — importing the core never requires it.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os

DOMAIN_SEP = b"eleata-audit-v1:"
BUNDLE_SEP = b"eleata-bundle-v1:"          # domain separation for bundle-provenance signatures
_VALID_DECISIONS = ("pass", "abstain")
_NONCE_MIN_BYTES = 16


def _b64e(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii")


def _b64d(s: str) -> bytes:
    return base64.urlsafe_b64decode(s.encode("ascii"))


def _canonical(obj: dict) -> bytes:
    """Deterministic JSON: sorted keys, compact separators, no NaN/Inf, ensure_ascii for byte-stability."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False,
                      ensure_ascii=True).encode("ascii")


def new_nonce(n_bytes: int = _NONCE_MIN_BYTES) -> str:
    """A fresh high-entropy nonce (urlsafe-b64). >= 16 bytes."""
    if n_bytes < _NONCE_MIN_BYTES:
        raise ValueError(f"nonce must be >= {_NONCE_MIN_BYTES} bytes")
    return _b64e(os.urandom(n_bytes))


def input_hash(claim: str, evidence: str) -> str:
    """SHA-256 (hex) binding the specific (claim, evidence) a decision was made on. Length-prefixed so
    `claim='ab',evidence='c'` and `claim='a',evidence='bc'` cannot collide."""
    c = "" if claim is None else str(claim)
    e = "" if evidence is None else str(evidence)
    return hashlib.sha256(f"{len(c)}:{c}\x00{len(e)}:{e}".encode()).hexdigest()


def bundle_hash(bundle: dict) -> str:
    """SHA-256 (hex) of the bundle's canonical core. Binds the token to THIS bundle (cert id + public key +
    certificate claim). Keys whose name starts with '_' are excluded (DX/comment fields that must not affect
    the binding); everything else — including `public_key_b64` and the `certificate` block — is bound."""
    core = {k: v for k, v in bundle.items() if not str(k).startswith("_")}
    return hashlib.sha256(_canonical(core)).hexdigest()


def generate_keypair() -> tuple[str, str]:
    """Generate an Ed25519 keypair. Returns (private_key_b64, public_key_b64) of the raw 32-byte keys.
    The private key is the client's secret; only the public key goes in the bundle."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    sk = Ed25519PrivateKey.generate()
    raw_priv = sk.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw,
                                serialization.NoEncryption())
    raw_pub = sk.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    return _b64e(raw_priv), _b64e(raw_pub)


def _payload(certificate_id: str, decision: str, risk_bound: float, nonce: str, ts: int,
             bundle_hash_hex: str, input_hash_hex: str) -> dict:
    if decision not in _VALID_DECISIONS:
        raise ValueError(f"decision must be one of {_VALID_DECISIONS}, got {decision!r}")
    if not isinstance(ts, int):
        raise ValueError("ts must be an int (nanoseconds, time.time_ns())")
    rb = round(float(risk_bound), 6)
    if not (0.0 <= rb <= 1.0):
        raise ValueError(f"risk_bound must be in [0,1], got {risk_bound}")
    if len(_b64d(nonce)) < _NONCE_MIN_BYTES:
        raise ValueError(f"nonce must decode to >= {_NONCE_MIN_BYTES} bytes")
    for nm, h in (("bundle_hash", bundle_hash_hex), ("input_hash", input_hash_hex)):
        if not (isinstance(h, str) and len(h) == 64):
            raise ValueError(f"{nm} must be a 64-char hex sha256")
    return {"bundle_hash": bundle_hash_hex, "cert": str(certificate_id), "decision": decision,
            "input_hash": input_hash_hex, "nonce": nonce, "risk_bound": rb, "ts": ts}


def sign_token(*, certificate_id: str, decision: str, risk_bound: float, nonce: str, ts: int,
               bundle_hash_hex: str, input_hash_hex: str, private_key_b64: str) -> str:
    """Sign a decision over DOMAIN_SEP + canonical(payload). The payload binds `input_hash` (the specific
    claim+evidence — so a token cannot be replayed onto another input) AND `bundle_hash` (the certificate)."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    msg = DOMAIN_SEP + _canonical(
        _payload(certificate_id, decision, risk_bound, nonce, ts, bundle_hash_hex, input_hash_hex))
    sk = Ed25519PrivateKey.from_private_bytes(_b64d(private_key_b64))
    return _b64e(sk.sign(msg))


def sign_bundle_core(core: dict, private_key_b64: str) -> str:
    """Provenance signature: 'eleata issued this bundle'. Signs BUNDLE_SEP + canonical(core) with eleata's
    key. NOTE: this proves provenance, NOT that the bundle's input data is authentic."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    sk = Ed25519PrivateKey.from_private_bytes(_b64d(private_key_b64))
    return _b64e(sk.sign(BUNDLE_SEP + _canonical(core)))


def verify_bundle_signature(core: dict, signature_b64: str, public_key_b64: str) -> bool:
    """Verify an eleata provenance signature over a bundle core. FAIL-CLOSED."""
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        pk = Ed25519PublicKey.from_public_bytes(_b64d(public_key_b64))
        try:
            pk.verify(_b64d(signature_b64), BUNDLE_SEP + _canonical(core))
            return True
        except InvalidSignature:
            return False
    except Exception:
        return False


def verify_token(token_b64: str, *, certificate_id: str, decision: str, risk_bound: float, nonce: str,
                 ts: int, bundle_hash_hex: str, input_hash_hex: str, public_key_b64: str) -> bool:
    """Verify a token against the bundle's public key. FAIL-CLOSED: False on ANY error, never raises."""
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        msg = DOMAIN_SEP + _canonical(
            _payload(certificate_id, decision, risk_bound, nonce, ts, bundle_hash_hex, input_hash_hex))
        pk = Ed25519PublicKey.from_public_bytes(_b64d(public_key_b64))
        try:
            pk.verify(_b64d(token_b64), msg)
            return True
        except InvalidSignature:
            return False
    except Exception:
        return False
