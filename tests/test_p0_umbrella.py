"""P0 umbrella tests: certificate_level (verified CP table), audit_token (Ed25519 security props),
mapping (JMESPath), and the CLI (mock-bundle + verify-audit round-trip, diagnose dogfood)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from eleata_verify import audit_token as at  # noqa: E402
from eleata_verify import certificate_level, map_log  # noqa: E402

# --------------------------------------------------------------------------- certificate_level
# Ground truth = scipy.stats.beta.ppf(0.95, k+1, N-k) (one-sided 95% CP upper bound). These were verified
# numerically; the max-council v6 doc table was WRONG (it used the two-sided number for k=0 and was
# incorrect for k>=1). Trust THIS table.
CP_TABLE = {(300, 0): 0.0099, (300, 5): 0.0347, (500, 1): 0.0095,
            (1000, 0): 0.0030, (1000, 5): 0.0105, (2000, 0): 0.0015}


@pytest.mark.parametrize("Nk,expected", CP_TABLE.items())
def test_certificate_bound_matches_scipy(Nk, expected):
    N, k = Nk
    out = certificate_level(N, k)
    assert abs(out["bound"] - expected) < 1e-4, f"{Nk}: {out['bound']} vs {expected}"
    # cross-check directly against scipy if present
    try:
        from scipy.stats import beta
        assert abs(out["bound"] - float(beta.ppf(0.95, k + 1, N - k))) < 1e-9
    except Exception:
        pass


def test_certificate_levels():
    assert certificate_level(10, 0)["level"] == "diagnostic"      # N<300
    assert certificate_level(10, 0)["reliable"] is False          # N<30
    assert certificate_level(300, 0)["level"] == "provisional"    # bound 0.99% but N<1000
    assert certificate_level(1000, 0)["level"] == "acceptance"    # bound 0.30% <=8%, N>=1000
    # dead-zone-by-design: N>=1000 but 0.08 < bound <= 0.10 -> provisional, not acceptance
    z = next(certificate_level(1000, k) for k in range(60, 110)
             if 0.08 < certificate_level(1000, k)["bound"] <= 0.10)
    assert z["level"] == "provisional"
    # bound > 0.10 -> diagnostic regardless of N
    assert certificate_level(1000, 200)["level"] == "diagnostic"
    assert certificate_level(50, 0)["reliable"] is True           # N>=30


def test_certificate_validation():
    for bad in [(0, 0), (10, 11), (-1, 0)]:
        with pytest.raises(ValueError):
            certificate_level(*bad)
    with pytest.raises(ValueError):
        certificate_level(100, 0, alpha=1.5)
    with pytest.raises(ValueError):
        certificate_level(100, 0, alpha=0.0)


# --------------------------------------------------------------------------- audit_token
def _bundle(pub):
    return {"schema": "eleata.bundle/0", "dev": False, "certificate_id": "cert-A",
            "public_key_b64": pub, "certificate": {"level": "acceptance", "bound": 0.003, "N": 1000, "k": 0},
            "domain": "legal", "_note": "ignored by bundle_hash"}


def _sign(bundle, priv, **over):
    fields = dict(certificate_id="cert-A", decision="pass", risk_bound=0.02,
                  nonce=at.new_nonce(), ts=time.time_ns(), bundle_hash_hex=at.bundle_hash(bundle),
                  input_hash_hex=at.input_hash("the claim", "the evidence"))
    fields.update(over)
    tok = at.sign_token(private_key_b64=priv, **fields)
    return tok, fields


def test_audit_token_input_binding_prevents_replay():
    priv, pub = at.generate_keypair()
    b = _bundle(pub)
    tok, f = _sign(b, priv)
    bad = dict(f); bad["input_hash_hex"] = at.input_hash("a DIFFERENT claim", "x")  # replay onto another input
    assert at.verify_token(tok, public_key_b64=pub, **bad) is False
    assert at.input_hash("ab", "c") != at.input_hash("a", "bc")        # length-prefixed: no collision


def test_audit_token_roundtrip():
    priv, pub = at.generate_keypair()
    b = _bundle(pub)
    tok, f = _sign(b, priv)
    assert at.verify_token(tok, public_key_b64=pub, **f) is True


def test_audit_token_wrong_key_fails():
    priv, pub = at.generate_keypair()
    _, pub2 = at.generate_keypair()
    b = _bundle(pub)
    tok, f = _sign(b, priv)
    assert at.verify_token(tok, public_key_b64=pub2, **f) is False    # different public key


def test_audit_token_tamper_fails():
    priv, pub = at.generate_keypair()
    b = _bundle(pub)
    tok, f = _sign(b, priv)
    bad = dict(f); bad["risk_bound"] = 0.001                          # claim a smaller risk
    assert at.verify_token(tok, public_key_b64=pub, **bad) is False
    bad2 = dict(f); bad2["decision"] = "abstain"
    assert at.verify_token(tok, public_key_b64=pub, **bad2) is False


def test_audit_token_bundle_confusion_fails():
    """A token minted for bundle A must NOT verify against a different bundle B (the council blocker)."""
    priv, pub = at.generate_keypair()
    bA = _bundle(pub)
    bB = _bundle(pub); bB["certificate"] = {"level": "acceptance", "bound": 0.001, "N": 5000, "k": 0}
    assert at.bundle_hash(bA) != at.bundle_hash(bB)
    tok, f = _sign(bA, priv)                                          # signed over bundle_hash(A)
    fB = dict(f); fB["bundle_hash_hex"] = at.bundle_hash(bB)          # verifier checks against B
    assert at.verify_token(tok, public_key_b64=pub, **fB) is False


def test_audit_token_failclosed_on_garbage():
    assert at.verify_token("!!notb64!!", certificate_id="x", decision="pass", risk_bound=0.1,
                           nonce="x", ts=1, bundle_hash_hex="0" * 64, input_hash_hex="0" * 64,
                           public_key_b64="bad") is False


def test_private_key_never_in_bundle():
    priv, pub = at.generate_keypair()
    b = _bundle(pub)
    assert priv not in json.dumps(b)                                  # the secret is never serialized
    assert "_b64" in "public_key_b64" and b.get("public_key_b64") == pub


def test_ignored_keys_dont_change_bundle_hash():
    priv, pub = at.generate_keypair()
    b1 = _bundle(pub)
    b2 = dict(b1); b2["_note"] = "different comment"; b2["_extra"] = "x"
    assert at.bundle_hash(b1) == at.bundle_hash(b2)                   # _-prefixed keys excluded


# --------------------------------------------------------------------------- mapping
def test_map_log_nested():
    raw = {"response": {"content": "X is affected"}, "context": {"chunks": [{"text": "advisory ..."}]},
           "metadata": {"session_id": "s1"}}
    m = {"claim": "response.content", "evidence": "context.chunks[0].text", "unit_id": "metadata.session_id"}
    out = map_log(raw, m)
    assert out["claim"] == "X is affected" and out["evidence"].startswith("advisory")
    assert out["unit_id"] == "s1" and out["_map_incomplete"] is False


def test_map_log_incomplete_flagged_not_dropped():
    out = map_log({"a": 1}, {"claim": "missing.path", "evidence": "a"})
    assert out["claim"] is None and out["_map_incomplete"] is True and "claim" in out["_missing"]


def test_map_log_validation():
    with pytest.raises(ValueError):
        map_log({}, {})
    with pytest.raises(ValueError):
        map_log({}, {"claim": 123})


# --------------------------------------------------------------------------- CLI
def test_cli_mock_bundle_and_verify_audit_roundtrip(tmp_path, capsys):
    from eleata_verify import cli
    bpath = tmp_path / "mock.json"
    assert cli.main(["mock-bundle", "-o", str(bpath)]) == 0
    bundle = json.loads(bpath.read_text())
    assert bundle["dev"] is True and bundle["allow_unsigned"] is True
    # sign a decision with a fresh keypair whose public key we put in a bundle, then verify via CLI
    priv, pub = at.generate_keypair()
    b = _bundle(pub); bp = tmp_path / "real.json"; bp.write_text(json.dumps(b))
    nonce = at.new_nonce(); ts = time.time_ns(); ih = at.input_hash("c", "e")
    tok = at.sign_token(certificate_id="cert-A", decision="pass", risk_bound=0.02, nonce=nonce, ts=ts,
                        bundle_hash_hex=at.bundle_hash(b), input_hash_hex=ih, private_key_b64=priv)
    rc = cli.main(["verify-audit", tok, "--bundle", str(bp), "--cert", "cert-A", "--decision", "pass",
                   "--risk-bound", "0.02", "--nonce", nonce, "--ts", str(ts), "--input-hash", ih])
    assert rc == 0 and "VALID" in capsys.readouterr().out


def test_cli_diagnose_jsonl(tmp_path, capsys):
    from eleata_verify import cli
    rows = []
    for i in range(40):                                              # 40 independent irrelevant units
        asserted = i < 14                                           # ~35% over-assert -> signal
        rows.append({"claim": f"c{i}", "evidence": f"e{i}", "irrelevant": True, "unit_id": f"u{i}",
                     "predicted": "supported" if asserted else "not_enough_evidence"})
    jp = tmp_path / "logs.jsonl"; jp.write_text("\n".join(json.dumps(r) for r in rows))
    assert cli.main(["diagnose", "--quick", "--jsonl", str(jp)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["n_independent_units"] == 40 and out["unit_escapes"] == 14
    assert "signal detected" in out["verdict"] and out["certificate"]["reliable"] is True


def test_cli_diagnose_jsonl_no_unit_id_forces_diagnostic(tmp_path, capsys):
    """Without unit_id, rows may be correlated -> must NOT fabricate independent units / certify a bound."""
    from eleata_verify import cli
    rows = [{"claim": f"c{i}", "evidence": f"e{i}", "irrelevant": True,
             "predicted": "supported" if i < 14 else "not_enough_evidence"} for i in range(40)]
    jp = tmp_path / "nouid.jsonl"; jp.write_text("\n".join(json.dumps(r) for r in rows))
    cli.main(["diagnose", "--quick", "--jsonl", str(jp)])
    out = json.loads(capsys.readouterr().out)
    assert out["independent_units"] is False
    assert out["certificate"]["level"] == "diagnostic" and out["certificate"]["bound"] is None
    assert "no unit_id" in out["verdict"]


def test_certificate_rounding_does_not_flip_decision():
    """The tier decision uses the unrounded bound; verify no (N,k) near the 0.08 boundary mis-classifies."""
    from scipy.stats import beta
    for N in (1000, 1200, 1500, 2000):
        for k in range(0, 200):
            out = certificate_level(N, k)
            raw = float(beta.ppf(0.95, k + 1, N - k))
            expect_acc = (raw <= 0.08) and (N >= 1000)
            assert (out["level"] == "acceptance") == expect_acc, (N, k, raw, out["level"])


@pytest.mark.skipif(not (ROOT / "eval" / "exp4_legal_arrays.npz").exists(), reason="dogfood npz absent")
def test_cli_diagnose_dogfood_legal(capsys):
    from eleata_verify import cli
    assert cli.main(["diagnose", "--quick", "--dogfood", "legal"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["n_independent_units"] > 300 and out["OA_pair_descriptive"] > 0.5  # legal NLI over-asserts
