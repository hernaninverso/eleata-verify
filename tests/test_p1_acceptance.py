"""P1 tests: acceptance_run (deterministic, no split/seed), manifest_hash (binds raw content),
verify_bundle (reproducibility + tamper detection + provenance), report rendering, CLI round-trip."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from eleata_verify import acceptance_run, manifest_hash, render_report, verify_bundle  # noqa: E402
from eleata_verify import audit_token as at  # noqa: E402


def _units(n_units=40, n_assert=14, with_text=True):
    rows = []
    for i in range(n_units):
        r = {"unit_id": f"u{i}", "irrelevant": True,
             "predicted": "supported" if i < n_assert else "not_enough_evidence"}
        if with_text:
            r["claim"] = f"claim {i}"; r["evidence"] = f"evidence {i}"
        rows.append(r)
    return rows


# --------------------------------------------------------------------------- acceptance_run
def test_acceptance_run_deterministic_and_no_seed():
    u = _units()
    b1, _ = acceptance_run(u, domain="legal")
    b2, _ = acceptance_run(u, domain="legal")
    # bundle core is identical except the per-run public key (fresh each run)
    strip = lambda b: {k: v for k, v in b.items() if k != "public_key_b64"}  # noqa: E731
    assert strip(b1) == strip(b2)
    assert "holdout_seed" not in b1 and b1["n_units"] == 40 and b1["k_over_assertions"] == 14
    assert b1["certificate"]["level"] == "diagnostic"    # N=40 < 300 (and 35% OA) -> diagnostic
    assert b1["independent_units"] is True
    # a clean, large enough sample certifies: 1200 units, 0 over-assertions -> acceptance
    clean = [{"unit_id": f"u{i}", "irrelevant": True, "predicted": "not_enough_evidence",
              "claim": f"c{i}", "evidence": f"e{i}"} for i in range(1200)]
    bc, _ = acceptance_run(clean, domain="legal")
    assert bc["certificate"]["level"] == "acceptance" and bc["k_over_assertions"] == 0


def test_acceptance_run_no_unit_id_is_diagnostic():
    u = [{"irrelevant": True, "predicted": "supported", "claim": "c", "evidence": "e"} for _ in range(40)]
    b, _ = acceptance_run(u, domain="x")
    assert b["independent_units"] is False
    assert b["certificate"]["level"] == "diagnostic" and b["certificate"]["bound"] is None


def test_acceptance_run_private_key_not_in_bundle():
    b, priv = acceptance_run(_units(), domain="legal")
    assert priv not in json.dumps(b)
    assert b["public_key_b64"] and "private" not in json.dumps(b).lower()


# --------------------------------------------------------------------------- manifest_hash binds content
def test_manifest_hash_binds_evidence_text():
    u = _units()
    h0 = manifest_hash(u)
    swapped = [dict(r) for r in u]
    swapped[0]["evidence"] = "DIFFERENT evidence"        # content-swap, same label
    assert manifest_hash(swapped) != h0                  # the swap flips the hash
    # same content, different order -> same hash (sorted/canonical)
    assert manifest_hash(list(reversed(u))) == h0


# --------------------------------------------------------------------------- verify_bundle
def test_verify_bundle_roundtrip_valid():
    u = _units()
    b, _ = acceptance_run(u, domain="legal")
    res = verify_bundle(b, u)
    assert res["valid"] is True and res["reasons"] == []
    assert res["recomputed"]["N"] == 40 and res["recomputed"]["k"] == 14


def test_verify_bundle_detects_content_swap():
    u = _units()
    b, _ = acceptance_run(u, domain="legal")
    swapped = [dict(r) for r in u]; swapped[0]["evidence"] = "tampered"
    res = verify_bundle(b, swapped)
    assert res["valid"] is False and any("manifest_hash" in r for r in res["reasons"])


def test_verify_bundle_detects_label_flip_changing_k():
    u = _units(n_assert=14)
    b, _ = acceptance_run(u, domain="legal")
    tampered = [dict(r) for r in u]
    tampered[0]["predicted"] = "not_enough_evidence"     # flip an over-assertion -> k changes
    res = verify_bundle(b, tampered)
    assert res["valid"] is False                          # manifest_hash AND certificate.k both mismatch


def test_verify_bundle_detects_tampered_domain():
    u = _units()
    b, _ = acceptance_run(u, domain="legal")
    b2 = dict(b); b2["domain"] = "cve"                    # mutate domain; certificate_id no longer consistent
    res = verify_bundle(b2, u)
    assert res["valid"] is False and any("certificate_id" in r for r in res["reasons"])


def test_certificate_id_includes_alpha():
    u = _units()
    b1, _ = acceptance_run(u, domain="legal", alpha=0.05)
    b2, _ = acceptance_run(u, domain="legal", alpha=0.01)
    assert b1["certificate_id"] != b2["certificate_id"]   # same manifest+domain, different alpha -> different id


def test_acceptance_run_rejects_bad_alpha():
    for bad in (0.0, 1.0, 1.5, float("nan")):
        with pytest.raises(ValueError):
            acceptance_run(_units(), domain="x", alpha=bad)


def test_verify_bundle_detects_forged_bound():
    u = _units()
    b, _ = acceptance_run(u, domain="legal")
    b["certificate"] = dict(b["certificate"]); b["certificate"]["bound"] = 0.0001  # fudge a tiny bound
    res = verify_bundle(b, u)
    assert res["valid"] is False and any("bound" in r for r in res["reasons"])


# --------------------------------------------------------------------------- provenance signature
def test_provenance_signature_roundtrip_and_tamper():
    priv, pub = at.generate_keypair()
    b, _ = acceptance_run(_units(), domain="legal", eleata_signing_key=priv)
    assert "eleata_provenance" in b
    res = verify_bundle(b, _units(), eleata_pubkey_b64=pub)
    assert res["valid"] is True and res["provenance"] == "verified"
    # wrong key -> provenance INVALID
    _, pub2 = at.generate_keypair()
    res2 = verify_bundle(b, _units(), eleata_pubkey_b64=pub2)
    assert res2["valid"] is False and res2["provenance"] == "INVALID"
    # tampering the signed core (domain) breaks provenance
    b2 = dict(b); b2["domain"] = "other"
    res3 = verify_bundle(b2, _units(), eleata_pubkey_b64=pub)
    assert res3["provenance"] == "INVALID"


def test_provenance_unverified_without_pubkey():
    priv, _ = at.generate_keypair()
    b, _ = acceptance_run(_units(), domain="legal", eleata_signing_key=priv)
    res = verify_bundle(b, _units())                      # no pubkey -> still valid by reproducibility
    assert res["valid"] is True and "unverified" in res["provenance"]


# --------------------------------------------------------------------------- report
def test_report_renders_and_never_overclaims():
    b, _ = acceptance_run(_units(), domain="legal")
    md = render_report(b)
    assert "Diagnostic Report" in md and "eleata verify --bundle" in md
    assert "conditional on the integrity of the labels" in md
    # a non-independent (no unit_id) bundle must say "Diagnostic" and NOT claim a bound
    bd, _ = acceptance_run([{"irrelevant": True, "predicted": "supported", "claim": "c", "evidence": "e"}] * 1
                           + [{"irrelevant": True, "predicted": "refuted", "claim": "d", "evidence": "f"}],
                           domain="x")
    mdd = render_report(bd)
    assert "Diagnostic" in mdd and "none emitted" in mdd


# --------------------------------------------------------------------------- CLI round-trip
def test_cli_acceptance_verify_report_roundtrip(tmp_path, capsys):
    from eleata_verify import cli
    jp = tmp_path / "data.jsonl"; jp.write_text("\n".join(json.dumps(r) for r in _units()))
    bp = tmp_path / "bundle.json"
    assert cli.main(["acceptance-run", "--jsonl", str(jp), "--domain", "legal", "-o", str(bp)]) == 0
    capsys.readouterr()
    rc = cli.main(["verify", "--bundle", str(bp), "--data", str(jp)])
    assert rc == 0 and "VALID" in capsys.readouterr().out
    # tamper the data file -> verify fails
    jp.write_text("\n".join(json.dumps({**r, "evidence": "X"}) for r in _units()))
    rc2 = cli.main(["verify", "--bundle", str(bp), "--data", str(jp)])
    assert rc2 == 1 and "INVALID" in capsys.readouterr().out
    rp = tmp_path / "r.md"
    assert cli.main(["report", "--bundle", str(bp), "-o", str(rp)]) == 0
    assert "Diagnostic Report" in rp.read_text()
