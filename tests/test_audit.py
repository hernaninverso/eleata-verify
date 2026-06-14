import sqlite3

import pytest

from eleata_verify.audit import AuditLog
from eleata_verify.verify import VerifyResult


def _result(abstain=False, shift=False):
    return VerifyResult(
        verdict="Supported", calibrated_confidence=0.91, abstain=abstain,
        abstain_reason="low_confidence" if abstain else None,
        sla_mode="balanced", sla_alpha=0.05, sla_certified=True, evidence_cited="art. 1004",
        score_outlier_warning=shift, raw_support_prob=0.88, sufficiency=0.9,
        base_name="stub", domain="legal-test")


def test_record_and_stats(tmp_path):
    log = AuditLog(tmp_path / "a.sqlite")
    log.record(_result(), "la cláusula es nula")
    log.record(_result(abstain=True), "el plazo prescribió")
    log.record(_result(shift=True), "otro dominio")
    s = log.stats()
    assert s["n"] == 3 and s["abstain"] == 1 and s["shift"] == 1
    assert s["abstain_rate"] == round(1 / 3, 4)


def test_claim_is_hashed_not_raw(tmp_path):
    log = AuditLog(tmp_path / "a.sqlite")
    log.record(_result(), "secreto del cliente")
    con = sqlite3.connect(str(tmp_path / "a.sqlite"))
    row = con.execute("SELECT claim_hash FROM verify_audit").fetchone()[0]
    assert "secreto" not in row and len(row) == 64  # sha256 hex, no raw PII


def test_append_only_blocks_update(tmp_path):
    log = AuditLog(tmp_path / "a.sqlite")
    log.record(_result(), "c")
    con = sqlite3.connect(str(tmp_path / "a.sqlite"))
    with pytest.raises(sqlite3.IntegrityError) as e:
        con.execute("UPDATE verify_audit SET verdict='Refuted' WHERE id=1")
    assert "append-only" in str(e.value)


def test_append_only_blocks_delete(tmp_path):
    log = AuditLog(tmp_path / "a.sqlite")
    log.record(_result(), "c")
    con = sqlite3.connect(str(tmp_path / "a.sqlite"))
    with pytest.raises(sqlite3.IntegrityError) as e:
        con.execute("DELETE FROM verify_audit WHERE id=1")
    assert "append-only" in str(e.value)
