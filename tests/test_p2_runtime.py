"""P2 tests: runtime Guard (pass/abstain + signed input-bound token, uncertified->abstain), diff_pipeline,
prepare_data (canonical unit_id), domain_similarity (cosine + fail-safe)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from eleata_verify import (  # noqa: E402
    CallableVerifier,
    Guard,
    RawVerdict,
    acceptance_run,
    calibration_centroid,
    diff_pipeline,
    domain_similarity,
    fit,
    prepare_data,
)
from eleata_verify import audit_token as at  # noqa: E402


# --------------------------------------------------------------------------- Guard
def _certified_calibrator():
    # a reliable base: high score => correct. fit() certifies a balanced threshold.
    rng = np.random.default_rng(0)
    raw = np.concatenate([rng.uniform(0.9, 1.0, 400), rng.uniform(0.3, 0.6, 200)])
    correct = np.concatenate([np.ones(400), (rng.uniform(0, 1, 200) < 0.5).astype(float)])
    return fit(raw, correct, domain="test", alpha_balanced=0.10)


def _base(support):
    return CallableVerifier(lambda c, e: RawVerdict("Supported", support), name="fake")


def _bundle():
    b, priv = acceptance_run([{"unit_id": "u1", "irrelevant": True, "predicted": "not_enough_evidence",
                               "claim": "c", "evidence": "e"}], domain="test")
    return b, priv


def test_guard_pass_emits_valid_input_bound_token():
    cal = _certified_calibrator()
    b, priv = _bundle()
    g = Guard(_base(0.99), cal, bundle=b, signing_key_b64=priv)
    gr = g.decide("the claim", "the evidence")
    assert gr.decision == "pass" and gr.certified is True and gr.risk_bound is not None
    assert g.verify_decision(gr) is True
    # the token is bound to THIS input — verifying with a different input_hash fails
    bad = at.verify_token(gr.audit_token, certificate_id=gr.certificate_id, decision=gr.decision,
                          risk_bound=gr.risk_bound, nonce=gr.nonce, ts=gr.ts,
                          bundle_hash_hex=at.bundle_hash(b), input_hash_hex=at.input_hash("other", "x"),
                          public_key_b64=b["public_key_b64"])
    assert bad is False


def test_guard_low_confidence_abstains():
    cal = _certified_calibrator()
    b, priv = _bundle()
    g = Guard(_base(0.40), cal, bundle=b, signing_key_b64=priv)   # below the certified threshold
    gr = g.decide("c", "e")
    assert gr.decision == "abstain" and g.verify_decision(gr) is True


def test_guard_uncertified_forces_abstain_no_risk():
    # an uncertified calibrator (too small to split) -> Guard must never sign a 'pass' with a risk bound
    cal = fit(np.array([0.9, 0.95]), np.array([1.0, 1.0]), domain="test")  # n too small -> certified False
    assert cal.certified is False
    b, priv = _bundle()
    g = Guard(_base(0.99), cal, bundle=b, signing_key_b64=priv)
    gr = g.decide("c", "e")
    assert gr.decision == "abstain" and gr.risk_bound is None and gr.certified is False
    assert g.verify_decision(gr) is True
    # the token signs risk_bound=1.0 ("no bound"), NEVER 0.0 ("zero risk") — a 0.0-risk verify must FAIL
    assert at.verify_token(gr.audit_token, certificate_id=gr.certificate_id, decision=gr.decision,
                           risk_bound=0.0, nonce=gr.nonce, ts=gr.ts, bundle_hash_hex=at.bundle_hash(b),
                           input_hash_hex=gr.input_hash, public_key_b64=b["public_key_b64"]) is False


# --------------------------------------------------------------------------- diff_pipeline
def test_diff_pipeline_model_and_prompt_and_retriever():
    base = {"model": {"provider": "openai", "name": "gpt-4o", "version": "2024-08"},
            "prompts": ["You are a verifier."], "retriever": {"mrr": 0.80}}
    assert diff_pipeline(base, base)["verdict"] == "valid"
    # provider change -> expired
    assert diff_pipeline(base, {**base, "model": {**base["model"], "provider": "anthropic"}})["verdict"] == "expired"
    # major version change -> expired; whitespace-only prompt change -> still valid
    v2 = {**base, "model": {**base["model"], "version": "2025-01"}}
    assert diff_pipeline(base, v2)["verdict"] == "expired"
    ws = {**base, "prompts": ["You are   a verifier. "]}            # only whitespace differs
    assert diff_pipeline(base, ws)["verdict"] == "valid"
    # a real prompt change with no cosine -> expired
    assert diff_pipeline(base, {**base, "prompts": ["Different prompt"]})["verdict"] == "expired"
    # cosine below min -> expired; retriever MRR drop -> expired
    assert diff_pipeline(base, base, prompt_similarity=0.80)["verdict"] == "expired"
    assert diff_pipeline(base, {**base, "retriever": {"mrr": 0.70}})["verdict"] == "expired"


def test_diff_pipeline_major_parsing():
    from eleata_verify.pipeline_diff import _major
    assert _major("v1.2.3") == _major("1.2.9") == "1"               # leading 'v' + patch ignored
    assert _major("2.0.0") != _major("1.9.9")
    assert _major("gpt-4o") == "gpt-4o"                             # non-numeric -> whole string (any change = major)


# --------------------------------------------------------------------------- prepare_data
def test_prepare_data_grouping_and_canonical_ids():
    rows = [{"meta": {"sid": "s1"}, "x": 1}, {"meta": {"sid": "s1"}, "x": 2},
            {"meta": {"sid": "s2"}, "x": 3}, {"other": 1}]            # last lacks the key
    res = prepare_data(rows, group_by="meta.sid")
    assert res["manifest"]["n_units"] == 2 and res["manifest"]["n_ungrouped"] == 1
    assert res["rows"][0]["unit_id"] == res["rows"][1]["unit_id"]    # same sid -> same unit
    assert res["rows"][3]["_ungrouped"] is True and "unit_id" not in res["rows"][3]


def test_prepare_data_no_typed_collision():
    # True vs "True" vs 1 must NOT collide (canonical json.dumps)
    rows = [{"g": True}, {"g": "True"}, {"g": 1}]
    res = prepare_data(rows, group_by="g")
    ids = {r["unit_id"] for r in res["rows"]}
    assert len(ids) == 3
    # a list-valued key is non-scalar -> ungrouped
    res2 = prepare_data([{"g": [1, 2]}], group_by="g")
    assert res2["rows"][0]["_ungrouped"] is True


# --------------------------------------------------------------------------- domain_similarity
def test_domain_similarity_cosine_and_threshold():
    c = calibration_centroid([[1.0, 0.0], [1.0, 0.0], [0.8, 0.2]])
    near = domain_similarity([1.0, 0.0], c, threshold=0.9)
    assert near["ood"] is False and near["score"] > 0.9
    far = domain_similarity([0.0, 1.0], c, threshold=0.5)
    assert far["ood"] is True


def test_domain_similarity_failsafe_on_bad_vectors():
    c = [1.0, 0.0]
    assert domain_similarity(None, c)["ood"] is True
    assert domain_similarity([0.0, 0.0], c)["reason"] == "bad_input_vector:zero_norm"
    assert domain_similarity([float("nan"), 1.0], c)["reason"] == "bad_input_vector:nan_or_inf"
    assert domain_similarity([1.0, 0.0, 0.0], c)["reason"].startswith("dim_mismatch")
    with pytest.raises(ValueError):
        calibration_centroid([])
