import os

import numpy as np
import pytest

try:
    from fastapi.testclient import TestClient
    HAVE_FASTAPI = True
except Exception:
    HAVE_FASTAPI = False

pytestmark = pytest.mark.skipif(not HAVE_FASTAPI, reason="fastapi not installed")


def _client(tmp_path, token=None):
    from eleata_verify import api as A
    from eleata_verify import CallableVerifier, RawVerdict, fit
    rng = np.random.default_rng(0)
    q = rng.normal(0, 1, 600)
    correct = (rng.random(600) < 1 / (1 + np.exp(-2 * q))).astype(int)
    raw = 1 / (1 + np.exp(-5 * q))
    cal = fit(raw, correct, domain="legal-test")
    base = CallableVerifier(lambda c, e: RawVerdict("Supported", 0.95, 0.9), name="stub")
    A.configure(base, cal, audit_db=str(tmp_path / "audit.sqlite"))
    if token:
        os.environ["EVERIFY_API_TOKEN"] = token
        os.environ.pop("EVERIFY_ALLOW_NO_AUTH", None)
    else:
        os.environ.pop("EVERIFY_API_TOKEN", None)
        os.environ["EVERIFY_ALLOW_NO_AUTH"] = "1"  # explicit dev opt-in (fail-closed default)
    os.environ.pop("EVERIFY_KILL_SWITCH", None)
    return TestClient(A.app)


def test_health(tmp_path):
    c = _client(tmp_path)
    r = c.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok" and r.json()["wired"]


def test_verify_ok(tmp_path):
    c = _client(tmp_path)
    r = c.post("/verify", json={"claim": "la cláusula es nula", "evidence": "art 1004", "mode": "balanced"})
    assert r.status_code == 200
    d = r.json()
    assert d["verdict"] == "Supported" and "calibrated_confidence" in d and d["evidence_cited"] == "art 1004"


def test_invalid_mode(tmp_path):
    c = _client(tmp_path)
    r = c.post("/verify", json={"claim": "c", "evidence": "e", "mode": "wild"})
    assert r.status_code == 422


def test_kill_switch(tmp_path):
    c = _client(tmp_path)
    os.environ["EVERIFY_KILL_SWITCH"] = "1"
    r = c.post("/verify", json={"claim": "c", "evidence": "e"})
    assert r.status_code == 503
    os.environ.pop("EVERIFY_KILL_SWITCH", None)


def test_auth_enforced(tmp_path):
    c = _client(tmp_path, token="secret123")
    assert c.post("/verify", json={"claim": "c", "evidence": "e"}).status_code == 401
    ok = c.post("/verify", json={"claim": "c", "evidence": "e"},
                headers={"Authorization": "Bearer secret123"})
    assert ok.status_code == 200
    os.environ.pop("EVERIFY_API_TOKEN", None)


def test_auth_fail_closed_when_unconfigured(tmp_path):
    # no token AND no explicit dev opt-in => FAIL CLOSED (503), never silently open
    c = _client(tmp_path)
    os.environ.pop("EVERIFY_API_TOKEN", None)
    os.environ.pop("EVERIFY_ALLOW_NO_AUTH", None)
    assert c.post("/verify", json={"claim": "c", "evidence": "e"}).status_code == 503
    os.environ["EVERIFY_ALLOW_NO_AUTH"] = "1"  # restore dev mode for other tests


def test_catch_all_404(tmp_path):
    c = _client(tmp_path)
    assert c.get("/nonexistent/path").status_code == 404


def test_audit_recorded(tmp_path):
    c = _client(tmp_path)
    c.post("/verify", json={"claim": "c1", "evidence": "e"})
    c.post("/verify", json={"claim": "c2", "evidence": "e"})
    s = c.get("/audit-stats").json()
    assert s["n"] == 2
