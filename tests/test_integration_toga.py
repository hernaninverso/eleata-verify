import os

from eleata_verify.integrations import toga_concordancia as T


def test_failsafe_when_model_missing(monkeypatch):
    # point at a non-existent model dir => integration must degrade gracefully, never raise
    monkeypatch.setenv("EVERIFY_TOGA_MODEL_DIR", "/nonexistent/model/path")
    # reset the lazy singleton
    T._state.update({"base": None, "cal": None, "loaded": False, "available": False})
    out = T.verify_concordancia("la cláusula es nula", "el art. 1004 ...")
    assert out["disponible"] is False
    # and disponible() agrees
    T._state.update({"base": None, "cal": None, "loaded": False, "available": False})
    assert T.disponible() is False
