"""Drop-in wiring of eleata-verify into Toga's concordancia flow. Toga's backend imports
`verify_concordancia(afirmacion, texto_oficial)` to get a CALIBRATED, abstaining concordancia verdict
in place of (or alongside) the raw NLI label. Lazy singletons (model + calibrator load on first call,
NOT at import — Toga's API boot is slow). Fail-safe: if the model/calibrator are unavailable, returns
`disponible=False` and Toga keeps its existing (existence-only) verdict — the calibration layer never
blocks the existing pipeline.

Env:
  EVERIFY_TOGA_MODEL_DIR   (default ~/toga/training/nli_legal_ar_v1)
  EVERIFY_TOGA_CALIBRATOR  (path to a Calibrator JSON; if absent => certified=False => abstains)
"""
from __future__ import annotations

import os
import threading

from ..calibration import Calibrator
from ..verify import verify

_lock = threading.Lock()
_state: dict = {"base": None, "cal": None, "loaded": False, "available": False}

_DEFAULT_MODEL = os.path.expanduser("~/toga/training/nli_legal_ar_v1")


def _load():
    if _state["loaded"]:
        return
    with _lock:
        if _state["loaded"]:
            return
        try:
            cal_path = os.environ.get("EVERIFY_TOGA_CALIBRATOR")
            if cal_path and not os.path.exists(cal_path):
                # configured but missing => misconfiguration; do NOT silently fall back to a default
                raise FileNotFoundError(f"EVERIFY_TOGA_CALIBRATOR not found: {cal_path}")
            from ..base import toga_nli_verifier
            _state["base"] = toga_nli_verifier(os.environ.get("EVERIFY_TOGA_MODEL_DIR", _DEFAULT_MODEL))
            _state["cal"] = (Calibrator.from_json(cal_path) if cal_path
                             else Calibrator())  # UNSET => certified=False => abstain-all (safe default)
            _state["available"] = True
        except Exception:
            _state["available"] = False
        finally:
            _state["loaded"] = True


def disponible() -> bool:
    _load()
    return _state["available"]


def verify_concordancia(afirmacion: str, texto_oficial: str, mode: str = "balanced") -> dict:
    """Calibrated concordancia for one (afirmacion, texto_oficial) pair. Returns the verify() contract
    dict (+ `disponible`). Conservative: when not certified or the score is out-of-domain, abstains
    (Toga should show the evidence + 'revisá igual', never a reassuring green check)."""
    _load()
    if not _state["available"]:
        return {"disponible": False}
    try:
        res = verify(afirmacion, texto_oficial, _state["base"], _state["cal"], mode=mode)
    except Exception:
        # inference-time failure (OOM, CUDA error, ...) must degrade gracefully, never 500
        return {"disponible": False}
    d = res.to_dict()
    d["disponible"] = True
    return d
