"""Frozen-pipeline enforcement (P2). A certificate is valid only for the pipeline it was measured on;
drift expires it. `diff_pipeline(old, new)` compares two pipeline manifests and returns valid/expired with
ALL the reasons. Over-expiry is the SAFE direction (a wrongly-expired cert just triggers re-certification);
under-expiry (a real change slipping through) is the dangerous one — so unknown drift NEVER passes silently.

Pure, deterministic, no heavy deps. The prompt-similarity (cross-encoder cosine) is CALLER-provided; absent
it, the safe fallback is an exact compare on whitespace-normalized prompts.

manifest shape (all fields optional):
  {"model": {"provider": str, "name": str, "version": str},
   "prompts": [str, ...],
   "retriever": {"mrr": float}, "reranker": {...}}
"""
from __future__ import annotations

import re


def _major(version: str) -> str:
    """Robust 'major' token of a version string: drop a leading 'v', take the leading integer run before the
    first '.'/'-'/'_'. Non-numeric schemes (e.g. a date or a model alias) fall back to the whole normalized
    string, so any change there is treated as major (safe)."""
    s = str(version).strip().lower().lstrip("v")
    m = re.match(r"^(\d+)(?:[.\-_]|$)", s)
    return m.group(1) if m else s


def _norm_prompt(p: str) -> str:
    return re.sub(r"\s+", " ", str(p)).strip()


def diff_pipeline(old: dict, new: dict, *, prompt_similarity: float | None = None,
                  prompt_cos_min: float = 0.95, mrr_drop_max: float = 0.05) -> dict:
    """Compare two pipeline manifests. Returns {"verdict": "valid"|"expired", "reasons": [...]}."""
    reasons: list[str] = []
    om, nm = (old or {}).get("model", {}) or {}, (new or {}).get("model", {}) or {}

    # --- model: provider change OR major version change => expired; minor/patch => a note (not expiry) ---
    if om.get("provider") != nm.get("provider"):
        reasons.append(f"model.provider changed ({om.get('provider')} -> {nm.get('provider')})")
    if om.get("name") != nm.get("name"):
        reasons.append(f"model.name changed ({om.get('name')} -> {nm.get('name')})")
    ov, nv = om.get("version"), nm.get("version")
    if ov is not None or nv is not None:
        if _major(ov or "") != _major(nv or ""):
            reasons.append(f"model major version changed ({ov} -> {nv})")
        elif ov != nv:
            reasons.append(f"NOTE: model minor/patch version changed ({ov} -> {nv}) — not an expiry")

    # --- prompts: cosine if provided, else exact compare on whitespace-normalized prompts ---
    op = [_norm_prompt(p) for p in (old or {}).get("prompts", []) or []]
    np_ = [_norm_prompt(p) for p in (new or {}).get("prompts", []) or []]
    if prompt_similarity is not None:
        if not (0.0 <= float(prompt_similarity) <= 1.0):
            reasons.append("prompt_similarity out of [0,1] — treating as drift")
        elif float(prompt_similarity) < prompt_cos_min:
            reasons.append(f"prompt drift: cosine {float(prompt_similarity):.3f} < {prompt_cos_min}")
    elif op != np_:                                  # no cosine signal -> any (normalized) change expires
        reasons.append("prompts changed (no cosine provided; exact compare on normalized prompts)")

    # --- retriever: a measured MRR DROP beyond the tolerance => expired; absent mrr => a note ---
    omrr = ((old or {}).get("retriever", {}) or {}).get("mrr")
    nmrr = ((new or {}).get("retriever", {}) or {}).get("mrr")
    if omrr is None or nmrr is None:
        if (old or {}).get("retriever") is not None or (new or {}).get("retriever") is not None:
            reasons.append("NOTE: retriever mrr missing on one side — drift not measured")
    elif float(omrr) - float(nmrr) > mrr_drop_max:
        reasons.append(f"retriever MRR dropped {float(omrr) - float(nmrr):.3f} > {mrr_drop_max}")

    expired = any(not r.startswith("NOTE:") for r in reasons)
    return {"verdict": "expired" if expired else "valid", "reasons": reasons}
