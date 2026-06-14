"""Base-verifier interface (the product is base-agnostic — the value is the calibration+abstention
LAYER on top). A base verifier maps (claim, evidence) -> a raw verdict + a support probability in
[0,1] + (optionally) a sufficiency score. Adapters plug in commodity MIT/Apache models or domain
models (e.g. the Toga legal-AR NLI, F1 0.939) for the legal beachhead.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional


@dataclass
class RawVerdict:
    verdict: str                 # Supported | Refuted | "Not Enough Evidence" | "Conflicting"
    support_prob: float          # the model's confidence in ITS OWN verdict = P(predicted class), [0,1].
                                 # NOT "probability the claim is supported" — it is the selective-
                                 # classification confidence the calibrator maps to P(verdict correct).
    sufficiency: Optional[float] = None  # optional independent evidence-sufficiency signal (NOT from
                                 # the same head as the verdict; None when no independent signal exists).


class BaseVerifier:
    """Implement verify_raw(claim, evidence) -> RawVerdict."""
    name: str = "base"

    def verify_raw(self, claim: str, evidence: str) -> RawVerdict:  # pragma: no cover
        raise NotImplementedError


class CallableVerifier(BaseVerifier):
    """Wrap any callable (claim, evidence)->RawVerdict (e.g. an HTTP call to HHEM/LettuceDetect or the
    Toga NLI service). Keeps the product decoupled from the base model."""
    def __init__(self, fn: Callable[[str, str], RawVerdict], name: str = "callable"):
        self.fn = fn
        self.name = name

    def verify_raw(self, claim: str, evidence: str) -> RawVerdict:
        return self.fn(claim, evidence)


class RelevanceScorer:
    """Maps (claim, evidence) -> relevance in [0,1]. A cross-encoder is required (exp #1: lexical
    over-fires, bi-encoder under-fires; only fine-grained cross-attention separates relevant evidence
    from same-domain-but-unrelated). Optional dependency — the core never imports it unless used."""
    name: str = "relevance"

    def score(self, claim: str, evidence: str) -> float:  # pragma: no cover
        raise NotImplementedError

    def score_batch(self, pairs):
        return [self.score(c, e) for c, e in pairs]


def cross_encoder_relevance(model_name: str = "BAAI/bge-reranker-v2-m3", device: str | None = None):
    """Cross-encoder relevance scorer (sentence-transformers CrossEncoder). Lazy heavy import; scores
    are squashed to [0,1] via sigmoid if the model returns logits. Pass device="cpu" to avoid GPU
    contention. Returns a RelevanceScorer."""
    import os as _os

    from sentence_transformers import CrossEncoder
    dev = device or _os.environ.get("EVERIFY_RELEVANCE_DEVICE") or "cpu"
    ce = CrossEncoder(model_name, device=dev, max_length=384)

    class _CE(RelevanceScorer):
        name = f"cross-encoder:{model_name}"

        @staticmethod
        def _to01(x):
            x = float(x)
            return x if 0.0 <= x <= 1.0 else float(1.0 / (1.0 + __import__("math").exp(-x)))

        def score(self, claim, evidence):
            return self._to01(ce.predict([[evidence, claim]])[0])

        def score_batch(self, pairs):
            out = ce.predict([[e, c] for c, e in pairs], batch_size=16, show_progress_bar=False)
            return [self._to01(v) for v in out]

    return _CE()


def toga_nli_verifier(model_dir: str):
    """Adapter for the Toga legal-AR NLI model (mDeBERTa, entailment/neutral/contradiction, F1 0.939).
    entailment->Supported, contradiction->Refuted, neutral->Not Enough Evidence. support_prob is the
    model's confidence in ITS OWN predicted class (P(entailment) for Supported, P(contradiction) for
    Refuted, P(neutral) for NEI) — a consistent selective-classification confidence the calibrator can
    map to P(verdict correct). sufficiency is left None: 1-P(neutral) would be circular (same head as
    the verdict), so we do not pass a fake independent signal. Lazy heavy import (transformers/torch)."""
    import os as _os

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
    # device: EVERIFY_NLI_DEVICE overrides (set "cpu" to avoid VRAM contention with another loader);
    # else auto-cuda. On any move failure, fall back fully to CPU (never leave params half-moved).
    want = _os.environ.get("EVERIFY_NLI_DEVICE", "").strip().lower()
    device = want or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    try:
        model = model.to(device)
    except Exception:
        device = "cpu"
        model = model.to("cpu")
    id2label = {int(k): v.lower() for k, v in (model.config.id2label or {}).items()}

    def fn(claim: str, evidence: str) -> RawVerdict:
        enc = tok(evidence, claim, return_tensors="pt", truncation=True, max_length=512).to(device)
        with torch.no_grad():
            probs = model(**enc).logits.softmax(-1)[0].tolist()
        p = {id2label.get(i, str(i)): probs[i] for i in range(len(probs))}
        ent = p.get("entailment", 0.0); con = p.get("contradiction", 0.0); neu = p.get("neutral", 0.0)
        if ent >= con and ent >= neu:
            return RawVerdict("Supported", ent)
        if con >= ent and con >= neu:
            return RawVerdict("Refuted", con)
        return RawVerdict("Not Enough Evidence", neu)  # confidence in the NEI prediction itself

    return CallableVerifier(fn, name=f"toga-nli:{model_dir}")
