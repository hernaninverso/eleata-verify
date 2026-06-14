# eleata-verify — API contract (FROZEN for parallel windows B & C)

> Window A (core) owns this. B (adapters) and C (gasket fusion) consume it as a BLACK BOX.
> **Guarantee to B/C: this surface is ADDITIVE-ONLY.** A will never remove/rename a public symbol,
> change a parameter's meaning, or remove a `VerifyResult`/`Calibrator` field. New optional params and
> new result fields may be ADDED. If A ever needs a breaking change, it ships as a new symbol + a
> deprecation note here, never an in-place break. → **B and C can pin to `main` and start immediately.**

Frozen as of `core-dev` base (main `cf4634f`), 2026-06-13.

## Public API (import from `eleata_verify`)

### `verify(claim, evidence, base, calibrator, mode="balanced") -> VerifyResult`
- `claim: str`, `evidence: str`, `base: BaseVerifier`, `calibrator: Calibrator`, `mode: "strict"|"balanced"`.
- Returns `VerifyResult`; `.to_dict()` keys (STABLE, additive-only):
  `verdict, calibrated_confidence, abstain, abstain_reason, sla_mode, sla_alpha, sla_certified,
   evidence_cited, score_outlier_warning, raw_support_prob, sufficiency, base_name, domain`.

### `fit(raw_scores, correct, domain=..., alpha_strict=0.01, alpha_balanced=0.05, delta=0.10, ...) -> Calibrator`
- `raw_scores: 1-D in [0,1]`, `correct: 1-D in {0,1}`. Returns a `Calibrator`. New optional kwargs may be added.

### `Calibrator` (dataclass)
- Methods: `confidence(raw_score)->float`, `abstain(raw_score, mode)->bool`, `score_outlier(raw_score)->bool`,
  `to_json(path)`, `from_json(path)`. Fields are additive-only; `certified: bool` indicates the SLA holds.

### `BaseVerifier` / `CallableVerifier` / `RawVerdict` / `toga_nli_verifier(model_dir)`
- `RawVerdict(verdict: str, support_prob: float in [0,1], sufficiency: float|None)`.
- Implement a base by returning `RawVerdict` from `verify_raw(claim, evidence)`.

### Canonical enums (FROZEN — for C's bundler validator + B's adapters)
- `verdict` ∈ **{"Supported", "Refuted", "Not Enough Evidence", "Conflicting"}**. The Toga legal base
  emits the first 3; "Conflicting" is reserved. **A will NOT emit a verdict outside this set without
  pinging C to extend `_RISK_VERDICTS`.**
- `sla_mode` ∈ **{"strict", "balanced"}**. Won't change without pinging C (`_SLA_MODES`).
- `abstain_reason` ∈ {null, "score_outlier", "low_confidence"} (additive: new reasons may be added;
  C/B should treat an unknown reason as a generic abstain, not fail-closed).
- **B (domain adapters):** if your base emits a different verdict vocabulary (e.g. CVE
  "Exploitable"/"NotExploitable"), MAP it to the canonical set in your adapter
  (Exploitable→Supported, NotExploitable→Refuted, Unknown→Not Enough Evidence). Do NOT emit a new
  verdict label or C's validator fail-closes. If a new label is genuinely needed, ping A+C to extend.

### Integration helper (for domain wiring)
- `eleata_verify.integrations.toga_concordancia.verify_concordancia(afirmacion, texto_oficial, mode)`
  — pattern for B's domain adapters to copy. Lazy, fail-safe (`{"disponible": False}` on any failure).

## What A is changing (internal, behind this contract)
- Exp #2: selective-risk threshold computed on the RAW score with a fixed grid dense near 1.0 +
  optional isotonic calibration for the reported `calibrated_confidence`. `fit()`/`verify()` signatures
  and `to_dict()` keys UNCHANGED (maybe + new optional fields).
- Exp #1: relevance gate folded into the SGR score (additive: maybe a new `relevance`/`gated` field).

→ **C: launch now.** Treat `verify()` and its dict as stable. Pin `eleata-verify` to current `main`.
