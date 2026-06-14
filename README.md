# eleata-verify

```
verify(claim, evidence, mode="balanced") -> {
  verdict,                  # Supported | Refuted | Not Enough Evidence
  calibrated_confidence,    # P(verdict correct), low-ECE temperature-scaled
  abstain, abstain_reason,  # route to human review when we can't meet the SLA
  sla_mode, sla_alpha, sla_certified,
  score_outlier_warning,    # input out of the validated domain => out-of-SLA
  evidence_cited            # always surfaced
}
```

A **calibration + selective-risk-abstention LAYER** for claim verifiers — the eleata "universal
verifier" (`verify()`) umbrella. The product differential is **NOT raw accuracy**: it is (1) a
**calibrated confidence** (low ECE) on top of any base verifier's score, and (2) a **selective-risk
SLA** with a finite-sample guarantee — it abstains under a controlled error budget instead of asserting
confidently.

**The guarantee (the only one we claim).** Fit temperature on a disjoint split; choose the answer
threshold on a held-out calibration split by **SGR** (Geifman & El-Yaniv): a fixed (data-independent)
threshold grid + **Clopper-Pearson exact** upper bound + **Bonferroni** over the grid + δ split across
the two SLAs. Result: **selective risk ≤ α with probability ≥ 1−δ on i.i.d. data from the calibration
domain.** The answered set equals the certified set ({not-outlier ∧ conf ≥ τ}). NOT universal — bounded
to validated domains with a score-outlier flag + periodic recalibration. If the set is too small to
certify, it is `certified=False` and abstains everything (never a silent fallback).

**Two SLAs.** `strict` (selective risk ≤ 1%) and `balanced` (≤ 5%).

## Why it matters
A weak base can't meet a 1–5% SLA → eleata-verify **refuses to answer** (abstain-all) rather than
overclaim. A strong base (e.g. the Toga legal NLI, F1 0.94) + a real calibration set answers a fraction
of cases with a *guaranteed* error rate. You sell the **floor on error**, not the accuracy.

## Validation (see `docs/MVP-STATUS.md`)
- **Legal base** (Toga NLI) on an adversarial concordancia set: 85.7% (Wilson 95% 68.5–94.3%); all
  errors are conservative retreats to "Not Enough Evidence" — zero confident wrong-direction.
- **The layer** on RAGTruth (MIT, held-out): ECE 0.23 → 0.088 (2.7×). SGR stress (40 seeds, fresh 10k):
  α=5% → 0/40 risk violations, ~15% coverage; α=1% → 0/40, abstains.
- 28/28 tests. audit-3 (codex+deepseek+aie): 2/3 APPROVE; the dissenting blocker was a proven false
  positive (CP binary search matches scipy to 1e-15).

## Use
```python
from eleata_verify import fit, verify, CallableVerifier, RawVerdict, toga_nli_verifier

base = toga_nli_verifier("/path/to/nli_legal_ar_v1")          # or any CallableVerifier
cal  = fit(raw_scores, correct, domain="toga-concordancia")    # large legal calibration set
res  = verify("la cláusula es nula", "el art. 1004 ...", base, cal, mode="balanced")
```

HTTP API: `uvicorn eleata_verify.api:app` (fail-closed auth, kill-switch, append-only audit log).
MCP tool: `eleata_verify.mcp_server`.

## Licensing
**MIT.** Built on commodity MIT/Apache verifiers + a layer calibrated on permissible data (RAGTruth MIT,
own legal corpus). NOT calibrated on AVeriTeC (CC BY-NC, research only). Separated from the NC research
harness (`../epokhe`). Beachhead: legal (Toga, AR).
