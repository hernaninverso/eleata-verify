import numpy as np

from eleata_verify import Calibrator, CallableVerifier, RawVerdict, fit, verify


def _stub(verdict="Supported", support=0.9, suff=0.9):
    return CallableVerifier(lambda c, e: RawVerdict(verdict, support, suff), name="stub")


def _fitted_calibrator(n=4000):
    # large calibration set so the finite-sample (Hoeffding) bound is tight enough to certify a
    # threshold below the top confidences — small-n correctly stays conservative (abstains more).
    rng = np.random.default_rng(0)
    q = rng.normal(0, 1, n)
    correct = (rng.random(n) < 1 / (1 + np.exp(-2 * q))).astype(int)
    raw = 1 / (1 + np.exp(-5 * q))
    return fit(raw, correct, domain="legal-test", alpha_strict=0.01, alpha_balanced=0.05)


class _RelStub:
    name = "relstub"

    def __init__(self, val):
        self.val = val

    def score(self, claim, evidence):
        return self.val


def test_no_regression_without_scorer():
    cal = _fitted_calibrator()
    a = verify("c", "e", _stub(support=0.8), cal, mode="balanced")            # no scorer
    b = verify("c", "e", _stub(support=0.8), cal, mode="balanced", relevance_scorer=None)
    assert a.to_dict() == b.to_dict()
    assert a.relevance is None and a.gated is False                            # additive defaults


def test_gate_off_when_calibrator_not_gated():
    # a scorer is passed but the calibrator was NOT fit_gated (tau_rel<0) => gate stays off
    cal = _fitted_calibrator()
    r = verify("c", "e", _stub(support=0.8), cal, mode="balanced", relevance_scorer=_RelStub(0.0))
    assert r.gated is False  # tau_rel = -1 => no gate


def test_gated_nei_on_irrelevant():
    from eleata_verify import fit_gated
    rng = np.random.default_rng(0)
    n = 3000
    # relevant rows: rel high, NLI reliable; irrelevant rows: rel ~0, gold is NEI
    rel = np.concatenate([rng.uniform(0.7, 1.0, n), rng.uniform(0.0, 0.1, n)])
    raw = np.concatenate([rng.uniform(0.6, 0.99, n), rng.uniform(0.4, 0.9, n)])
    correct_nli = np.concatenate([(rng.random(n) < 0.95).astype(int), (rng.random(n) < 0.3).astype(int)])
    gold_neutral = np.concatenate([np.zeros(n, int), np.ones(n, int)])
    cal = fit_gated(rel, raw, correct_nli, gold_neutral, domain="t", alpha_balanced=0.05, alpha_strict=0.01)
    assert cal.tau_rel >= 0.0 and cal.certified
    # an irrelevant pair (rel below tau_rel) => gated NEI, answered (not abstain)
    r = verify("c", "e", _stub(support=0.9), cal, mode="balanced", relevance_scorer=_RelStub(0.02))
    assert r.gated is True and r.verdict == "Not Enough Evidence" and r.abstain is False
    assert r.raw_support_prob == 0.0                        # no base ran on a gated row (contract)
    # a relevant pair (rel above tau_rel) => base path
    rr = verify("c", "e", _stub(support=0.95), cal, mode="balanced", relevance_scorer=_RelStub(0.9))
    assert rr.gated is False and rr.relevance == 0.9


def test_gated_calibrator_without_scorer_fails_closed():
    from eleata_verify import Calibrator
    cal = Calibrator(tau_rel=0.3, certified=True, tau_raw_balanced=0.8, tau_raw_strict=0.9)
    r = verify("c", "e", _stub(support=0.99), cal, mode="balanced")   # no scorer for a gated calibrator
    assert r.abstain is True and r.abstain_reason == "relevance_scorer_required" and r.gated is False


def test_gate_invalid_relevance_fails_closed():
    from eleata_verify import fit_gated
    rng = np.random.default_rng(1)
    n = 2000
    rel = np.concatenate([rng.uniform(0.7, 1.0, n), rng.uniform(0.0, 0.1, n)])
    raw = rng.uniform(0.5, 0.99, 2 * n)
    cn = np.concatenate([(rng.random(n) < 0.95).astype(int), (rng.random(n) < 0.3).astype(int)])
    gnl = np.concatenate([np.zeros(n, int), np.ones(n, int)])
    cal = fit_gated(rel, raw, cn, gnl, domain="t")
    r = verify("c", "e", _stub(support=0.9), cal, mode="balanced", relevance_scorer=_RelStub(float("nan")))
    assert r.abstain is True and r.abstain_reason == "invalid_relevance"


def test_contract_shape():
    cal = _fitted_calibrator()
    r = verify("la cláusula es nula", "el art. 1004 declara nulo el objeto", _stub(), cal)
    d = r.to_dict()
    for k in ("verdict", "calibrated_confidence", "abstain", "abstain_reason", "sla_mode", "sla_alpha",
              "sla_certified", "evidence_cited", "score_outlier_warning", "raw_support_prob", "base_name", "domain"):
        assert k in d
    assert r.evidence_cited == "el art. 1004 declara nulo el objeto"  # evidence always surfaced
    assert r.base_name == "stub" and r.domain == "legal-test"


def test_decision_consistent_with_certified_threshold():
    cal = _fitted_calibrator()
    from eleata_verify import CallableVerifier, RawVerdict
    # tau_balanced is now a RAW-score threshold: a raw score above it (and not an outlier) answers
    if cal.tau_balanced <= 1.0:
        raw = min(0.9999, (cal.tau_balanced + 1.0) / 2)
        cal.score_mean, cal.score_std = raw, 1.0  # ensure not flagged an outlier
        above = verify("c", "e", CallableVerifier(lambda c, e: RawVerdict("Supported", raw)), cal, mode="balanced")
        # the abstain decision must equal "raw score below the certified raw threshold"
        assert above.abstain == (raw < cal.tau_balanced)
        if not above.abstain:
            assert above.abstain_reason is None


def test_low_confidence_abstains_with_reason():
    cal = _fitted_calibrator()
    r = verify("c", "e", _stub(support=0.5, suff=None), cal, mode="strict")
    if r.abstain:
        assert r.abstain_reason in ("low_confidence", "low_data_sufficiency", "score_outlier")


def test_sufficiency_is_advisory_not_gating():
    cal = _fitted_calibrator()
    cal.score_mean, cal.score_std = 0.95, 0.5      # 0.95 is NOT an outlier vs this dist
    # low independent sufficiency must NOT flip an otherwise-answerable verdict (keeps certified==answered)
    hi = verify("c", "e", _stub(support=0.95, suff=0.9), cal, mode="balanced")
    lo = verify("c", "e", _stub(support=0.95, suff=0.1), cal, mode="balanced")
    assert hi.abstain == lo.abstain            # sufficiency does not change the decision
    assert lo.sufficiency == 0.1               # but it IS surfaced
    assert lo.abstain_reason in (None, "low_confidence", "score_outlier")  # never a sufficiency reason


def test_abstain_reason_never_sufficiency():
    cal = _fitted_calibrator()
    r = verify("c", "e", _stub(support=0.95, suff=0.0), cal)
    assert r.abstain_reason != "low_data_sufficiency"


def test_score_outlier_forces_out_of_sla():
    cal = _fitted_calibrator()
    cal.score_mean, cal.score_std = 0.5, 0.05  # tight calibration distribution
    r = verify("c", "e", _stub(support=0.999), cal)  # 0.999 is far from 0.5 => outlier
    assert r.score_outlier_warning is True
    assert r.abstain is True
    assert r.abstain_reason == "score_outlier"


def test_strict_abstains_more_than_balanced():
    cal = _fitted_calibrator()
    base = _stub(support=0.8)
    # tau_strict >= tau_balanced => strict at least as likely to abstain
    s = verify("c", "e", base, cal, mode="strict").abstain
    b = verify("c", "e", base, cal, mode="balanced").abstain
    assert (s or not b) or (s == b)
