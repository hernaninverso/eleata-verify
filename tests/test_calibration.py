import numpy as np

from eleata_verify import calibration as C


def _synthetic(n=600, seed=0):
    """A base score that is informative but mis-calibrated (over-confident)."""
    rng = np.random.default_rng(seed)
    q = rng.normal(0, 1, n)
    p_true = 1 / (1 + np.exp(-2 * q))
    correct = (rng.random(n) < p_true).astype(int)
    raw = 1 / (1 + np.exp(-5 * q))  # over-confident
    return raw, correct


def test_temperature_reduces_ece_heldout():
    raw, correct = _synthetic(n=1200)
    cal = C.fit(raw, correct, domain="synthetic")
    # held-out ECE of the calibrated score should beat the raw score's ECE on the same held-out split
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(raw))
    cal_i = idx[: len(raw) // 2]
    ece_raw_heldout = C._ece(raw[cal_i], correct[cal_i])
    assert cal.ece_heldout <= ece_raw_heldout + 1e-9
    assert cal.temperature >= 1.0  # over-confident base => softening temperature


def test_confidence_monotone():
    cal = C.Calibrator(temperature=2.0)
    xs = [0.1, 0.3, 0.5, 0.7, 0.9]
    cs = [cal.confidence(x) for x in xs]
    assert all(cs[i] <= cs[i + 1] for i in range(len(cs) - 1))
    assert abs(cal.confidence(0.5) - 0.5) < 1e-9  # midpoint fixed by temp scaling


def test_selective_risk_controlled_on_FRESH_set():
    """The defensible guarantee: the split-conformal threshold controls selective risk on data NOT
    used to fit it (in-sample thresholding does NOT — this is the audit-3 BLOCKER we fixed)."""
    raw, correct = _synthetic(n=2000, seed=3)
    cal = C.fit(raw, correct, domain="synthetic", alpha_strict=0.05, alpha_balanced=0.10, delta=0.10)
    # fresh test draw from the SAME distribution; tau is now a RAW-score threshold
    traw, tcorr = _synthetic(n=4000, seed=999)
    elig = ~np.array([cal.score_outlier(r) for r in traw])
    for tau, alpha in [(cal.tau_strict, 0.05), (cal.tau_balanced, 0.10)]:
        ans = elig & (traw >= tau)
        if ans.sum() > 30:
            risk = 1 - tcorr[ans].mean()
            assert risk <= alpha + 0.03, f"fresh-set risk {risk:.3f} > alpha {alpha} (+slack) at tau {tau:.3f}"


def test_stricter_alpha_higher_threshold():
    raw, correct = _synthetic(n=2000, seed=7)
    cal = C.fit(raw, correct, domain="synthetic", alpha_strict=0.01, alpha_balanced=0.10)
    assert cal.tau_strict >= cal.tau_balanced  # tighter risk => higher confidence cut


def test_no_threshold_when_impossible():
    # all-wrong calibration set => cannot guarantee any positive coverage => abstain-all (tau=1.01)
    raw = np.linspace(0.5, 0.99, 200)
    correct = np.zeros(200, dtype=int)
    cal = C.fit(raw, correct, domain="bad", alpha_strict=0.01, alpha_balanced=0.05)
    assert cal.tau_balanced >= 1.0 and cal.tau_strict >= 1.0


def test_input_validation():
    import pytest
    with pytest.raises(ValueError):
        C.fit([], [])
    with pytest.raises(ValueError):
        C.fit([0.5, 0.6], [1])                       # length mismatch
    with pytest.raises(ValueError):
        C.fit([0.5, 1.5], [1, 0])                    # raw out of [0,1]
    with pytest.raises(ValueError):
        C.fit([0.5, 0.6], [1, 2])                    # non-binary correct
    with pytest.raises(ValueError):
        C.fit([0.5, 0.6], [1, 0], alpha_strict=1.5)  # alpha out of (0,1)


def test_tiny_n_not_certified():
    raw = np.linspace(0.4, 0.95, 28)
    correct = (raw > 0.6).astype(int)
    cal = C.fit(raw, correct, domain="tiny")
    assert cal.certified is False
    assert cal.tau_strict >= 1.0 and cal.tau_balanced >= 1.0  # abstain-all


def test_nonfinite_input_is_failsafe():
    cal = C.Calibrator(tau_raw_balanced=0.8, tau_raw_strict=0.9, score_mean=0.5, score_std=0.1)
    assert cal.abstain(float("nan")) is True       # NaN must abstain, never answer
    assert cal.abstain(float("inf")) is True
    assert cal.confidence(float("nan")) == 0.0
    assert cal.score_outlier(float("nan")) is True


def test_old_calibrator_without_tau_raw_abstains_all():
    # an OLD persisted calibrator (no tau_raw_* keys) must abstain-all, never misread an old tau
    old = C.Calibrator(tau_strict=0.91, tau_balanced=0.88)  # legacy calibrated-conf values
    assert old.tau_raw_strict == 1.01 and old.tau_raw_balanced == 1.01
    assert old.abstain(0.95, "balanced") is True   # 0.95 < 1.01 => abstain (safe)


def test_isotonic_handles_duplicate_raw_scores():
    # ties in raw must not break np.interp (strictly-increasing breakpoints)
    raw = np.array([0.5, 0.5, 0.5, 0.7, 0.7, 0.9, 0.9, 0.9, 0.95, 0.99] * 6)
    correct = (raw > 0.6).astype(int)
    cal = C.fit(raw, correct, domain="dups", min_cal=10)
    xs = cal.isotonic_x
    assert all(xs[i] < xs[i + 1] for i in range(len(xs) - 1))  # strictly increasing
    assert np.isfinite(cal.confidence(0.8))


def test_score_outlier():
    cal = C.Calibrator(score_mean=0.5, score_std=0.1)
    assert not cal.score_outlier(0.55)
    assert cal.score_outlier(0.95)  # >3 sigma
    assert cal.shift_flag(0.95)     # backwards-compatible alias


def test_isotonic_reported_confidence_monotone_and_calibrated():
    raw, correct = _synthetic(n=2000)
    cal = C.fit(raw, correct, domain="synthetic")
    assert cal.isotonic_x and cal.isotonic_y          # isotonic was fitted
    xs = np.linspace(0.01, 0.99, 50)
    cs = [cal.confidence(x) for x in xs]
    assert all(cs[i] <= cs[i + 1] + 1e-9 for i in range(len(cs) - 1))  # monotone non-decreasing
    assert all(0.0 <= c <= 1.0 for c in cs)
    assert cal.ece_heldout <= 0.12                     # reported confidence is well-calibrated


def test_raw_threshold_isolates_reliable_top():
    # a base whose top raw scores are nearly perfect: the raw-grid SHOULD certify a tight alpha
    rng = np.random.default_rng(0)
    q = rng.normal(0, 1, 6000)
    correct = (rng.random(6000) < 1 / (1 + np.exp(-(1.2 + 2.4 * q)))).astype(int)
    raw = 1 / (1 + np.exp(-6 * q))
    cal = C.fit(raw, correct, domain="reliable", alpha_strict=0.02, alpha_balanced=0.05)
    # at least the balanced SLA certifies positive coverage (tau below the abstain-all sentinel)
    assert cal.tau_balanced < 1.0 and cal.cov_heldout_balanced > 0.0


def test_roundtrip_json(tmp_path):
    raw, correct = _synthetic()
    cal = C.fit(raw, correct, domain="x")
    p = tmp_path / "cal.json"
    cal.to_json(p)
    back = C.Calibrator.from_json(p)
    assert abs(back.temperature - cal.temperature) < 1e-9
    assert back.tau_strict == cal.tau_strict and back.tau_balanced == cal.tau_balanced
