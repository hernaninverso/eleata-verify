"""The product's differential: turn a base verifier's confidence into (1) a CALIBRATED probability
(low ECE, monotone) and (2) a SELECTIVE-RISK threshold with a finite-sample guarantee (Selective
Guaranteed Risk, Geifman & El-Yaniv 2017). MIT, clean re-implementation.

Exp #2 (2026-06-13): the SGR threshold operates on the RAW score over a FIXED grid DENSE near 1.0 (the
raw score separates the reliable top, which temperature scaling compresses), and the REPORTED
confidence uses isotonic regression (monotone, non-parametric, low ECE). The two are DECOUPLED: the
guarantee rides on the raw-score threshold; isotonic only shapes the displayed probability, so it can
never break the SLA.

Honest guarantee (the only one we claim):
  Fit the reporting calibrator (isotonic, temperature fallback) on a DISJOINT fit split. On a held-out
  CALIBRATION split, over a FIXED (data-independent) grid of RAW-score thresholds, pick the highest-
  coverage threshold whose Clopper-Pearson EXACT upper bound on the selective risk is <= alpha, at a
  Bonferroni per-threshold confidence delta/|grid|. The certified risk set ({eligible AND raw >= tau},
  eligible excludes score outliers) == the production answered set. delta is SPLIT across the two SLAs.
  Result: selective risk <= alpha with prob >= 1-delta on i.i.d. data from the domain. If the set is too
  small to split (n < 2*min_cal) thresholds are NOT certified (certified=False, abstain-all). In-sample
  thresholding does NOT generalize (verified: 10.9% held-out risk at a nominal 5%).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import numpy as np


@dataclass
class Calibrator:
    temperature: float = 1.0          # temp scaling fallback when isotonic is absent
    tau_strict: float = 1.01          # legacy mirror of tau_raw_strict (kept for display/compat)
    tau_balanced: float = 1.01        # legacy mirror of tau_raw_balanced
    tau_raw_strict: float = 1.01      # RAW-score answer threshold for strict SLA (1.01 = abstain-all).
    tau_raw_balanced: float = 1.01    # NEW field: an OLD persisted calibrator lacks it => 1.01 =>
                                      # abstain-all (safe migration; never misreads an old calibrated tau).
    alpha_strict: float = 0.01
    alpha_balanced: float = 0.05
    delta: float = 0.10
    certified: bool = False
    domain: str = "unknown"
    n_fit: int = 0
    n_cal: int = 0
    ece_fit: float = 0.0
    ece_heldout: float = 0.0          # ECE of the REPORTED confidence on the held-out cal split
    risk_heldout_strict: float = 0.0
    cov_heldout_strict: float = 0.0
    risk_heldout_balanced: float = 0.0
    cov_heldout_balanced: float = 0.0
    score_mean: float = 0.0
    score_std: float = 1.0
    isotonic_x: list = field(default_factory=list)  # breakpoints for np.interp (reporting calibration)
    isotonic_y: list = field(default_factory=list)
    tau_rel: float = -1.0             # relevance gate threshold (rel<=tau_rel => gated NEI). -1 = no gate.
    gate_confidence: float = 1.0      # certified P(verdict correct | gated) = P(gold==NEI | rel<=tau_rel)

    def confidence(self, raw_score: float) -> float:
        """Calibrated P(verdict correct). Isotonic if fitted (>=2 finite strictly-increasing
        breakpoints), else temperature. Non-finite input => 0.0 (conservative)."""
        rs = float(raw_score)
        if not np.isfinite(rs):
            return 0.0
        r = min(1.0, max(0.0, rs))
        x, y = self.isotonic_x, self.isotonic_y
        if len(x) >= 2 and len(x) == len(y):
            return float(np.interp(r, x, y))
        p = min(1 - 1e-6, max(1e-6, r))
        logit = np.log(p / (1 - p)) / self.temperature
        return float(1 / (1 + np.exp(-logit)))

    def abstain(self, raw_score: float, mode: str = "balanced") -> bool:
        """The answer/abstain gate: abstain if the RAW score is below the risk-controlled threshold.
        Non-finite raw_score => abstain (fail-safe). The full verify() decision is this OR
        score_outlier; together they match the certified set {not-outlier AND raw >= tau_raw}."""
        rs = float(raw_score)
        if not np.isfinite(rs):
            return True
        tau = self.tau_raw_strict if mode == "strict" else self.tau_raw_balanced
        return rs < tau

    def score_outlier(self, raw_score: float, z: float = 3.0) -> bool:
        """WEAK heuristic: raw score far (>z sigma) from the calibration mean. Non-finite => outlier.
        NOT a domain-shift guarantee; real mitigation = bounded SLA + periodic recalibration."""
        rs = float(raw_score)
        if not np.isfinite(rs):
            return True
        if self.score_std <= 0:
            return False
        return abs(rs - self.score_mean) > z * self.score_std

    def shift_flag(self, raw_score: float, z: float = 3.0) -> bool:  # backwards-compatible alias
        return self.score_outlier(raw_score, z)

    def to_json(self, path):
        from pathlib import Path
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def from_json(cls, path):
        return cls(**json.loads(open(path).read()))


def _ece(conf, correct, n_bins=10):
    conf, acc = np.asarray(conf, float), np.asarray(correct, float)
    bins = np.linspace(0, 1, n_bins + 1)
    e, n = 0.0, max(1, len(conf))
    for b in range(n_bins):
        m = (conf > bins[b]) & (conf <= bins[b + 1])
        if m.any():
            e += (m.sum() / n) * abs(conf[m].mean() - acc[m].mean())
    return float(e)


def _fit_temperature(raw, correct, grid=None):
    if grid is None:
        grid = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0]
    p = np.clip(np.asarray(raw, float), 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p))
    y = np.asarray(correct, float)
    best_t, best_nll = 1.0, np.inf
    for T in grid:
        q = 1 / (1 + np.exp(-logit / T))
        nll = -np.mean(y * np.log(np.clip(q, 1e-9, 1)) + (1 - y) * np.log(np.clip(1 - q, 1e-9, 1)))
        if nll < best_nll:
            best_nll, best_t = nll, T
    return best_t


def _sanitize_breakpoints(xs, ys):
    """Make (xs, ys) safe for np.interp: finite, xs STRICTLY increasing (collapse ties to the last y,
    which preserves monotonicity since ys is non-decreasing), >=2 points. Else ([],[]) -> temperature."""
    xs = np.asarray(xs, float); ys = np.asarray(ys, float)
    ok = np.isfinite(xs) & np.isfinite(ys)
    xs, ys = xs[ok], ys[ok]
    if len(xs) < 2:
        return [], []
    order = np.argsort(xs, kind="stable")
    xs, ys = xs[order], ys[order]
    # keep the LAST index of each unique x (ys already non-decreasing) => strictly increasing xs
    keep = np.concatenate([np.diff(xs) > 0, [True]])
    xs, ys = xs[keep], ys[keep]
    if len(xs) < 2:
        return [], []
    return xs.tolist(), np.maximum.accumulate(ys).tolist()  # enforce monotone non-decreasing


def _isotonic_fit(raw, correct):
    """Fit isotonic regression raw->P(correct); return sanitized (x, y) breakpoints for np.interp.
    sklearn if available (exact PAVA), else a pure-numpy PAVA fallback. ([],[]) -> temperature."""
    raw = np.asarray(raw, float)
    y = np.asarray(correct, float)
    if len(np.unique(raw)) < 3:
        return [], []
    try:
        from sklearn.isotonic import IsotonicRegression
        ir = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(raw, y)
        return _sanitize_breakpoints(ir.X_thresholds_, ir.y_thresholds_)
    except Exception:
        order = np.argsort(raw)
        xs = raw[order]
        vals = y[order].astype(float).copy()
        blocks = []  # (value, weight, end_x_index)
        for j in range(len(vals)):
            cv, cw = vals[j], 1.0
            while blocks and blocks[-1][0] > cv:
                pv, pw, _ = blocks.pop()
                cv = (pv * pw + cv * cw) / (pw + cw); cw = pw + cw
            blocks.append((cv, cw, j))
        fitted = np.empty(len(vals)); start = 0
        for v, w, end in blocks:
            fitted[start:end + 1] = v; start = end + 1
        keep = np.unique(np.linspace(0, len(xs) - 1, min(64, len(xs))).astype(int))
        return _sanitize_breakpoints(xs[keep], fitted[keep])


def _binom_cdf_le(k, m, p):
    """Exact P(X <= k) for X ~ Binomial(m, p), log-space (stable for large m)."""
    from math import exp, lgamma, log
    if p <= 0:
        return 1.0
    if p >= 1:
        return 0.0
    lp, l1p = log(p), log(1 - p)
    logterms = [lgamma(m + 1) - lgamma(j + 1) - lgamma(m - j + 1) + j * lp + (m - j) * l1p
                for j in range(0, k + 1)]
    mx = max(logterms)
    return float(exp(mx) * sum(exp(t - mx) for t in logterms))


def _risk_upper_cp(k, m, delta):
    """Clopper-Pearson EXACT upper (1-delta) bound on the Bernoulli error rate from k errors in m
    trials. scipy Beta quantile if available, else binary search on the exact binomial tail."""
    if m <= 0 or k >= m:
        return 1.0
    try:
        from scipy.stats import beta
        return float(beta.ppf(1 - delta, k + 1, m - k))
    except Exception:
        lo, hi = k / m, 1.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if _binom_cdf_le(k, m, mid) > delta:
                lo = mid
            else:
                hi = mid
        return float(hi)


# Pre-specified RAW-score grid, data-INDEPENDENT, DENSE near 1.0 so the reliable top is isolable
# (temperature scaling compresses it; the raw score does not).
_RAW_GRID = np.concatenate([np.linspace(0.50, 0.90, 9),
                            np.array([0.92, 0.94, 0.96, 0.98, 0.99, 0.995, 0.999, 0.9999])])


def _sgr_threshold(score, correct, eligible, alpha, delta, grid=_RAW_GRID, none_sentinel=1.01):
    """SGR threshold over a FIXED grid on a monotone `score` (raw support prob): pick the highest-
    coverage threshold whose Clopper-Pearson upper bound on the selective risk is <= alpha, at a
    Bonferroni per-threshold confidence delta/|grid|. eligible = production mask (not a score outlier)
    => certified set == answered set {eligible AND score >= tau}. 1.01 (abstain-all) if none qualify."""
    score = np.asarray(score, float)
    err = 1.0 - np.asarray(correct, float)
    elig = np.asarray(eligible, bool)
    delta_per = delta / len(grid)
    best, best_cov = none_sentinel, -1
    for tau in grid:
        ans = elig & (score >= tau)
        m = int(ans.sum())
        if m == 0:
            continue
        k = int(err[ans].sum())
        if k / m > alpha:
            continue
        if _risk_upper_cp(k, m, delta_per) <= alpha and m > best_cov:
            best, best_cov = float(tau), m
    return best


def fit(raw_scores, correct, domain="unknown", alpha_strict=0.01, alpha_balanced=0.05,
        delta=0.10, cal_frac=0.5, seed=0, min_cal=50) -> Calibrator:
    """Fit a Calibrator with a proper split: reporting calibrator (isotonic + temperature) on the FIT
    split, RAW-score risk-controlled thresholds on the DISJOINT calibration split via SGR (fixed grid +
    Bonferroni + Clopper-Pearson). delta is SPLIT across the two SLAs. If too small to split
    (n < 2*min_cal): NOT certified (tau=1.01, certified=False). raw_scores in [0,1] = base confidence."""
    raw = np.asarray(raw_scores, float)
    y = np.asarray(correct, float)
    if raw.ndim != 1 or len(raw) == 0 or raw.shape != y.shape:
        raise ValueError("raw_scores and correct must be non-empty 1-D arrays of equal length")
    if not np.all(np.isfinite(raw)) or raw.min() < 0 or raw.max() > 1:
        raise ValueError("raw_scores must be finite and in [0,1]")
    if not np.all(np.isin(np.unique(y), (0.0, 1.0))):
        raise ValueError("correct must be binary {0,1}")
    for nm, v in (("alpha_strict", alpha_strict), ("alpha_balanced", alpha_balanced),
                  ("delta", delta), ("cal_frac", cal_frac)):
        if not (0.0 < v < 1.0):
            raise ValueError(f"{nm} must be in (0,1), got {v}")
    n = len(raw)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_cal = int(round(n * cal_frac))

    def _report_cal(cal, fit_idx):
        cal.temperature = _fit_temperature(raw[fit_idx], y[fit_idx])
        cal.isotonic_x, cal.isotonic_y = _isotonic_fit(raw[fit_idx], y[fit_idx])

    if n_cal < min_cal or (n - n_cal) < 2:
        cal = Calibrator(domain=domain, n_fit=0, n_cal=0, delta=delta, alpha_strict=alpha_strict,
                         alpha_balanced=alpha_balanced, certified=False,
                         score_mean=float(raw.mean()), score_std=float(raw.std() or 1.0))
        _report_cal(cal, np.arange(n))
        cal.ece_fit = cal.ece_heldout = _ece([cal.confidence(r) for r in raw], y)
        return cal

    cal_i, fit_i = idx[:n_cal], idx[n_cal:]
    cal = Calibrator(domain=domain, n_fit=len(fit_i), n_cal=len(cal_i), delta=delta,
                     alpha_strict=alpha_strict, alpha_balanced=alpha_balanced, certified=True,
                     score_mean=float(raw[fit_i].mean()), score_std=float(raw[fit_i].std() or 1.0))
    _report_cal(cal, fit_i)

    elig_cal = ~np.array([cal.score_outlier(r) for r in raw[cal_i]])  # production eligibility mask
    delta_each = delta / 2.0
    cal.tau_raw_strict = _sgr_threshold(raw[cal_i], y[cal_i], elig_cal, alpha_strict, delta_each)
    cal.tau_raw_balanced = _sgr_threshold(raw[cal_i], y[cal_i], elig_cal, alpha_balanced, delta_each)
    cal.tau_strict, cal.tau_balanced = cal.tau_raw_strict, cal.tau_raw_balanced  # legacy mirror

    cal.ece_fit = _ece([cal.confidence(r) for r in raw[fit_i]], y[fit_i])
    cal.ece_heldout = _ece([cal.confidence(r) for r in raw[cal_i]], y[cal_i])
    for tau, ra, ca in ((cal.tau_raw_strict, "risk_heldout_strict", "cov_heldout_strict"),
                        (cal.tau_raw_balanced, "risk_heldout_balanced", "cov_heldout_balanced")):
        ans = elig_cal & (raw[cal_i] >= tau)
        setattr(cal, ca, float(ans.mean()))
        setattr(cal, ra, float((1 - y[cal_i][ans]).mean()) if ans.any() else 0.0)
    return cal


# gated-policy SGR grid: the raw grid PLUS a "gated-only" point (1.5) so {s>=1.5} answers only the
# gated examples (which carry the sentinel score 2.0). none_sentinel 3.0 = true abstain-all.
_GATED_GRID = np.concatenate([_RAW_GRID, np.array([1.5])])


def fit_gated(relevance, raw_support, correct_nli, gold_is_neutral, domain="unknown",
              alpha_strict=0.01, alpha_balanced=0.05, delta=0.10, cal_frac=0.5, seed=0, min_cal=50):
    """Fit a relevance-GATED Calibrator (exp #1d). Policy: rel<=tau_rel => answer "Not Enough Evidence"
    (gated); else run the base verifier and gate on its raw support. tau_rel is FIXED on the FIT split
    (maximizes combined accuracy) so the CAL split stays an unbiased i.i.d. sample (council req). The
    COMPOSITE policy is certified directly on CAL with the SGR (gated rows carry a sentinel score 2.0 =>
    always answered; non-gated carry raw_support): selective risk of the WHOLE answered set <= alpha
    w.p. >= 1-delta (full delta per SLA mode; no extra two-path split — codex/gemini recommendation).
    Inputs are per-example and aligned: relevance, raw_support in [0,1]; correct_nli, gold_is_neutral
    in {0,1} (gold_is_neutral=1 iff the gold verdict is 'Not Enough Evidence')."""
    rel = np.asarray(relevance, float); raw = np.asarray(raw_support, float)
    cn = np.asarray(correct_nli, float); gn = np.asarray(gold_is_neutral, float)
    n = len(rel)
    if not (len(raw) == len(cn) == len(gn) == n) or n == 0 or rel.ndim != 1:
        raise ValueError("relevance/raw_support/correct_nli/gold_is_neutral must be equal-length 1-D")
    if not np.all(np.isfinite(rel)) or rel.min() < 0 or rel.max() > 1:
        raise ValueError("relevance must be finite in [0,1]")
    if not np.all(np.isfinite(raw)) or raw.min() < 0 or raw.max() > 1:
        raise ValueError("raw_support must be finite in [0,1] (sentinel scores 1.5/2.0/3.0 assume this)")
    if not np.all(np.isin(np.unique(cn), (0.0, 1.0))) or not np.all(np.isin(np.unique(gn), (0.0, 1.0))):
        raise ValueError("correct_nli and gold_is_neutral must be binary {0,1}")
    for nm, v in (("alpha_strict", alpha_strict), ("alpha_balanced", alpha_balanced),
                  ("delta", delta), ("cal_frac", cal_frac)):
        if not (0.0 < v < 1.0):
            raise ValueError(f"{nm} must be in (0,1), got {v}")
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_cal = int(round(n * cal_frac))
    if n_cal < min_cal or (n - n_cal) < 2:
        cal = Calibrator(domain=domain, certified=False, tau_rel=-1.0,
                         alpha_strict=alpha_strict, alpha_balanced=alpha_balanced, delta=delta,
                         score_mean=float(raw.mean()), score_std=float(raw.std() or 1.0))
        cal.temperature = _fit_temperature(raw, cn); cal.isotonic_x, cal.isotonic_y = _isotonic_fit(raw, cn)
        return cal
    cal_i, fit_i = idx[:n_cal], idx[n_cal:]

    # 1. tau_rel FIXED on FIT (maximize combined accuracy over a fixed relevance grid)
    rel_grid = np.linspace(0.05, 0.95, 19)
    best_tr, best_acc = 0.5, -1.0
    for tr in rel_grid:
        gated = rel[fit_i] <= tr
        acc = float(np.where(gated, gn[fit_i], cn[fit_i]).mean())
        if acc > best_acc:
            best_acc, best_tr = acc, float(tr)
    tau_rel = best_tr

    cal = Calibrator(domain=domain, n_fit=len(fit_i), n_cal=len(cal_i), delta=delta, certified=True,
                     alpha_strict=alpha_strict, alpha_balanced=alpha_balanced, tau_rel=tau_rel,
                     score_mean=float(raw[fit_i].mean()), score_std=float(raw[fit_i].std() or 1.0))
    # reporting calibrator on the NON-GATED head of FIT (production reports confidence only when rel>tau_rel)
    ng_fit = fit_i[rel[fit_i] > tau_rel]
    if len(ng_fit) >= 3:
        cal.temperature = _fit_temperature(raw[ng_fit], cn[ng_fit])
        cal.isotonic_x, cal.isotonic_y = _isotonic_fit(raw[ng_fit], cn[ng_fit])
    # gate confidence = certified P(verdict correct | gated) = empirical P(gold==NEI) among gated on FIT
    g_fit = fit_i[rel[fit_i] <= tau_rel]
    cal.gate_confidence = float(gn[g_fit].mean()) if len(g_fit) else 1.0

    # 2. composite policy on CAL; certify tau_raw on the sentinel-augmented score
    rc, rawc, cnc, gnc = rel[cal_i], raw[cal_i], cn[cal_i], gn[cal_i]
    gated_c = rc <= tau_rel
    s = np.where(gated_c, 2.0, rawc)                                   # gated => always answered
    comb_correct = np.where(gated_c, gnc, cnc)
    elig = np.where(gated_c, True, ~np.array([cal.score_outlier(x) for x in rawc]))
    delta_each = delta / 2.0
    cal.tau_raw_strict = _sgr_threshold(s, comb_correct, elig, alpha_strict, delta_each,
                                        grid=_GATED_GRID, none_sentinel=3.0)
    cal.tau_raw_balanced = _sgr_threshold(s, comb_correct, elig, alpha_balanced, delta_each,
                                          grid=_GATED_GRID, none_sentinel=3.0)
    cal.tau_strict, cal.tau_balanced = cal.tau_raw_strict, cal.tau_raw_balanced
    cal.ece_heldout = _ece([cal.confidence(x) for x in rawc[~gated_c]], cnc[~gated_c]) if (~gated_c).any() else 0.0
    for tau, ra, ca in ((cal.tau_raw_strict, "risk_heldout_strict", "cov_heldout_strict"),
                        (cal.tau_raw_balanced, "risk_heldout_balanced", "cov_heldout_balanced")):
        ans = elig & (s >= tau)
        setattr(cal, ca, float(ans.mean()))
        setattr(cal, ra, float((1 - comb_correct[ans]).mean()) if ans.any() else 0.0)
    return cal
