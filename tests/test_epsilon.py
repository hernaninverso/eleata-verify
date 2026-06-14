"""Tests del estimador de ε (epsilon.py): CP correcto, fail-safe, inflate_alpha (cota ii), planning,
end-to-end interference_risk_bound, e invariantes de honestidad. Cross-check numérico vs el teorema."""
import math

import numpy as np
import pytest

from eleata_verify import (EpsilonEstimate, estimate_epsilon, inflate_alpha,
                           interference_risk_bound, sample_size_for_target)
from eleata_verify.epsilon import DISCLAIMER


# --- estimate_epsilon -------------------------------------------------------------------------------
def test_eps_hat_and_upper_basic():
    spends = [1, 2, 3, 4, 100]            # 1 de 5 excede cap=10
    e = estimate_epsilon(spends, cap=10)
    assert isinstance(e, EpsilonEstimate)
    assert e.k == 1 and e.m == 5 and e.eps_hat == 0.2
    assert e.eps_upper >= e.eps_hat       # el CP upper nunca por debajo del puntual


def test_cp_matches_scipy_when_available():
    spends = [0.0] * 90 + [50.0] * 10     # k=10, m=100, cap=1
    e = estimate_epsilon(spends, cap=1, delta_eps=0.05)
    try:
        from scipy.stats import beta
    except Exception:
        pytest.skip("scipy no disponible")
    assert abs(e.eps_upper - float(beta.ppf(0.95, e.k + 1, e.m - e.k))) < 1e-9


def test_k_zero_rule_of_three():
    # k=0: eps_hat=0 pero eps_upper>0 (= 1 - delta_eps**(1/m)); no se afirma ε=0 con muestra finita.
    e = estimate_epsilon([1.0] * 100, cap=1000, delta_eps=0.05)
    assert e.k == 0 and e.eps_hat == 0.0
    assert e.eps_upper == pytest.approx(1 - 0.05 ** (1 / 100), abs=1e-6)
    assert 0.0 < e.eps_upper < 0.1


def test_k_equals_m_certainty():
    e = estimate_epsilon([100.0] * 20, cap=1)   # todos exceden
    assert e.k == e.m and e.eps_upper == 1.0


def test_empty_sample_failsafe():
    e = estimate_epsilon([], cap=10)
    assert e.m == 0 and e.eps_upper == 1.0 and e.eps_hat == 0.0
    assert any("fail-safe" in w for w in e.warnings)


def test_strict_validation_no_silent_cleaning():
    for bad in ([1.0, float("nan"), 2.0], [1.0, -5.0], [1.0, float("inf")]):
        with pytest.raises(ValueError):
            estimate_epsilon(bad, cap=10)
    with pytest.raises(ValueError):
        estimate_epsilon([1, 2], cap=-1)            # cap negativo
    with pytest.raises(ValueError):
        estimate_epsilon([1, 2], cap=10, delta_eps=0)   # delta_eps fuera de (0,1)
    # cap=0 es VÁLIDO (evento spend>0)
    assert estimate_epsilon([0.0, 1.0], cap=0).k == 1


# --- inflate_alpha (la cota ii) ---------------------------------------------------------------------
def test_inflate_alpha_formula_and_endpoints():
    assert inflate_alpha(0.05, 0.0, 0.5) == 0.05            # ε=0 ⇒ sin degradación
    assert inflate_alpha(0.05, 0.02, 1.0) == pytest.approx(0.05 + 0.02 * 1.05 / 0.98)
    assert inflate_alpha(0.05, 0.5, 0.5) == 1.0             # ε>=c ⇒ satura (vacua)
    assert inflate_alpha(0.05, 0.9, 0.5) == 1.0


def test_inflate_alpha_monotone_in_eps():
    vals = [inflate_alpha(0.05, eps, 0.6) for eps in (0.0, 0.05, 0.1, 0.2, 0.4)]
    assert all(a <= b + 1e-12 for a, b in zip(vals, vals[1:]))


def test_inflate_alpha_validation():
    for kw in (dict(alpha=1.5, eps=0.1, coverage=0.5), dict(alpha=0.05, eps=1.5, coverage=0.5),
               dict(alpha=0.05, eps=0.1, coverage=0.0), dict(alpha=0.05, eps=0.1, coverage=1.5)):
        with pytest.raises(ValueError):
            inflate_alpha(**kw)


def test_matches_theorem_witness_table():
    # reproduce la tabla (ii) del witness gasket/examples/noninterference/check_noninterference.py
    # (ALPHA=0.05, coverage c=1.0): bound(eps) = min(1, (alpha*c + eps)/(c - eps))
    alpha, c = 0.05, 1.0
    for eps in (0.0, 0.005, 0.01, 0.02, 0.05):
        expected = min(1.0, (alpha * c + eps) / (c - eps))
        assert inflate_alpha(alpha, eps, c) == pytest.approx(expected, abs=1e-12)


# --- sample_size_for_target -------------------------------------------------------------------------
def test_sample_size_for_target_achieves_target():
    t, d = 0.05, 0.05
    m = sample_size_for_target(t, d)
    assert m == math.ceil(math.log(d) / math.log(1 - t))
    # con ese m y k=0, el eps_upper resultante DEBE ser <= target
    e = estimate_epsilon([0.0] * m, cap=1, delta_eps=d)   # todos 0 < cap ⇒ k=0
    assert e.k == 0 and e.eps_upper <= t + 1e-9


def test_sample_size_validation():
    for kw in (dict(target_eps_upper=0.0), dict(target_eps_upper=1.0), dict(target_eps_upper=0.05, delta_eps=1.0)):
        with pytest.raises(ValueError):
            sample_size_for_target(**kw)


# --- interference_risk_bound (end-to-end) -----------------------------------------------------------
def test_irb_non_vacuous_and_joint_confidence():
    spends = [1.0] * 195 + [100.0] * 5     # k=5, m=200, eps_hat=0.025
    r = interference_risk_bound(alpha=0.05, delta=0.10, spends=spends, cap=10, coverage=0.5, delta_eps=0.05)
    assert r["joint_confidence"] == pytest.approx(1 - 0.10 - 0.05)
    assert r["non_vacuous"] is True
    assert r["alpha_base"] < r["alpha_effective"] < 1.0     # se degradó pero no saturó
    assert r["eps_upper"] >= r["eps_hat"]
    assert r["disclaimer"] == DISCLAIMER and "NOT an end-to-end SLA" in r["disclaimer"]


def test_irb_vacuous_when_eps_upper_exceeds_coverage():
    # cobertura chica + pocos runs ⇒ eps_upper >= coverage ⇒ vacua, alpha_effective=1, non_vacuous False
    r = interference_risk_bound(alpha=0.05, delta=0.1, spends=[1.0] * 5, cap=1000, coverage=0.02)
    assert r["non_vacuous"] is False and r["alpha_effective"] == 1.0
    assert any("VACUOUS" in w for w in r["warnings"])


def test_irb_rejects_bad_confidence_budget():
    with pytest.raises(ValueError):                # delta + delta_eps >= 1
        interference_risk_bound(alpha=0.05, delta=0.6, spends=[1, 2], cap=10, coverage=0.5, delta_eps=0.6)


def test_irb_empty_sample_failsafe():
    r = interference_risk_bound(alpha=0.05, delta=0.1, spends=[], cap=10, coverage=0.5)
    assert r["eps_upper"] == 1.0 and r["non_vacuous"] is False and r["alpha_effective"] == 1.0


def test_irb_vacuous_by_saturation_not_eps_ge_coverage():
    # eps_upper < coverage PERO la fórmula satura a 1.0 (audit codex: distinguir las 2 causas).
    spends = [0.0] * 700 + [100.0] * 300       # eps_hat=0.30, eps_upper~0.33 < coverage=0.5
    r = interference_risk_bound(alpha=0.5, delta=0.1, spends=spends, cap=1, coverage=0.5)
    assert r["eps_upper"] < 0.5 and r["alpha_effective"] == 1.0 and r["non_vacuous"] is False
    assert any("saturated to 1.0" in w for w in r["warnings"])
    assert not any(">= coverage" in w for w in r["warnings"])   # NO el warning falso de eps>=coverage


def test_bounds_not_rounded_down():
    # las cotas se devuelven sin redondear (no subestimar el riesgo) — audit codex BLOCKER.
    spends = [1.0] * 997 + [100.0] * 3
    r = interference_risk_bound(alpha=0.05, delta=0.1, spends=spends, cap=10, coverage=0.6)
    from eleata_verify.epsilon import estimate_epsilon as _ee, inflate_alpha as _ia
    e = _ee(spends, 10, delta_eps=0.05)
    assert r["eps_upper"] == e.eps_upper                       # exacto, no round(...,6)
    assert r["alpha_effective"] == _ia(0.05, e.eps_upper, 0.6)


def test_sample_size_target_near_one_no_div0():
    m = sample_size_for_target(0.9999999999, delta_eps=0.05)   # 1-target ~ 1e-10: log1p evita div/0
    assert m >= 1
