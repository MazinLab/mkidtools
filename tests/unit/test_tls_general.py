"""Unit tests for the generalised (Crowley) TLS form.

The form under test is

    1/Q_TLS = A(T) tanh(hf/2kT) / sqrt[1 + (n/n_sat(T))^beta2 tanh(hf/2kT)]
    A(T) = A_ref (T/T_ref)^p ,   n_sat(T) = n_sat_ref (T/T_ref)^(beta1/beta2)

after Crowley et al., Phys. Rev. X 13, 041005 (2023), Eqs. (A2)-(A6), with the
amplitude exponent p added.  See ``docs/background/tls.md``.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mkidtools.models.tls import (
    H_PLANCK,
    K_B,
    pc_dbm_from_photon_number,
    photon_number,
    tls_amplitude,
    tls_frequency_shift,
    tls_frequency_shift_general,
    tls_inverse_q,
    tls_inverse_q_general,
    tls_saturation_denominator,
    tls_saturation_photon_number,
)

_F = 6.5e9  # Hz
_T_REF = 0.0075  # K, a typical base temperature
_A = 5e-6
_NSAT = 3.0


def _thermal(T: float) -> float:
    return float(np.tanh(H_PLANCK * _F / (2.0 * K_B * T)))


# ---------------------------------------------------------------- amplitude --
@pytest.mark.unit
def test_amplitude_is_A_ref_at_T_ref():
    for p in (0.0, 0.33, 1.0, -0.5):
        assert tls_amplitude(_T_REF, _A, _T_REF, p) == pytest.approx(_A)


@pytest.mark.unit
def test_amplitude_constant_when_p_zero():
    T = np.array([0.0074, 0.05, 0.09, 0.3])
    assert np.allclose(tls_amplitude(T, _A, _T_REF, 0.0), _A)


@pytest.mark.unit
def test_amplitude_power_law_exponent():
    """A(2 T_ref)/A(T_ref) must be exactly 2**p."""
    for p in (0.25, 0.5, 1.0, 2.0):
        ratio = tls_amplitude(2 * _T_REF, _A, _T_REF, p) / _A
        assert ratio == pytest.approx(2.0**p)


# -------------------------------------------------------- saturation scale --
@pytest.mark.unit
def test_n_sat_is_n_sat_ref_at_T_ref():
    assert tls_saturation_photon_number(_T_REF, _NSAT, _T_REF, 0.5, 0.9) == pytest.approx(_NSAT)


@pytest.mark.unit
@pytest.mark.parametrize(("beta1", "beta2"), [(0.5, 1.0), (-0.41, 0.87), (1.3, 0.55)])
def test_n_sat_exponent_is_beta1_over_beta2(beta1, beta2):
    ratio = tls_saturation_photon_number(2 * _T_REF, _NSAT, _T_REF, beta1, beta2) / _NSAT
    assert ratio == pytest.approx(2.0 ** (beta1 / beta2))


@pytest.mark.unit
def test_negative_beta1_lowers_n_sat_with_warming():
    """beta1 < 0 must make the ensemble easier to saturate as T rises.

    Crowley et al. Table I and Alexander et al. Table I both report negative
    beta1, so this sign must be representable, not clipped.
    """
    hot = tls_saturation_photon_number(4 * _T_REF, _NSAT, _T_REF, -0.41, 0.87)
    assert hot < _NSAT


# ------------------------------------------------------ saturation factor ---
@pytest.mark.unit
def test_saturation_denominator_unity_at_zero_photons():
    d = tls_saturation_denominator(_F, _T_REF, 0.0, _NSAT, _T_REF, -0.41, 0.87)
    assert d == pytest.approx(1.0)


@pytest.mark.unit
def test_saturation_denominator_at_least_one():
    n = np.logspace(-6, 6, 40)
    d = tls_saturation_denominator(_F, 0.05, n, _NSAT, _T_REF, -0.41, 0.87)
    assert np.all(d >= 1.0)


@pytest.mark.unit
def test_saturation_denominator_monotonic_in_photon_number():
    n = np.logspace(-3, 5, 60)
    d = tls_saturation_denominator(_F, 0.05, n, _NSAT, _T_REF, 0.0, 1.0)
    assert np.all(np.diff(d) > 0)


# ----------------------------------------------------------------- the loss --
@pytest.mark.unit
def test_loss_zero_when_amplitude_zero():
    T = np.array([0.01, 0.05])
    n = np.array([1.0, 100.0])
    out = tls_inverse_q_general(_F, T, n, 0.0, _NSAT, _T_REF)
    assert out.shape == (2,)
    assert np.all(out == 0.0)


@pytest.mark.unit
def test_unsaturated_limit_is_amplitude_times_tanh():
    """As n -> 0 the loss must reduce to A(T) tanh(hf/2kT)."""
    for T in (0.0074, 0.05, 0.2):
        got = tls_inverse_q_general(_F, T, 1e-12, _A, _NSAT, _T_REF, p=0.33)
        want = tls_amplitude(T, _A, _T_REF, 0.33) * _thermal(T)
        assert float(got) == pytest.approx(float(want), rel=1e-9)


@pytest.mark.unit
def test_high_power_slope_is_beta2_over_two():
    """Deeply saturated, the loss must fall as n**(-beta2/2).

    This is the convention trap: beta2 sits inside the square root, so an
    exponent quoted on the whole bracket equals beta2/2 and the STM ideal is
    beta2 = 1, not 1/2.
    """
    for beta2 in (0.5, 0.87, 1.0):
        n = np.array([1e6, 1e8])  # both far above n_sat
        loss = tls_inverse_q_general(_F, _T_REF, n, _A, _NSAT, _T_REF, beta2=beta2)
        slope = np.log(loss[1] / loss[0]) / np.log(n[1] / n[0])
        assert slope == pytest.approx(-beta2 / 2.0, abs=1e-3)


@pytest.mark.unit
def test_agrees_with_ideal_form_in_low_temperature_limit():
    """With p = beta1 = 0, beta2 = 1 the only difference from the ideal form is
    the tanh inside the radical, which vanishes as tanh -> 1."""
    n = np.logspace(-2, 4, 25)
    pc = float(pc_dbm_from_photon_number(_NSAT, _F))
    p_int = np.array([float(pc_dbm_from_photon_number(x, _F)) for x in n])
    T_cold = 0.0075  # tanh = 1 to 1e-9 at 6.5 GHz
    a = tls_inverse_q(_F, T_cold, p_int, _A, pc)
    b = tls_inverse_q_general(_F, T_cold, n, _A, _NSAT, _T_REF)
    assert np.allclose(a, b, rtol=1e-6)


@pytest.mark.unit
def test_differs_from_ideal_form_where_tanh_departs_from_one():
    """The tanh inside the radical is a real structural difference, not cosmetic.

    At 300 mK and 6.5 GHz tanh ~ 0.48, and the two forms must disagree once
    the ensemble is saturated.  If this test ever passes trivially, the tanh has
    been dropped from the denominator.
    """
    n = 1e3
    pc = float(pc_dbm_from_photon_number(_NSAT, _F))
    p_int = float(pc_dbm_from_photon_number(n, _F))
    a = float(tls_inverse_q(_F, 0.3, p_int, _A, pc))
    b = float(tls_inverse_q_general(_F, 0.3, n, _A, _NSAT, _T_REF))
    assert b / a > 1.2


@pytest.mark.unit
def test_loss_decreases_with_photon_number():
    n = np.logspace(-2, 6, 50)
    loss = tls_inverse_q_general(_F, 0.05, n, _A, _NSAT, _T_REF, 0.33, -0.41, 0.87)
    assert np.all(np.diff(loss) < 0)


# ----------------------------------------------------------- frequency shift --
@pytest.mark.unit
def test_frequency_shift_zero_when_amplitude_zero():
    out = tls_frequency_shift_general(_F, np.array([0.01, 0.05]), 1.0, 0.0, _NSAT, _T_REF)
    assert np.all(out == 0.0)


@pytest.mark.unit
def test_frequency_shift_agrees_with_ideal_form_when_cold():
    n = np.logspace(-2, 3, 20)
    pc = float(pc_dbm_from_photon_number(_NSAT, _F))
    p_int = np.array([float(pc_dbm_from_photon_number(x, _F)) for x in n])
    a = tls_frequency_shift(_F, 0.0074, p_int, _A, pc)
    b = tls_frequency_shift_general(_F, 0.0074, n, _A, _NSAT, _T_REF)
    assert np.allclose(a, b, rtol=1e-6)


# --------------------------------------------------------------- properties --
@pytest.mark.unit
@given(
    T=st.floats(min_value=5e-3, max_value=0.5),
    n=st.floats(min_value=1e-6, max_value=1e6),
    p=st.floats(min_value=-1.0, max_value=2.0),
    beta1=st.floats(min_value=-2.0, max_value=2.0),
    beta2=st.floats(min_value=0.1, max_value=1.8),
)
@settings(max_examples=200, deadline=None)
def test_loss_is_positive_and_finite(T, n, p, beta1, beta2):
    out = float(tls_inverse_q_general(_F, T, n, _A, _NSAT, _T_REF, p, beta1, beta2))
    assert np.isfinite(out)
    assert out > 0.0


@pytest.mark.unit
@given(
    T=st.floats(min_value=5e-3, max_value=0.2),
    n=st.floats(min_value=1e-4, max_value=1e4),
)
@settings(max_examples=100, deadline=None)
def test_loss_never_exceeds_unsaturated_value(T, n):
    """Saturation can only reduce the loss, never increase it."""
    sat = float(tls_inverse_q_general(_F, T, n, _A, _NSAT, _T_REF, 0.33, -0.41, 0.87))
    unsat = float(tls_amplitude(T, _A, _T_REF, 0.33)) * _thermal(T)
    assert sat <= unsat * (1.0 + 1e-12)


@pytest.mark.unit
def test_photon_number_round_trip_through_dbm():
    """The fitting layer converts Pc_dbm -> n_sat_ref, so that must round-trip."""
    for n_c in (0.01, 1.0, 3.1, 1000.0):
        dbm = float(pc_dbm_from_photon_number(n_c, _F))
        assert float(photon_number(dbm, _F)) == pytest.approx(n_c, rel=1e-9)
