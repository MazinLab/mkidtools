"""Unit tests for stored energy / photon-number conversions."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mkidtools.models.energy import (
    dissipated_power,
    energy_to_photons,
    ki_scale_from_swenson_a,
    peak_photon_number,
    photons_to_energy,
    rescale_for_attenuation,
    stored_energy,
    swenson_a_from_ki_scale,
)
from mkidtools.models.tls import (
    HBAR,
    dbm_to_watts,
    internal_power_dbm,
    photon_number,
)

_F_R = 4.25e9


@pytest.mark.unit
class TestPhotonNumber:
    @pytest.mark.parametrize("P_dbm", [-140.0, -110.0, -85.0])
    @pytest.mark.parametrize(("Q_i", "Q_c"), [(1e5, 2e4), (3e4, 3e5), (2e6, 5e4)])
    def test_matches_tls_photon_number(self, P_dbm, Q_i, Q_c):
        """On resonance U/(ħω) equals tls.photon_number(internal_power_dbm(...))."""
        Q_t = 1.0 / (1.0 / Q_i + 1.0 / Q_c)
        P_g = float(dbm_to_watts(P_dbm))
        U = stored_energy(P_g, Q_t, Q_c, 0.0, _F_R)
        n_tls = photon_number(internal_power_dbm(P_dbm, Q_i, Q_c), _F_R)
        assert energy_to_photons(U, _F_R) == pytest.approx(float(n_tls), rel=1e-12)
        assert peak_photon_number(P_g, Q_t, Q_c, _F_R) == pytest.approx(float(n_tls), rel=1e-12)

    def test_energy_photon_round_trip(self):
        n = np.logspace(-2, 8, 11)
        np.testing.assert_allclose(
            energy_to_photons(photons_to_energy(n, _F_R), _F_R), n, rtol=1e-15
        )
        assert photons_to_energy(1.0, _F_R) == pytest.approx(HBAR * 2 * np.pi * _F_R, rel=1e-15)

    def test_lorentzian_detuning(self):
        P_g, Q_t, Q_c = 1e-15, 2e4, 5e4
        U0 = stored_energy(P_g, Q_t, Q_c, 0.0, _F_R)
        x_half = 1.0 / (2.0 * Q_t)  # half-power point
        assert stored_energy(P_g, Q_t, Q_c, x_half, _F_R) == pytest.approx(U0 / 2, rel=1e-14)
        assert stored_energy(P_g, Q_t, Q_c, -x_half, _F_R) == pytest.approx(U0 / 2, rel=1e-14)


@pytest.mark.unit
class TestSwenson:
    def test_round_trip(self):
        P_g, Q_t, Q_c = 3e-14, 2.5e4, 6e4
        for n_KI in (1e3, 1e6, 1e9):
            a = swenson_a_from_ki_scale(P_g, Q_t, Q_c, _F_R, n_KI)
            assert ki_scale_from_swenson_a(a, P_g, Q_t, Q_c, _F_R) == pytest.approx(n_KI, rel=1e-14)

    def test_closed_form(self):
        P_g, Q_t, Q_c, n_KI = 3e-14, 2.5e4, 6e4, 1e7
        omega = 2 * np.pi * _F_R
        expected = 2 * Q_t**3 * P_g / (Q_c * HBAR * omega**2 * n_KI)
        assert swenson_a_from_ki_scale(P_g, Q_t, Q_c, _F_R, n_KI) == pytest.approx(
            expected, rel=1e-14
        )

    def test_a_is_detuning_shift_at_resonance(self):
        """a/Q_t = n̄(x=0)/n_KI: the on-resonance KI detuning."""
        P_g, Q_t, Q_c, n_KI = 3e-14, 2.5e4, 6e4, 1e7
        a = swenson_a_from_ki_scale(P_g, Q_t, Q_c, _F_R, n_KI)
        n0 = energy_to_photons(stored_energy(P_g, Q_t, Q_c, 0.0, _F_R), _F_R)
        assert a / Q_t == pytest.approx(n0 / n_KI, rel=1e-14)


@pytest.mark.unit
class TestAttenuation:
    def test_identity_and_inverse(self):
        v = np.array([1.0, 37.0, 1e6])
        np.testing.assert_array_equal(rescale_for_attenuation(v, 60.0, 60.0), v)
        back = rescale_for_attenuation(rescale_for_attenuation(v, 60.0, 63.0), 63.0, 60.0)
        np.testing.assert_allclose(back, v, rtol=1e-15)
        # 3 dB more attenuation halves every photon number (to 0.2 %)
        assert rescale_for_attenuation(100.0, 60.0, 63.0) == pytest.approx(50.0, rel=3e-3)
        # per-photon slopes scale the other way
        assert rescale_for_attenuation(1.0, 60.0, 70.0, power=-1.0) == pytest.approx(10.0)

    def test_degeneracy_with_photon_axis(self):
        """Rescaled n̄ and rescaled n_X keep every ratio n̄/n_X unchanged."""
        P_vna_dbm, Q_i, Q_c = -60.0, 1e5, 3e4
        Q_t = 1 / (1 / Q_i + 1 / Q_c)
        A_old, A_new = 62.0, 58.5

        def n_bar(A):
            return peak_photon_number(dbm_to_watts(P_vna_dbm - A), Q_t, Q_c, _F_R)

        n_h_old = 123.0
        n_h_new = rescale_for_attenuation(n_h_old, A_old, A_new)
        assert n_bar(A_new) / n_h_new == pytest.approx(n_bar(A_old) / n_h_old, rel=1e-13)
        # a per-photon slope times n̄ is also invariant
        K_old = 4e-9
        K_new = rescale_for_attenuation(K_old, A_old, A_new, power=-1.0)
        assert K_new * n_bar(A_new) == pytest.approx(K_old * n_bar(A_old), rel=1e-13)


@pytest.mark.unit
class TestDissipation:
    def test_definition(self):
        assert dissipated_power(2e-20, 1e5, _F_R) == pytest.approx(
            2 * np.pi * _F_R * 2e-20 / 1e5, rel=1e-15
        )

    @settings(max_examples=200, deadline=None)
    @given(
        log_qi=st.floats(min_value=3.0, max_value=7.0),
        log_qc=st.floats(min_value=3.0, max_value=7.0),
        y=st.floats(min_value=-20.0, max_value=20.0),
    )
    def test_energy_conservation_symmetric_notch(self, log_qi, log_qc, y):
        """P_g(1 − |S21|² − |S11|²) = ωU/Q_i for the symmetric notch.

        S21 = 1 − (Q_t/Q_c)/(1 + 2iQ_t x), S11 = S21 − 1; y = Q_t x.
        """
        Q_i, Q_c = 10.0**log_qi, 10.0**log_qc
        Q_t = 1.0 / (1.0 / Q_i + 1.0 / Q_c)
        x = y / Q_t
        P_g = 1e-15
        s21 = 1.0 - (Q_t / Q_c) / (1.0 + 2j * Q_t * x)
        s11 = s21 - 1.0
        absorbed = P_g * (1.0 - abs(s21) ** 2 - abs(s11) ** 2)
        U = stored_energy(P_g, Q_t, Q_c, x, _F_R)
        expected = dissipated_power(U, Q_i, _F_R)
        # The left side is a difference of O(1) numbers: allow cancellation
        # at the level of machine epsilon relative to P_g.
        assert absorbed == pytest.approx(expected, rel=1e-9, abs=1e-14 * P_g)
