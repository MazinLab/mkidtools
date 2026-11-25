"""Unit tests for the TLS frequency-shift, loss, and power-conversion helpers."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mkidtools.models.tls import (
    H_PLANCK,
    K_B,
    _saturation_factor,
    dbm_to_watts,
    internal_power_dbm,
    photon_number,
    tls_frequency_shift,
    tls_inverse_q,
    watts_to_dbm,
)

_F_PROBE = 5e9  # Hz, typical MKID readout
_FD = 1e-4  # F·tanδ, typical for a moderately TLS-loaded device


@pytest.mark.unit
class TestPowerConversions:
    """dBm ↔ watts round trip and Bruno/Probst internal-power formula."""

    def test_dbm_to_watts_zero_dbm(self):
        assert float(dbm_to_watts(0.0)) == pytest.approx(1e-3, rel=1e-10)

    def test_dbm_to_watts_roundtrip(self):
        p = np.array([-100.0, -60.0, 0.0, 13.0])
        recovered = watts_to_dbm(dbm_to_watts(p))
        np.testing.assert_allclose(recovered, p, rtol=1e-12)

    def test_internal_power_gain_critical_coupling(self):
        """At Q_i = Q_c the gain is 2·(Q_i/2)²/Q_c = Q_i/2 → 10·log10(Q_i/2)."""
        Q_i = Q_c = 1e5
        gain_db = float(internal_power_dbm(0.0, Q_i, Q_c))
        expected_gain = 10.0 * np.log10(Q_i / 2.0)
        assert gain_db == pytest.approx(expected_gain, rel=1e-10)

    def test_internal_power_undercoupled(self):
        """Q_c ≫ Q_i: Q_l → Q_i, gain → 2 Q_i²/Q_c (within 1%)."""
        Q_i, Q_c = 1e5, 1e7
        gain_db = float(internal_power_dbm(0.0, Q_i, Q_c))
        expected_gain_qi = 10.0 * np.log10(2.0 * Q_i**2 / Q_c)
        # Q_l ≈ Q_i to within 1% → gain differs by ~0.09 dB in absolute.
        assert abs(gain_db - expected_gain_qi) < 0.1

    def test_internal_power_broadcasts(self):
        P_feed = np.array([-80.0, -70.0, -60.0])
        Q_i = np.array([1e5, 1e5, 1e5])
        Q_c = np.array([2e5, 2e5, 2e5])
        out = internal_power_dbm(P_feed, Q_i, Q_c)
        assert out.shape == (3,)

    def test_photon_number_scales_linearly(self):
        n1 = float(photon_number(-60.0, _F_PROBE))
        n2 = float(photon_number(-50.0, _F_PROBE))
        # 10 dB → factor of 10 in linear power → factor of 10 in n
        assert n2 / n1 == pytest.approx(10.0, rel=1e-10)


@pytest.mark.unit
class TestSaturationFactor:
    """1/√(1 + P/Pc) limiting behavior."""

    def test_zero_power_gives_unit_factor(self):
        sat = _saturation_factor(-120.0, Pc_dbm=-60.0)
        assert sat == pytest.approx(1.0, rel=1e-5)

    def test_saturation_far_above_pc(self):
        sat = _saturation_factor(0.0, Pc_dbm=-60.0)
        assert sat == pytest.approx(1.0 / np.sqrt(1.0 + 1e6), rel=1e-4)

    def test_at_pc_gives_one_over_sqrt2(self):
        sat = _saturation_factor(-60.0, Pc_dbm=-60.0)
        assert sat == pytest.approx(1.0 / np.sqrt(2.0), rel=1e-10)

    def test_broadcasts_over_array(self):
        powers = np.array([-100.0, -60.0, 0.0])
        sat = _saturation_factor(powers, Pc_dbm=-60.0)
        assert sat.shape == (3,)
        assert sat[0] > sat[1] > sat[2]


@pytest.mark.unit
class TestTLSInverseQ:
    """Limiting cases of 1/Q_TLS."""

    def test_zero_fd_gives_zero_loss(self):
        Q_tls = tls_inverse_q(_F_PROBE, T=0.1, P_int_dbm=-80.0,
                              F_tan_delta=0.0, Pc_dbm=-60.0)
        assert float(Q_tls) == 0.0

    def test_low_power_unsaturated_form(self):
        """Far below Pc, 1/Q_TLS → F·tanδ · tanh(ℏω/2k_BT)."""
        T = 0.020
        expected = _FD * np.tanh(H_PLANCK * _F_PROBE / (2 * K_B * T))
        actual = tls_inverse_q(_F_PROBE, T, P_int_dbm=-150.0,
                               F_tan_delta=_FD, Pc_dbm=-60.0)
        assert float(actual) == pytest.approx(expected, rel=1e-6)

    def test_high_power_saturates_to_zero(self):
        actual = tls_inverse_q(_F_PROBE, T=0.020, P_int_dbm=+50.0,
                               F_tan_delta=_FD, Pc_dbm=-60.0)
        assert float(actual) < 1e-8

    def test_low_T_saturates_tanh(self):
        actual = tls_inverse_q(_F_PROBE, T=1e-4, P_int_dbm=-150.0,
                               F_tan_delta=_FD, Pc_dbm=-60.0)
        assert float(actual) == pytest.approx(_FD, rel=1e-6)

    def test_high_T_loss_decays(self):
        actual = tls_inverse_q(_F_PROBE, T=10.0, P_int_dbm=-150.0,
                               F_tan_delta=_FD, Pc_dbm=-60.0)
        low_T = tls_inverse_q(_F_PROBE, T=0.020, P_int_dbm=-150.0,
                              F_tan_delta=_FD, Pc_dbm=-60.0)
        assert float(actual) < 0.1 * float(low_T)


@pytest.mark.unit
class TestTLSFrequencyShift:
    """Limiting cases of δf_TLS/f."""

    def test_zero_fd_gives_zero_shift(self):
        df = tls_frequency_shift(_F_PROBE, T=0.1, P_int_dbm=-80.0,
                                 F_tan_delta=0.0, Pc_dbm=-60.0)
        assert float(df) == 0.0

    def test_low_T_limit_goes_to_zero(self):
        df = tls_frequency_shift(_F_PROBE, T=1e-5, P_int_dbm=-150.0,
                                 F_tan_delta=_FD, Pc_dbm=-60.0)
        assert float(df) == pytest.approx(0.0, abs=1e-7)

    def test_high_power_saturates(self):
        df_low = tls_frequency_shift(_F_PROBE, T=0.020, P_int_dbm=-150.0,
                                     F_tan_delta=_FD, Pc_dbm=-60.0)
        df_high = tls_frequency_shift(_F_PROBE, T=0.020, P_int_dbm=+30.0,
                                      F_tan_delta=_FD, Pc_dbm=-60.0)
        assert abs(float(df_high)) < 0.01 * abs(float(df_low))

    def test_high_T_shift_exceeds_low_T_shift(self):
        """Re ψ(½ + iy) − ln(y) grows with T well above ℏω/k_B."""
        df_lowT = tls_frequency_shift(_F_PROBE, T=1e-4, P_int_dbm=-150.0,
                                      F_tan_delta=_FD, Pc_dbm=-60.0)
        df_highT = tls_frequency_shift(_F_PROBE, T=1.0, P_int_dbm=-150.0,
                                       F_tan_delta=_FD, Pc_dbm=-60.0)
        assert float(df_highT) > float(df_lowT)
        assert float(df_highT) > 0

    def test_broadcasts_over_T_and_P(self):
        T = np.array([0.020, 0.040, 0.080])
        P = np.array([-80.0, -70.0, -60.0])
        df = tls_frequency_shift(_F_PROBE, T, P,
                                 F_tan_delta=_FD, Pc_dbm=-60.0)
        assert df.shape == (3,)
        assert np.all(np.isfinite(df))


@pytest.mark.unit
class TestTLSHypothesis:
    """Property-based checks for physical reasonableness."""

    @settings(max_examples=40, deadline=None)
    @given(
        T=st.floats(min_value=1e-3, max_value=10.0, allow_nan=False),
        P_dbm=st.floats(min_value=-150.0, max_value=30.0, allow_nan=False),
        fd=st.floats(min_value=0.0, max_value=1e-2, allow_nan=False),
        pc_dbm=st.floats(min_value=-120.0, max_value=0.0, allow_nan=False),
    )
    def test_finite_real_nonnegative_loss(self, T, P_dbm, fd, pc_dbm):
        q = tls_inverse_q(_F_PROBE, T, P_dbm, fd, pc_dbm)
        assert np.isfinite(q)
        assert q >= 0.0

    @settings(max_examples=40, deadline=None)
    @given(
        T=st.floats(min_value=1e-3, max_value=10.0, allow_nan=False),
        P_dbm=st.floats(min_value=-150.0, max_value=30.0, allow_nan=False),
        fd=st.floats(min_value=0.0, max_value=1e-2, allow_nan=False),
        pc_dbm=st.floats(min_value=-120.0, max_value=0.0, allow_nan=False),
    )
    def test_freq_shift_finite_real(self, T, P_dbm, fd, pc_dbm):
        df = tls_frequency_shift(_F_PROBE, T, P_dbm, fd, pc_dbm)
        assert np.isfinite(df)
