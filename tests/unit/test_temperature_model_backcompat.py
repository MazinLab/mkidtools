"""Regression test: predict_fr_qi with TLS disabled matches pre-TLS behavior.

If ``powers_int_dbm`` is None and ``F_tan_delta == 0``, the new function
must reproduce the pure Mattis-Bardeen result bit-for-bit.  This test
encodes the pre-TLS formulae directly so a future refactor of the MB
path can't silently change the answer.
"""

from __future__ import annotations

import numpy as np
import pytest

from mkidtools.models.conductivity import complex_conductivity_from_physical
from mkidtools.models.temperature_model import predict_fr_qi


@pytest.mark.unit
def test_pure_mb_matches_reference_formula():
    T_c = 0.395
    bcs_ratio = 1.5
    gamma_ratio = 0.006
    f_probe = 5e9
    Q_i_floor_inv = 1.0 / 200_000
    alpha = 0.96
    temps = np.linspace(0.010, 0.250, 12)

    f_r_model, Q_i_model = predict_fr_qi(
        temps, T_c, bcs_ratio, gamma_ratio,
        f_probe, f_probe, Q_i_floor_inv, alpha,
    )

    # Direct reimplementation of the original formula
    s1 = np.empty(temps.size)
    s2 = np.empty(temps.size)
    for i, T in enumerate(temps):
        s1[i], s2[i] = complex_conductivity_from_physical(
            T, T_c, bcs_ratio, gamma_ratio, f_probe
        )
    s1_0 = s1[0]
    s2_0 = s2[0]
    f_r_ref = f_probe * (1.0 + (alpha / 2.0) * (s2 / s2_0 - 1.0))
    Q_i_inv_ref = Q_i_floor_inv + alpha * (s1 / s2 - s1_0 / s2_0)
    Q_i_inv_ref = np.maximum(Q_i_inv_ref, 1e-10)
    Q_i_ref = 1.0 / Q_i_inv_ref

    np.testing.assert_allclose(f_r_model, f_r_ref, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(Q_i_model, Q_i_ref, rtol=0.0, atol=0.0)


@pytest.mark.unit
def test_zero_fd_with_powers_supplied_still_pure_mb():
    """Even when powers are provided, F_tan_delta=0 must zero out TLS."""
    T_c = 0.395
    temps = np.linspace(0.020, 0.200, 8)
    powers = np.full(8, -60.0)

    f_r_no_p, Q_i_no_p = predict_fr_qi(
        temps, T_c, 1.5, 0.006, 5e9, 5e9, 1e-5, 0.5,
        powers_int_dbm=None, F_tan_delta=0.0,
    )
    f_r_with_p, Q_i_with_p = predict_fr_qi(
        temps, T_c, 1.5, 0.006, 5e9, 5e9, 1e-5, 0.5,
        powers_int_dbm=powers, F_tan_delta=0.0, Pc_dbm=-60.0,
    )

    np.testing.assert_array_equal(f_r_no_p, f_r_with_p)
    np.testing.assert_array_equal(Q_i_no_p, Q_i_with_p)


@pytest.mark.unit
def test_tls_active_changes_observables():
    """Sanity: turning on TLS actually shifts f_r and changes 1/Q_i."""
    T_c = 0.395
    temps = np.array([0.020, 0.100, 0.200])
    powers = np.array([-80.0, -80.0, -80.0])

    f_r_off, Q_i_off = predict_fr_qi(
        temps, T_c, 1.5, 0.006, 5e9, 5e9, 1e-5, 0.5,
        powers_int_dbm=powers, F_tan_delta=0.0, Pc_dbm=-60.0,
    )
    f_r_on, Q_i_on = predict_fr_qi(
        temps, T_c, 1.5, 0.006, 5e9, 5e9, 1e-5, 0.5,
        powers_int_dbm=powers, F_tan_delta=1e-4, Pc_dbm=-60.0,
    )

    # Reference point (index 0) must match exactly: f_r_base is preserved
    # there by construction.  Q_i can differ because Q_TLS is absolute.
    assert f_r_on[0] == pytest.approx(f_r_off[0], rel=1e-12)
    # Q_i at the reference includes the TLS loss now -> total Q_i drops
    assert Q_i_on[0] < Q_i_off[0]
    # Off-reference points must differ in f_r as well
    assert f_r_on[1] != f_r_off[1]
    assert f_r_on[2] != f_r_off[2]
