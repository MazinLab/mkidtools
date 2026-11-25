"""Tests for the exact IQ inversion (``mkidtools.models.iq_inversion``).

The physics is in ``docs/background/iq-inversion.md`` and is verified symbolically in
``docs/derivations/iq_inversion_d1.py``.  These tests cover the package functions:
round trips with :func:`resonance_from_detuning`, asymmetric coupling, stored energy,
the KI subtraction on a slaved steady state with strong KI feedback, the ring-down
correction on an ODE simulation, and noise-bias Monte Carlo.  A further test checks
agreement with a brute-force self-consistent power sweep (heating + KI).
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from mkidtools.models.energy import energy_to_photons, stored_energy
from mkidtools.models.iq_inversion import (
    invert_s21_state,
    invert_s21_state_dynamic,
    ki_corrected_detuning,
    photon_number_from_zeta,
    s21_from_state,
    stored_energy_ratio,
    zeta_from_s21,
)
from mkidtools.models.quasiparticle import rt_density_ratio
from mkidtools.models.s21 import resonance_from_detuning
from mkidtools.models.tls import HBAR

# Representative heating + KI parameters of a strongly heated resonator, with r = 0.9 (rather
# than r -> 1) so that the steady state is far from runaway.
F_R0 = 5.0e9
Q_C = 1.7e4
ASYM = 0.06
X_A = ASYM / (2.0 * Q_C)
INV_Q_OTHER = 1.0 / 7e4
INV_Q_QP0 = 1.0 / 1.2e6
N_H = 3000.0
R_LIN = 0.9
BETA_QP = 2.5
N_KI = 1.7e5 * N_H


def _w_scale(inv_Qi, y, Q_c):
    return np.abs(inv_Qi + 1.0 / Q_c + 2j * y)


# --------------------------------------------------------------------------------------
# exact inversion
# --------------------------------------------------------------------------------------
@pytest.mark.unit
@settings(max_examples=200, deadline=None)
@given(
    log_qi=st.floats(3.0, 7.0),
    log_qc=st.floats(3.0, 6.0),
    y_lw=st.floats(-20.0, 20.0),  # detuning in half-linewidths 2 Q_r y
    asym=st.floats(-0.5, 0.5),
    g_mag=st.floats(0.01, 10.0),
    g_phase=st.floats(-np.pi, np.pi),
)
# over-coupled on resonance, |S21| ≈ 1.2e-4: the naive 1 - (1/Q̂_c)/w forward map is 1.6e-12 off
@example(log_qi=6.9375, log_qc=3.0, y_lw=0.0, asym=0.0, g_mag=1.0, g_phase=0.0)
def test_round_trip_with_resonance_from_detuning(log_qi, log_qc, y_lw, asym, g_mag, g_phase):
    Q_i, Q_c = 10.0**log_qi, 10.0**log_qc
    Q_r = 1.0 / (1.0 / Q_i + 1.0 / Q_c)
    y = y_lw / (2.0 * Q_r)
    g = g_mag * np.exp(1j * g_phase)
    s21 = g * resonance_from_detuning(y, Q_i, Q_c, x_a=asym / (2.0 * Q_c))
    inv_qi, y_hat = invert_s21_state(s21, Q_c, asym, g=g)
    # absolute error relative to |w| = |1/Q_r + 2iy|: S21 = 1 - zeta loses digits when
    # zeta is small (far off resonance), so relative accuracy is ~eps/|zeta|
    zeta = abs(1 - s21 / g)
    tol = 1e-12 / zeta * _w_scale(1.0 / Q_i, y, Q_c)
    assert abs(inv_qi - 1.0 / Q_i) <= tol
    assert abs(y_hat - y) <= tol
    # forward map is the exact inverse and equals the package S21.  Neither form computes
    # 1 - (...), so both keep relative accuracy down to |S21/g| ≈ Q_c/Q_i = 1e-4
    np.testing.assert_allclose(s21_from_state(1.0 / Q_i, y, Q_c, asym, g), s21, rtol=1e-12)


@pytest.mark.unit
def test_forward_map_keeps_relative_accuracy_near_transmission_zero():
    """Over-coupled on resonance, S21 = Q_c/(Q_i + Q_c) ≪ 1 is computed to a few eps."""
    Q_c = 1.0e3
    inv_qi = np.logspace(-3.0, -9.0, 7)  # Q_i/Q_c from 1 to 1e6
    expected = inv_qi / (inv_qi + 1.0 / Q_c)
    # 1 - (1/Q̂_c)/w would carry ~eps absolute error, i.e. ~eps Q_i/Q_c = 2e-10 relative
    np.testing.assert_allclose(s21_from_state(inv_qi, 0.0, Q_c), expected, rtol=1e-14)


@pytest.mark.unit
def test_inversion_is_exact_far_from_small_signal():
    """Recovered state is exact for states many linewidths from the operating point."""
    Q_c, asym = 2.0e4, 0.1
    inv_qi = np.array([1e-6, 1e-5, 1e-4, 1e-3])  # loss up to 20x the coupling rate
    y = np.array([-3e-4, -1e-5, 0.0, 2e-4])
    s21 = s21_from_state(inv_qi, y, Q_c, asym)
    a, b = invert_s21_state(s21, Q_c, asym)
    np.testing.assert_allclose(a, inv_qi, rtol=1e-10)
    np.testing.assert_allclose(b, y, rtol=1e-10, atol=1e-18)


@pytest.mark.unit
def test_asymmetric_coupling_needs_complex_qc():
    """Ignoring the asymmetry mixes frequency into loss; the complex Q̂_c removes it exactly."""
    Q_i, Q_c, x_a = 6.0e4, 1.7e4, 2.0e-6  # asym = 0.069
    asym = 2.0 * Q_c * x_a
    y = np.linspace(-3e-5, 3e-5, 11)
    s21 = resonance_from_detuning(y, Q_i, Q_c, x_a=x_a)
    inv_qi, y_hat = invert_s21_state(s21, Q_c, asym)
    np.testing.assert_allclose(inv_qi, 1.0 / Q_i, rtol=1e-10)
    np.testing.assert_allclose(y_hat, y, rtol=1e-10, atol=1e-18)
    # with asym = 0 the recovered 1/Q_i acquires the term -2 asym (y + x_a)/(1 + asym^2)
    # (a rotation of w - 1/Qhat_c by 1/(1 - i asym)): large compared with 1/Q_i here
    inv_qi0, _ = invert_s21_state(s21, Q_c, 0.0)
    v = 1.0 / Q_i + 2j * (y + x_a)
    expected = (v / complex(1.0, -asym)).real
    np.testing.assert_allclose(inv_qi0, expected, rtol=1e-10)
    assert np.max(np.abs(inv_qi0 - 1.0 / Q_i)) > 0.2 / Q_i


@pytest.mark.unit
def test_matches_zobrist_2021_analytic_coordinates():
    """Zobrist et al. (2021) Eqs. (10a)/(10b) brackets are y and 1/Q_i of the inversion."""
    rng = np.random.default_rng(3)
    Q_c, x_a = 1.5e4, 3e-6
    Z = 1 - (0.2 + 0.6 * rng.random(50)) * np.exp(1j * rng.uniform(-1.2, 1.2, 50))
    Iz, Qz = Z.real, Z.imag
    den = np.abs(1 - Z) ** 2
    x_zob = (Qz + 2 * Q_c * x_a * (Iz - 1)) / (2 * Q_c * den)
    invqi_zob = (Iz - np.abs(Z) ** 2 + 2 * Q_c * x_a * Qz) / (Q_c * den)
    inv_qi, y = invert_s21_state(Z, Q_c, 2 * Q_c * x_a)
    # y changes sign, so it needs an atol too: rounding is ~eps |w| <= 7e-20 here
    np.testing.assert_allclose(y, x_zob, rtol=1e-12, atol=1e-18)
    np.testing.assert_allclose(inv_qi, invqi_zob, rtol=1e-12, atol=1e-18)


@pytest.mark.unit
def test_invalid_inputs():
    with pytest.raises(ValueError):
        invert_s21_state(0.5, -1.0)
    with pytest.raises(ValueError):
        invert_s21_state(0.5, 1e4, np.nan)
    with pytest.raises(ValueError):
        stored_energy_ratio(0.3, 0.0)
    with pytest.raises(ValueError):
        invert_s21_state_dynamic(np.ones(4) * 0.5, 1e4, 0.0, 5e9, 0.0)


@pytest.mark.unit
def test_broadcasting_over_traces():
    s21 = s21_from_state(np.full((3, 5), 1e-5), np.linspace(-1e-5, 1e-5, 5), 2e4, 0.05)
    g = np.array([1.0, 0.5j, 2.0])[:, None]
    a, b = invert_s21_state(s21 * g, 2e4, 0.05, g=g)
    assert a.shape == b.shape == (3, 5)
    np.testing.assert_allclose(a, 1e-5, rtol=1e-10)


# --------------------------------------------------------------------------------------
# stored energy
# --------------------------------------------------------------------------------------
@pytest.mark.unit
def test_stored_energy_matches_energy_module():
    """n̄ from ζ equals energy.stored_energy (c_U = 1) for any state, asymmetry included."""
    P = 1e-14
    Q_c, asym = 1.7e4, 0.06
    inv_qi = np.array([1e-5, 2e-5, 5e-5])
    y = np.array([-4e-5, 0.0, 1e-5])
    Q_t = 1.0 / (inv_qi + 1.0 / Q_c)
    zeta = zeta_from_s21(s21_from_state(inv_qi, y, Q_c, asym))
    n_expected = energy_to_photons(stored_energy(P, Q_t, Q_c, y, F_R0), F_R0)
    np.testing.assert_allclose(photon_number_from_zeta(zeta, P, Q_c, asym, F_R0), n_expected)
    np.testing.assert_allclose(
        stored_energy_ratio(zeta, zeta[1]), n_expected / n_expected[1], rtol=1e-12
    )
    # c_U scales the absolute number only
    np.testing.assert_allclose(
        photon_number_from_zeta(zeta, P, Q_c, asym, F_R0, c_U=0.9), 0.9 * n_expected
    )


def _ki_steady_state(inv_qi, x_qp, x_g, D, Q_c, n_ki):
    """Slaved steady state with KI only: n = D Q_t^2/(1 + 4 Q_t^2 (x_g + x_qp + n/n_KI)^2)."""
    Q_t = 1.0 / (inv_qi + 1.0 / Q_c)

    def h(n):
        x = x_g + x_qp + n / n_ki
        return D * Q_t**2 / (1.0 + 4.0 * Q_t**2 * x**2) - n

    n_grid = np.linspace(0.0, 1.01 * D * Q_t**2, 4001)
    hv = h(n_grid)
    idx = np.nonzero(np.sign(hv[:-1]) != np.sign(hv[1:]))[0]
    assert idx.size == 1, "state must be single-valued (below the KI bifurcation)"
    n = brentq(h, n_grid[idx[0]], n_grid[idx[0] + 1], xtol=1e-14, rtol=1e-15)
    return n, x_g + x_qp + n / n_ki


@pytest.mark.unit
def test_ki_subtraction_recovers_qp_detuning_under_strong_feedback():
    """A qp pulse at fixed drive with strong KI feedback (Swenson a ≈ 0.4 at the bias point).

    The raw δy contains the KI response to the changed stored energy.  δy − x_KI,op δn/n_op,
    computed from the observed |ζ|², recovers the qp detuning exactly, with no Swenson cubic.
    """
    Q_c, asym = 1.7e4, 0.06
    inv_qi0 = 1.6e-5
    Q_t0 = 1.0 / (inv_qi0 + 1.0 / Q_c)
    n_ki = 1.0e6
    D = 0.35 * n_ki / Q_t0 / Q_t0**2  # n_peak/n_KI = 0.35/Q_t0 at the unshifted peak
    x_g = -0.3 / (2 * Q_t0)  # tone below the low-power resonance
    t = np.linspace(0.0, 1.0, 101)
    pulse = np.exp(-t / 0.3) * (1 - np.exp(-t / 0.02))
    d_inv_qi = 4.0 * inv_qi0 * pulse  # loss up to 5x
    d_x_qp = 0.5 * 2.5 * d_inv_qi  # beta = 2.5
    n, y_true = np.empty_like(t), np.empty_like(t)
    for k in range(t.size):
        n[k], y_true[k] = _ki_steady_state(inv_qi0 + d_inv_qi[k], d_x_qp[k], x_g, D, Q_c, n_ki)
    s21 = s21_from_state(inv_qi0 + d_inv_qi, y_true, Q_c, asym, g=0.3 - 0.1j)
    inv_qi, y = invert_s21_state(s21, Q_c, asym, g=0.3 - 0.1j)
    np.testing.assert_allclose(inv_qi - inv_qi0, d_inv_qi, atol=1e-12 * inv_qi0)
    zeta = zeta_from_s21(s21, 0.3 - 0.1j)
    n_ratio = stored_energy_ratio(zeta, zeta[0])
    np.testing.assert_allclose(n_ratio, n / n[0], rtol=1e-10)
    x_ki_op = n[0] / n_ki
    y_qp = ki_corrected_detuning(y, n_ratio, x_ki_op)
    np.testing.assert_allclose(y_qp - y_qp[0], d_x_qp, atol=1e-10 * d_x_qp.max())
    # the uncorrected detuning is visibly wrong: KI feedback of order 10% of the qp signal
    raw_err = np.max(np.abs((y - y[0]) - d_x_qp)) / d_x_qp.max()
    assert raw_err > 0.05


# --------------------------------------------------------------------------------------
# power sweep: brute-force self-consistent steady state (heating + KI)
# --------------------------------------------------------------------------------------
def _heating_model(n):
    nu = np.asarray(rt_density_ratio(n, N_H, R_LIN), dtype=float)
    inv_qi = INV_Q_OTHER + nu * INV_Q_QP0
    dx_qp = 0.5 * BETA_QP * (nu - 1.0) * INV_Q_QP0
    return inv_qi, dx_qp


def _brute_force_state(P_g, f_tone):
    """All roots of n = D Q_t(n)^2 cos^2 θ(n) on a dense grid, refined by brentq."""
    omega = 2.0 * np.pi * F_R0
    D = 2.0 * P_g / (Q_C * HBAR * omega**2)
    x_g = (f_tone - F_R0) / F_R0

    def h(n):
        inv_qi, dx_qp = _heating_model(n)
        Q_t = 1.0 / (inv_qi + 1.0 / Q_C)
        x = x_g + dx_qp + n / N_KI
        return D * Q_t**2 / (1.0 + 4.0 * Q_t**2 * x**2) - n

    Q_t_max = 1.0 / (INV_Q_OTHER + INV_Q_QP0 + 1.0 / Q_C)
    n_grid = np.concatenate([[0.0], np.geomspace(1e-6, 1.01 * D * Q_t_max**2, 20000)])
    hv = h(n_grid)
    idx = np.nonzero(np.sign(hv[:-1]) != np.sign(hv[1:]))[0]
    roots = [brentq(h, n_grid[i], n_grid[i + 1], xtol=1e-13, rtol=1e-15) for i in idx]
    return roots


@pytest.mark.unit
def test_power_sweep_matches_brute_force_steady_state():
    """Invert the S21 of a heating + KI power sweep at a fixed tone.

    Recovers 1/Q_i(n̄), y(n̄) and n̄ at every power, and the qp detuning after KI subtraction.

    The steady state is found by a brute-force root scan built on ``rt_density_ratio``,
    independent of :mod:`mkidtools.models.self_consistent`; the next test repeats the
    comparison against ``s21_self_consistent``.
    """
    Q_r0 = 1.0 / (INV_Q_OTHER + INV_Q_QP0 + 1.0 / Q_C)
    f_tone = F_R0 * (1.0 - 0.6 / (2 * Q_r0))  # 0.6 half-linewidths below f_r0
    P = np.geomspace(1e-16, 2.5e-14, 25)
    n = np.empty_like(P)
    for k, p in enumerate(P):
        roots = _brute_force_state(p, f_tone)
        assert len(roots) == 1, f"multivalued at P={p:g}: {roots}"
        n[k] = roots[0]
    assert n.max() > 0.5 * N_H  # the sweep reaches strong heating (ν up to ~2)
    inv_qi_m, dx_qp_m = _heating_model(n)
    x_g = (f_tone - F_R0) / F_R0
    y_m = x_g + dx_qp_m + n / N_KI
    s21 = resonance_from_detuning(y_m, 1.0 / inv_qi_m, Q_C, x_a=X_A)
    inv_qi, y = invert_s21_state(s21, Q_C, ASYM)
    np.testing.assert_allclose(inv_qi, inv_qi_m, rtol=1e-9)
    np.testing.assert_allclose(y, y_m, rtol=1e-9)
    zeta = zeta_from_s21(s21)
    np.testing.assert_allclose(photon_number_from_zeta(zeta, P, Q_C, ASYM, F_R0), n, rtol=1e-9)
    op = 12
    n_ratio = stored_energy_ratio(zeta, zeta[op], power_ratio=P / P[op])
    np.testing.assert_allclose(n_ratio, n / n[op], rtol=1e-9)
    y_qp = ki_corrected_detuning(y, n_ratio, n[op] / N_KI)
    np.testing.assert_allclose(y_qp - y_qp[op], dx_qp_m - dx_qp_m[op], atol=1e-9 * dx_qp_m.max())


@pytest.mark.unit
def test_fixed_drive_frequency_sweep_stored_energy_ratio():
    """At one drive power, n̄/n̄_op = |ζ|²/|ζ_op|² along a tone sweep of the heated resonator."""
    Q_r0 = 1.0 / (INV_Q_OTHER + INV_Q_QP0 + 1.0 / Q_C)
    P = 1.5e-14
    f = F_R0 * (1.0 + np.linspace(-3.0, 1.5, 19) / (2 * Q_r0))
    n = np.empty_like(f)
    for k, fk in enumerate(f):
        roots = _brute_force_state(P, fk)
        assert len(roots) == 1
        n[k] = roots[0]
    inv_qi_m, dx_qp_m = _heating_model(n)
    y_m = (f - F_R0) / F_R0 + dx_qp_m + n / N_KI
    zeta = zeta_from_s21(resonance_from_detuning(y_m, 1.0 / inv_qi_m, Q_C, x_a=X_A))
    np.testing.assert_allclose(stored_energy_ratio(zeta, zeta[5]), n / n[5], rtol=1e-9)


@pytest.mark.unit
def test_power_sweep_matches_s21_self_consistent():
    """The same power sweep against the package solver ``s21_self_consistent``.

    r = 0.9 is far from the r → 1 runaway, where the solver's handling of the response peak
    matters; this test does not exercise that regime.
    """
    from mkidtools.models.self_consistent import PowerResponseModel, s21_self_consistent

    model = PowerResponseModel(
        f_r0=F_R0,
        Q_c=Q_C,
        x_a=X_A,
        inv_Q_other=INV_Q_OTHER,
        inv_Q_qp0=INV_Q_QP0,
        n_h=N_H,
        r=R_LIN,
        beta_qp=BETA_QP,
        n_KI=N_KI,
    )
    Q_r0 = 1.0 / (INV_Q_OTHER + INV_Q_QP0 + 1.0 / Q_C)
    f_tone = F_R0 * (1.0 - 0.6 / (2 * Q_r0))
    P = np.geomspace(1e-16, 2.5e-14, 25)
    s21, sol = s21_self_consistent(np.array([f_tone]), model, P)
    s21, n = s21[:, 0], sol.n_bar[:, 0]
    inv_qi, y = invert_s21_state(s21, Q_C, ASYM)
    np.testing.assert_allclose(inv_qi, 1.0 / sol.Q_i[:, 0], rtol=1e-9)
    np.testing.assert_allclose(y, sol.x[:, 0], rtol=1e-9)
    zeta = zeta_from_s21(s21)
    np.testing.assert_allclose(photon_number_from_zeta(zeta, P, Q_C, ASYM, F_R0), n, rtol=1e-9)
    y_qp = ki_corrected_detuning(
        y, stored_energy_ratio(zeta, zeta[12], power_ratio=P / P[12]), n[12] / N_KI
    )
    dx_qp = sol.delta_x[:, 0] - n / N_KI
    np.testing.assert_allclose(y_qp - y_qp[12], dx_qp - dx_qp[12], atol=1e-9 * dx_qp.max())


# --------------------------------------------------------------------------------------
# ring-down
# --------------------------------------------------------------------------------------
def _simulate_ring(w_of_t, Q_c, asym, f_tone, t):
    """Integrate dζ/dt = −(ω/2)(w ζ − 1/Q̂_c) from the steady state at t[0]."""
    q = complex(1.0, -asym) / Q_c
    om2 = np.pi * f_tone  # ω/2

    def rhs(tt, v):
        z = v[0] + 1j * v[1]
        dz = -om2 * (w_of_t(tt) * z - q)
        return [dz.real, dz.imag]

    z0 = q / w_of_t(t[0])
    sol = solve_ivp(
        rhs, (t[0], t[-1]), [z0.real, z0.imag], t_eval=t, method="DOP853", rtol=1e-11, atol=1e-14
    )
    assert sol.success
    return sol.y[0] + 1j * sol.y[1]


@pytest.mark.unit
def test_dynamic_inversion_removes_ring_down_lag():
    """Pulse rising in ~0.3 field times: quasi-static inversion lags; the dynamic one does not."""
    Q_c, asym, f_tone = 17215.0, 0.0595, 4.921e9
    Q_r = 13335.0
    tau_field = 2 * Q_r / (2 * np.pi * f_tone)  # 0.86 µs
    w0 = 1.0 / Q_r + 2j * (-0.42 / Q_r)
    dw = (0.4 + 1.0j) / Q_r  # beta = 2.5 pulse, 0.4 linewidths of extra loss at the peak
    tr, td, t0 = 0.3 * tau_field, 20 * tau_field, 5 * tau_field

    def p(tt):
        s = np.clip(np.asarray(tt, dtype=float) - t0, 0.0, None)
        return np.exp(-s / td) * (1 - np.exp(-((s / tr) ** 2)))

    def w_of_t(tt):
        return w0 + dw * p(tt)

    fs = 200e6
    t = np.arange(0.0, 40 * tau_field, 1 / fs)
    zeta = _simulate_ring(w_of_t, Q_c, asym, f_tone, t)
    s21 = 1.0 - zeta
    w_true = w_of_t(t)
    a_qs, y_qs = invert_s21_state(s21, Q_c, asym)
    a_dy, y_dy = invert_s21_state_dynamic(s21, Q_c, asym, f_tone, fs)
    w_qs = a_qs + 1 / Q_c + 2j * y_qs
    w_dy = a_dy + 1 / Q_c + 2j * y_dy
    err_qs = np.max(np.abs(w_qs - w_true)) / abs(dw)
    err_dy = np.max(np.abs(w_dy - w_true)[2:-2]) / abs(dw)
    assert err_qs > 0.3  # the static inversion is badly wrong during a fast rise
    assert err_dy < 2e-3


@pytest.mark.unit
def test_quasi_static_lag_matches_first_order_formula():
    """For a slow rise, w_qs − w ≈ −τ_c dw/dt with complex τ_c = 2/(ω w)."""
    Q_c, asym, f_tone = 17215.0, 0.0595, 4.921e9
    Q_r = 13335.0
    tau_field = 2 * Q_r / (2 * np.pi * f_tone)
    w0 = 1.0 / Q_r + 2j * (-0.42 / Q_r)
    dw = (0.1 + 0.25j) / Q_r
    T = 30 * tau_field

    def w_of_t(tt):
        return w0 + dw * 0.5 * (1 + np.tanh((np.asarray(tt, dtype=float) - 10 * T) / T))

    fs = 20e6
    t = np.arange(0.0, 20 * T, 1 / fs)
    zeta = _simulate_ring(w_of_t, Q_c, asym, f_tone, t)
    a_qs, y_qs = invert_s21_state(1 - zeta, Q_c, asym)
    w_qs = a_qs + 1 / Q_c + 2j * y_qs
    w = w_of_t(t)
    wdot = dw * 0.5 / T / np.cosh((t - 10 * T) / T) ** 2
    tau_c = 2.0 / (2 * np.pi * f_tone * w)
    pred = -tau_c * wdot
    sel = np.abs(t - 10 * T) < 2 * T
    err = np.max(np.abs(w_qs - w - pred)[sel]) / np.max(np.abs(pred[sel]))
    assert err < 0.1  # residual is O(τ/T) relative ≈ 1/30
    # off resonance the lag is complex: dissipation picks up a dy/dt term
    assert abs(np.angle(tau_c[0])) > 0.5


# --------------------------------------------------------------------------------------
# noise
# --------------------------------------------------------------------------------------
@pytest.mark.unit
def test_stored_energy_noise_bias_correction():
    rng = np.random.default_rng(11)
    zeta0 = 0.48 + 0.35j
    sigma2 = 0.02
    N = 400_000
    nu = np.sqrt(sigma2 / 2) * (rng.standard_normal(N) + 1j * rng.standard_normal(N))
    z = zeta0 + nu
    se = 2 * np.sqrt(2 * abs(zeta0) ** 2 * sigma2 + sigma2**2) / np.sqrt(N) / abs(zeta0) ** 2
    raw = stored_energy_ratio(z, zeta0).mean()
    corrected = stored_energy_ratio(z, zeta0, noise_var=sigma2).mean()
    assert abs(raw - 1 - sigma2 / abs(zeta0) ** 2) < 5 * se
    assert abs(corrected - 1) < 5 * se
    assert raw - 1 > 20 * se  # the bias is resolved
    # absolute photon number: same correction
    n_raw = photon_number_from_zeta(z, 1e-14, Q_C, ASYM, F_R0).mean()
    n_cor = photon_number_from_zeta(z, 1e-14, Q_C, ASYM, F_R0, noise_var=sigma2).mean()
    n0 = photon_number_from_zeta(zeta0, 1e-14, Q_C, ASYM, F_R0)
    assert abs(n_cor / n0 - 1) < 5 * se < abs(n_raw / n0 - 1)


@pytest.mark.unit
def test_inverse_bias_circular_vs_noncircular():
    """E[1/(ζ+ν)]: exponentially small bias for circular noise, ρ/ζ³ law for non-circular."""
    rng = np.random.default_rng(5)
    zeta0 = 0.48 + 0.35j  # |ζ| = 0.594
    sigma = 0.1  # |ζ|/σ ≈ 6: exp(-|ζ|²/σ²) ~ 5e-16
    N = 1_000_000
    circ = sigma / np.sqrt(2) * (rng.standard_normal(N) + 1j * rng.standard_normal(N))
    m = np.mean(1.0 / (zeta0 + circ))
    se = sigma / abs(zeta0) ** 2 / np.sqrt(N)
    assert abs(m - 1 / zeta0) < 5 * se
    # rank-1 (fully non-circular) noise of the same power along e^{i alpha}:
    # rho = E[nu^2] = sigma^2 e^{2i alpha}
    alpha = 2.0
    lin = sigma * rng.standard_normal(N) * np.exp(1j * alpha)
    rho = sigma**2 * np.exp(2j * alpha)
    m_lin = np.mean(1.0 / (zeta0 + lin))
    pred = (1 / zeta0) * (1 + rho / zeta0**2 + 3 * rho**2 / zeta0**4)
    assert abs(m_lin - pred) < 5 * se
    assert abs(m_lin - 1 / zeta0) > 20 * se  # bias resolved: |ρ/ζ³| ≈ 0.048


@pytest.mark.unit
def test_inverse_mean_exact_law_at_low_snr():
    """E[1/(ζ+ν)] = (1/ζ)(1 − exp(−|ζ|²/σ²)) for circular Gaussian ν, tested at |ζ|/σ = 1."""
    rng = np.random.default_rng(9)
    zeta0 = 0.48 + 0.35j
    sigma = abs(zeta0)
    N = 2_000_000
    nu = sigma / np.sqrt(2) * (rng.standard_normal(N) + 1j * rng.standard_normal(N))
    m = np.mean(1.0 / (zeta0 + nu))
    pred = (1 / zeta0) * (1 - np.exp(-(abs(zeta0) ** 2) / sigma**2))
    # heavy (log-divergent variance) tail: use a loose, fixed-seed tolerance
    assert abs(m - pred) < 0.03 * abs(pred)
    assert abs(m - 1 / zeta0) > 0.3 * abs(1 / zeta0)


@pytest.mark.unit
def test_linearised_noise_is_circular_and_ki_noise_factor():
    """Circular noise on ζ gives equal, uncorrelated noise in 1/Q_i and 2y; KI factor formula."""
    rng = np.random.default_rng(21)
    Q_c, asym = Q_C, ASYM
    Q_r = 13335.0
    inv_qi0 = 1.0 / Q_r - 1.0 / Q_c
    y0 = -0.42 / Q_r
    zeta0 = zeta_from_s21(s21_from_state(inv_qi0, y0, Q_c, asym))
    sigma = 1e-4 * abs(zeta0)
    N = 400_000
    nu = sigma / np.sqrt(2) * (rng.standard_normal(N) + 1j * rng.standard_normal(N))
    a, y = invert_s21_state(1 - (zeta0 + nu), Q_c, asym)
    da, d2y = a - inv_qi0, 2 * (y - y0)
    qc_hat_abs = Q_c / np.hypot(1.0, asym)
    var_pred = sigma**2 / (2 * qc_hat_abs**2 * abs(zeta0) ** 4)
    np.testing.assert_allclose([da.var(), d2y.var()], var_pred, rtol=0.01)
    assert abs(np.corrcoef(da, d2y)[0, 1]) < 0.01
    x_ki = 0.0553 / Q_r
    y_qp = ki_corrected_detuning(y, stored_energy_ratio(zeta0 + nu, zeta0), x_ki)
    w2 = abs(1.0 / Q_r + 2j * y0) ** 2
    factor = 1 + 16 * (x_ki**2 + x_ki * y0) / w2
    np.testing.assert_allclose(y_qp.var() / y.var(), factor, rtol=0.01)
    assert factor < 1.0  # tone below resonance: the KI subtraction lowers the white y noise
