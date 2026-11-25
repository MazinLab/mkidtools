"""Validation of the quasistatic nonlinear kinetic inductance (multilayer_kinetic_inductance).

* the exact stiffness slope dK/du (implicit differentiation) against finite differences;
* Clem & Kogan (PRB 86, 174521): dirty film at T -> 0, differential 0.409, secant 0.136;
* the RF (fundamental-harmonic) inductance against harmonic balance and its J^2 coefficient;
* n_KI against a direct small-amplitude shift through the photon-number mapping
  (``docs/derivations/usadel_multilayer_d6_rf_kinetic_inductance.py``);
* the depairing point and minigap closing of a TiN-on-Hf test bilayer (regression values,
  20 mK).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from mkidtools.models.energy import ki_scale_from_swenson_a, swenson_a_from_ki_scale
from mkidtools.models.multilayer_kinetic_inductance import (
    PHI_RED,
    _rf_inductance,
    depairing_current,
    minigap_threshold,
    nonlinear_kinetic_inductance,
    photon_number_at_current,
    stiffness,
)
from mkidtools.models.usadel_multilayer import (
    HBAR,
    Layer,
    Stack,
    UsadelOptions,
    fixed_gap,
    n0_from_ev_um3,
    solve_gap,
)

HF = Layer(d=80e-9, rho=92e-8, T_c=0.38, Theta_D=252.0, N0=n0_from_ev_um3(1.965e10), name="Hf")
TIN = Layer(d=13e-9, rho=73e-8, T_c=4.0, Theta_D=750.0, N0=n0_from_ev_um3(3.0e10), name="TiN")


@pytest.mark.unit
@pytest.mark.parametrize("stack", [Stack((HF,)), Stack((TIN, HF), (1e-13,))], ids=["Hf", "TiN-Hf"])
def test_stiffness_slope_matches_finite_differences(stack):
    o = UsadelOptions(nodes=6) if len(stack.layers) == 1 else UsadelOptions(nodes=(24, 32))
    T = 0.02
    for Q in (3e5, 3e6):
        g = solve_gap(stack, T, Q, options=o)
        h = 1e-4 * Q
        gp = solve_gap(stack, T, Q + h, options=o, Delta_init=g.Delta, theta_init=g.theta)
        gm = solve_gap(stack, T, Q - h, options=o, Delta_init=g.Delta, theta_init=g.theta)
        fd = (stiffness(gp).J - stiffness(gm).J) / (2 * h)
        assert abs(stiffness(g).dJ_dQ / fd - 1) < 1e-8
        gr_p = fixed_gap(stack, T, g.Delta, Q + h, options=o)
        gr_m = fixed_gap(stack, T, g.Delta, Q - h, options=o)
        fd_r = (stiffness(gr_p).J - stiffness(gr_m).J) / (2 * h)
        assert abs(stiffness(g, rigid=True).dJ_dQ / fd_r - 1) < 1e-8


@pytest.mark.unit
def test_clem_kogan_coefficients_and_rf_inductance():
    st = Stack((HF,))
    o = UsadelOptions(nodes=6)
    T = 0.005
    nk = nonlinear_kinetic_inductance(st, T, J=None, options=o)
    D0 = solve_gap(st, T, options=o).Delta[0]
    jc = nk.J_dep / HF.d / (1.602176634e-19 * HF.n0 * D0**1.5 * math.sqrt(HF.diffusion / HBAR))
    assert abs(jc - 1.491) < 2e-3  # Kupriyanov-Lukichev, single-spin N0
    assert abs(nk.C_diff - 0.409) < 1e-3  # slow: Delta follows
    assert abs(nk.C_sec - 0.136) < 1e-3  # fast: n_s frozen
    assert abs(nk.C_diff - 3 * nk.C_sec) < 1e-12
    assert abs(nk.C_rf - 0.75 * nk.C_sec) < 1e-12
    # strictly Delta-frozen differential is *not* Clem-Kogan's fast value (theta still follows Q)
    assert abs(nk.C_diff_rigid - 0.1436) < 1e-3
    # full nonlinear L_rf at small amplitude: C_rf j^2 (1 + O(j^2))
    j = np.array([0.05, 0.1])
    nk2 = nonlinear_kinetic_inductance(st, T, J=j * nk.J_dep, options=o)
    c_eff = (nk2.L_rf / nk2.L0 - 1) / j**2
    c0 = c_eff[0] - (c_eff[1] - c_eff[0]) * j[0] ** 2 / (j[1] ** 2 - j[0] ** 2)
    assert abs(c0 / nk.C_rf - 1) < 2e-3
    assert np.all(nk2.L_diff > nk2.L_sec) and np.all(nk2.L_sec > nk2.L_rf)


@pytest.mark.unit
def test_rf_inductance_harmonic_balance():
    """Q(J) = (J/K0)(1 + b J^2): L_rf = (hbar/2e)(1/K0)(1 + (3/4) b J_p^2) exactly."""
    K0, b = 2e-5, 1e-6
    Jp = np.array([10.0, 100.0, 300.0])
    L = _rf_inductance(Jp, lambda J: (J / K0) * (1 + b * J**2))
    assert np.max(np.abs(L / (PHI_RED / K0 * (1 + 0.75 * b * Jp**2)) - 1)) < 1e-13


@pytest.mark.unit
def test_n_ki_matches_direct_shift_and_swenson():
    st = Stack((HF,))
    o = UsadelOptions(nodes=6)
    T = 0.02
    nk = nonlinear_kinetic_inductance(st, T, options=o)
    area, omega, ak = 1260e-12, 2 * np.pi * 3.51e9, 0.9
    nKI = nk.n_KI(area=area, omega=omega, alpha_k=ak)
    n = 1e-4 * nKI  # small amplitude (j^2 ~ 2e-3)
    Jp = math.sqrt(2 * n * HBAR * omega * ak / (nk.L0 * area))
    assert abs(photon_number_at_current(Jp, nk.L0, area, omega, ak) / n - 1) < 1e-14
    nk2 = nonlinear_kinetic_inductance(st, T, J=[Jp], options=o)
    dx = -0.5 * ak * (nk2.L_rf[0] / nk.L0 - 1)
    assert abs(dx / (-n / nKI) - 1) < 2e-3  # O(n/n_KI) nonlinearity beyond the J^2 term
    a = swenson_a_from_ki_scale(1e-12, 2e4, 3e4, 3.51e9, nKI)
    assert abs(ki_scale_from_swenson_a(a, 1e-12, 2e4, 3e4, 3.51e9) / nKI - 1) < 1e-14


@pytest.mark.integration
def test_bilayer_depairing_and_minigap_closing():
    """TiN-on-Hf, R_B = 1e-13, 20 mK (regression).

    J(Q) has a shallow first maximum where the Hf goes gapless; 2 E_g = hbar omega (3.51 GHz) is
    reached at 0.97 J_dep, E_g = 0 at J_dep."""
    st = Stack((TIN, HF), (1e-13,))
    o = UsadelOptions(nodes=(40, 56))
    T = 0.02
    dep = depairing_current(st, T, options=o)
    assert abs(dep.J_dep / 485.241 - 1) < 1e-4
    thr = minigap_threshold(st, T, 0.5 * HBAR * 2 * np.pi * 3.51e9, dep=dep, options=o)
    assert thr.below_depairing and abs(thr.J_over_J_dep - 0.9709) < 1e-3
    gl = minigap_threshold(st, T, 0.0, dep=dep, options=o)
    assert abs(gl.J_over_J_dep - 1) < 1e-3 and abs(gl.Q / dep.Q_dep - 1) < 0.02
