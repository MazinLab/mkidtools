"""Validation of the multilayer Nam conductivity and sheet impedance.

``mkidtools.models.multilayer_conductivity``: (a) the decoupled limit against Dynes/MB at
Gamma -> 0, per layer; (b) sigma_2 against the Matsubara stiffness at every node,
sigma_2 hbar omega/sigma_n -> 2 S (Richardson in omega); (c) pair breaking (hbar omega > 2 Delta)
against the T = 0 MB closed form; (d) energy-grid convergence and smoothness in R_B; (e) the slab
transfer matrix against the uniform-film closed form and the first-order internal-inductance
formula (``docs/derivations/usadel_multilayer_d7_nam_kk_and_slab.py``); (f) opaque interfaces:
the high-gap layer's narrow coherence peak resolved, and the warning for an unresolved edge.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
import scipy.special

from mkidtools.models.conductivity import complex_conductivity
from mkidtools.models.multilayer_conductivity import (
    DEFAULT_GRID,
    EPS0,
    MU0,
    conductivity_profile,
    rf_current_fractions,
    sheet_impedance,
)
from mkidtools.models.usadel_multilayer import (
    HBAR,
    Layer,
    Stack,
    UsadelOptions,
    n0_from_ev_um3,
    solve_gap,
    supercurrent,
)

HF = Layer(d=80e-9, rho=92e-8, T_c=0.38, Theta_D=252.0, N0=n0_from_ev_um3(1.965e10), name="Hf")
TIN = Layer(d=13e-9, rho=73e-8, T_c=4.0, Theta_D=750.0, N0=n0_from_ev_um3(3.0e10), name="TiN")
OMEGA = 2 * np.pi * 3.51e9
ONE = UsadelOptions(nodes=6)


def _dynes_g0(T, Delta, omega):
    """Dynes/MB extrapolated linearly to Gamma -> 0 (its floor 1e-8 Delta shifts sigma_1 ~1e-6)."""
    a = complex_conductivity(T, Delta, 1e-8 * Delta, omega, epsrel=1e-13)
    b = complex_conductivity(T, Delta, 2e-8 * Delta, omega, epsrel=1e-13)
    return 2 * a[0] - b[0], 2 * a[1] - b[1]


def _static_extrapolation(cond):
    """Richardson (omega, omega/2, omega/4) of sigma_2 hbar omega/(2 S sigma_n) to omega -> 0."""
    R = cond.static_ratio
    R0 = (4 * R[1] - R[0]) / 3
    R1 = (4 * R[2] - R[1]) / 3
    return (16 * R1 - R0) / 15


@pytest.mark.unit
@pytest.mark.parametrize("T", [0.05, 0.15])
def test_single_bcs_layer_matches_mattis_bardeen(T):
    g = solve_gap(Stack((HF,)), T, options=ONE)
    c = conductivity_profile(g, OMEGA)
    s1, s2 = _dynes_g0(T, g.Delta[0], OMEGA)
    assert np.max(np.abs(c.sigma1[0] / s1 - 1)) < 2e-8
    assert np.max(np.abs(c.sigma2[0] / s2 - 1)) < 1e-8
    assert c.anchors == [(c.spectral.E_g, "edge")]


@pytest.mark.integration
def test_decoupled_bilayer_is_two_bcs_layers():
    """R_B = inf: every TiN node is BCS with Delta_TiN, every Hf node with Delta_Hf."""
    st = Stack((TIN, HF), (np.inf,))
    T = 0.12
    g = solve_gap(st, T)
    c = conductivity_profile(g, OMEGA)
    assert [k for _, k in c.anchors] == ["edge", "edge"]
    for i in (0, 1):
        sl = g.layer_nodes(i)
        s1, s2 = _dynes_g0(T, g.Delta[sl][0], OMEGA)
        assert np.max(np.abs(c.sigma2[0, sl] / s2 - 1)) < 1e-8
        if s1 > 1e-30:
            assert np.max(np.abs(c.sigma1[0, sl] / s1 - 1)) < 1e-7


@pytest.mark.integration
@pytest.mark.parametrize("RB", [0.0, 1e-13, 1e-11])
def test_sigma2_static_limit_equals_matsubara_stiffness_at_every_node(RB):
    """sigma_2 hbar omega/(2 S sigma_n) -> 1 at every node (T = 20 mK, thermal terms ~e^-30).

    The finite-omega part is negative and ~ (hbar omega)^2 (Kramers-Kronig); R_B = 1e-11 has a
    0.5 ueV-wide TiN peak (peak anchors), R_B = 0 a 1/E^2 tail at the interface nodes (far grid).
    """
    g = solve_gap(Stack((TIN, HF), (RB,)), 0.02, options=UsadelOptions(nodes=(40, 56)))
    c = conductivity_profile(g, [OMEGA, OMEGA / 2, OMEGA / 4])
    R00 = _static_extrapolation(c)
    # R_B = 0: the interface nodes converge slowest (1/E^2 tail); 8.6e-7 there
    tol = 1e-6 if RB == 0.0 else 3e-7
    assert np.max(np.abs(R00 - 1)) < tol
    dev = 1 - c.static_ratio
    assert np.all(dev[0] > 0)
    # ~ omega^2; at R_B = 0 the two TiN nodes next to the interface (1/E^2 tail) reach 4.06
    assert np.all(np.abs(dev[0] / dev[1] - 4) < (0.1 if RB == 0.0 else 0.05))


@pytest.mark.unit
def test_pair_breaking_layer_static_limit():
    """alpha > 0 (Usadel pair breaking): the symmetry n(-E) = n*, p(-E) = -p* gives sigma_2 equal to
    the Matsubara stiffness (the even/odd choice of usadel_conductivity is ~25 % off here)."""
    hf = Layer(d=80e-9, rho=92e-8, T_c=0.38, Theta_D=252.0, N0=n0_from_ev_um3(1.965e10),
               alpha=0.09 * HF.delta_bcs0)
    g = solve_gap(Stack((hf,)), 0.03, options=ONE)
    c = conductivity_profile(g, [OMEGA, OMEGA / 2, OMEGA / 4])
    assert c.spectral.folds[0].kind == "fold"
    assert np.max(np.abs(_static_extrapolation(c) - 1)) < 1e-8
    assert 0 < 1 - c.static_ratio[0, 0] < 0.01


@pytest.mark.unit
@pytest.mark.parametrize("x", [2.5, 4.0])
def test_pair_breaking_frequency_against_mb_closed_form(x):
    """hbar omega = x Delta > 2 Delta at k_B T << Delta: sigma_1 = (1 + 1/y) E(k) - (2/y) K(k),
    y = hbar omega/2 Delta, k = (y - 1)/(y + 1) (Mattis & Bardeen)."""
    g = solve_gap(Stack((HF,)), 0.01, options=ONE)
    D = g.Delta[0]
    c = conductivity_profile(g, x * D / HBAR)
    y = x / 2
    m = ((y - 1) / (y + 1)) ** 2
    ref = (1 + 1 / y) * scipy.special.ellipe(m) - (2 / y) * scipy.special.ellipk(m)
    assert abs(c.sigma1[0, 0] / ref - 1) < 1e-8


@pytest.mark.integration
def test_grid_convergence_and_smoothness_in_rb():
    st0 = Stack((TIN, HF), (1e-13,))
    T = 0.05
    g = solve_gap(st0, T)
    a = conductivity_profile(g, OMEGA)
    b = conductivity_profile(g, OMEGA, grid=DEFAULT_GRID.scaled(2.0))
    assert np.max(np.abs(b.sigma2 / a.sigma2 - 1)) < 1e-7
    assert np.max(np.abs(b.sigma1 / a.sigma1 - 1)) < 1e-6

    def obs(RB):
        gg = solve_gap(Stack((TIN, HF), (RB,)), T)
        cc = conductivity_profile(gg, OMEGA, nodes=[0, 79])
        return np.array([cc.sigma2[0, 0], cc.sigma2[0, 79], cc.sigma1[0, 79]])

    f0 = obs(1e-13)
    der = []
    for h in (1e-3, 1e-4, 1e-5):
        der.append((obs(1e-13 * (1 + h)) - obs(1e-13 * (1 - h))) / (2 * h) / f0)
    der = np.array(der)
    # O(h^2) truncation only: no kinks from moving knots
    assert np.all(np.abs(der[1] / der[2] - 1) < 1e-3)
    assert np.all(np.abs(der[0] / der[2] - 1) < 1e-2)


@pytest.mark.integration
@pytest.mark.parametrize("RB", [3e-8, 1e-6])
def test_opaque_interface_tin_peak_resolved(RB):
    """Behind a very opaque barrier the TiN coherence peak is only ~hbar/(4 e^2 N0 d R_B) wide.

    That is the McMillan coupling energy: 88 peV at R_B = 3e-8 and 2.6 peV at 1e-6 Ohm m^2.
    The peak grading resolves it, so sigma_2 at every TiN node still meets the Matsubara
    stiffness to 3e-7.  A grading that
    started at 1e-7 of the segment missed by 6e-5 at 3e-8 and stalled from 1e-7 on.  The
    turn-over of the Hf edge is not resolved at these R_B, and conductivity_profile warns.
    """
    g = solve_gap(Stack((TIN, HF), (RB,)), 0.02, options=UsadelOptions(nodes=(40, 56)))
    with pytest.warns(RuntimeWarning, match="turns over from its BCS-like form"):
        c = conductivity_profile(g, [OMEGA, OMEGA / 2, OMEGA / 4])
    R00 = _static_extrapolation(c)
    assert np.max(np.abs(R00[g.layer == 0] - 1)) < 3e-7


@pytest.mark.unit
def test_unresolved_edge_turnover_warning():
    """The warning starts where the Hf-edge turn-over outgrows the knots next to it.

    At R_B = 1e-9 sigma at the Hf nodes is still accurate to 1e-8, so no warning.  At 1e-8 the
    error is 5e-6 and it must warn.
    """
    for RB, expected in ((1e-9, False), (1e-8, True)):
        g = solve_gap(Stack((TIN, HF), (RB,)), 0.02)
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            conductivity_profile(g, OMEGA, nodes=[0])
        assert any("turns over from its BCS-like form" in str(w.message) for w in rec) is expected


@pytest.mark.unit
def test_scaled_grid_refines_peak_start_not_edge_start():
    """scaled() shrinks peak_first with the knot density, but keeps edge_first: a closer edge
    start adds rounding noise from the ill-conditioned theta near a BCS-like edge."""
    g2 = DEFAULT_GRID.scaled(2.0)
    assert g2.peak_first == DEFAULT_GRID.peak_first / 2
    assert g2.edge_first == DEFAULT_GRID.edge_first
    assert g2.m == 2 * DEFAULT_GRID.m


@pytest.mark.unit
def test_dynes_broadened_layer():
    """Broadened mode (Dynes Gamma > 0) against conductivity.complex_conductivity."""
    hf = Layer(d=80e-9, rho=92e-8, T_c=0.38, Theta_D=252.0, N0=n0_from_ev_um3(1.965e10),
               Gamma=1e-3 * HF.delta_bcs0)
    T = 0.08
    g = solve_gap(Stack((hf,)), T, options=ONE)
    c = conductivity_profile(g, OMEGA)
    assert c.spectral.mode == "broadened"
    s1, s2 = complex_conductivity(T, g.Delta[0], hf.Gamma, OMEGA, epsrel=1e-12)
    assert abs(c.sigma2[0, 0] / s2 - 1) < 3e-8
    assert abs(c.sigma1[0, 0] / s1 - 1) < 1e-7


@pytest.mark.unit
def test_slab_transfer_matrix_uniform_film():
    """Uniform film: M = [[cosh kd, eta sinh kd], [sinh kd/eta, cosh kd]] and the expansions."""
    g = solve_gap(Stack((HF,)), 0.05, options=UsadelOptions(nodes=12))
    c = conductivity_profile(g, OMEGA)
    z = sheet_impedance(c)
    sig = c.sigma(0)[0] + 1j * OMEGA * EPS0  # the slab ODE keeps the displacement current
    k = np.sqrt(1j * OMEGA * MU0 * sig)
    eta = 1j * OMEGA * MU0 / k
    kd = k * HF.d
    M = np.array([[np.cosh(kd), eta * np.sinh(kd)], [np.sinh(kd) / eta, np.cosh(kd)]])
    assert np.max(np.abs(z.M / M - 1)) < 1e-12
    assert abs(z.Z_thin * c.sigma(0)[0] * HF.d - 1) < 1e-13
    x = kd**2
    assert abs(z.Z_shunt / (eta / np.sinh(kd)) - 1) < 1e-12
    assert abs((z.Z_sym / z.Z_thin - 1) / (x / 12) - 1) < 1e-2
    assert abs(z.L_shunt / z.L_thin - 1 + x.real / 6) < 1e-3 * abs(x)


@pytest.mark.integration
def test_bilayer_sheet_impedance_thin_limit_and_internal_inductance():
    """L_thin -> supercurrent L_k as omega -> 0; Z_top - Z_thin = j w mu0 int (Sigma/Sigma_d)^2."""
    st = Stack((TIN, HF), (1e-13,))
    g = solve_gap(st, 0.02, options=UsadelOptions(nodes=(40, 56)))
    c = conductivity_profile(g, [OMEGA, OMEGA / 2, OMEGA / 4])
    Ls = np.array([sheet_impedance(c, k).L_thin for k in range(3)])
    L0 = (16 * (4 * Ls[2] - Ls[1]) / 3 - (4 * Ls[1] - Ls[0]) / 3) / 15
    assert abs(L0 / supercurrent(g).L_k - 1) < 3e-7
    z = sheet_impedance(c, 0, eps_substrate=1e12)  # ~shorted substrate: H'(0) ~ 0 load removed
    sys = g.sys
    sig = c.sigma(0)
    # cumulative conductance at the nodes, layer by layer (Clenshaw-Curtis is not cumulative;
    # integrate the internal-inductance weight on a fine grid of the layer polynomials)
    zz = np.linspace(0, st.thickness, 20001)
    s_z = np.concatenate([g.interpolate(sig, zz[zz <= TIN.d], "below"),
                          g.interpolate(sig, zz[zz > TIN.d], "above")])
    cum = np.concatenate([[0], np.cumsum(0.5 * (s_z[1:] + s_z[:-1]) * np.diff(zz))])
    w_top = np.trapezoid((cum / cum[-1]) ** 2, zz)
    # one-sided impedance from the top with an open substrate (H'(0) = 0):
    M = z.M
    Z_open = M[0, 0] / M[1, 0]
    pred = 1 / np.sum(sys.wz * sig) + 1j * OMEGA * MU0 * w_top
    assert abs((Z_open - pred) / (Z_open - z.Z_thin)) < 0.02
    fr = rf_current_fractions(c)
    assert abs(fr.sum() - 1) < 1e-12
    assert abs(fr[0] / supercurrent(g).layer_fraction[0] - 1) < 1e-2
    assert math.isfinite(z.L_top)
