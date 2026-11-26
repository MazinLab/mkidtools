"""Validation of the multilayer Usadel solver (``mkidtools.models.usadel_multilayer``).

Letters refer to the validation list of ``docs/background/proximity-effect.md``:
(a) decoupled layers = uniform ``usadel.py``; (b) identical transparent layers = one layer;
(c) McMillan thin-layer limit; (d) minigap of a thick normal layer on a rigid superconductor;
(e) Cooper-limit T_c; (f) convergence; (g) smoothness in R_B.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
import scipy.optimize
import scipy.special

from mkidtools.models import usadel as U
from mkidtools.models.usadel_multilayer import (
    E_CHARGE,
    HBAR,
    K_B,
    Layer,
    Stack,
    UsadelOptions,
    _cheb,
    _clencurt,
    _fornberg,
    fixed_gap,
    matsubara_set,
    minigap,
    n0_from_ev_um3,
    solve_gap,
    solve_spectral,
    spectral_grid,
    stack_tc,
    supercurrent,
)

MEV = 1.602176634e-22
# Representative TiN-on-Hf proximity bilayer used as the test stack throughout.
HF = Layer(d=80e-9, rho=92e-8, T_c=0.38, Theta_D=252.0, N0=n0_from_ev_um3(1.965e10), name="Hf")
TIN = Layer(d=13e-9, rho=73e-8, T_c=4.0, Theta_D=750.0, N0=n0_from_ev_um3(3.0e10), name="TiN")
# c in E_g = c hbar D_N / d_N^2 (rigid S, transparent): first-integral value, see
# docs/derivations/usadel_multilayer_d4_mcmillan_minigap.py
C_MINIGAP = 0.780404784402719


def _mcmillan_two_sided(gS: float, gN: float) -> float:
    """Fold of the two-layer McMillan model with rigid Delta_S (units of Delta)."""

    def E_of(pN):
        def G(e):
            pS = pN - np.arcsinh(e * np.cosh(pN) / gN)
            return e * np.cosh(pS) - np.sinh(pS) + gS * np.sinh(pN - pS)

        return scipy.optimize.brentq(G, 1e-300, 1.0, xtol=1e-17, rtol=1e-15)

    r = scipy.optimize.minimize_scalar(lambda p: -E_of(p), bracket=(0.1, 2.0, 8.0), tol=1e-12)
    return E_of(r.x)


# ----------------------------------------------------------------------------------------
# building blocks
# ----------------------------------------------------------------------------------------
@pytest.mark.unit
def test_chebyshev_derivative_and_weights_exact_on_polynomials():
    x, D = _cheb(17)
    p = 3 * x**7 - x**4 + 2 * x - 1
    dp = 21 * x**6 - 4 * x**3 + 2
    assert np.max(np.abs(D @ p - dp)) < 1e-11
    w = _clencurt(17)
    assert abs(w @ x**10 - 2.0 / 11.0) < 1e-14
    c = _fornberg(0.0, np.arange(-6.0, 0.0), 3)
    f = np.exp(np.arange(-6.0, 0.0) * 0.1)
    assert abs(c[1] @ f - 0.1) < 1e-5  # extrapolated one step beyond the stencil


@pytest.mark.unit
@pytest.mark.parametrize("T", [0.005, 0.05, 0.3, 2.0])
def test_matsubara_weights_reproduce_closed_forms(T):
    """w_gap and w_current sum 1/(eps + mu) and Delta^2/(eps^2 + Delta^2) to rounding."""
    cut = np.pi * K_B * 252.0
    ms = matsubara_set(T, [cut, 3 * cut])
    h = 2 * np.pi * K_B * T
    for mu in (0.0, 1e-24, 3e-23, 1e-21):
        exact = math.log((cut + mu) / h) - scipy.special.psi(0.5 + mu / h)
        assert abs(ms.w_gap[0] @ (1.0 / (ms.eps + mu)) / exact - 1) < 1e-12
    for Delta in (1e-24, 1e-23, 1e-22):
        exact = 0.5 * np.pi * Delta * math.tanh(Delta / (2 * K_B * T))
        got = ms.w_current @ (Delta**2 / (ms.eps**2 + Delta**2))
        assert abs(got / exact - 1) < 1e-12


# ----------------------------------------------------------------------------------------
# (a) R_B -> inf: every layer is a uniform usadel.py superconductor
# ----------------------------------------------------------------------------------------
@pytest.mark.unit
def test_decoupled_layers_match_uniform_usadel():
    a1 = 0.03 * TIN.delta_bcs0
    a2 = 0.05 * HF.delta_bcs0
    st = Stack((dataclass_replace(TIN, alpha=a1), dataclass_replace(HF, alpha=a2)), (np.inf,))
    T = 0.05
    g = solve_gap(st, T)
    assert g.converged
    ref = [U.gap_self_consistent(T, 4.0, a1, Theta_D=750.0),
           U.gap_self_consistent(T, 0.38, a2, Theta_D=252.0)]
    for i in (0, 1):
        d = g.Delta[g.layer == i]
        assert np.max(np.abs(d / ref[i] - 1)) < 1e-11
        # Matsubara pair angles at the explicit Matsubara energies
        eps = g.matsubara.eps[:48]
        s_ref = U._matsubara_sin(eps, ref[i], [a1, a2][i])
        assert np.max(np.abs(np.sin(g.theta[:48, g.layer == i]) - s_ref[:, None])) < 1e-11
    assert abs(g.T_c / U.suppressed_tc(4.0, a1, Theta_D=750.0) - 1) < 1e-9
    Eg, folds = minigap(g, return_folds=True)
    gaps = [U.spectral_gap(ref[i], [a1, a2][i]) for i in (0, 1)]
    for i in (0, 1):
        assert abs(folds[i].E_g / gaps[i] - 1) < 1e-11
    assert Eg == min(f.E_g for f in folds)
    E = np.linspace(0.0, 4 * ref[0], 400)
    sp = solve_spectral(g, E)
    for i in (0, 1):
        dos_ref = U.usadel_dos(E, ref[i], [a1, a2][i])
        assert np.max(np.abs(sp.dos[:, g.layer == i] - dos_ref[:, None])) < 1e-9


def dataclass_replace(layer, **kw):
    import dataclasses

    return dataclasses.replace(layer, **kw)


@pytest.mark.unit
def test_large_finite_rb_converges_to_decoupled():
    g_inf = solve_gap(Stack((TIN, HF), (np.inf,)), 0.05)
    errs = []
    for RB in (1e-9, 1e-8):
        g = solve_gap(Stack((TIN, HF), (RB,)), 0.05)
        errs.append(np.max(np.abs(g.Delta / g_inf.Delta - 1)))
    assert errs[1] < 1e-4
    assert 8.0 < errs[0] / errs[1] < 12.0  # error ~ 1/R_B


# ----------------------------------------------------------------------------------------
# (b) identical layers, transparent interface = one layer
# ----------------------------------------------------------------------------------------
@pytest.mark.unit
def test_identical_transparent_layers_are_one_layer():
    a = 0.04 * HF.delta_bcs0
    hfa = dataclass_replace(HF, alpha=a)
    split = Stack((dataclass_replace(hfa, d=30e-9), dataclass_replace(hfa, d=50e-9)), (0.0,))
    T = 0.1
    g = solve_gap(split, T)
    ref = U.gap_self_consistent(T, 0.38, a, Theta_D=252.0)
    assert np.max(np.abs(g.Delta / ref - 1)) < 1e-11
    assert abs(g.T_c / U.suppressed_tc(0.38, a, Theta_D=252.0) - 1) < 1e-9
    assert abs(minigap(g) / U.spectral_gap(ref, a) - 1) < 1e-10
    one = solve_gap(Stack((hfa,)), T)
    assert abs(supercurrent(g).J_over_Q / supercurrent(one).J_over_Q - 1) < 1e-11


# ----------------------------------------------------------------------------------------
# (c) McMillan thin-layer limit
# ----------------------------------------------------------------------------------------
@pytest.mark.unit
@pytest.mark.parametrize("gamma_N", [0.02, 0.15])
def test_mcmillan_thin_layer_limit(gamma_N):
    """Thin N on a thin rigid S behind a resistive barrier: the two-sided McMillan model.

    Gamma_i = hbar/(4 e^2 N0_i d_i R_B) with single-spin N0 (= hbar D_i/(2 d_i R_B sigma_i)).
    At fixed Gamma_N the McMillan small parameters rho_N d_N/R_B and d_N^2 E_g/(hbar D_N)
    both scale as d_N^2, so the solver's error must fall 4x when d_N halves.
    """
    Delta = 0.2 * MEV
    rhoN, DN = 1e-7, 1e-3
    errs = []
    for dN in (2e-9, 1e-9):
        RB = HBAR * DN * rhoN / (2 * dN * gamma_N * Delta)
        S = Layer(d=5e-9, rho=1e-10, T_c=0.0, D=1e-2)
        N = Layer(d=dN, rho=rhoN, T_c=0.0, D=DN)
        g = fixed_gap(Stack((S, N), (RB,)), 0.01, [Delta, 0.0], options=UsadelOptions(nodes=12))
        GN = HBAR / (4 * E_CHARGE**2 * N.n0 * dN * RB)
        GS = HBAR / (4 * E_CHARGE**2 * S.n0 * S.d * RB)
        assert abs(GN / (gamma_N * Delta) - 1) < 1e-12
        ref = _mcmillan_two_sided(GS / Delta, GN / Delta) * Delta
        errs.append(abs(minigap(g) / ref - 1))
        small = rhoN * dN / RB
    # ~d^1.6 rather than d^2: the fold's psi_N grows as Gamma_S/Gamma_N ~ d_N falls
    assert errs[1] < 15 * small
    assert errs[1] < 0.4 * errs[0]


@pytest.mark.unit
def test_mcmillan_one_sided_formula():
    """Gamma_S -> 0 and rho_N d_N/R_B -> 0: E_g (sqrt(Delta^2 - E_g^2) + Gamma_N) = Gamma_N Delta.

    Here Gamma_S/Gamma_N = 5e-5 and rho_N d_N/R_B = 1e-5.
    """
    Delta = 0.2 * MEV
    S = Layer(d=20e-9, rho=1e-11, T_c=0.0, D=1e-2)
    N = Layer(d=1e-9, rho=1e-7, T_c=0.0, D=1e-3)
    RB = 1e-11
    g = fixed_gap(Stack((S, N), (RB,)), 0.01, [Delta, 0.0], options=UsadelOptions(nodes=12))
    gN = HBAR / (4 * E_CHARGE**2 * N.n0 * N.d * RB) / Delta
    e = scipy.optimize.brentq(lambda x: x * (math.sqrt(1 - x * x) + gN) - gN, 0.0, 1 - 1e-12,
                              xtol=1e-16, rtol=1e-15)
    assert abs(minigap(g) / (e * Delta) - 1) < 6e-4


# ----------------------------------------------------------------------------------------
# (d) thick transparent normal layer on a rigid superconductor
# ----------------------------------------------------------------------------------------
@pytest.mark.unit
def test_minigap_thick_normal_layer_on_rigid_superconductor():
    dN, DN = 200e-9, 1e-3
    ETh = HBAR * DN / dN**2
    vals = []
    ratios = (3e-3, 1e-3)
    for r in ratios:
        S = Layer(d=2e-6, rho=1e-11, T_c=0.0, D=1e-2)
        N = Layer(d=dN, rho=1e-7, T_c=0.0, D=DN)
        g = fixed_gap(Stack((S, N), (0.0,)), 0.01, [ETh / r, 0.0])
        vals.append(minigap(g) / ETh)
    # E_g/E_Th = c (1 - k E_Th/Delta): linear extrapolation to the rigid, E_Th << Delta limit
    slope = (vals[1] - vals[0]) / (ratios[1] - ratios[0])
    c = vals[1] - slope * ratios[1]
    assert abs(c - C_MINIGAP) < 2e-5
    assert abs(c - 3.122 / 4) < 2e-4  # Zhou et al. (1998): 3.122 hbar D/L^2, L = 2 d_N


# ----------------------------------------------------------------------------------------
# (e) Cooper limit
# ----------------------------------------------------------------------------------------
@pytest.mark.unit
def test_cooper_limit_tc():
    """Thin transparent layers: T_c from the N0 d weighted coupling.

    The Cooper limit needs hbar D/d^2 >> k_B Theta_D (the layers must stay coupled up to
    the Debye cutoff), so D is set artificially large; the deviation falls ~1/D.
    """
    errs = []
    for D in (3e-2, 3e-1):
        l1 = Layer(d=1.0e-9, rho=73e-8, T_c=4.0, Theta_D=750.0, D=D)
        l2 = Layer(d=1.5e-9, rho=92e-8, T_c=0.38, Theta_D=252.0, D=D)
        st = Stack((l1, l2), (0.0,))
        # BCS coupling for a cutoff at k_B Theta_D: 1/lambda = ln(2 e^gamma Theta_D/(pi T_c))
        lam = [1.0 / math.log(2 * math.exp(np.euler_gamma) * lay.Theta_D / (math.pi * lay.T_c))
               for lay in (l1, l2)]
        w = np.array([l1.n0 * l1.d, l2.n0 * l2.d])
        w /= w.sum()
        lnc = [math.log(2 * math.exp(np.euler_gamma) * lay.Theta_D / math.pi) for lay in (l1, l2)]
        lnTc = (sum(w[i] * lam[i] * lnc[i] for i in (0, 1)) - 1.0) / sum(w * lam)
        Tc = stack_tc(st, options=UsadelOptions(nodes=12))
        errs.append(abs(Tc / math.exp(lnTc) - 1))
    assert errs[1] < 1e-4
    assert 5 < errs[0] / errs[1] < 20
    g = solve_gap(st, 0.3 * Tc, options=UsadelOptions(nodes=12))
    s0 = np.sin(g.theta[0])  # the pair angle is uniform through the stack
    assert np.max(s0) / np.min(s0) - 1 < 1e-3


# ----------------------------------------------------------------------------------------
# supercurrent, depairing, symmetry
# ----------------------------------------------------------------------------------------
@pytest.mark.unit
@pytest.mark.parametrize("T", [0.02, 0.2, 0.33])
def test_london_limit_kinetic_inductance(T):
    g = solve_gap(Stack((HF,)), T)
    D = g.Delta[0]
    Rsq = HF.rho / HF.d
    Lk = HBAR * Rsq / (np.pi * D * math.tanh(D / (2 * K_B * T)))
    sc = supercurrent(g)
    assert abs(sc.L_k / Lk - 1) < 1e-12
    assert abs(sc.layer_fraction[0] - 1) < 1e-14


@pytest.mark.unit
def test_supercurrent_depairing_matches_abrikosov_gorkov():
    """Uniform layer at finite Q: T_c(Q) is AG with alpha = hbar D Q^2/2."""
    Q = 2.0e6
    Gd = 0.5 * HBAR * HF.diffusion * Q**2
    Tc = stack_tc(Stack((HF,)), Q)
    assert abs(Tc / U.suppressed_tc(0.38, Gd, Theta_D=252.0) - 1) < 1e-9
    g = solve_gap(Stack((HF,)), 0.05, Q)
    assert abs(g.Delta[0] / U.gap_self_consistent(0.05, 0.38, Gd, Theta_D=252.0) - 1) < 1e-11


@pytest.mark.unit
def test_negative_energy_symmetry_and_retardation():
    """The retarded solution at E > 0 conjugated solves the equation at -E; DOS >= 0 -> 1."""
    g = solve_gap(Stack((TIN, HF), (1e-15,)), 0.05)
    sp = solve_spectral(g, np.array([0.5, 1.0, 1.5, 3.0, 10.0]) * g.Delta.max())
    sys = g.sys
    Dt = g.Delta / sys.E_ref
    at = sys.a_t(0.0)
    for k, E in enumerate(sp.E):
        th = -1j * np.log(sp.cos_theta[k] + 1j * sp.sin_theta[k])
        kz = np.full(sys.Nz, 1j * E / sys.E_ref)
        assert np.max(np.abs(sys.residual(th[None], kz[None], Dt, at))) < 1e-9
        assert np.max(np.abs(sys.residual(np.conj(th)[None], -kz[None], Dt, at))) < 1e-9
    assert np.all(sp.dos >= -1e-12)
    assert np.max(np.abs(sp.dos[-1] - 1)) < 0.02


# ----------------------------------------------------------------------------------------
# T_c and Delta near T_c
# ----------------------------------------------------------------------------------------
@pytest.mark.unit
def test_tc_and_gl_scaling_near_tc():
    st = Stack((TIN, HF), (1e-14,))
    Tc = stack_tc(st)
    d1 = solve_gap(st, Tc * (1 - 1e-3)).Delta
    d2 = solve_gap(st, Tc * (1 - 4e-3)).Delta
    ratio = np.max(d2) / np.max(d1)
    assert abs(ratio - 2.0) < 0.01  # Delta ~ (1 - T/T_c)^1/2
    assert np.max(solve_gap(st, Tc * (1 + 1e-6)).Delta) == 0.0


def _quadrature_gap_matrix(g, T):
    """Linearised gap map from the explicit + Euler-Maclaurin + quadrature Matsubara set."""
    sys = g.sys
    ms = matsubara_set(T, [K_B * lay.Theta_D for lay in g.stack.layers])
    k = np.broadcast_to(-(ms.eps / sys.E_ref)[:, None], (ms.eps.size, sys.Nz))
    J = sys.jacobian(np.zeros((ms.eps.size, sys.Nz)), k, 0 * g.Delta, sys.a_t(0.0))
    Jinv = np.linalg.inv(J)
    W = ms.w_gap[sys.layer].T / sys.E_ref
    M = -g.lam[sys.layer][:, None] * np.einsum("fz,fzj->zj", W, Jinv)
    return M[np.ix_(sys.ii, sys.ii)]


@pytest.mark.unit
def test_tc_eigen_matches_quadrature_kernel():
    """Closed-form (eigen) Matsubara sum vs the explicit + Euler-Maclaurin + quadrature set."""
    st = Stack((TIN, HF), (1e-15,))
    Tc = stack_tc(st)
    g = solve_gap(st, 0.5 * Tc)
    w = np.linalg.eigvals(_quadrature_gap_matrix(g, Tc))
    assert abs(np.max(w.real) - 1.0) < 1e-11
    # and the nonlinear solver's Delta vanishes there: Delta ~ (1 - T/T_c)^1/2
    assert np.max(solve_gap(st, Tc * (1 - 1e-8)).Delta) < 1e-3 * TIN.delta_bcs0


# ----------------------------------------------------------------------------------------
# cutoff-free option
# ----------------------------------------------------------------------------------------
@pytest.mark.unit
def test_cutoff_free_form_converges_to_weak_coupling_for_decoupled_layers():
    a = 0.03 * HF.delta_bcs0
    hfa = dataclass_replace(HF, alpha=a)
    ref = U.gap_self_consistent(0.05, 0.38, a, Theta_D=np.inf)
    errs = []
    for ec in (1e-20, 1e-19):
        o = UsadelOptions(gap_form="cutoff_free", eps_c=ec, n_panels=14)
        errs.append(abs(solve_gap(Stack((hfa,)), 0.05, options=o).Delta[0] / ref - 1))
    assert errs[1] < 1e-5 and 8 < errs[0] / errs[1] < 12  # alpha/eps_c tail


# ----------------------------------------------------------------------------------------
# (f) convergence
# ----------------------------------------------------------------------------------------
@pytest.mark.integration
@pytest.mark.parametrize("RB", [0.0, 1e-14])
def test_convergence_in_nodes(RB):
    st = Stack((TIN, HF), (RB,))
    out = []
    for n in ((24, 32), (40, 40), (56, 72)):
        g = solve_gap(st, 0.02, options=UsadelOptions(nodes=n))
        out.append(np.array([g.Delta[0], g.Delta[-1], minigap(g), supercurrent(g).J_over_Q,
                             g.T_c]))
    e1 = np.max(np.abs(out[0] / out[2] - 1))
    e2 = np.max(np.abs(out[1] / out[2] - 1))
    assert e2 < 3e-8 and e2 < e1


@pytest.mark.integration
def test_convergence_in_matsubara_controls():
    st = Stack((TIN, HF), (1e-15,))
    base = solve_gap(st, 0.3)
    fine = solve_gap(st, 0.3, options=UsadelOptions(n_explicit=96, n_panels=16, panel_order=10,
                                                    tail_order=16))
    # default vs refined Matsubara quadrature: agreement to ~1e-11 (1.4e-11 for J/Q with the
    # k_B Theta_D cutoff, whose quadrature tail starts closer to the gap scale)
    assert np.max(np.abs(base.Delta / fine.Delta - 1)) < 3e-11
    assert abs(supercurrent(base).J_over_Q / supercurrent(fine).J_over_Q - 1) < 3e-11


@pytest.mark.integration
def test_brute_force_matsubara_sum():
    """Pair sums P(z) of the bilayer against every Matsubara term solved explicitly.

    ``P = lim_M [h sum_{n<M} s_n - int_cut^{Mh} s]``: brute force to ``N h`` (beyond both
    cutoffs), plus ``int_cut^{Nh}`` by Gauss-Legendre and the h^2/24 s'(Nh) end term.
    """
    from mkidtools.models.usadel_multilayer import _theta_newton

    st = Stack((TIN, HF), (1e-15,))
    T = 0.25
    g = solve_gap(st, T)
    sys = g.sys
    Dt, at = g.Delta / sys.E_ref, sys.a_t(0.0)
    h = 2 * np.pi * K_B * T
    N = 6000

    def theta_at(eps):
        k = np.broadcast_to(-(eps / sys.E_ref)[:, None], (eps.size, sys.Nz))
        th0 = np.arctan2(np.broadcast_to(Dt, k.shape), -k)
        return _theta_newton(sys, k, Dt, at, th0, 1e-14, 30)[0]

    eps_n = h * (np.arange(N) + 0.5)
    s_n = np.concatenate([np.sin(theta_at(e)) for e in np.array_split(eps_n, 12)])
    S = h * s_n.sum(axis=0)
    ds = (s_n[-1] - s_n[-2]) / h  # s'(N h - h) ~ s'(N h)
    P_ref = np.empty(sys.Nz)
    xg, wg = np.polynomial.legendre.leggauss(40)
    for i, lay in enumerate(st.layers):
        cut = K_B * lay.Theta_D
        u = 0.5 * (math.log(N * h) - math.log(cut)) * xg + 0.5 * (math.log(N * h) + math.log(cut))
        e = np.exp(u)
        tail = (0.5 * (math.log(N * h) - math.log(cut)) * wg * e) @ np.sin(theta_at(e))
        sel = sys.layer == i
        P_ref[sel] = (S - tail + h * h / 24 * ds)[sel]
    P = np.einsum("fz,fz->z", g.matsubara.w_gap[sys.layer].T, np.sin(g.theta))
    assert np.max(np.abs(P / P_ref - 1)) < 1e-10


@pytest.mark.integration
def test_real_axis_current_matches_matsubara():
    """int_0^inf tanh(E/2kT) Im sin^2 theta^R dE = h_T sum_n sin^2 theta_n at every node."""
    from scipy.integrate import simpson

    st = Stack((TIN, HF), (1e-15,))
    T = 0.05
    g = solve_gap(st, T)
    acc = g.matsubara.w_current @ np.sin(g.theta) ** 2
    Dmax = g.Delta.max()
    E = spectral_grid(minigap(g), Dmax, n_sub=20, n_dense=3000, n_sparse=600, max_factor=40)
    E = np.concatenate([E, np.geomspace(40 * Dmax, 4000 * Dmax, 800)[1:]])
    sp = solve_spectral(g, E)
    f = np.tanh(E / (2 * K_B * T))[:, None] * np.imag(sp.sin_theta**2)
    real_axis = simpson(f, x=E, axis=0)
    assert abs(real_axis[0] / acc[0] - 1) < 1e-6
    assert np.max(np.abs(real_axis / acc - 1)) < 1e-4


@pytest.mark.integration
def test_broadened_mode_converges_to_hard_gap():
    st = Stack((TIN, HF), (1e-15,))
    g = solve_gap(st, 0.05)
    E = np.linspace(1.2, 3.0, 25) * minigap(g)
    hard = solve_spectral(g, E)
    errs = []
    for eta in (1e-3 * MEV * 1e-3, 1e-4 * MEV * 1e-3):  # 1e-3, 1e-4 ueV
        soft = solve_spectral(g, E, eta=eta)
        errs.append(np.max(np.abs(soft.cos_theta - hard.cos_theta)))
    assert errs[1] < 2e-3 and errs[1] < errs[0]


# ----------------------------------------------------------------------------------------
# (g) smoothness in R_B
# ----------------------------------------------------------------------------------------
@pytest.mark.integration
def test_smooth_in_boundary_resistance():
    RB0 = 1e-14

    def obs(RB):
        g = solve_gap(Stack((TIN, HF), (RB,)), 0.02)
        return np.array([minigap(g), supercurrent(g).J_over_Q])

    steps = (1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8)
    f0 = obs(RB0)
    der = np.array([(obs(RB0 * (1 + h)) - obs(RB0 * (1 - h))) / (2 * h) for h in steps])
    ref = der[2]
    slope = np.abs(ref / f0)  # |d ln f / d ln R_B|
    for k, h in enumerate(steps):
        rel = np.abs(der[k] / ref - 1)
        # O(h^2) truncation + rounding noise ~1e-12 relative in f, nothing else (no kinks)
        bound = 2e-3 * (h / 1e-3) ** 2 + 2e-12 / (h * slope) + 1e-8
        assert np.all(rel < bound), (h, rel, bound)


@pytest.mark.unit
def test_degenerate_bcs_edge_and_interpolation():
    """A uniform alpha = 0 layer has a log (not square-root) edge: E_g = Delta to rounding."""
    g = solve_gap(Stack((HF,)), 0.05)
    Eg, folds = minigap(g, return_folds=True)
    assert folds[0].kind == "degenerate"
    assert abs(Eg / g.Delta[0] - 1) < 1e-12
    # layer polynomials reproduce node values and interpolate smoothly
    st = Stack((TIN, HF), (1e-14,))
    g2 = solve_gap(st, 0.05)
    assert np.allclose(g2.Delta_at(g2.z[:40], "below"), g2.Delta[:40], rtol=1e-13, atol=0)
    assert abs(g2.Delta_at([TIN.d], "above")[0] - g2.Delta[40]) < 1e-12 * g2.Delta[40]
    zz = np.linspace(TIN.d, st.thickness, 7)
    assert np.all(np.diff(g2.Delta_at(zz, "above")) < 0)  # decays into the Hf


@pytest.mark.unit
def test_clem_kogan_nonlinear_kinetic_inductance():
    """Uniform dirty film at T -> 0: depairing current and L_k(J) (Clem & Kogan, PRB 86, 174521).

    j_dep = 1.491 e N0 Delta_0^{3/2} (D/hbar)^{1/2} (Kupriyanov-Lukichev; N0 single-spin);
    differential (slow, Delta follows) L/L0 - 1 = 0.409 (J/J_dep)^2; secant (fast, n_s frozen)
    0.136 (J/J_dep)^2.
    """
    st = Stack((HF,))
    T = 0.005
    o = UsadelOptions(nodes=6)
    g0 = solve_gap(st, T, options=o)
    D0 = g0.Delta[0]
    Qs = math.sqrt(D0 / (HBAR * HF.diffusion))

    def J(Q):
        return supercurrent(solve_gap(st, T, Q, options=o)).J

    r = scipy.optimize.minimize_scalar(lambda q: -J(q * Qs), bounds=(0.4, 1.0), method="bounded",
                                       options=dict(xatol=1e-8))
    Jdep = -r.fun
    jc = Jdep / HF.d / (E_CHARGE * HF.n0 * D0**1.5 * math.sqrt(HF.diffusion / HBAR))
    assert abs(jc - 1.491) < 2e-3
    L0 = HBAR / (2 * E_CHARGE) / supercurrent(g0).J_over_Q
    cd, cs, js = [], [], []
    for frac in (0.03, 0.06):
        Q = frac * r.x * Qs
        h = 1e-4 * Q
        dJ = (J(Q + h) - J(Q - h)) / (2 * h)
        j = J(Q) / Jdep
        cd.append((HBAR / (2 * E_CHARGE) / dJ / L0 - 1) / j**2)
        cs.append((HBAR / (2 * E_CHARGE) * Q / J(Q) / L0 - 1) / j**2)
        js.append(j)
    # C(j) = C0 + c1 j^2: two-point extrapolation
    w = js[0] ** 2 / (js[1] ** 2 - js[0] ** 2)
    assert abs(cd[0] - w * (cd[1] - cd[0]) - 0.409) < 1e-3
    assert abs(cs[0] - w * (cs[1] - cs[0]) - 0.136) < 1e-3


# ----------------------------------------------------------------------------------------
# Regression tests for solver failure modes: wrong Newton branch, silent non-convergence,
# loss of a weakly coupled gap near T_c, N(0) in gapless layers, weak-coupling continuation
# ----------------------------------------------------------------------------------------
def _qs_hf():
    g0 = solve_gap(Stack((HF,)), 0.02)
    return math.sqrt(g0.Delta[0] / (HBAR * HF.diffusion))


def _on_branch(g):
    return (np.min(np.sin(g.theta)) >= 0 and np.min(np.cos(g.theta)) >= 0
            and np.min(g.Delta) >= 0)


@pytest.mark.integration
def test_finite_q_branch_independent_of_start():
    """J(Q) is the same from a cold start (Q-continuation) and from the previous Q.

    TiN-on-Hf, R_B = 1e-12, 20 mK, through the regime where the Hf is gapless (Q > Q_s).  An
    unguarded Newton can land on unphysical roots here, with sin(theta) ~ -0.96 and
    Delta_Hf < 0 (J 5-13 % off).
    """
    st = Stack((TIN, HF), (1e-12,))
    Qs = _qs_hf()
    prev = solve_gap(st, 0.02, 1.0 * Qs)
    for q in (1.1, 1.5, 1.7, 2.0):
        cold = solve_gap(st, 0.02, q * Qs)
        warm = solve_gap(st, 0.02, q * Qs, Delta_init=prev.Delta, theta_init=prev.theta)
        assert cold.converged and warm.converged
        assert _on_branch(cold) and _on_branch(warm)
        Jc, Jw = supercurrent(cold).J, supercurrent(warm).J
        assert abs(Jw / Jc - 1) < 1e-10, (q, Jc, Jw)
        prev = warm


@pytest.mark.integration
@pytest.mark.parametrize("a_over_d0, RB", [(1.5, 1e-14), (3.0, 1e-12)])
def test_gapless_pair_breaking_layer_is_physical(a_over_d0, RB):
    """At Q = 0, a strongly pair-broken (gapless) Hf layer stays on the physical branch."""
    hf = dataclasses_replace(HF, alpha=a_over_d0 * HF.delta_bcs0)
    g = solve_gap(Stack((TIN, hf), (RB,)), 0.02)
    assert g.converged and _on_branch(g)
    Eg, folds = minigap(g, return_folds=True)
    assert Eg == 0.0 and folds[0].kind == "gapless"


@pytest.mark.unit
def test_unconverged_solution_is_not_silent():
    """Non-convergence raises by default, warns on request, and is refused downstream."""
    st = Stack((TIN, HF), (1e-14,))
    o = UsadelOptions(max_iter=1)
    with pytest.raises(RuntimeError, match="did not converge"):
        solve_gap(st, 0.02, options=o)
    with pytest.warns(RuntimeWarning, match="did not converge"):
        g = solve_gap(st, 0.02, options=o, on_fail="warn")
    assert not g.converged
    with pytest.raises(ValueError, match="did not converge"):
        supercurrent(g)
    with pytest.raises(ValueError, match="did not converge"):
        minigap(g)


@pytest.mark.unit
@pytest.mark.parametrize("x", [1e-6, 1e-9])
def test_converges_very_close_to_tc(x):
    """Within 1e-6 and 1e-9 of T_c, Newton stops at the rounding floor and says so."""
    st = Stack((TIN, HF), (1e-14,))
    Tc = stack_tc(st)
    g = solve_gap(st, Tc * (1 - x))
    ref = solve_gap(st, Tc * (1 - 1e-4))
    assert g.converged
    # Delta ~ (1 - T/T_c)^{1/2}; the attainable relative accuracy is ~1e-16 x^{-3/2}
    ratio = np.max(g.Delta) / np.max(ref.Delta) / math.sqrt(x / 1e-4)
    assert abs(ratio - 1) < 1e-3 + 1e-15 * x**-1.5
    assert g.precision < 1e-15 * x**-1.5 + 1e-6


@pytest.mark.unit
def test_weakly_coupled_second_superconductor_near_tc():
    """Near the stack T_c, a weakly coupled second superconductor keeps its own gap."""
    A = Layer(d=50e-9, rho=1e-6, T_c=1.0, Theta_D=300, N0=n0_from_ev_um3(2e10))
    B = Layer(d=50e-9, rho=1e-6, T_c=0.9, Theta_D=300, N0=n0_from_ev_um3(2e10))
    T = 0.85
    bulk_B = U.gap_self_consistent(T, 0.9, 0.0, Theta_D=300)
    for RB in (1e-9, 1e-12):
        st = Stack((A, B), (RB,))
        with warnings.catch_warnings():
            # at 1e-9 the "B normal" stationary point also exists; the lower free energy wins
            warnings.filterwarnings("ignore", "solve_gap: two starts", RuntimeWarning)
            g = solve_gap(st, T)
        init = np.where(g.layer == 0, U.gap_self_consistent(T, 1.0, 0.0, Theta_D=300), bulk_B)
        g2 = solve_gap(st, T, Delta_init=init)
        assert np.max(np.abs(g.Delta - g2.Delta)) < 1e-9 * np.max(g.Delta)
        assert g.Delta[-1] > 0.99 * bulk_B


@pytest.mark.unit
def test_free_energy_bcs_and_stationarity():
    """free_energy: uniform BCS film = -N0 d [Delta^2/2 - (pi^2/3)(k_B T)^2] at k_B T << Delta,
    and stationary in Delta (odd part of Omega(Delta(1 +- d)) ~ d^3)."""
    from mkidtools.models.usadel_multilayer import free_energy

    st = Stack((HF,))
    o = UsadelOptions(nodes=6)
    T = 0.005
    g = solve_gap(st, T, options=o)
    D = g.Delta[0]
    ref = -HF.n0 * HF.d * (D**2 / 2 - math.pi**2 / 3 * (K_B * T) ** 2)
    # weak coupling holds up to O((Delta/eps_D)^2 ln) ~ 1e-6
    assert abs(free_energy(g) / ref - 1) < 2e-6
    F0 = free_energy(g)
    odd = []
    for dl in (1e-2, 1e-3):
        Fp = free_energy(fixed_gap(st, T, [D * (1 + dl)], options=o))
        Fm = free_energy(fixed_gap(st, T, [D * (1 - dl)], options=o))
        odd.append((Fp - Fm) / abs(F0))
        assert Fp > F0 and Fm > F0
    assert abs(odd[1] / odd[0]) < 2e-3  # ~ dl^3, i.e. no first-order term


@pytest.mark.integration
def test_gapless_dos_at_zero_energy():
    """In a gapless part, N(E = 0) is the limit E -> 0+, not the forced fold value 0."""
    hf = dataclasses_replace(HF, alpha=1.5 * HF.delta_bcs0)
    g = solve_gap(Stack((TIN, hf), (1e-14,)), 0.02)
    E = np.array([0.0, 1e-6, 1e-3]) * 1e-3 * MEV  # 0, 1e-6, 1e-3 ueV
    sp = solve_spectral(g, E)
    n0 = sp.dos[0]
    assert np.all(n0 > 0.0) and n0[-1] > 0.9  # finite everywhere, ~0.93 at the Hf surface
    assert np.max(np.abs(sp.dos[1] - n0)) < 1e-6
    # depairing-induced gaplessness (TiN-on-Hf, R_B = 1e-12, Q = 1.5 Q_s): N(0) at the Hf surface
    g2 = solve_gap(Stack((TIN, HF), (1e-12,)), 0.02, 1.5 * _qs_hf())
    sp2 = solve_spectral(g2, E)
    assert 0.9 < sp2.dos[0, -1] < 1.0
    assert abs(sp2.dos[0, -1] - sp2.dos[1, -1]) < 1e-6


@pytest.mark.unit
def test_fold_fallback_accepts_jittering_thin_layer_fold(monkeypatch):
    """Thin, stiff N layer (the one-sided McMillan case) at the rounding floor of its fold.

    The 1 nm layer's collocation rows are huge cancelling terms, so after the quadratic phase
    the backward error sits at ~eps while E_g jitters by ~1e-10 relative.  The fixed step
    test accepted that only when a noise step happened to land in its stall window, which
    depends on the BLAS (Accelerate lost, OpenBLAS won).  This disables the stall branch for
    the refinement (tol <= 1e-13; minigap makes no other such call), so the backward-error
    fallback alone must return the same E_g, on any BLAS.
    """
    import mkidtools.models.usadel_multilayer as M

    Delta = 0.2 * MEV
    S = Layer(d=20e-9, rho=1e-11, T_c=0.0, D=1e-2)
    N = Layer(d=1e-9, rho=1e-7, T_c=0.0, D=1e-3)
    g = fixed_gap(Stack((S, N), (1e-11,)), 0.01, [Delta, 0.0], options=UsadelOptions(nodes=12))
    ref = minigap(g)
    real = M._converged

    def no_stall(dn, dprev, scale, tol):
        return dn < tol * scale if tol <= 1e-13 else real(dn, dprev, scale, tol)

    monkeypatch.setattr(M, "_converged", no_stall)
    assert abs(minigap(g) / ref - 1) < 1e-8


@pytest.mark.integration
# 1e-9: well-conditioned fold; 1e-5, 3e-5: ill-conditioned folds (psi_max ~ 14); 1e-3: the
# sub-gap branch crosses psi = 15 first and is treated as a degenerate (BCS-like) edge
@pytest.mark.parametrize("RB", [1e-9, 1e-5, 3e-5, 1e-3])
def test_weak_coupling_spectral_does_not_crash(RB):
    """At weak coupling the TiN edge is a near-singular peak; the continuation detours
    through the upper half plane instead of stalling, and E_g tends to the bare Hf gap."""
    st = Stack((TIN, HF), (RB,))
    g = solve_gap(st, 0.02)
    sp = solve_spectral(g)
    Eg_hf = minigap(solve_gap(Stack((HF,)), 0.02))
    assert abs(sp.E_g / Eg_hf - 1) < 1e-3
    assert np.all(np.isfinite(sp.cos_theta)) and np.min(sp.dos) > -1e-9


@pytest.mark.unit
@pytest.mark.parametrize("T", [0.02, 0.021])
def test_weak_coupling_fold_is_rounding_limited(T):
    """Weakly coupled TiN/Hf: the minigap fold is found although it is ill-conditioned.

    The fold sits at large psi (the Hf layer close to its own BCS edge), where the fold
    system's condition number grows like exp(2 max psi), roughly R_B^{4/3}, and Newton stalls
    on a rounding floor above any fixed step tolerance.  Across that window the returned point
    must still be a regular fold (c2 < 0) whose residual is at the rounding level of its own
    evaluation, and the minigap shift above the bare Hf gap must be first order in the
    tunnelling rate, ~1/R_B.
    """
    from mkidtools.models.usadel_multilayer import _fold_backward_error, _parts

    Eg_hf = minigap(solve_gap(Stack((HF,)), T))
    RBs = np.logspace(-6.5, -4.5, 6)  # max psi at the fold 11.7 ... 14.5, below the psi = 15 cut
    Egs = []
    for RB in RBs:
        g = solve_gap(Stack((TIN, HF), (RB,)), T)
        Eg, (fold,) = minigap(g, return_folds=True)
        assert fold.kind == "fold" and fold.c2 < 0
        _, sub, Dt, at, _ = _parts(g)[0]
        Y = np.concatenate([fold.psi, fold.v, [Eg / g.sys.E_ref]])
        lvec = fold.v / (fold.v @ fold.v)
        assert _fold_backward_error(sub, Y, Dt, at, lvec) <= sub.n * np.finfo(float).eps
        Egs.append(Eg)
    Egs = np.array(Egs)
    assert np.all(np.diff(Egs) < 0)  # weaker coupling, smaller proximity shift
    shift_times_RB = (Egs / Eg_hf - 1) * RBs
    assert np.max(np.abs(shift_times_RB / shift_times_RB[-1] - 1)) < 1e-2


def dataclasses_replace(layer, **kw):
    import dataclasses

    return dataclasses.replace(layer, **kw)


@pytest.mark.unit
def test_depairing_coefficient_convention_free():
    """-d ln T_c/dQ^2 (Q -> 0) is the dirty-GL xi(0)^2 = pi hbar D/(8 k_B T_c).

    Independent of how Gamma_dep is written: AG gives ln(T_c0/T_c) = (pi/4) Gamma/k_B T_c at
    small Gamma, and Gamma = hbar D Q^2/2 for the pair-phase gradient Q.  The smooth Debye cutoff
    eps_D = k_B Theta_D adds -Gamma/eps_D, i.e. a factor 1 - 4 T_c/(pi Theta_D) (2e-3 for Hf).
    """
    st = Stack((HF,))
    o = UsadelOptions(nodes=6)
    Tc0 = stack_tc(st, options=o)
    xi2 = math.pi * HBAR * HF.diffusion / (8 * K_B * Tc0)
    slopes = []
    for q2 in (1e-4 / xi2, 2e-4 / xi2):
        Tc = stack_tc(st, math.sqrt(q2), options=o)
        slopes.append(-math.log(Tc / Tc0) / q2)
    s0 = 2 * slopes[0] - slopes[1]  # linear extrapolation in Q^2
    cutoff = 1 - 4 * Tc0 / (math.pi * HF.Theta_D)
    assert abs(s0 / (xi2 * cutoff) - 1) < 1e-6
