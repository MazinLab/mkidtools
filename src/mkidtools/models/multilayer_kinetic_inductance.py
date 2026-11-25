"""Quasistatic nonlinear kinetic inductance of a multilayer stack, and its resonator mapping.

What this computes
------------------
For a uniform in-plane pair-phase gradient ``Q`` (the same in every layer, ``d << lambda``), the
sheet supercurrent ``J(Q) = K(u) Q`` with ``u = Q^2`` and the stiffness ``K = J/Q`` [A].  ``Q``
enters the Usadel problem only through the depairing energy ``hbar D Q^2/2``, so ``K`` is a
function of ``u``.  From it:

* ``L_sec = (hbar/2e) Q/J = (hbar/2e)/K`` and ``L_diff = (hbar/2e)/(dJ/dQ)``,
  ``dJ/dQ = K + 2 u dK/du`` [H per square];
* the depairing current ``J_dep = max_Q J`` (first zero of ``dJ/dQ``);
* the minigap ``E_g(J)`` and the currents where ``2 E_g = hbar omega`` and ``E_g -> 0``;
* the coefficients of ``L(J)/L_0 - 1 = C (J/J_dep)^2`` for the secant, differential and
  RF (fundamental-harmonic) inductances, with ``Delta`` either following the current
  (adiabatic) or frozen;
* the resonator scales ``n_KI`` (``delta x = -n/n_KI``) and the Swenson ``a``.

``dK/du`` is exact: implicit differentiation of the converged Newton system of
:func:`mkidtools.models.usadel_multilayer.solve_gap` (one extra linear solve per Matsubara
energy, through the same Schur complement), with ``d Delta/du`` included (self-consistent) or
set to zero (rigid ``Delta``).

RF mapping (lumped inductor, uniform current)
---------------------------------------------
Derived in ``docs/derivations/usadel_multilayer_d6_rf_kinetic_inductance.py``.
With ``J(t) = J_p cos(omega t)`` and the quasistatic ``Q(J)``, the resonator sees the
fundamental-harmonic inductance ``L_rf(J_p) = (hbar/2e) Q_1/J_p``,
``Q_1 = (2/pi) int_0^pi Q(J_p cos phi) cos phi d phi``.  For ``K = K_0 + K' u``:

* adiabatic (``Delta`` and the spectra follow ``Q(t)``):  ``L_rf/L_0 - 1 = (3/4) C_sec j^2``;
* ``Delta`` frozen at its time average (``omega tau_Delta >> 1``): ``(1/2 C_sec + 1/4
  C_sec,rigid) j^2``;
* superfluid density frozen (all pairing frozen): ``(1/2) C_sec j^2``,

with ``j = J_p/J_dep``, ``C_sec = -K' J_dep^2/K_0^3`` and ``C_diff = 3 C_sec``.  At
``k_B T << E_g`` and ``hbar omega << 2 E_g`` there are no quasiparticles to relax and the
condensate follows adiabatically, so the first line applies.  For an inductor of area ``A``
(``N_sq w^2``) carrying the full resonator current, kinetic fraction ``alpha_k`` and stored
energy ``U = (1/2) L_tot I_p^2 = n hbar omega``:

    J_p^2 = 2 n hbar omega alpha_k / (L_s A),
    delta x = -(alpha_k/2) C_rf j^2 = -n / n_KI,
    n_KI = L_s A J_dep^2 / (hbar omega alpha_k^2 C_rf) = 2 E_dep/(hbar omega alpha_k^2 C_rf),

``E_dep = L_s J_dep^2 A/2``, and the Swenson ``a = Q_t n_peak/n_KI``
(:func:`mkidtools.models.energy.swenson_a_from_ki_scale`).

References
----------
Clem & Kogan, PRB 86, 174521 (2012); Anthore, Pothier & Esteve, PRL 90, 127001 (2003);
Swenson et al., J. Appl. Phys. 113, 104501 (2013); Zmuidzinas, Annu. Rev. CMP 3, 169 (2012).
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import scipy.interpolate
import scipy.optimize
from numpy.typing import ArrayLike, NDArray

from mkidtools.models.usadel_multilayer import (
    DEFAULT_OPTIONS,
    E_CHARGE,
    HBAR,
    GapResult,
    Stack,
    UsadelOptions,
    fixed_gap,
    minigap,
    solve_gap,
)

PHI_RED: float = HBAR / (2.0 * E_CHARGE)  # reduced flux quantum hbar/2e [Wb]


# ----------------------------------------------------------------------------------------
# Stiffness and its exact u-derivative
# ----------------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class Stiffness:
    """Superfluid stiffness of a gap solution and its derivative in ``u = Q^2``.

    Attributes
    ----------
    Q : float
        Pair-phase gradient [1/m].
    K : float
        ``J/Q`` [A].
    dK_du : float
        ``dK/d(Q^2)`` [A m^2] (self-consistent or rigid, see ``rigid``).
    J : float
        Sheet current ``K Q`` [A/m].
    dJ_dQ : float
        ``K + 2 Q^2 dK/du`` [A].
    k_z, dk_du_z : ndarray (Nz,)
        Local ``j(z)/Q`` [A/m] and its ``u``-derivative [A m].
    dDelta_du : ndarray (Nz,)
        ``d Delta/du`` [J m^2] (zero if rigid).
    rigid : bool
    """

    Q: float
    K: float
    dK_du: float
    J: float
    dJ_dQ: float
    k_z: NDArray[np.float64]
    dk_du_z: NDArray[np.float64]
    dDelta_du: NDArray[np.float64]
    rigid: bool

    @property
    def L_sec(self) -> float:
        """Secant kinetic inductance ``(hbar/2e) Q/J`` [H per square]."""
        return PHI_RED / self.K if self.K > 0 else math.inf

    @property
    def L_diff(self) -> float:
        """Differential kinetic inductance ``(hbar/2e)/(dJ/dQ)`` [H per square]."""
        return PHI_RED / self.dJ_dQ if self.dJ_dQ != 0 else math.inf


def stiffness(gap: GapResult, *, rigid: bool | None = None) -> Stiffness:
    """Stiffness ``K = J/Q`` and its exact derivative ``dK/du`` (``u = Q^2``) of a gap solution.

    Parameters
    ----------
    gap : GapResult
        From :func:`solve_gap` or :func:`fixed_gap`, at its own ``Q``.
    rigid : bool, optional
        Hold ``Delta`` fixed in the derivative.  Default: ``not gap.self_consistent``.

    Returns
    -------
    Stiffness

    Notes
    -----
    At the converged solution ``R_f(theta_f, Delta; u) = 0`` (collocation, every Matsubara
    energy ``f``) and ``G = Delta - lambda sum_f W_f sin theta_f = 0``.  With ``J_f = dR_f/d
    theta_f``, ``C_f = dR_f/d Delta = cos theta_f`` (interior rows) and ``dR_f/du = -(hbar D/2)
    sin theta_f cos theta_f`` (interior rows)::

        [I + Lambda sum_f W_f cos theta_f J_f^-1 C_f] dDelta/du
            = -Lambda sum_f W_f cos theta_f J_f^-1 dR_f/du,
        dtheta_f/du = -J_f^-1 (dR_f/du + C_f dDelta/du),

    the Schur complement of the Newton step of :func:`solve_gap`.  Then
    ``dK/du = sum_z w_z (sigma_n(z)/e) sum_f w_cur,f 2 sin theta cos theta dtheta_f/du``.
    """
    sys = gap.sys
    if rigid is None:
        rigid = not gap.self_consistent
    th = gap.theta
    s, c = np.sin(th), np.cos(th)
    acc = gap.matsubara.w_current @ (s * s)
    k_z = sys.sigma * acc / E_CHARGE
    K = float(np.sum(sys.wz * k_z))
    Q = float(gap.Q)
    Nz = sys.Nz
    if not np.max(np.abs(gap.Delta)) > 0:
        z = np.zeros(Nz)
        return Stiffness(Q, K, 0.0, K * Q, K, k_z, z, z, bool(rigid))
    E_ref = sys.E_ref
    eps_t = gap.matsubara.eps / E_ref
    kcoef = -(eps_t[:, None] + sys.gamma_t[None, :])
    Dt = gap.Delta / E_ref
    a_t = sys.a_t(Q)
    Jm = sys.jacobian(th, kcoef, Dt, a_t)
    ii = sys.ii
    Ru = np.zeros_like(th)
    Ru[:, ii] = -(0.5 * HBAR * sys.Dc[ii] / E_ref) * s[:, ii] * c[:, ii]
    Jinv = np.linalg.inv(Jm)
    av = np.einsum("fij,fj->fi", Jinv, Ru)
    if rigid:
        dD = np.zeros(Nz)
        dth = -av
    else:
        lam_n = gap.lam[sys.layer]
        Wt = gap.matsubara.w_gap[sys.layer].T / E_ref
        Cf = np.zeros_like(th)
        Cf[:, ii] = c[:, ii]
        B = Jinv * Cf[:, None, :]
        wc = Wt * c
        S = np.eye(Nz) + lam_n[:, None] * np.einsum("fz,fzk->zk", wc, B)
        rhs = -lam_n * np.einsum("fz,fz->z", wc, av)
        dD = np.linalg.solve(S, rhs)
        dth = -av - np.einsum("fzk,k->fz", B, dD)
    dk_z = sys.sigma * (gap.matsubara.w_current @ (2.0 * s * c * dth)) / E_CHARGE
    dK = float(np.sum(sys.wz * dk_z))
    return Stiffness(Q, K, dK, K * Q, K + 2.0 * Q * Q * dK, k_z, dk_z, dD * E_ref, bool(rigid))


# ----------------------------------------------------------------------------------------
# Current-phase relation, depairing, minigap closing
# ----------------------------------------------------------------------------------------
@dataclasses.dataclass
class CurrentPhaseRelation:
    """``J(Q)`` of a stack at temperature ``T`` on a set of ``Q``.

    Attributes
    ----------
    Q, J, K, dK_du, dJ_dQ : ndarray
        [1/m], [A/m], [A], [A m^2], [A].
    E_g : ndarray
        Minigap [J] at each ``Q`` (NaN if not requested; 0 if gapless).
    gaps : list of GapResult
    rigid : bool
    """

    Q: NDArray[np.float64]
    J: NDArray[np.float64]
    K: NDArray[np.float64]
    dK_du: NDArray[np.float64]
    dJ_dQ: NDArray[np.float64]
    E_g: NDArray[np.float64]
    gaps: list = dataclasses.field(repr=False)
    rigid: bool = False

    @property
    def L_sec(self) -> NDArray[np.float64]:
        """[H per square]."""
        return PHI_RED / self.K

    @property
    def L_diff(self) -> NDArray[np.float64]:
        """[H per square]."""
        return PHI_RED / self.dJ_dQ


def _gap_at(stack, T, Q, options, Delta_rigid, prev):
    if Delta_rigid is not None:
        return fixed_gap(stack, T, Delta_rigid, Q, options=options)
    if prev is None:
        return solve_gap(stack, T, Q, options=options)
    return solve_gap(stack, T, Q, options=options, Delta_init=prev.Delta, theta_init=prev.theta)


def current_phase_relation(
    stack: Stack,
    T: float,
    Q: ArrayLike,
    *,
    Delta_rigid: ArrayLike | None = None,
    with_minigap: bool = False,
    options: UsadelOptions = DEFAULT_OPTIONS,
) -> CurrentPhaseRelation:
    """Sheet current, stiffness and its slope on a set of pair-phase gradients.

    Parameters
    ----------
    stack : Stack
    T : float
        Temperature [K].
    Q : array_like
        Pair-phase gradients [1/m], ascending (each solve starts from the previous ``Delta``).
    Delta_rigid : array_like, optional
        Hold ``Delta(z)`` [J] fixed at this profile (nodes, or per-layer constants) instead of
        solving it at each ``Q``.
    with_minigap : bool, optional
        Also compute ``E_g(Q)`` (hard-gap stacks only).
    options : UsadelOptions

    Returns
    -------
    CurrentPhaseRelation
    """
    Q = np.atleast_1d(np.asarray(Q, dtype=float))
    out = {k: np.empty(Q.size) for k in ("J", "K", "dK", "dJ", "Eg")}
    gaps = []
    prev = None
    for i, q in enumerate(Q):
        g = _gap_at(stack, T, q, options, Delta_rigid, prev)
        if g.self_consistent:
            prev = g
        st = stiffness(g, rigid=Delta_rigid is not None)
        out["J"][i], out["K"][i], out["dK"][i], out["dJ"][i] = st.J, st.K, st.dK_du, st.dJ_dQ
        out["Eg"][i] = minigap(g) if with_minigap else math.nan
        gaps.append(g)
    return CurrentPhaseRelation(
        Q, out["J"], out["K"], out["dK"], out["dJ"], out["Eg"], gaps, Delta_rigid is not None
    )


def _q_scale(stack: Stack, T: float, options: UsadelOptions) -> float:
    """``(Delta_scale/(hbar D_max))^{1/2}`` [1/m]: the depairing scale of the stack."""
    g = solve_gap(stack, T, options=options)
    D = max(lay.diffusion for lay in stack.layers)
    Ds = (
        float(np.max(g.Delta))
        if np.max(g.Delta) > 0
        else max(lay.delta_bcs0 for lay in stack.layers)
    )
    return math.sqrt(Ds / (HBAR * D))


@dataclasses.dataclass(frozen=True)
class DepairingPoint:
    """Depairing (maximum) of ``J(Q)``.

    Attributes
    ----------
    Q_dep : float
        [1/m].
    J_dep : float
        Sheet depairing current [A/m].
    E_g : float
        Minigap there [J] (0 if gapless).
    """

    Q_dep: float
    J_dep: float
    E_g: float


def depairing_current(
    stack: Stack,
    T: float,
    *,
    options: UsadelOptions = DEFAULT_OPTIONS,
    Q_start: float | None = None,
    growth: float = 1.15,
    max_drop: float = 0.5,
    xtol: float = 1e-10,
) -> DepairingPoint:
    """First maximum of ``J(Q)``: the sheet depairing current.

    Parameters
    ----------
    stack : Stack
    T : float
        Temperature [K].
    options : UsadelOptions
    Q_start : float, optional
        First ``Q`` of the upward scan [1/m].  Default 0.02 of the stack's depairing scale.
    growth : float, optional
        Largest ratio of successive ``Q`` in the scan.
    max_drop : float, optional
        Each step is shortened so that the linearly extrapolated ``dJ/dQ`` falls by at most
        this fraction (a narrow first maximum is not stepped over).
    xtol : float, optional
        Relative tolerance on ``Q_dep``.

    Returns
    -------
    DepairingPoint

    Notes
    -----
    ``Q`` is raised (continuing ``Delta`` and ``theta`` from step to step) until ``dJ/dQ = K +
    2 Q^2 dK/du`` changes sign, then ``brentq`` refines the root.  The first sign change is the
    instability of the current-carrying state.  In a bilayer whose low-gap layer goes gapless
    before the high-gap layer is depaired, ``J(Q)`` can rise again past a shallow dip;
    that later branch is not followed here.
    """
    if Q_start is None:
        Q_start = 0.02 * _q_scale(stack, T, options)
    state = {"g": None}

    def slope(q):
        prev = state["g"]
        if prev is None:
            g = solve_gap(stack, T, q, options=options)
        else:
            g = solve_gap(
                stack, T, q, options=options, Delta_init=prev.Delta, theta_init=prev.theta
            )
        state["g"] = g
        return stiffness(g).dJ_dQ

    pts = [(Q_start, slope(Q_start))]
    if pts[0][1] <= 0:
        raise RuntimeError("dJ/dQ <= 0 at the start of the scan; lower Q_start")
    g_lo = state["g"]
    for _ in range(2000):
        q, s_q = pts[-1]
        q_next = q * growth
        if len(pts) >= 2:
            (q0, s0), (q1, s1) = pts[-2], pts[-1]
            ds = (s1 - s0) / (q1 - q0)
            if ds < 0:
                q_next = min(q_next, q1 + max_drop * s1 / (-ds))
        q_next = max(q_next, q * (1.0 + 1e-6))
        g_lo = state["g"]
        s_next = slope(q_next)
        if s_next <= 0:
            break
        pts.append((q_next, s_next))
    else:
        raise RuntimeError("no depairing maximum found")
    q_lo = pts[-1][0]

    def f(x):
        state["g"] = g_lo
        return slope(x)

    Qd = scipy.optimize.brentq(f, q_lo, q_next, xtol=xtol * q_next, rtol=4 * np.finfo(float).eps)
    g = solve_gap(stack, T, Qd, options=options, Delta_init=g_lo.Delta, theta_init=g_lo.theta)
    st = stiffness(g)
    return DepairingPoint(Q_dep=float(Qd), J_dep=float(st.J), E_g=float(minigap(g)))


@dataclasses.dataclass(frozen=True)
class MinigapThreshold:
    """Current at which the quasistatic minigap reaches a target.

    Attributes
    ----------
    E_target : float
        [J].
    Q, J : float
        [1/m] and sheet current [A/m] there (NaN if not reached below depairing).
    J_over_J_dep : float
    below_depairing : bool
        Whether the threshold lies on the stable branch (``Q < Q_dep``).
    """

    E_target: float
    Q: float
    J: float
    J_over_J_dep: float
    below_depairing: bool


def minigap_threshold(
    stack: Stack,
    T: float,
    E_target: float,
    *,
    dep: DepairingPoint,
    options: UsadelOptions = DEFAULT_OPTIONS,
    Q_hi_factor: float = 3.0,
    xtol: float = 1e-9,
) -> MinigapThreshold:
    """``Q`` and ``J`` at which ``E_g(Q) = E_target`` (``E_target = 0``: the gapless point).

    Parameters
    ----------
    stack : Stack
    T : float
        Temperature [K].
    E_target : float
        Target minigap [J]; 0 for the onset of gaplessness.
    dep : DepairingPoint
        From :func:`depairing_current` (sets the scan range and the stability flag).
    options : UsadelOptions
    Q_hi_factor : float
        The search extends to ``Q_hi_factor Q_dep``.
    xtol : float
        Relative tolerance on ``Q``.

    Returns
    -------
    MinigapThreshold

    Notes
    -----
    ``E_g(Q)`` decreases monotonically.  A bracket is found first: ``Q`` starts at ``Q_dep`` and
    is stepped up by factors of 1.25 until ``E_g <= E_target`` (NaN if that needs more than
    ``Q_hi_factor Q_dep``).  For ``E_target > 0`` ``brentq`` is
    then applied to ``E_g - E_target``.  For ``E_target = 0``, ``E_g`` closes as
    ``(Q_gl - Q)^{3/2}`` and is identically zero beyond ``Q_gl``, so there is no sign change for
    a root finder; instead the bracket is bisected on the predicate ``E_g > 0`` until its width
    is below ``xtol`` (relative), and the midpoint is returned.
    """

    def Eg(q):
        g = solve_gap(stack, T, q, options=options)
        return minigap(g), g

    lo, hi = 0.0, dep.Q_dep
    E0 = Eg(lo)[0]
    if E_target >= E0:
        return MinigapThreshold(E_target, 0.0, 0.0, 0.0, True)
    # find a bracket
    q = hi
    while Eg(q)[0] > E_target:
        lo = q
        q *= 1.25
        if q > Q_hi_factor * dep.Q_dep:
            return MinigapThreshold(E_target, math.nan, math.nan, math.nan, False)
    hi = q
    if E_target > 0:
        Qt = scipy.optimize.brentq(lambda x: Eg(x)[0] - E_target, lo, hi, xtol=xtol * hi)
    else:
        a, b = lo, hi  # E_g(a) > 0, E_g(b) = 0
        while b - a > xtol * b:
            mid = 0.5 * (a + b)
            if Eg(mid)[0] > 0:
                a = mid
            else:
                b = mid
        Qt = 0.5 * (a + b)
    g = solve_gap(stack, T, Qt, options=options)
    J = float(stiffness(g).J)
    return MinigapThreshold(E_target, float(Qt), J, J / dep.J_dep, bool(Qt < dep.Q_dep))


# ----------------------------------------------------------------------------------------
# Nonlinear kinetic inductance: coefficients and the RF effective inductance
# ----------------------------------------------------------------------------------------
@dataclasses.dataclass
class NonlinearKI:
    """Quasistatic nonlinear kinetic inductance of a stack at temperature ``T``.

    Attributes
    ----------
    T : float
        [K].
    L0 : float
        Linear kinetic sheet inductance ``(hbar/2e)/K_0`` [H per square].
    K0 : float
        ``J/Q`` at ``Q -> 0`` [A].
    dK_du_sc, dK_du_rigid : float
        ``dK/du`` at ``Q = 0`` with ``Delta`` self-consistent and rigid [A m^2].
    J_dep, Q_dep : float
        Depairing current [A/m] and gradient [1/m].
    C_sec, C_diff : float
        ``L/L0 - 1 = C (J/J_dep)^2`` (secant, differential), adiabatic ``Delta``.
    C_sec_rigid, C_diff_rigid : float
        The same at fixed ``Delta``.
    C_rf : float
        Fundamental-harmonic coefficient for the adiabatic case, ``(3/4) C_sec``.
    C_rf_frozen_gap, C_rf_frozen_all : float
        ``Delta`` frozen at its time average, ``C_sec/2 + C_sec_rigid/4``; all pairing frozen,
        ``C_sec/2``.
    J : ndarray
        Requested sheet currents (or RF amplitudes) [A/m].
    Q : ndarray
        ``Q(J)`` [1/m].
    L_sec, L_diff, L_rf : ndarray
        At ``J`` [H per square]; ``L_rf`` is the adiabatic fundamental-harmonic inductance for
        an RF amplitude ``J`` (full nonlinearity, not only the ``J^2`` term).
    E_g : ndarray
        Minigap at ``J`` [J] (NaN if not requested).
    """

    T: float
    L0: float
    K0: float
    dK_du_sc: float
    dK_du_rigid: float
    J_dep: float
    Q_dep: float
    C_sec: float
    C_diff: float
    C_sec_rigid: float
    C_diff_rigid: float
    C_rf: float
    C_rf_frozen_gap: float
    C_rf_frozen_all: float
    J: NDArray[np.float64]
    Q: NDArray[np.float64]
    L_sec: NDArray[np.float64]
    L_diff: NDArray[np.float64]
    L_rf: NDArray[np.float64]
    E_g: NDArray[np.float64]

    def n_KI(
        self,
        *,
        L_s: float | None = None,
        area: float,
        omega: float,
        alpha_k: float = 1.0,
        mode: str = "adiabatic",
    ) -> float:
        """Kinetic-inductance photon scale ``n_KI`` (``delta x = -n/n_KI``).

        Parameters
        ----------
        L_s : float, optional
            Kinetic sheet inductance used in the energy relation [H per square].  Default
            ``L0``.  (Pass a measured value to rescale; ``J_dep`` is kept.)
        area : float
            Inductor area carrying the resonator current, ``N_sq w^2`` [m^2].
        omega : float
            Resonance angular frequency [rad/s].
        alpha_k : float
            Kinetic inductance fraction ``L_k/L_tot``.
        mode : {"adiabatic", "frozen_gap", "frozen_all"}

        Returns
        -------
        float
            ``n_KI = L_s A J_dep^2/(hbar omega alpha_k^2 C_rf)``.
        """
        C = {
            "adiabatic": self.C_rf,
            "frozen_gap": self.C_rf_frozen_gap,
            "frozen_all": self.C_rf_frozen_all,
        }[mode]
        Ls = self.L0 if L_s is None else L_s
        return ki_photon_scale(Ls, self.J_dep, area, omega, alpha_k, C)


def ki_photon_scale(
    L_s: float, J_dep: float, area: float, omega: float, alpha_k: float, C_rf: float
) -> float:
    """``n_KI = L_s A J_dep^2/(hbar omega alpha_k^2 C_rf)`` (``delta x = -n/n_KI``).

    Parameters
    ----------
    L_s : float
        Kinetic sheet inductance [H per square].
    J_dep : float
        Sheet depairing current [A/m].
    area : float
        Inductor area ``N_sq w^2`` [m^2].
    omega : float
        Resonance angular frequency [rad/s].
    alpha_k : float
        Kinetic inductance fraction.
    C_rf : float
        Fundamental-harmonic coefficient, ``L_rf/L0 - 1 = C_rf (J_p/J_dep)^2``.

    Returns
    -------
    float
        Dimensionless photon scale.
    """
    return L_s * area * J_dep**2 / (HBAR * omega * alpha_k**2 * C_rf)


def photon_number_at_current(
    J_peak: ArrayLike, L_s: float, area: float, omega: float, alpha_k: float = 1.0
) -> NDArray[np.float64] | float:
    """Mean photon number at which the peak RF sheet current is ``J_peak``.

    Parameters
    ----------
    J_peak : array_like
        Peak sheet current [A/m].
    L_s : float
        Kinetic sheet inductance [H per square].
    area : float
        Inductor area ``N_sq w^2`` [m^2].
    omega : float
        Angular frequency [rad/s].
    alpha_k : float
        Kinetic inductance fraction.

    Returns
    -------
    float or ndarray
        ``n = J_p^2 L_s A/(2 hbar omega alpha_k)`` (from ``U = L_tot I_p^2/2 = n hbar omega``,
        ``L_tot = L_s N_sq/alpha_k``, ``I_p = J_p w``; lumped inductor, uniform current).
    """
    J = np.asarray(J_peak, dtype=float)
    out = J**2 * L_s * area / (2.0 * HBAR * omega * alpha_k)
    return float(out) if out.ndim == 0 else out


def _rf_inductance(J_amp: NDArray, Q_of_J, n_phi: int = 48) -> NDArray:
    """``(hbar/2e) Q_1/J_p`` with ``Q_1 = (4/pi) int_0^{pi/2} Q(J_p cos phi) cos phi d phi``."""
    x, w = np.polynomial.legendre.leggauss(n_phi)
    phi = 0.25 * np.pi * (x + 1.0)
    wp = 0.25 * np.pi * w
    out = np.empty(J_amp.size)
    for i, Jp in enumerate(J_amp):
        Q1 = (4.0 / np.pi) * np.sum(wp * Q_of_J(Jp * np.cos(phi)) * np.cos(phi))
        out[i] = PHI_RED * Q1 / Jp
    return out


def nonlinear_kinetic_inductance(
    stack: Stack,
    T: float,
    J: ArrayLike | None = None,
    *,
    Q: ArrayLike | None = None,
    with_minigap: bool = False,
    options: UsadelOptions = DEFAULT_OPTIONS,
    dep: DepairingPoint | None = None,
    n_table: int = 20,
) -> NonlinearKI:
    """Quasistatic ``L_k(J)``: secant, differential and RF inductance, with the coefficients.

    Parameters
    ----------
    stack : Stack
    T : float
        Temperature [K].
    J : array_like, optional
        Sheet currents (RF amplitudes for ``L_rf``) [A/m], below ``J_dep``.
    Q : array_like, optional
        Pair-phase gradients [1/m] instead of ``J``.
    with_minigap : bool, optional
        Also return ``E_g(J)``.
    options : UsadelOptions
    dep : DepairingPoint, optional
        Precomputed :func:`depairing_current`.
    n_table : int, optional
        Chebyshev points in ``Q`` of the table used to invert ``J(Q)`` (Hermite data
        ``J, dJ/dQ``).

    Returns
    -------
    NonlinearKI

    Notes
    -----
    The coefficients use the exact ``dK/du`` at ``Q = 0``: ``C_sec = -K' J_dep^2/K_0^3``.
    ``L_rf`` integrates the full ``Q(J)`` over the RF cycle (``_rf_inductance``), using a
    cubic Hermite interpolant of ``J(Q)`` on ``n_table`` Chebyshev points (``J`` and
    ``dJ/dQ`` exact at each), inverted by ``brentq``.
    """
    if dep is None:
        dep = depairing_current(stack, T, options=options)
    g0 = solve_gap(stack, T, options=options)
    s_sc = stiffness(g0, rigid=False)
    s_rg = stiffness(g0, rigid=True)
    K0 = s_sc.K
    Jd2 = dep.J_dep**2
    C_sec = -s_sc.dK_du * Jd2 / K0**3
    C_sec_rg = -s_rg.dK_du * Jd2 / K0**3
    empty = np.zeros(0)
    Jq = Qq = Ls = Ld = Lr = Eg = empty
    if J is not None or Q is not None:
        if J is not None:
            Jq = np.atleast_1d(np.asarray(J, dtype=float))
            if np.any(Jq >= dep.J_dep) or np.any(Jq <= 0):
                raise ValueError("J must lie in (0, J_dep)")
            # Q(J) <= Q_dep; table on [0, Q_max]
            Q_max = dep.Q_dep
        else:
            Qq = np.atleast_1d(np.asarray(Q, dtype=float))
            if np.any(Qq > dep.Q_dep) or np.any(Qq <= 0):
                raise ValueError("Q must lie in (0, Q_dep]")
            Q_max = float(np.max(Qq))
        k = np.arange(n_table)
        Qt = Q_max * 0.5 * (1.0 - np.cos(np.pi * k / (n_table - 1)))
        cpr = current_phase_relation(stack, T, Qt, options=options)
        herm = scipy.interpolate.CubicHermiteSpline(Qt, cpr.J, cpr.dJ_dQ)

        def Q_of_J(Jv):
            Jv = np.atleast_1d(Jv)
            out = np.empty(Jv.size)
            for i, jv in enumerate(Jv):
                a = abs(jv)
                if a == 0:
                    out[i] = 0.0
                    continue
                out[i] = math.copysign(
                    scipy.optimize.brentq(
                        lambda q, a=a: herm(q) - a, 0.0, Q_max, xtol=1e-14 * Q_max
                    ),
                    jv,
                )
            return out

        if J is not None:
            Qq = Q_of_J(Jq)
        cpr_q = current_phase_relation(stack, T, Qq, options=options, with_minigap=with_minigap)
        Jq = cpr_q.J
        Ls, Ld = cpr_q.L_sec, cpr_q.L_diff
        Eg = cpr_q.E_g
        Lr = _rf_inductance(Jq, Q_of_J)
    return NonlinearKI(
        T=float(T),
        L0=PHI_RED / K0,
        K0=K0,
        dK_du_sc=s_sc.dK_du,
        dK_du_rigid=s_rg.dK_du,
        J_dep=dep.J_dep,
        Q_dep=dep.Q_dep,
        C_sec=C_sec,
        C_diff=3.0 * C_sec,
        C_sec_rigid=C_sec_rg,
        C_diff_rigid=3.0 * C_sec_rg,
        C_rf=0.75 * C_sec,
        C_rf_frozen_gap=0.5 * C_sec + 0.25 * C_sec_rg,
        C_rf_frozen_all=0.5 * C_sec,
        J=Jq,
        Q=Qq,
        L_sec=Ls,
        L_diff=Ld,
        L_rf=Lr,
        E_g=Eg,
    )


def rigid_current_phase(
    gap0: GapResult, Q: ArrayLike, *, options: UsadelOptions | None = None
) -> CurrentPhaseRelation:
    """``J(Q)`` with ``Delta(z)`` frozen at the profile of ``gap0``.

    Parameters
    ----------
    gap0 : GapResult
        Source of the frozen profile (and of the stack and temperature).
    Q : array_like
        Pair-phase gradients [1/m].
    options : UsadelOptions, optional
        Default ``gap0.options``.

    Returns
    -------
    CurrentPhaseRelation
    """
    return current_phase_relation(
        gap0.stack, gap0.T, Q, Delta_rigid=gap0.Delta, options=options or gap0.options
    )


__all__ = [
    "PHI_RED",
    "CurrentPhaseRelation",
    "DepairingPoint",
    "MinigapThreshold",
    "NonlinearKI",
    "Stiffness",
    "current_phase_relation",
    "depairing_current",
    "ki_photon_scale",
    "minigap_threshold",
    "nonlinear_kinetic_inductance",
    "photon_number_at_current",
    "rigid_current_phase",
    "stiffness",
]
