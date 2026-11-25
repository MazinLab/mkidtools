"""Usadel pair-breaking density of states for a spatially uniform superconductor.

Why this exists alongside the Dynes form
----------------------------------------
The Dynes parameterisation in :mod:`mkidtools.models.conductivity` broadens
the gap by a Lorentzian tail that runs all the way to the Fermi level: it *fills*
the gap without moving the gap edge.  Abrikosov-Gor'kov / Usadel pair breaking
does the opposite -- below the critical pair-breaking strength it retains a
**hard** spectral gap at

    Omega_g = Delta [1 - (alpha/Delta)^(2/3)]^(3/2)  <  Delta

so it *displaces* the edge.  The two therefore predict different things for a
resonator: a Lorentzian tail contributes a smooth, weakly temperature-dependent
sub-gap loss, whereas a displaced hard edge shifts the temperature at which the
thermal quasiparticle response switches on, leaving zero residual sub-gap
dissipation at T -> 0.

The distinction matters in practice because resonator temperature sweeps of
disordered films can return an activation energy well below the BCS
1.764 k_B T_c.  A Dynes tail large enough to reproduce that (Gamma/Delta_0 of
order 1e-3 to 1e-2) also predicts sub-gap loss that the data can reject, and
channel-resolved fits in which sigma_1 and sigma_2 agree on the activation
energy are the signature of a displaced edge rather than a tail.

The important structural difference from the Dynes fit
-----------------------------------------------------
In the Dynes-broadened model the gap ratio Delta_0/(k_B T_c) is a *free
parameter*: the fit is told what the gap is.  Here it is not free.  Given the clean
(pair-breaking-free) T_c and alpha, :func:`gap_self_consistent` fixes Delta(T) and
:func:`pair_angle` fixes the density of states, so the reduced activation energy is
a *prediction* rather than a fitted quantity.  A successful fit with T_c tied to the
independently measured value (through :func:`suppressed_tc`, which gives the
measurable T_c for a clean T_c and alpha) and a single alpha is a much stronger
statement than a fitted gap ratio.

Equations
---------
For a spatially uniform superconductor the Usadel equation reduces to
(Zobrist 2022, Eq. 2.6)

    Delta cos(theta) + i eps sin(theta) - alpha sin(theta) cos(theta) = 0

with ``alpha`` a constant elastic spin-flip scattering rate on magnetic
impurities and ``Delta`` real and energy independent.  The order parameter
follows from the Matsubara self-consistency relation (Eq. 2.7).

Observables follow from the pair angle:

    N(eps)/N_0 = Re[cos(theta)]          quasiparticle density of states
    P(eps)     = Im[sin^2(theta)]        pair (spectral current) weighting, Eq. 2.4

References
----------
- N. Zobrist, *Improving the Resolving Power of Ultraviolet to Near-Infrared
  Microwave Kinetic Inductance Detectors*, PhD thesis,
  University of California, Santa Barbara (2022), Sec. 2.1.2, Eqs. 2.4, 2.6-2.8
  and Fig. 2.2.
- A. A. Abrikosov and L. P. Gor'kov, Sov. Phys. JETP 12, 1243 (1961); K. Maki,
  in *Superconductivity*, ed. R. D. Parks (Marcel Dekker, 1969), for the
  spectral gap under pair breaking.
- K. D. Usadel, Phys. Rev. Lett. 25, 507 (1970).
- F. Herman and R. Hlubina, Phys. Rev. B 97, 014517 (2018), arXiv:1710.03465 -- note that
  pair breaking pushes the
  *thermodynamic* ratio Delta_0/(k_B T_c) *above* the BCS value while the
  measurable edge Omega_g falls.  Quote the two separately; conflating them
  inverts the sign of the effect.
"""

from __future__ import annotations

import functools

import numpy as np
from numpy.typing import NDArray

# Boltzmann constant [J/K]
K_B: float = 1.380649e-23

# BCS weak-coupling gap ratio Delta_0/(k_B T_c)
BCS_RATIO: float = float(np.pi / np.exp(np.euler_gamma))  # ~1.7639

# Infinitesimal for the retarded analytic continuation eps -> eps + i.eta.
# Only used in the alpha = 0 closed form; the alpha > 0 path selects its branch by
# continuity from eps = 0 instead.
_ETA: float = 1e-12

# Matsubara energies below this multiple of Delta + alpha are solved by bisection.
# Above it the gap equation sums sin(theta) analytically from its power series;
# see gap_self_consistent.
_MATSUBARA_CUT: float = 50.0

# Order of that power series in (Delta + alpha)/eps.  Its coefficients stay O(1)
# (radius of convergence ~1), so above the cut the truncation error is ~50^-25
# of the leading term.  At the Debye edge (eps/(Delta + alpha) > 4 is required)
# it is < 4^-25.
_SERIES_ORDER: int = 24


def spectral_gap(Delta: float, alpha: float) -> float:
    """Spectral (hard) gap edge under Usadel pair breaking.

    Parameters
    ----------
    Delta : float
        Order parameter [any energy unit].
    alpha : float
        Elastic spin-flip pair-breaking rate [same unit as ``Delta``].

    Returns
    -------
    float
        ``Omega_g`` in the same unit, i.e. the energy below which the density of
        states vanishes.  Zero once ``alpha >= Delta`` (gapless regime).

    Notes
    -----
    ``Omega_g = Delta [1 - (alpha/Delta)^(2/3)]^(3/2)``.  This is the analytic
    result and is used here as an independent check on the numerical pair-angle
    solution rather than as an input to it.

    Sanity anchor: ``alpha/Delta = 0.1`` gives ``Omega_g = 0.695 Delta``, which is
    where the ``alpha = 0.1 Delta_0`` curve of Zobrist Fig. 2.2 leaves zero.
    """
    if Delta <= 0:
        return 0.0
    a = alpha / Delta
    if a >= 1.0:
        return 0.0
    return float(Delta * (1.0 - a ** (2.0 / 3.0)) ** 1.5)


def _pair_angle_roots(u: complex, a: float) -> NDArray[np.complex128]:
    """Roots of the quartic for ``sin(theta)`` at reduced energy ``u``.

    Parameters
    ----------
    u : complex
        Reduced energy ``eps/Delta``.  Real for real-axis evaluation, imaginary
        for Matsubara evaluation.
    a : float
        Reduced pair breaking ``alpha/Delta``.

    Returns
    -------
    ndarray
        The four complex roots for ``x = sin(theta)``.

    Notes
    -----
    Eliminating ``cos(theta)`` from Eq. 2.6 using ``sin^2 + cos^2 = 1`` turns it
    into a polynomial, which is both faster and far more robust than handing the
    transcendental form to a generic root finder -- no initial guess, and every
    branch is returned so the physical one can be selected explicitly:

        cos(theta) = -i u sin(theta) / (1 - a sin(theta))

        a^2 x^4 - 2 a x^3 + (1 - u^2 - a^2) x^2 + 2 a x - 1 = 0

    For ``a = 0`` the quartic degenerates; that case is handled analytically by
    the caller.
    """
    return np.roots([a * a, -2.0 * a, 1.0 - u * u - a * a, 2.0 * a, -1.0])


def _cos_from_sin(sin_t: NDArray[np.complex128], u: complex, a: float) -> NDArray[np.complex128]:
    """Evaluate ``cos(theta)`` from ``sin(theta)`` via the Usadel equation."""
    denom = 1.0 - a * sin_t
    return np.where(np.abs(denom) > 1e-300, -1j * u * sin_t / denom, np.inf + 0j)


def _matsubara_sin(
    eps_n: NDArray[np.float64],
    Delta: float,
    alpha: float,
    *,
    n_bisect: int = 80,
) -> NDArray[np.float64]:
    """Solve for ``sin(theta)`` at Matsubara energies, vectorised over all of them.

    Parameters
    ----------
    eps_n : ndarray
        Matsubara energies ``(2n+1) pi k_B T`` [J], all positive.
    Delta : float
        Order parameter [J].
    alpha : float
        Pair-breaking rate [J].
    n_bisect : int, optional
        Bisection iterations.  80 is far past double precision for a bracket of
        width 1.  Default 80.

    Returns
    -------
    ndarray
        Real ``sin(theta)`` in ``(0, 1)`` for each energy.

    Notes
    -----
    On the imaginary axis ``theta`` is real, so with ``s = sin(theta)`` and
    ``cos(theta) = sqrt(1 - s^2)`` Eq. 2.6 becomes

        sqrt(1 - s^2) (Delta - alpha s) = eps_n s
        =>  f(s) = (1 - s^2)(Delta - alpha s)^2 - eps_n^2 s^2 = 0

    and ``f(0) = Delta^2 > 0`` while ``f(1) = -eps_n^2 < 0``, so a root is always
    bracketed by ``(0, 1)`` and bisection cannot fail.  Bisecting all energies
    simultaneously as arrays is ~80 vectorised passes however many there are,
    where a separate ``np.roots`` call per term would be minutes per temperature.

    ``f`` may have a second root above ``Delta/alpha``; the bracket ``(0, 1)``
    together with ``alpha < Delta`` keeps the physical one.

    Every energy passed is solved.  The gap equation passes only
    ``eps_n < _MATSUBARA_CUT (Delta + alpha)`` and sums the rest analytically
    (:func:`_matsubara_gap_sum`).
    """
    eps_n = np.asarray(eps_n, dtype=np.float64)
    if alpha == 0.0:
        return Delta / np.sqrt(Delta * Delta + eps_n * eps_n)

    def f(s: NDArray[np.float64]) -> NDArray[np.float64]:
        return (1.0 - s * s) * (Delta - alpha * s) ** 2 - eps_n * eps_n * s * s

    lo = np.zeros_like(eps_n)
    hi = np.ones_like(eps_n)
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        pos = f(mid) > 0.0
        lo = np.where(pos, mid, lo)
        hi = np.where(pos, hi, mid)
    return 0.5 * (lo + hi)


@functools.cache
def _sin_series_table(order: int = _SERIES_ORDER) -> NDArray[np.float64]:
    """Coefficients of the large-energy power series of ``sin(theta)``.

    Parameters
    ----------
    order : int, optional
        Highest power of ``y`` kept.  Default :data:`_SERIES_ORDER`.

    Returns
    -------
    ndarray, shape (order + 1, order + 1)
        ``Q[k, j]`` (zero for ``j > k``), such that on the imaginary axis

            sin(theta(i eps)) = sum_k b_k y^k,
            b_k = sum_j Q[k, j] delta^(k-j) a^j,

        with ``E = Delta + alpha``, ``y = E/eps``, ``delta = Delta/E`` and
        ``a = alpha/E``.

    Notes
    -----
    With ``s = sin(theta)`` and ``c = sqrt(1 - s^2)`` the Matsubara equation of
    :func:`_matsubara_sin` is ``s = c (y delta - y a s)``.  The coefficient of
    ``y^k`` is a homogeneous polynomial of degree ``k`` in ``(delta, a)``, stored
    by its power of ``a``, so a product of two coefficients is a convolution and
    a factor ``a`` is a shift.  Matching powers of ``y`` gives, order by order,

        s_k = delta c_{k-1} - a sum_{i<k-1} c_i s_{k-1-i}
        c_k = -(1/2) [sum_{0<i<k} s_i s_{k-i} + sum_{0<i<k} c_i c_{k-i}]

    from ``c_0 = 1``, ``s_0 = 0``.  Scaling by ``E`` rather than ``Delta`` keeps
    every ``b_k`` O(1) for any ``alpha/Delta``, including ``Delta -> 0`` at the
    bracket's lower end.  The first terms are ``b_1 = delta``,
    ``b_2 = -a delta``, ``b_3 = delta (a^2 - delta^2/2)``.
    """
    K = order

    def conv(p: NDArray[np.float64], q: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.convolve(p, q)[: K + 1]

    s = np.zeros((K + 1, K + 1))
    c = np.zeros((K + 1, K + 1))
    c[0, 0] = 1.0
    for k in range(1, K + 1):
        acc = sum((conv(c[i], s[k - 1 - i]) for i in range(k - 1)), np.zeros(K + 1))
        s[k] = c[k - 1]
        s[k, 1:] -= acc[:-1]
        pairs = (conv(s[i], s[k - i]) + conv(c[i], c[k - i]) for i in range(1, k))
        acc = sum(pairs, np.zeros(K + 1))
        c[k] = -0.5 * acc
    return s


def _matsubara_gap_sum(D: float, alpha: float, step: float, eps_D: float) -> float:
    """Pair sum of the gap equation, with the Debye cutoff as a smooth edge [J].

    Parameters
    ----------
    D : float
        Trial order parameter [J], positive.
    alpha : float
        Pair-breaking rate [J].
    step : float
        Matsubara spacing ``2 pi k_B T`` [J]; ``eps_n = step (n + 1/2)``.
    eps_D : float
        Cutoff energy ``k_B Theta_D`` [J].  ``inf`` drops the edge term.

    Returns
    -------
    float
        ``step sum_{n>=0} [s_n - D/eps_n] - int_{eps_D}^inf [s - D/eps] d eps``,
        with ``s = sin(theta(i eps))`` at order parameter ``D``.

    Notes
    -----
    Terms with ``eps_n < _MATSUBARA_CUT (D + alpha)`` are bisected.  Above that
    ``s - D/eps = sum_{k>=2} b_k y^k`` (:func:`_sin_series_table`), so the rest
    of the sum is ``sum_k b_k (E/step)^k zeta(k, n_s + 1/2)`` with the Hurwitz
    zeta function, and the edge integral is ``eps_D sum_k b_k y_D^k/(k-1)``.
    Both are exact to double precision.  The number of bisected terms ``n_s``
    changes discretely with ``D``, ``alpha`` and ``T``, but because the series is
    exact the split leaves no trace in the result.

    The cut is keyed on ``D + alpha``, not ``D``.  The series is in powers of
    both ``D/eps`` and ``alpha/eps``, and brentq's bracket probes
    ``D ~ 1e-8 Delta_guess``, where a cut on ``D`` alone would collapse.  A
    first-order tail cut on ``D`` alone makes exactly that mistake, and it turns
    ``sin(theta)`` negative.
    """
    from scipy.special import zeta

    E = D + alpha
    n_s = max(int(np.ceil(_MATSUBARA_CUT * E / step - 0.5)), 0)
    e = step * (np.arange(n_s) + 0.5)
    body = float(np.sum(_matsubara_sin(e, D, alpha) - D / e))
    Q = _sin_series_table()
    kk, jj = np.indices(Q.shape)
    b = np.sum(Q * (D / E) ** np.maximum(kk - jj, 0) * (alpha / E) ** jj, axis=1)
    k = np.arange(2, Q.shape[0])
    tail = float(np.sum(b[2:] * (E / step) ** k * zeta(k, n_s + 0.5)))
    edge = 0.0
    if np.isfinite(eps_D):
        edge = float(eps_D * np.sum(b[2:] * (E / eps_D) ** k / (k - 1)))
    return step * (body + tail) - edge


def _ladder(abs_eps: NDArray[np.float64], Delta: float, n_min: int) -> NDArray[np.float64]:
    """Ascending energy ladder containing ``abs_eps``, dense enough to track branches.

    Parameters
    ----------
    abs_eps : ndarray
        Requested absolute energies.
    Delta : float
        Order parameter, used to set the ladder's natural scale.
    n_min : int
        Minimum number of auxiliary rungs.

    Returns
    -------
    ndarray
        Sorted unique energies starting at zero.

    Notes
    -----
    The requested energies alone are not a safe path: continuity-based branch
    selection needs steps small compared with the scale over which the roots
    move, and a caller asking for a handful of widely spaced points (or a single
    scalar) would otherwise jump branches at the gap edge.  Auxiliary rungs are
    therefore always inserted, and the sweep always starts at zero where the
    solution is known analytically.
    """
    top = float(np.max(abs_eps)) if abs_eps.size else Delta
    top = max(top, 2.0 * Delta)
    aux = np.linspace(0.0, top, max(n_min, 4 * abs_eps.size + 1))
    return np.unique(np.concatenate([[0.0], aux, abs_eps]))


def pair_angle(
    eps: NDArray[np.float64] | float,
    Delta: float,
    alpha: float,
    *,
    matsubara: bool = False,
    n_ladder: int = 400,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """Solve the uniform Usadel equation for ``(sin theta, cos theta)``.

    Parameters
    ----------
    eps : float or array_like
        Energy [same unit as ``Delta``].  Interpreted as a real energy unless
        ``matsubara`` is True, in which case these are the Matsubara energies
        ``eps_n`` and the equation is evaluated at ``i eps_n``.
    Delta : float
        Order parameter [energy].  Must be positive.
    alpha : float
        Elastic spin-flip pair-breaking rate [energy].  Zero recovers BCS.
    matsubara : bool, optional
        Evaluate on the imaginary axis.  Default False.
    n_ladder : int, optional
        Minimum number of auxiliary energies used for branch tracking on the
        real axis.  Ignored in the Matsubara case.  Default 400.

    Returns
    -------
    sin_theta, cos_theta : ndarray
        Complex arrays shaped like ``eps``.

    Notes
    -----
    ``sin`` and ``cos`` are returned rather than ``theta`` deliberately.
    Recovering them from ``theta = arcsin(sin theta)`` loses the branch: for
    ``|sin theta| > 1``, which happens throughout the sub-gap region,
    ``cos(arcsin(x))`` can come back with the wrong sign and the density of
    states silently changes character.

    Real axis.  Only ``|eps|`` is solved for, and ``eps < 0`` returns the
    value at ``|eps|``.  That is not the retarded function there, which is the
    complex conjugate: conjugating Eq. 2.6 shows ``theta(-eps) = theta(eps)^*``.
    The density of states ``Re[cos theta]`` is even either way.  Callers that
    need the signed functions conjugate for ``eps < 0``, as
    ``usadel_conductivity._coherence_at`` does; taking this evenness for the
    symmetry of the coherence factors would put the wrong sign on ``Im n`` and
    ``Im p`` at negative energy.  The sweep
    starts at ``eps = 0``, where Eq. 2.6 reduces to
    ``cos(theta) (Delta - alpha sin(theta)) = 0``; for ``alpha < Delta`` the
    second factor cannot vanish for physical ``|sin theta| <= 1``, so
    ``cos(theta) = 0`` and ``sin(theta) = 1``.  That exact starting point plus a
    dense ladder keeps the solution on one sheet across the gap edge.

    Matsubara axis.  No tracking is needed: with imaginary argument the physical
    root is the unique one with ``sin theta`` real in ``(0, 1]``, so it is
    selected directly.
    """
    eps_arr = np.atleast_1d(np.asarray(eps, dtype=np.float64))
    if Delta <= 0:
        raise ValueError(f"Delta must be positive, got {Delta}")
    a = alpha / Delta

    if matsubara:
        sin_out = _matsubara_sin(eps_arr, Delta, alpha)
        u = 1j * eps_arr / Delta
        return sin_out.astype(np.complex128), _cos_from_sin(
            sin_out.astype(np.complex128), u, a
        )

    abs_eps = np.abs(eps_arr)
    if a == 0.0:
        # Retarded continuation: eps -> eps + i.eta with eta -> 0+.  Without the
        # infinitesimal, sqrt(1 - u^2) takes the principal branch above the gap,
        # which returns +i.sqrt(u^2 - 1) and flips the sign of cos(theta), so
        # Re[cos theta] comes out negative and the density of states is clipped to
        # zero.  The iota selects the physical sheet on which N/N_0 -> 1 as
        # |eps| -> infinity.
        u = abs_eps / Delta + 1j * _ETA
        sin_t = 1.0 / np.sqrt(1.0 - u * u)
        return sin_t, _cos_from_sin(sin_t, u, 0.0)

    path = _ladder(abs_eps, Delta, n_ladder)
    sin_path = np.empty(path.shape, dtype=np.complex128)
    previous = complex(1.0, 0.0)  # exact solution at eps = 0 for alpha < Delta
    for i, e in enumerate(path):
        u = complex(e / Delta)
        if e == 0.0:
            sin_path[i] = previous
            continue
        roots = _pair_angle_roots(u, a)
        cos_r = _cos_from_sin(roots, u, a)
        ok = np.isfinite(cos_r) & (cos_r.real >= -1e-9)
        cand = roots[ok] if ok.any() else roots
        sin_path[i] = cand[int(np.argmin(np.abs(cand - previous)))]
        previous = complex(sin_path[i])

    # The requested energies are rungs of the ladder by construction, so look them
    # up exactly rather than interpolating: sin(theta) turns over sharply at the
    # gap edge and linear interpolation there would round it off.
    idx = np.searchsorted(path, abs_eps)
    sin_out = sin_path[idx]
    u_out = abs_eps / Delta + 0j
    return sin_out, _cos_from_sin(sin_out, u_out, a)


def usadel_dos(
    eps: NDArray[np.float64] | float,
    Delta: float,
    alpha: float,
) -> NDArray[np.float64]:
    """Normalised quasiparticle density of states ``N(eps)/N_0``.

    Parameters
    ----------
    eps : float or array_like
        Energy [same unit as ``Delta``].
    Delta : float
        Order parameter [energy].
    alpha : float
        Pair-breaking rate [energy].

    Returns
    -------
    ndarray
        ``Re[cos(theta)]``, clipped at zero.

    Notes
    -----
    Unlike the Dynes form this vanishes identically below
    :func:`spectral_gap`, which is the property that lets a resonator fit
    distinguish a displaced edge from a filled gap: a hard edge implies zero
    residual quasiparticle loss as T -> 0.
    """
    _, cos_t = pair_angle(eps, Delta, alpha)
    return np.clip(cos_t.real, 0.0, None)


def usadel_pair_weight(
    eps: NDArray[np.float64] | float,
    Delta: float,
    alpha: float,
) -> NDArray[np.float64]:
    """Pair (spectral current) weighting ``P(eps) = Im[sin^2(theta)]``.

    Parameters
    ----------
    eps : float or array_like
        Energy [same unit as ``Delta``].
    Delta : float
        Order parameter [energy].
    alpha : float
        Pair-breaking rate [energy].

    Returns
    -------
    ndarray
        ``Im[sin^2 theta]``, Zobrist Eq. 2.4, at ``|eps|`` (see
        :func:`pair_angle`), so even in ``eps``.  The retarded function is odd.

    Notes
    -----
    In the BCS limit this collapses to delta functions at ``eps = +/- Delta``,
    i.e. all the spectral current sits at the gap edge.  Pair breaking spreads it
    over a finite range starting at ``Omega_g``.
    """
    sin_t, _ = pair_angle(eps, Delta, alpha)
    return np.imag(sin_t ** 2)


def gap_self_consistent(
    T: float,
    T_c: float,
    alpha: float,
    *,
    Theta_D: float = 252.0,
    Delta_guess: float | None = None,
    tol: float = float(np.finfo(float).eps),
    max_iter: int = 200,
) -> float:
    """Solve the Matsubara self-consistency relation for ``Delta(T)``.

    Parameters
    ----------
    T : float
        Temperature [K].
    T_c : float
        Clean (pair-breaking-free) critical temperature [K].  With ``alpha > 0``
        the film's actual, measurable T_c is lower; see :func:`suppressed_tc`.
    alpha : float
        Pair-breaking rate [J].
    Theta_D : float, optional
        Debye temperature [K], setting the Matsubara cutoff.  Default 252 K
        (hafnium).  ``np.inf`` gives the weak-coupling limit.  The result is
        weakly sensitive to this; see Notes.
    Delta_guess : float, optional
        Starting value [J].  Defaults to the BCS zero-temperature gap.
    tol : float, optional
        Convergence tolerance on ``Delta``: brentq's ``xtol`` is
        ``4 tol Delta_guess``, on top of its own ``4 eps |Delta|``.  Default
        machine epsilon.
    max_iter : int, optional
        Iteration cap.

    Returns
    -------
    float
        ``Delta(T)`` [J].  Zero if no superconducting solution exists, i.e. above
        the pair-breaking-suppressed T_c.

    Raises
    ------
    ValueError
        If ``k_B Theta_D < 4 (4 Delta_guess + alpha)``, where the cutoff is too
        close to the gap for the edge series (and for weak coupling).

    Notes
    -----
    Implements Zobrist Eq. 2.7,

        Delta = 2 pi k_B T / [log(T/T_c) + psi(n_c + 3/2) - psi(1/2)]
                * sum_{n=0}^{n_c} sin(theta(i eps_n))

    with ``eps_n = (2n+1) pi k_B T`` and ``n_c = floor(Theta_D/(2 pi T) - 1/2)``,
    i.e. a cutoff at the Debye energy ``hbar omega_D = k_B Theta_D``, except for
    how the cutoff is applied (see below).

    ``Delta`` appears on both sides through ``theta``, so this is genuinely
    implicit; it is solved by brentq on the scalar residual.

    The digamma difference is ``sum_{n=0}^{n_c} 2 pi k_B T/eps_n``, so the
    relation is equivalently

        Delta log(T/T_c) = 2 pi k_B T sum_{n=0}^{n_c} [sin(theta_n) - Delta/eps_n].

    For ``alpha = 0`` the summand falls as ``Delta^3/eps_n^3`` and the cutoff
    barely matters.  For ``alpha > 0`` it falls only as ``alpha Delta/eps_n^2``, so
    the truncated remainder moves ``Delta`` by ``alpha/(2 pi k_B T (n_c + 1))``
    relative, ~``alpha/(k_B Theta_D)``.  That is ~1.2e-4 for
    ``alpha/Delta_0 = 0.028`` (T_c = 0.6 K, Theta_D = 252 K).  The integer ``n_c``
    jumps as ``T`` changes, so the shift carries a sawtooth in ``T`` whose relative
    peak-to-peak amplitude is that shift times ``2 pi T/Theta_D``, of order 1e-7 at
    40 mK.  With the sum truncated there, ``Delta(T)`` comes out *above*
    ``Delta_0`` at the lowest temperatures, by an amount of the same order.  The ratio
    ``sigma_2(T)/sigma_2(T_0)`` in a frequency fit does not cancel that, since
    it is temperature dependent.

    The cutoff is therefore applied as the continuum edge ``eps_D = k_B Theta_D``
    (where ``eps_{n_c}`` lands on average):

        Delta log(T/T_c) = 2 pi k_B T sum_{n=0}^{inf} [sin(theta_n) - Delta/eps_n]
                           - int_{eps_D}^{inf} [sin(theta) - Delta/eps] d eps

    This is the hard cutoff averaged over the position of its last term.  It
    keeps the ``alpha/(k_B Theta_D)`` dependence on the Debye temperature but
    is smooth in ``T``, ``alpha`` and ``Theta_D``.  With ``Theta_D = inf`` it is
    the weak-coupling limit, in which ``T_c`` suppression is exactly
    Abrikosov-Gor'kov (see :func:`suppressed_tc`).  :func:`_matsubara_gap_sum`
    evaluates the right side to double precision.

    The dependence on ``Theta_D`` is only ~``alpha/(k_B Theta_D)``, well under
    a percent for a factor of two.  That is worth knowing because the Debye
    temperature of an alloy film is often not precisely known.

    Two further details.  Above the cut, ``sin(theta)`` is summed as an exact
    series (:func:`_matsubara_gap_sum`).  Expanding it only to first order in
    ``alpha`` would leave a relative error ``(alpha/eps)^2`` per term.  At low
    temperature, where the cut is ~50 Delta, that is < 1e-9 in ``Delta``.  Near
    ``T_c``, though, ``Delta -> 0``, the cut falls to ``50 alpha``, and the error
    integrates to ``1/(2 * 50^2) = 2e-4`` of the linearised equation, which puts
    :func:`suppressed_tc` 2-3e-4 low against Abrikosov-Gor'kov (0.17 mK at
    ``alpha/Delta_0 = 0.088`` for T_c ≈ 0.6 K).  And the default tolerance is
    machine epsilon: a looser ``xtol = 1e-10 * 4 Delta_guess`` is a 4e-10
    relative bound, although brentq's superlinear finish usually lands far
    inside it (5e-13 at ``alpha/Delta_0 = 0.028``, 8e-11 at 0.087).
    """
    if T <= 0:
        T = 1e-6
    step = 2.0 * np.pi * K_B * T  # eps_n = step (n + 1/2)
    eps_D = K_B * Theta_D
    log_t = np.log(T / T_c)

    def residual(D: float) -> float:
        """Right side minus left side of the gap equation [J]; zero at the solution."""
        if D <= 0:
            return -1.0
        return _matsubara_gap_sum(D, alpha, step, eps_D) - D * log_t

    hi = float(Delta_guess if Delta_guess is not None else BCS_RATIO * K_B * T_c) * 4.0
    if eps_D < 4.0 * (hi + alpha):
        raise ValueError(
            f"Theta_D = {Theta_D} K is too close to the gap: need k_B Theta_D >= "
            f"4 (4 Delta_guess + alpha) = {4.0 * (hi + alpha) / K_B:.3g} K"
        )
    lo = hi * 1e-8
    # Bracket then bisect on the scalar residual instead of iterating the map.
    # The damped fixed point needed O(100) passes over the full Matsubara sum;
    # brentq converges in ~15, and a sign change is guaranteed whenever a
    # superconducting solution exists because residual(0+) > 0 (the sum saturates
    # at s = 1 as D grows relative to eps_n) while residual(hi) < 0.
    if residual(lo) <= 0.0:
        return 0.0
    if residual(hi) >= 0.0:
        return hi
    import scipy.optimize

    return float(scipy.optimize.brentq(residual, lo, hi, xtol=tol * hi, maxiter=max_iter))


def suppressed_tc(
    T_c_clean: float,
    alpha: float,
    *,
    Theta_D: float = 252.0,
    n_bisect: int = 50,
) -> float:
    """Physical critical temperature of a film with pair breaking.

    Parameters
    ----------
    T_c_clean : float
        The ``T_c`` argument taken by :func:`gap_self_consistent`, i.e. the
        pair-breaking-*free* critical temperature [K].
    alpha : float
        Pair-breaking rate [J].
    Theta_D : float, optional
        Debye temperature [K].  Default 252.
    n_bisect : int, optional
        Bisection iterations.  Default 50.

    Returns
    -------
    float
        Highest temperature at which a superconducting solution survives [K].

    Notes
    -----
    **This is the function to reach for before quoting any reduced gap ratio.**
    ``gap_self_consistent`` takes the clean ``T_c``, not the measured one: near
    the transition its relation reduces to the Abrikosov-Gor'kov result

        log(T_c_clean / T_c) = psi(1/2 + alpha / (2 pi k_B T_c)) - psi(1/2)

    so passing a measured ``T_c`` as that argument silently models a film whose
    actual ``T_c`` is *lower* than the measurement.  At ``alpha/Delta_0 = 0.1``
    the suppression is 13%, the same size as the gap-ratio anomalies such a
    model is used to test, so ``Delta_0/(k_B T_c)`` and ``Omega_g/(k_B T_c)``
    computed against the argument rather than against this value are not
    comparable with anything measured.  The reference implementation, N.
    Zobrist's ``superconductivity`` package
    (https://github.com/zobristnicholas/superconductivity, MIT), makes the same
    choice and warns about it in ``Stack.update_tc``
    (``src/superconductivity/multilayer/stack.py`` L394–398,
    https://github.com/zobristnicholas/superconductivity/blob/1a87c7dbc540652ead6e1803ecae243c5728c4ac/src/superconductivity/multilayer/stack.py#L394-L398).

    Found by bisecting on the existence of a solution rather than from the
    analytic formula above, so it reports what the solver in use actually does.
    Cheap: near ``T_c`` only a few dozen Matsubara terms are solved.
    """
    lo, hi = 0.02 * T_c_clean, 1.05 * T_c_clean
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        if gap_self_consistent(mid, T_c_clean, alpha, Theta_D=Theta_D) > 0.0:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


__all__ = [
    "BCS_RATIO",
    "K_B",
    "gap_self_consistent",
    "pair_angle",
    "spectral_gap",
    "suppressed_tc",
    "usadel_dos",
    "usadel_pair_weight",
]
