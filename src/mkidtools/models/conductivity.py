"""Dynes-broadened Mattis-Bardeen complex conductivity.

Computes σ₁/σ_n (dissipative) and σ₂/σ_n (reactive) from the generalized
Mattis-Bardeen integrals with Dynes disorder broadening Γ.

Uses the Li et al. (arXiv:2502.19818v2) convention:
- Principal branch sqrt: Re[√z] ≥ 0
- sgn(E) prefactor on coherence factors
- σ₂ integral yields a negative value (inductive response); we return
  the physical |σ₂|/σ_n (positive) since all observables use ratios.

All kernel functions work in reduced units:
    e = E/Δ,  t = k_BT/Δ,  w = hf/Δ,  g = Γ/Δ

References
----------
- Li et al., arXiv:2502.19818v2, Sec. 3 (supplement)
- N. Zobrist, *Improving the Resolving Power of Ultraviolet to Near-Infrared
  Microwave Kinetic Inductance Detectors*, PhD thesis,
  University of California, Santa Barbara (2022), Eq. 2.14
- D. C. Mattis and J. Bardeen, Phys. Rev. 111, 412 (1958)
- S. B. Nam, Phys. Rev. 156, 470 (1967)
- N. Zobrist, superconductivity, https://github.com/zobristnicholas/superconductivity (MIT):
  this module reimplements ``complex_conductivity.dynes_integral`` and its Dynes kernels with
  the same reduced variables and quadrature recipe
  (https://github.com/zobristnicholas/superconductivity/blob/1a87c7dbc540652ead6e1803ecae243c5728c4ac/src/superconductivity/complex_conductivity.py#L357-L429).
"""

from __future__ import annotations

import cmath
import functools
import math

import numpy as np
import scipy.integrate
from numpy.typing import NDArray

from mkidtools.models.gap import K_B

# Planck constant [J·s]
H_PLANCK: float = 6.62607015e-34

# Minimum Γ/Δ to avoid BCS singularities (used when Gamma=0 is requested)
_GAMMA_FLOOR = 1e-8


# ---------------------------------------------------------------------------
# Coherence factors
# ---------------------------------------------------------------------------


def coherence_factors(
    e: float | NDArray,
    g: float,
) -> tuple[NDArray, NDArray]:
    """Compute Dynes-broadened coherence factors n(e) and p(e).

    Uses the Li et al. convention: sgn(e) prefactor, principal branch sqrt
    (Re ≥ 0).

    Parameters
    ----------
    e : float or array_like
        Reduced energy E/Δ.
    g : float
        Reduced Dynes broadening Γ/Δ.

    Returns
    -------
    n, p : complex ndarray
        Coherence factors at each energy.
    """
    e = np.asarray(e, dtype=np.float64)
    sign_e = np.sign(e)
    # For e = 0 exactly, sgn(0) = 0 by convention — but this is a measure-zero
    # point in the integral, so it doesn't affect results.

    z = (e + 1j * g) ** 2 - 1.0  # reduced: Δ = 1
    # Principal branch sqrt: Re ≥ 0
    sqrt_z = np.lib.scimath.sqrt(z)

    n = sign_e * (e + 1j * g) / sqrt_z
    p = sign_e * 1.0 / sqrt_z  # Δ = 1 in reduced units
    return n, p


# ---------------------------------------------------------------------------
# Fermi function (tanh form for numerical stability)
# ---------------------------------------------------------------------------


def _fermi(e: float, t: float) -> float:
    """Fermi-Dirac distribution in reduced units: f(e, t) = 1/(1 + exp(e/t)).

    Uses tanh form to avoid overflow for large |e/t|.

    Parameters
    ----------
    e : float
        Reduced energy E/Δ.
    t : float
        Reduced temperature k_BT/Δ.
    """
    if t <= 0:
        # T = 0: step function
        if e < 0:
            return 1.0
        elif e > 0:
            return 0.0
        else:
            return 0.5
    return 0.5 * (1.0 - math.tanh(e / (2.0 * t)))


def _logistic(x: float) -> float:
    """1/(1 + exp(x)) with full relative precision in both tails."""
    if x > 0.0:
        q = math.exp(-x)
        return q / (1.0 + q)
    return 1.0 / (1.0 + math.exp(x))


def _fermi_diff(e: float, w: float, t: float) -> float:
    """Thermal factor f(e) − f(e+w) of the σ₁ integrand, without cancellation.

    Uses the identity f(e) − f(e+w) = f(e)·f(−e−w)·(1 − e^{−w/t}).  Each
    factor is a logistic evaluated in its stable branch, so the relative
    error stays ~1e-16 at any temperature.  The difference form
    ``_fermi(e) - _fermi(e + w)`` has a relative error growing like
    1e-16·e^{|e|/t}.  That is harmless at a typical fitted Dynes Γ (≤ 5e-10
    in σ₁ down to T/T_c = 0.03), but in the clean limit (Γ/Δ = 1e-8, σ₁ ≲
    1e-12) it puts σ₁ off by 2 % at T/T_c = 0.04.

    Parameters
    ----------
    e : float
        Reduced energy E/Δ.
    w : float
        Reduced photon energy ħω/Δ (> 0).
    t : float
        Reduced temperature k_BT/Δ.
    """
    if t <= 0:
        return 1.0 if -w < e < 0.0 else (0.5 if e == 0.0 or e == -w else 0.0)
    return _logistic(e / t) * _logistic(-(e + w) / t) * -math.expm1(-w / t)


# ---------------------------------------------------------------------------
# Mattis-Bardeen integration kernels (scalar, for use with quad)
# ---------------------------------------------------------------------------


def _sigma1_kernel(e: float, t: float, w: float, g: float) -> float:
    """σ₁ integrand in reduced units.

    K₁(e) = [f(e) − f(e+w)] × [Re(n_e)·Re(n_{e+w}) + Re(p_e)·Re(p_{e+w})] / w

    Notes
    -----
    Written with :mod:`cmath`/:mod:`math` on Python scalars rather than numpy
    scalar functions.  ``quad`` calls this ~10³ times per conductivity
    evaluation and the conductivity is the bottleneck of every temperature
    fit; a version using numpy scalar functions is ~12× slower for bit-identical integrals.
    ``cmath.sqrt`` and ``np.lib.scimath.sqrt`` both return the principal
    branch (Re ≥ 0), which is the Li et al. convention used here.
    """
    # Coherence factors at e and e+w
    c_e = complex(e, g)
    sqrt_e = cmath.sqrt(c_e * c_e - 1.0)
    sign_e = 0.0 if e == 0.0 else math.copysign(1.0, e)

    ew = e + w
    c_ew = complex(ew, g)
    sqrt_ew = cmath.sqrt(c_ew * c_ew - 1.0)
    sign_ew = 0.0 if ew == 0.0 else math.copysign(1.0, ew)

    n_e = sign_e * c_e / sqrt_e
    p_e = sign_e / sqrt_e
    n_ew = sign_ew * c_ew / sqrt_ew
    p_ew = sign_ew / sqrt_ew

    coherence = n_e.real * n_ew.real + p_e.real * p_ew.real

    result = _fermi_diff(e, w, t) * coherence / w

    # Guard against NaN from 0 * inf at singularities
    if result != result:
        return 0.0
    return result


def _sigma2_kernel(e: float, t: float, w: float, g: float) -> float:
    """σ₂ integrand in reduced units (Li et al. form).

    K₂(e) = [1 − 2f(e+w)] × [Im(n_e)·Re(n_{e+w}) + Im(p_e)·Re(p_{e+w})] / w

    See :func:`_sigma1_kernel` for why this uses :mod:`cmath` scalars.
    """
    c_e = complex(e, g)
    sqrt_e = cmath.sqrt(c_e * c_e - 1.0)
    sign_e = 0.0 if e == 0.0 else math.copysign(1.0, e)

    ew = e + w
    c_ew = complex(ew, g)
    sqrt_ew = cmath.sqrt(c_ew * c_ew - 1.0)
    sign_ew = 0.0 if ew == 0.0 else math.copysign(1.0, ew)

    n_e = sign_e * c_e / sqrt_e
    p_e = sign_e / sqrt_e
    n_ew = sign_ew * c_ew / sqrt_ew
    p_ew = sign_ew / sqrt_ew

    coherence = n_e.imag * n_ew.real + p_e.imag * p_ew.real
    # 1 − 2f(e+w) = tanh((e+w)/2t), evaluated directly rather than via _fermi
    fermi_factor = math.tanh(ew / (2.0 * t)) if t > 0 else 1.0 - 2.0 * _fermi(ew, t)

    result = fermi_factor * coherence / w

    if result != result:
        return 0.0
    return result


# ---------------------------------------------------------------------------
# Full conductivity computation
# ---------------------------------------------------------------------------

# Integration bounds in reduced units
_E_MAX = 100.0
# quad subinterval limit, per panel
_QUAD_LIMIT = 200
# Default tolerances: a purely relative criterion on each integral (see the
# Notes of complex_conductivity).  An absolute default cannot be right for
# both integrals: σ₂ is O(1) while the thermal σ₁ is ~1e-6 at T/T_c ~ 0.1 and
# falls as e^{−Δ/k_BT}.  quad's own 1.49e-8 left σ₁ several per cent wrong.
_QUAD_EPSABS = 0.0
_QUAD_EPSREL = 1e-10
# Smallest epsrel quad accepts when epsabs = 0 (50 × machine epsilon).
_EPSREL_MIN = 50.0 * 2.220446049250313e-16
# The above-gap σ₁ panel is split at e = 1 + _THERMAL_CUT·t: past it the Fermi
# factor is < e^{−40} of its gap-edge value.
_THERMAL_CUT = 40.0
# Geometric ratio of the sub-panels in s = |e − edge|^{1/2} (see _panels).
_EDGE_RATIO = 4.0
# Relative resolution of the kernel at distance δ from a gap edge e₀: e = e₀ ± δ
# is stored to ~1e-16 absolute, so the edge factor (δ + ig) is only known to
# ~_EDGE_ULP/|δ + ig| relative (a few ulp for |e₀| + w ≲ 5, with margin).
_EDGE_ULP = 3e-15


def _edge_integrand(s: float, kernel, e0: float, direction: float,
                    t: float, w: float, g: float) -> float:
    """``kernel`` near the gap edge ``e0``, in the variable s with e = e0 + direction·s²."""
    return 2.0 * s * kernel(e0 + direction * s * s, t, w, g)


def _edge_panels(kernel, e0: float, direction: float, d_lo: float, d_hi: float,
                 t: float, w: float, g: float) -> list:
    """quad panels for ∫ kernel de over e = e0 + direction·δ, δ ∈ [d_lo, d_hi].

    Integrated in s = δ^{1/2} and split at s = √g·4^k.  Each panel carries a
    relative-tolerance floor _EDGE_ULP/max(s_a², g), the precision to which the
    kernel is known on it (s_a is the panel's lower end).
    """
    args = (kernel, e0, direction, t, w, g)
    s_a, s_hi = math.sqrt(d_lo), math.sqrt(d_hi)
    s_b = math.sqrt(g)
    while s_b <= s_a:
        s_b *= _EDGE_RATIO
    out = []
    while s_b < s_hi:
        out.append((_edge_integrand, s_a, s_b, args, _EDGE_ULP / max(s_a * s_a, g)))
        s_a, s_b = s_b, _EDGE_RATIO * s_b
    out.append((_edge_integrand, s_a, s_hi, args, _EDGE_ULP / max(s_a * s_a, g)))
    return out


def _panels(kernel, lo: float, hi: float, points, edges, t: float, w: float, g: float):
    """Split [lo, hi] at ``points`` into quad panels, substituting near gap edges.

    Parameters
    ----------
    kernel : callable
        ``kernel(e, t, w, g)``, the integrand in e.
    lo, hi : float
        Integration range in reduced energy.
    points : iterable of float
        Breakpoints; those outside (lo, hi) are ignored.  Must include every
        edge inside (lo, hi).
    edges : iterable of float
        The kernel's gap edges, inside or outside [lo, hi].
    t, w, g : float
        Reduced temperature, photon energy and Dynes parameter.

    Returns
    -------
    panels : list of (func, a, b, args, epsrel_floor)
        ``quad(func, a, b, args=args)`` for each; their sum is ∫_lo^hi kernel de.

    Notes
    -----
    Near a gap edge e₀, with δ = |e − e₀|, the coherence factors go as δ^{−1/2}
    above the edge and as the Dynes tail g·δ^{−3/2} below it.  Both are rounded
    off at δ ~ g, where there are complex singularities at δ = ±ig.  QUADPACK
    treats a panel end near such a point as a true singularity and extrapolates
    the bisection sequence (Wynn ε).  That breaks down once bisection reaches
    the g scale: quad reports "roundoff error" or "probably divergent" and
    returns results off by up to ~1 % at *any* tolerance.  Worse, a long
    panel's first Gauss–Kronrod nodes can miss the δ ~ g structure altogether.

    So every panel closer to an edge than its own length is integrated in
    s = δ^{1/2}, anchored at that edge (whether or not the edge is the panel
    end: a breakpoint such as e = −w can sit 1e-9 from the edge at −1 when
    ħω ≈ Δ).  There both behaviours are bounded: a bump of width √g at s = 0,
    then a constant or an s^{−2} tail.  The panel is also split geometrically
    at s = √g·4^k, which keeps the singularities at |s| ≈ √g about one panel
    length from every sub-panel.  Each integrand is then analytic on its
    sub-panel, a single 21-point rule usually converges, and nothing is left
    to extrapolate.  A panel near an edge at each end is split at its midpoint.
    """
    edges = tuple(edges)
    cuts = sorted({lo, hi, *(p for p in points if lo < p < hi)})
    panels = []
    for a, b in zip(cuts[:-1], cuts[1:], strict=False):
        length = b - a
        if not length > 0.0:
            continue
        below = max((x for x in edges if x <= a), default=-math.inf)
        above = min((x for x in edges if x >= b), default=math.inf)
        d_below, d_above = a - below, above - b
        near_below, near_above = d_below < length, d_above < length
        if near_below and near_above:
            m = 0.5 * (a + b)
            panels += _edge_panels(kernel, below, 1.0, d_below, m - below, t, w, g)
            panels += _edge_panels(kernel, above, -1.0, d_above, above - m, t, w, g)
        elif near_below:
            panels += _edge_panels(kernel, below, 1.0, d_below, b - below, t, w, g)
        elif near_above:
            panels += _edge_panels(kernel, above, -1.0, d_above, above - a, t, w, g)
        else:
            panels.append((kernel, a, b, (t, w, g), 0.0))
    return panels


def _integrate_panels(panels, epsabs: float, epsrel: float) -> float:
    """Sum of quad over ``panels``, the first panel being the dominant one.

    Panel p is converged to max(epsabs, epsrel·|running total|)/n_panels
    absolute or max(epsrel, floor_p) relative, whichever is looser.  With the
    dominant panel first, the absolute floor stops quad from chasing relative
    accuracy on panels that are negligible or cancel internally; floor_p (see
    :func:`_edge_panels`) stops it chasing precision the kernel does not have.
    The error of the sum stays ≲ epsabs + 2·epsrel·Σ|I_p| + Σ floor_p·|I_p|.
    """
    epsrel = max(epsrel, _EPSREL_MIN)
    n = len(panels)
    total = 0.0
    for func, a, b, args, floor in panels:
        val, _ = scipy.integrate.quad(
            func, a, b, args=args, limit=_QUAD_LIMIT,
            epsabs=max(epsabs, epsrel * abs(total)) / n, epsrel=max(epsrel, floor),
        )
        total += val
    return total


def _anchored_at(p, e0: float, direction: float) -> bool:
    """Whether panel ``p`` is integrated from the edge ``e0`` in ``direction``."""
    return p[0] is _edge_integrand and p[3][1] == e0 and p[3][2] == direction


def _sigma1_integral(t: float, w: float, g: float, epsabs: float, epsrel: float) -> float:
    """σ₁/σ_n = ∫ K₁ de in reduced units (see :func:`_sigma1_kernel`).

    Uses K₁(e) = K₁(−e−w): Re n is even in e, Re p is odd, and
    f(e) − f(e+w) is invariant under e → −e−w.  So σ₁ = 2∫_{−w/2}^{E_MAX} K₁,
    which also keeps every thermal factor on the side where it is a small
    number computed to full relative precision.  Breakpoints: gap edges at
    1 − w and 1; the Fermi crossover at 0; the thermal cutoff 1 + 40t.  The
    omitted sliver ∫_{E_MAX−w}^{E_MAX} K₁ is ~e^{−99/t}.
    """
    edges = (-1.0 - w, -1.0, 1.0 - w, 1.0)
    points = [0.0, 1.0 - w, 1.0, 1.0 + _THERMAL_CUT * t]
    panels = _panels(_sigma1_kernel, -0.5 * w, _E_MAX, points, edges, t, w, g)
    # Dominant first: the panels above the gap edge e = 1 carry the thermal
    # quasiparticles, which dominate σ₁ except deep in the ground state.
    panels.sort(key=lambda p: not _anchored_at(p, 1.0, 1.0))
    return 2.0 * _integrate_panels(panels, epsabs, epsrel)


def _sigma2_integral(t: float, w: float, g: float, epsabs: float, epsrel: float) -> float:
    """Li et al. σ₂ integral ∫ K₂ de (negative; see :func:`_sigma2_kernel`).

    Breakpoints: gap edges at ±1 and ±1 − w; the sgn()/tanh sign changes at
    e = 0 and e = −w.  The dominant panels are those in [1 − w, 1] (paired
    states below the gap scattered above it, the Mattis–Bardeen σ₂ window).
    """
    edges = (-1.0 - w, -1.0, 1.0 - w, 1.0)
    panels = _panels(_sigma2_kernel, -_E_MAX, _E_MAX, [*edges, -w, 0.0], edges, t, w, g)
    panels.sort(key=lambda p: not (
        _anchored_at(p, 1.0 - w, 1.0) or _anchored_at(p, 1.0, -1.0)
        or (p[0] is not _edge_integrand and 1.0 - w <= p[1] and p[2] <= 1.0)
    ))
    return _integrate_panels(panels, epsabs, epsrel)


def complex_conductivity(
    T: float,
    Delta: float,
    Gamma: float,
    omega: float,
    epsabs: float = _QUAD_EPSABS,
    epsrel: float = _QUAD_EPSREL,
) -> tuple[float, float]:
    """Compute the complex conductivity σ₁/σ_n and σ₂/σ_n.

    Parameters
    ----------
    T : float
        Temperature [K].
    Delta : float
        Superconducting gap Δ(T) [J].  Must be > 0.
    Gamma : float
        Dynes broadening parameter [J].  Use 0 for clean BCS
        (a small floor is applied internally).
    omega : float
        Angular probe frequency 2πf [rad/s].
    epsabs, epsrel : float, optional
        Absolute and relative tolerances for each of the σ₁ and σ₂ integrals
        (reduced units): an integral is accepted when its estimated error is
        below max(epsabs, epsrel·|integral|).  The default is relative only,
        epsrel = 1e-10.  ``epsrel`` is clamped to ≥ 50 machine epsilon, the
        smallest value quad accepts.

    Returns
    -------
    sigma1_over_sigma_n : float
        Dissipative conductivity ratio σ₁/σ_n.
    sigma2_over_sigma_n : float
        Reactive conductivity ratio |σ₂|/σ_n (positive, physical convention).

    Raises
    ------
    ValueError
        If Delta <= 0 or omega <= 0.

    Notes
    -----
    Each integral is split into panels at every feature of its integrand:
    the gap edges at ±1 and ±1 − w, the sign changes of sgn(e) and of the
    thermal factor at e = 0 and e = −w, and (σ₁) the thermal cutoff 1 + 40t.
    Panels near a gap edge are integrated in s = |e − edge|^{1/2} and split
    geometrically on the Dynes scale (:func:`_panels`), and σ₁ is folded onto
    e ≥ −w/2 by its particle–hole symmetry (:func:`_sigma1_integral`).  The
    tolerance criterion above holds up to that bookkeeping: see
    :func:`_integrate_panels` for the per-panel split.

    Why the panels: the simpler approach, one ``quad`` call per integral over
    [−E_MAX, E_MAX] with only the four gap edges as breakpoints and quad's
    default tolerances (epsabs = epsrel = 1.49e-8), has two failure modes, both
    on σ₁ and both silent:

    * The absolute tolerance is comparable to the thermal σ₁ itself
      (σ₁/σ_n ≈ 2e-7 to 1e-6 at T/T_c ≈ 0.1 and ħω/Δ ≈ 0.25, for Γ/Δ = 1e-4
      to 1e-3), so σ₁ is sporadically wrong by up to
      ~3 % at T/T_c ≈ 0.1, and by up to ~90 % for Γ/Δ ≲ 1e-4 at
      T/T_c ≲ 0.08, a spike pattern a minimiser can exploit.
    * Independently of tolerance, qagp's extrapolation breaks down on the
      Dynes-rounded gap-edge peaks in ~1 % of (t, w, g) (reported as
      "roundoff error", then ignored): σ₁ off by up to ~1.5 %, e.g. at
      w ≈ 1.1, t = 0.27, g = 4.5e-4.

    Against a many-panel reference the present scheme agrees to ≲1e-12
    relative for both integrals and is 2–4× faster than that single-call
    default (1.7–2.2 ms against 4–7 ms per call over 7.5–300 mK for a film
    with T_c ≈ 0.5 K).
    """
    if Delta <= 0:
        raise ValueError(f"Delta must be > 0, got {Delta}")
    if omega <= 0:
        raise ValueError(f"omega must be > 0, got {omega}")

    hbar = H_PLANCK / (2.0 * np.pi)
    hf = hbar * omega  # energy of probe photon [J]

    # Reduced units
    t = K_B * T / Delta
    w = hf / Delta
    g = max(Gamma / Delta, _GAMMA_FLOOR)

    if w <= 0:
        raise ValueError(f"Probe frequency too low: hf/Delta = {w}")
    if w >= 2.0:
        raise ValueError(
            f"hf/Delta = {w:.3f} >= 2: pair-breaking regime not supported. "
            f"This model assumes hf << 2Δ (microwave readout)."
        )

    sigma1 = _sigma1_integral(t, w, g, epsabs, epsrel)
    sigma2_raw = _sigma2_integral(t, w, g, epsabs, epsrel)

    # σ₂ from the Li et al. integral is negative (inductive response).
    # Return the physical (positive) value.
    sigma2 = -sigma2_raw

    return float(sigma1), float(sigma2)


@functools.lru_cache(maxsize=8192)
def complex_conductivity_from_physical(
    T: float,
    T_c: float,
    bcs_ratio: float,
    gamma_ratio: float,
    f_probe: float,
    epsabs: float = _QUAD_EPSABS,
    epsrel: float = _QUAD_EPSREL,
) -> tuple[float, float]:
    """Convenience wrapper using physical parameters.

    Parameters
    ----------
    T : float
        Temperature [K].
    T_c : float
        Critical temperature [K].
    bcs_ratio : float
        Δ₀ / (k_B T_c).
    gamma_ratio : float
        Γ / Δ₀ (dimensionless).
    f_probe : float
        Probe frequency [Hz].
    epsabs, epsrel : float, optional
        Quadrature tolerances forwarded to :func:`complex_conductivity`.  They
        are part of the cache key, so results at different tolerances never
        alias.

    Returns
    -------
    sigma1_over_sigma_n, sigma2_over_sigma_n : float
        Conductivity ratios.

    Notes
    -----
    Memoized on the exact argument tuple.  This is a pure function of five
    scalars, and least-squares fitters re-request identical conductivities
    constantly: when the finite-difference Jacobian perturbs a parameter that
    does not enter σ (Q_i_floor, F·tanδ, P_c), every temperature's σ is
    unchanged.  Caching roughly halves the cost of a TLS + MB fit.  Call
    ``complex_conductivity_from_physical.cache_clear()`` to release the cache.
    """
    from mkidtools.models.gap import bcs_gap

    Delta_0 = bcs_ratio * K_B * T_c
    Delta_T = bcs_gap(T, T_c, bcs_ratio)
    Gamma = gamma_ratio * Delta_0
    omega = 2.0 * np.pi * f_probe

    if Delta_T <= 0:
        # Above T_c: normal state, σ₁ = σ_n, σ₂ = 0
        return 1.0, 0.0

    return complex_conductivity(T, Delta_T, Gamma, omega, epsabs=epsabs, epsrel=epsrel)
