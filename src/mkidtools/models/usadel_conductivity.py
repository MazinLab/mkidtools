"""Mattis-Bardeen complex conductivity with a Usadel pair-breaking density of states.

This is the Usadel counterpart to :mod:`mkidtools.models.conductivity`, which
uses the Dynes form.  The Mattis-Bardeen integrals are unchanged -- same kernels,
same Li et al. conventions, same reduced units -- and only the coherence factors
are replaced.

How the substitution works
--------------------------
The Mattis-Bardeen kernels need two complex coherence factors, ``n(e)`` (which
carries the quasiparticle density of states, ``N/N_0 = Re[n]``) and ``p(e)`` (the
pair amplitude).  These are exactly the retarded Usadel pair angle:

    n(e) = cos(theta(e))
    p(e) = -i sin(theta(e))

The factor of ``-i`` is not cosmetic: the Dynes
``p = sgn(e)/sqrt((e + i g)^2 - 1)`` is real above the gap where ``sin(theta)``
is imaginary, and dropping it silently swaps ``Re[p]`` for ``Im[p]`` in the
kernels.

Only ``e >= 0`` is tabulated.  Conjugating the Usadel equation shows that
``theta^*`` solves it at ``-e + i0``, so the retarded pair angle has
``theta(-e) = theta(e)^*`` and

    n(-e) = n(e)^*,    p(-e) = -p(e)^*

``Re n`` and ``Im p`` are even in energy, and ``Im n`` and ``Re p`` are odd.  The
Dynes factors have the same symmetry, and the Li et al. kernels were written
for it.  There the ``sgn(e)`` is what turns the principal square root into the
retarded function at ``e < 0``; here the conjugation does that job.

Getting this symmetry wrong is easy and silent.  Taking ``n(-e) = n(e)`` and
``p(-e) = -p(e)`` instead, i.e. ``n`` even and ``p`` odd as complex functions,
leaves the real parts right, so ``sigma_1`` is unaffected.  ``Im n`` and
``Im p``, which only ``sigma_2`` uses, then have the wrong sign at ``e < 0``.  In
BCS that half of the ``sigma_2`` integrand vanishes, so the error grows from zero
with the pair breaking.  ``sigma_2(a)/sigma_2(0) - 1`` comes out as ``-3.0 a`` at
6.5 GHz, against the correct ``-0.43 a`` (``-4a/(3 pi)`` as ``omega -> 0``), and
``sigma_2`` is 30 % low at ``a = 0.087``.  See
``docs/background/proximity-effect.md``.

Why the density of states is tabulated
--------------------------------------
The Dynes coherence factors are a closed-form expression, cheap enough to
evaluate inside the integrand.  The Usadel pair angle is the root of a quartic
solved along a continuity-tracked ladder, and the integration rule evaluates the
integrand at ~10^5 energies per conductivity.  Evaluating it per call would be
prohibitive, so ``n`` and ``p`` are tabulated once and interpolated.  The
integrals are then taken exactly for the interpolant (see
:func:`complex_conductivity_usadel`), so the table is the only approximation.

The tabulation is cheap because of a scaling property: in reduced units the pair
angle depends only on ``a = alpha/Delta`` and ``e = E/Delta``, so a single table
per ``a`` serves every temperature.  Note that ``a`` is still temperature
dependent -- ``alpha`` is a fixed material property while ``Delta(T)`` shrinks --
so the table is keyed on ``a``, not on the film.

The parameter that is *not* free
--------------------------------
The Dynes model fits ``Delta_0/(k_B T_c)`` as a free parameter.  Here it is
derived: :func:`usadel_delta0_and_alpha` solves the self-consistency relation for
``Delta_0`` given ``T_c`` and the single pair-breaking parameter ``alpha/Delta_0``.
That ``T_c`` is the clean (pair-breaking-free) critical temperature, not the measured
one; :func:`mkidtools.models.usadel.suppressed_tc` gives the measurable ``T_c`` it
implies.  The reduced activation energy that a resonator sees is then a
prediction, not an input.

References
----------
- N. Zobrist, *Improving the Resolving Power of Ultraviolet to Near-Infrared
  Microwave Kinetic Inductance Detectors*, PhD thesis,
  University of California, Santa Barbara (2022), Sec. 2.1.2, Eqs. 2.4-2.7.
- Li et al., arXiv:2502.19818v2, Sec. 3 -- the Mattis-Bardeen integral
  conventions reproduced here.
- See :mod:`mkidtools.models.usadel` for the pair-angle solver.
"""

from __future__ import annotations

import functools
import math

import numpy as np
import scipy.special
from numpy.typing import NDArray

from mkidtools.models.conductivity import _E_MAX, H_PLANCK, complex_conductivity
from mkidtools.models.gap import K_B
from mkidtools.models.usadel import (
    BCS_RATIO,
    gap_self_consistent,
    pair_angle,
    spectral_gap,
)

# Energy grid for the tabulated coherence factors, in units of Delta.  Dense
# below 3 Delta where all the structure lives (gap edge, coherence peak), sparse
# out to _E_MAX where n -> 1 and p -> 0 smoothly.  The dense knots follow the
# spectral gap edge; see _table_knots for why.
_TABLE_DENSE_MAX = 3.0
_TABLE_N_SPARSE = 600
# Largest knot spacing in the dense region, for Omega_g in [0.5, 1] Delta
# (alpha/Delta <= 0.26).
_TABLE_STEP = 1e-3
# Geometric clustering at the gap edge.  The innermost knot below it sits 1e-6
# of Omega_g away, and the one above it (3 Delta/Omega_g - 1) * 5e-7 away: 1e-6
# at alpha = 0, 1.2e-6 at alpha/Delta = 0.028, 2.5e-6 at Omega_g = 0.5 Delta.
# From there the gaps grow by this ratio until they reach _TABLE_STEP.
_EDGE_OFFSET_MIN = 1e-6
_EDGE_RATIO = (0.05 / 1e-6) ** (1.0 / 119.0)  # ~1.095

# The coherence tables are cached on the exact a = alpha/Delta (see _table_key),
# so repeated requests at the same pair breaking reuse the ~0.5 s table build.
# An integer here rounds a to that many decimals first.  That is only for
# convergence studies that measure what rounding does.  Do not set it in a fit.
#
# Why the keys are exact: any rounding, even one "far below the resolution of any
# fit" such as 5 decimals, makes the density of states a *staircase* in the fit
# parameter rather than merely an approximation of it.  The tread height is tiny
# in absolute terms (~0.01 ppm in the frequency channel, 0.05 sigma per point at
# 5 decimals) but chi-squared noise scales as residual x model noise, so where a
# model fits badly -- exactly the case a pair-breaking test is trying to
# adjudicate -- the treads move chi-squared by O(10-100).  In a test fit with
# 1e-5 bins, the profiled Usadel chi-squared minimum came out ~1.8x its converged
# value (reached at 1e-8 and finer), and a plain leastsq fit stalled at its seed
# at ~10x the converged value.
#
# Rounding to 10 decimals converges chi-squared at the profile nodes but not its
# gradient.  The frequency shift is the ratio sigma_2(T)/sigma_2(T_0), which
# cancels the common a-dependence of the two conductivities to ~1e-4.  Rounding
# is not common: a(T) and a(T_0) round differently.  One 1e-10 tread at a single
# temperature moves sigma_2 by 5.5e-10 relative, which is 2 in chi-squared at
# 150-sigma residuals.  In the same test fit that made the h = 1e-6
# finite-difference gradient an outlier (~1.7x the converged value) and biased
# the small-step gradient by 20 %.  Exact keys cost ~15 % more table builds than
# 10 decimals, because only the lowest temperatures, where Delta(T) = Delta_0 to
# 1e-9, ever share a bin.
_A_CACHE_DECIMALS: int | None = None

# Gauss-Legendre order on each panel of the conductivity integrals (see
# _panel_nodes).  Between table knots the coherence part of each integrand is a
# polynomial of degree <= 6, which a 4-point rule already integrates exactly; the
# other two orders are for the Fermi factor, which is entire and varies on the
# scale t.  On a panel no wider than 2t the 6-point rule's error on it is
# < 2e-16 relative.
_GL_ORDER = 6
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(_GL_ORDER)

# Panels in the dense region wider than 2t are split, which only happens below
# t ~ 5e-4 (~0.5 mK): above that the knot spacing (~1e-3) is already finer.
# Below _T_REFINE_MIN the split is skipped.  There sigma_1 ~ exp(-Omega_g/t)
# underflows, and the Fermi factors are steps at the breakpoints 0 and -w.
_T_REFINE_MIN = 1e-5


def _table_key(a: float) -> float:
    """Cache key of the coherence table for reduced pair breaking ``a``.

    ``a`` itself, unless ``_A_CACHE_DECIMALS`` asks for rounding (see there).
    """
    return a if _A_CACHE_DECIMALS is None else round(a, _A_CACHE_DECIMALS)


@functools.lru_cache(maxsize=256)
def _coherence_interpolators(a: float):
    """Build a C1 interpolator for the Usadel coherence factors.

    Parameters
    ----------
    a : float
        Reduced pair breaking ``alpha/Delta``.

    Returns
    -------
    scipy.interpolate.PchipInterpolator
        Maps non-negative reduced energy to the columns
        ``(Re n, Im n, Re p, Im p)`` (PCHIP acts on each column separately).

    Notes
    -----
    PCHIP rather than a natural cubic spline because it is shape preserving:
    the density of states rises from exactly zero at the spectral gap edge with a
    square-root profile, and an unconstrained cubic overshoots there, producing a
    small negative density of states just below the edge.

    The interpolant is a cubic between knots, and the integrals are taken on
    knot-aligned panels (:func:`_breakpoints`), so they are exact for it
    whatever its smoothness.  That is not true of adaptive ``quad``
    integration, where the smoothness of the table matters.  With ``quad``, a
    piecewise-linear table (C0) gives irregular errors ~1e-7 in ``sigma_2``,
    seen as non-monotonic ``sigma_2(T)``.  PCHIP (C1) cuts that to ~3e-9, but
    its jumps in the second derivative at the knots still stop qagp (see
    :func:`complex_conductivity_usadel`).

    Accuracy of the table itself, against the exact pair angle on the same
    quadrature nodes (alpha/Delta_0 = 0.02-0.2, 50-120 mK): the error is 3e-9 to
    4e-8 relative in ``sigma_2`` and 1e-9 to 1.4e-8 in ``sigma_1``.  The
    ``sigma_2`` error changes by <= 4e-10 over that temperature range, so a
    reference-subtracted ``sigma_2(T)/sigma_2(T_0) - 1`` inherits <= 2e-10.  The
    simpler grid described in :func:`_table_knots` is 10-1000x worse: 0.6-2.2e-7
    in ``sigma_2`` (varying by up to 5e-8 with T) and 0.6-4e-6 in ``sigma_1``.
    """
    import scipy.interpolate

    e_grid, n_re, n_im, p_re, p_im = _coherence_tables(a)
    return scipy.interpolate.PchipInterpolator(
        e_grid, np.column_stack([n_re, n_im, p_re, p_im]), extrapolate=True
    )


@functools.cache
def _graded_offsets(first: float, step: float) -> NDArray[np.float64]:
    """Ascending offsets in [first, 1]: geometric from ``first``, then uniform.

    The gaps grow by ``_EDGE_RATIO`` until the next one would reach ``step``,
    and from there the offsets are uniform, with gaps no wider than ``step``,
    up to exactly 1.
    """
    n_geo = math.ceil(math.log(step / (first * (_EDGE_RATIO - 1.0))) / math.log(_EDGE_RATIO))
    geo = first * _EDGE_RATIO ** np.arange(n_geo + 1)
    n_uni = math.ceil((1.0 - geo[-1]) / step)
    return np.concatenate([geo[:-1], np.linspace(geo[-1], 1.0, n_uni + 1)])


def _table_knots(edge: float) -> NDArray[np.float64]:
    """Knots of the coherence table for a spectral gap edge ``edge`` (units of Delta).

    Parameters
    ----------
    edge : float
        Spectral gap ``Omega_g/Delta``.  Zero in the gapless regime.

    Returns
    -------
    ndarray
        Strictly ascending reduced energies, from 0 to ``_E_MAX``.

    Notes
    -----
    Below the edge the knots are fixed fractions of it, ``e = Omega_g (1 - r)``.
    Between the edge and ``_TABLE_DENSE_MAX`` they are fixed fractions of the
    remaining interval, ``e = Omega_g + (3 - Omega_g) s``.  Above that they are
    fixed.  ``r`` and ``s`` come from :func:`_graded_offsets`: geometric from
    ~1e-6 of ``Omega_g`` at the edge, then uniform at <= ``_TABLE_STEP`` in
    energy.  The number of knots and their order therefore never change with
    ``a``.  Each knot moves linearly with ``Omega_g(a)``, so the table and every
    conductivity built from it are smooth functions of ``a``.

    That is the point of the construction.  The simpler grid, a fixed uniform
    one to 3 Delta plus a geometric cluster
    ``Omega_g (1 +- geomspace(1e-6, 0.05, 120))`` that moves with the edge, is
    not smooth in ``a``.  As ``a`` changes, cluster knots cross the fixed knots.
    Near a = 0.028 that happens every ~3.6e-6 in ``a``, plus a burst of ~90
    crossings each time the edge passes a fixed knot (every 3.2e-4).  The two
    knots trade places at every crossing.
    The interpolant depends on their positions through ``min`` and ``max``, so
    the conductivities have a kink there, a jump of ~1e-4 in the slope
    d sigma/d a.  A fit's finite-difference gradient samples those kinks, which
    makes the chi-squared gradient depend on the step size (see
    ``docs/background/proximity-effect.md``).  Rounding the cache key causes the
    same symptom, and more strongly (see ``_A_CACHE_DECIMALS``).

    Dropping fixed knots that come too close to cluster knots does not help: it
    changes the number of knots with ``a``, which makes a jump rather than a
    kink.  The only way to avoid crossings is to move every dense knot with the
    edge.
    """
    sparse = np.linspace(_TABLE_DENSE_MAX, _E_MAX, _TABLE_N_SPARSE)[1:]
    if edge <= 0.0:
        n_dense = math.ceil(_TABLE_DENSE_MAX / _TABLE_STEP) + 1
        return np.concatenate([np.linspace(0.0, _TABLE_DENSE_MAX, n_dense), sparse])
    # Below: r in [1e-6, 1], so e runs from exactly 0 up to Omega_g (1 - 1e-6),
    # with gaps Omega_g * _TABLE_STEP.
    below = edge * (1.0 - _graded_offsets(_EDGE_OFFSET_MIN, _TABLE_STEP)[::-1])
    # Above: gaps (3 - Omega_g) * step_s, which are <= _TABLE_STEP for
    # Omega_g >= 0.5.  The first offset is 1e-6/(3 - 1), which puts the
    # innermost knot 1e-6 of Omega_g above the edge at alpha = 0.
    span = _TABLE_DENSE_MAX - 1.0
    step_s = _TABLE_STEP / (_TABLE_DENSE_MAX - 0.5)
    above = edge + (_TABLE_DENSE_MAX - edge) * _graded_offsets(_EDGE_OFFSET_MIN / span, step_s)
    above[-1] = _TABLE_DENSE_MAX
    return np.concatenate([below, above, sparse])


@functools.lru_cache(maxsize=256)
def _coherence_tables(
    a: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64],
           NDArray[np.float64], NDArray[np.float64]]:
    """Tabulate the Usadel coherence factors on a reduced energy grid.

    Parameters
    ----------
    a : float
        Reduced pair breaking ``alpha/Delta``.

    Returns
    -------
    e_grid : ndarray
        Non-negative reduced energies ``E/Delta``, ascending, starting at 0.
    n_re, n_im, p_re, p_im : ndarray
        Real and imaginary parts of ``n`` and ``p`` at ``e_grid``, for positive
        energy.  Negative energies follow from ``n(-e) = n(e)^*`` and
        ``p(-e) = -p(e)^*`` (:func:`_coherence_at`).

    Notes
    -----
    The knots are :func:`_table_knots` of the spectral gap edge
    :func:`~mkidtools.models.usadel.spectral_gap`, where the density of
    states rises from exactly zero with a square-root edge.
    """
    e_grid = _table_knots(spectral_gap(1.0, a))
    sin_t, cos_t = pair_angle(e_grid, 1.0, a, n_ladder=max(4000, e_grid.size))
    n = cos_t
    p = -1j * sin_t  # positive-energy branch; _coherence_at conjugates for e < 0
    return (e_grid, n.real.copy(), n.imag.copy(), p.real.copy(), p.imag.copy())


def _breakpoints(w: float, a_key: float) -> NDArray[np.float64]:
    """Panel ends for the integrals at reduced photon energy ``w``.

    Parameters
    ----------
    w : float
        Reduced photon energy ``hbar omega/Delta``.
    a_key : float
        Rounded ``alpha/Delta``, the cache key of the coherence table.

    Returns
    -------
    ndarray
        Ascending cuts spanning [-E_MAX, E_MAX]: every table knot ``E_k`` as seen
        by the factors at ``e`` (``e = +-E_k``) and at ``e + w``
        (``e = +-E_k - w``).

    Notes
    -----
    On each panel both interpolants are single cubics, so the coherence part of
    the integrand is a polynomial.  The panels include the integrand's other
    features, because ``E_0 = 0`` is a knot.  The odd parts ``Im n`` and
    ``Re p`` of the factors at ``e`` and at ``e + w`` change sign at ``e = 0``
    and ``e = -w``, as do the thermal factors, and those are cuts.
    The spectral-gap edges need no cut of their own.  The table resolves them
    with knots down to 1e-6 relative, and between those knots the interpolant is
    smooth.
    """
    knots = _coherence_tables(a_key)[0]
    cuts = np.concatenate([knots, -knots, knots - w, -knots - w])
    cuts = cuts[np.abs(cuts) < _E_MAX]
    return np.unique(np.concatenate([cuts, [-_E_MAX, _E_MAX]]))


def _panel_nodes(
    cuts: NDArray[np.float64], t: float, w: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Gauss-Legendre nodes and weights on the panels between consecutive ``cuts``.

    Panels in the dense part of the table wider than 2t are first split evenly
    (see ``_T_REFINE_MIN``).  At the temperatures of any fit that never happens.
    """
    lo, hi = cuts[:-1], cuts[1:]
    if t >= _T_REFINE_MIN:
        width = hi - lo
        dense = (hi > -_TABLE_DENSE_MAX - w) & (lo < _TABLE_DENSE_MAX)
        n_sub = np.where(dense & (width > 2.0 * t), np.ceil(width / (2.0 * t)), 1.0)
        n_sub = n_sub.astype(np.int64)
        if np.any(n_sub > 1):
            idx = np.repeat(np.arange(lo.size), n_sub)
            k = np.arange(idx.size) - np.repeat(np.cumsum(n_sub) - n_sub, n_sub)
            step = (width / n_sub)[idx]
            lo, hi = lo[idx] + k * step, lo[idx] + (k + 1) * step
    half = 0.5 * (hi - lo)
    mid = 0.5 * (hi + lo)
    e = (mid[:, None] + half[:, None] * _GL_NODES).ravel()
    weights = (half[:, None] * _GL_WEIGHTS).ravel()
    return e, weights


def _coherence_at(e: NDArray[np.float64], interp) -> tuple[NDArray[np.float64], ...]:
    """``(Re n, Im n, Re p, Im p)`` at signed reduced energies ``e``.

    ``interp`` is the table interpolant from :func:`_coherence_interpolators`,
    which holds the positive-energy branch.  Negative energies follow from
    ``n(-e) = n(e)^*`` and ``p(-e) = -p(e)^*`` (see the module docstring), so
    the sign is applied to ``Im n`` and ``Re p`` and not to ``Re n`` or ``Im p``.

    Putting the sign on ``Re p`` and ``Im p`` instead would make ``n`` even and
    ``p`` odd as complex functions.  ``sigma_1`` uses only the real parts and
    would be unaffected.  ``sigma_2`` uses ``Im n`` and ``Im p`` and would get
    the wrong sign for their negative-energy part.  That part vanishes in the
    BCS limit, so the error would grow from zero with the pair breaking.
    """
    c = interp(np.abs(e))
    s = np.sign(e)
    return c[:, 0], s * c[:, 1], s * c[:, 2], c[:, 3]


def _coherence_products(
    e: NDArray[np.float64], w: float, interp
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Coherence parts of the sigma_1 and sigma_2 integrands, each over ``w``.

    ``[Re n_e Re n_ew + Re p_e Re p_ew] / w`` and
    ``[Im n_e Re n_ew + Im p_e Re p_ew] / w``, with ``ew = e + w``.
    """
    nr, ni, pr, pi = _coherence_at(e, interp)
    nr_w, _, pr_w, _ = _coherence_at(e + w, interp)
    return (nr * nr_w + pr * pr_w) / w, (ni * nr_w + pi * pr_w) / w


def _tanh_argument(e: NDArray[np.float64], t: float, w: float) -> NDArray[np.float64]:
    """``(e + w)/2t``, so that ``1 - 2 f(e + w) = tanh`` of it; +-inf at t = 0."""
    if t > 0.0:
        return (e + w) / (2.0 * t)
    return np.copysign(np.inf, e + w)


def _integrands(
    e: NDArray[np.float64], t: float, w: float, interp
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """sigma_1 and sigma_2 integrands at ``e``, Usadel coherence factors.

    Same forms as :func:`mkidtools.models.conductivity._sigma1_kernel` and
    ``_sigma2_kernel``:

        K1 = [f(e) - f(e+w)] [Re n_e Re n_ew + Re p_e Re p_ew] / w
        K2 = [1 - 2 f(e+w)] [Im n_e Re n_ew + Im p_e Re p_ew] / w

    The thermal factors are the cancellation-free forms of
    :func:`~mkidtools.models.conductivity._fermi_diff`:
    ``f(e) - f(e+w) = f(e) f(-e-w) (1 - e^{-w/t})`` and ``1 - 2 f = tanh``.
    Non-finite values are returned as they are; the callers guard them.
    """
    c1, c2 = _coherence_products(e, w, interp)
    if t > 0.0:
        th1 = scipy.special.expit(-e / t) * scipy.special.expit((e + w) / t)
        th1 *= -math.expm1(-w / t)
    else:
        th1 = ((e > -w) & (e < 0.0)).astype(np.float64)
    return th1 * c1, np.tanh(_tanh_argument(e, t, w)) * c2


def _finite_or_zero(k: NDArray[np.float64]) -> NDArray[np.float64]:
    """Zero the non-finite (0 x inf) values, as the scalar kernels did."""
    return np.where(np.isfinite(k), k, 0.0)


def sigma2_difference(
    T: float,
    T_ref: float,
    Delta_T: float,
    Delta_ref: float,
    alpha: float,
    omega: float,
) -> float:
    """``sigma_2(T) - sigma_2(T_ref)`` computed as a single localised integral.

    Parameters
    ----------
    T, T_ref : float
        Target and reference temperature [K].
    Delta_T, Delta_ref : float
        Order parameter at each temperature [J].
    alpha : float
        Pair-breaking rate [J].
    omega : float
        Angular probe frequency [rad/s].

    Returns
    -------
    float
        The difference of the reduced ``|sigma_2|/sigma_n`` values.

    Notes
    -----
    The difference of the two integrands is integrated on the union of both
    panel sets, so each panel is exact for both tables.  Pointwise it is
    written as

        tanh(x1) (C1 - C0) + [tanh(x1) - tanh(x0)] C0,

    with ``C`` the coherence part and ``x = (e + w)/2t``.  The coherence part
    cancels exactly when the gap is the same at both temperatures.  The tanh
    difference is taken as a difference of logistic tails, ``2 [expit(-2 x0) -
    expit(-2 x1)]`` (or its mirror for ``x < 0``), rather than of two numbers
    near +-1.  At 30 mK against 7.4 mK ``sigma_2`` changes by only ~1e-12
    absolute.  Subtracting the two tanh values directly would leave ~3e-5 of
    that, and differencing two :func:`complex_conductivity_usadel` values
    (each good to ~1e-15 relative) ~1e-2.

    The non-finite guard is applied to the pair, not term by term.  Guarding
    each separately drops one side of a difference whose other side is finite,
    which fabricates a contribution of order sigma_2 itself rather than
    discarding a singular point.

    A single qagp call on the difference kernel does not work: the difference
    integrand is as knot-riddled as the :func:`complex_conductivity_usadel` ones
    and fails the same way.

    Unlike :func:`complex_conductivity_usadel`, this integrates the table at
    ``alpha = 0`` too, where the difference is off by ~5e-4 of itself (the
    table's truncated BCS peak).  The function has no callers.
    """
    hbar = H_PLANCK / (2.0 * np.pi)
    t1, w1 = K_B * T / Delta_T, hbar * omega / Delta_T
    t0, w0 = K_B * T_ref / Delta_ref, hbar * omega / Delta_ref
    key1 = _table_key(alpha / Delta_T)
    key0 = _table_key(alpha / Delta_ref)
    cuts = np.union1d(_breakpoints(w1, key1), _breakpoints(w0, key0))
    e, weights = _panel_nodes(cuts, min(t1, t0), max(w1, w0))
    c_1 = _coherence_products(e, w1, _coherence_interpolators(key1))[1]
    c_0 = _coherence_products(e, w0, _coherence_interpolators(key0))[1]
    x1, x0 = _tanh_argument(e, t1, w1), _tanh_argument(e, t0, w0)
    expit = scipy.special.expit
    d_tanh = np.where(x1 + x0 > 0.0,
                      2.0 * (expit(-2.0 * x0) - expit(-2.0 * x1)),
                      2.0 * (expit(2.0 * x1) - expit(2.0 * x0)))
    diff = np.tanh(x1) * (c_1 - c_0) + d_tanh * c_0
    diff = np.where(np.isfinite(c_1) & np.isfinite(c_0), diff, 0.0)
    # sigma_2 is returned with the physical (positive) sign, so negate as in
    # complex_conductivity_usadel.
    return float(-math.fsum(weights * diff))


def complex_conductivity_usadel(
    T: float,
    Delta: float,
    alpha: float,
    omega: float,
) -> tuple[float, float]:
    """Complex conductivity ratios with a Usadel pair-breaking DOS.

    Parameters
    ----------
    T : float
        Temperature [K].
    Delta : float
        Order parameter at this temperature [J].  Must be positive.
    alpha : float
        Pair-breaking rate [J].
    omega : float
        Angular probe frequency [rad/s].

    Returns
    -------
    sigma1_over_sigma_n, sigma2_over_sigma_n : float
        ``sigma_1/sigma_n`` and the physical (positive) ``|sigma_2|/sigma_n``.

    Raises
    ------
    ValueError
        If ``Delta <= 0``, ``omega <= 0``, or the probe photon reaches the
        pair-breaking regime.

    Notes
    -----
    The integrand is built from the PCHIP table of the coherence factors, so
    it is exactly a cubic in ``|e|`` and a cubic in ``|e + w|`` between knots,
    times a Fermi factor.  Both integrals are taken on the panels between every
    knot as seen from ``e`` and from ``e + w`` (:func:`_breakpoints`), ~1.5e4 of
    them, with a 6-point Gauss-Legendre rule on each.  That is exact for the
    coherence part and converged to rounding for the Fermi factor
    (``_GL_ORDER``).  The result is the exact integral of the tabulated model
    to ~1e-15 relative (<= 1e-12 in tests).  It is a smooth function of
    (T, Delta, alpha, omega) and needs no tolerance and no error estimate.  It
    takes ~25 ms, against ~0.3 s for two adaptive qagp calls.  The ~0.4 s table
    build, repeated whenever Delta(T) moves ``a``, dominates.

    Why not adaptive quadrature: take one qagp call per integral over
    [-E_MAX, E_MAX], with points at the spectral-gap edges, +-1 and 1 - w, and
    epsabs = epsrel = 1e-12.  The integrand has ~3800 knots where the PCHIP
    second derivative jumps, most densely in the geometric cluster that resolves
    the gap edge.  qagp's Gauss-Kronrod error estimate cannot converge across
    them.  In a test of 768 calls every sigma_2 integral and 2/3 of sigma_1
    integrals ended with ier = 2 ("roundoff error") or 4 ("roundoff in the
    extrapolation table") after ~100 subintervals, and emitted an
    IntegrationWarning.  For 10 % of sigma_1 integrals quad's own error estimate
    was below the true error.  Against the exact integral (a film with
    T_c ≈ 0.6 K, 7-150 mK, 6-6.5 GHz) the errors were:

    * alpha/Delta_0 >= 0.05: sigma_2 off by ~3e-9 relative (max 7e-8), and
      sigma_1 by ~6e-9 relative (|d sigma_1|/sigma_2 <= 3e-10).  The sigma_2
      error was nearly constant below ~80 mK and jumped by a few 1e-9 above
      it.  That is up to 0.012 ppm in the reference-subtracted frequency shift
      (alpha_k = 1).  Small next to typical ~0.2 ppm data errors, but the same
      size as the cache staircase that can move a badly-fitting chi-squared by
      O(10-100) (see ``_A_CACHE_DECIMALS``).
    * 0 < alpha/Delta_0 < 0.05: sigma_2 off by ~7e-9 (max 2.5e-7), and up to
      0.024 ppm in the frequency shift.
    * alpha = 0 (the BCS limit, where the table carries the 1/sqrt peak):
      sigma_2 was off by 2.3e-4, and by 1.2e-3 at one probe frequency up to
      120 mK, where qagp switched from ier = 4 to ier = 2.  That jump alone is
      a 720 ppm artefact in the frequency shift, against a 600 ppm signal.
      sigma_1 was off by 3-5e-4.

    ``alpha = 0`` is passed to
    :func:`mkidtools.models.conductivity.complex_conductivity` at
    ``Gamma = 0`` (floored there at 1e-8 Delta), which is the same BCS model.
    The table cannot carry the BCS 1/sqrt coherence peak: it stops 1e-6 of
    Delta from the edge, and integrating it leaves sigma_2 1.16e-3 low and
    sigma_1 1.7-2.6e-3 low (w = 0.305, t = k_B T/Delta = 0.05-0.12).  That is a
    discontinuity and not a smooth bias.  For ``a >= 1e-6`` the table resolves
    the sharpened peak.  At w = 0.305 and t = 0.05-0.12,
    ``sigma_2(a)/sigma_2(0) - 1`` is ``-0.433 a`` to ``-0.435 a``, within 8e-7
    absolute for ``1e-6 <= a <= 1e-3``.  As ``omega, T -> 0`` the slope is
    ``-4/(3 pi) = -0.424``, the Abrikosov-Gor'kov superfluid stiffness
    ``Delta (pi/2 - 2a/3)``.  (With the wrong negative-energy symmetry it reads
    ``-3.0 a``; see the module docstring.)  The table is still
    resolution-limited for ``0 < a < 1e-6``, e.g. sigma_2 is off by 2e-6 at
    ``a = 1e-7`` and by 1e-3 at ``a = 1e-10``.  No fit goes there.

    The integrals stop at ``|e| = E_MAX = 100``.  With pair breaking ``Im n``
    and ``Im p`` fall only as ``a/e^3`` (they vanish above the gap in BCS), so
    the cutoff drops ``~2 a/(pi E_MAX^2) = 6.4e-5 a`` of ``sigma_2``.
    Measured at w = 0.0023: 5.9e-5 a, and 1.1e-5 a with ``E_MAX = 200``.  The
    tail lies far above any thermal energy, so the bias is a constant factor
    in T, which cancels in ``sigma_2(T)/sigma_2(T_0)``.  In
    ``sigma_1/sigma_2`` it is 6e-6 at ``a = 0.09``.
    """
    if Delta <= 0:
        raise ValueError(f"Delta must be > 0, got {Delta}")
    if omega <= 0:
        raise ValueError(f"omega must be > 0, got {omega}")

    hbar = H_PLANCK / (2.0 * np.pi)
    t = K_B * T / Delta
    w = hbar * omega / Delta
    a = max(alpha / Delta, 0.0)
    if w >= 2.0:
        raise ValueError(
            f"hbar.omega/Delta = {w:.3f} >= 2: pair-breaking regime not supported."
        )

    a_key = _table_key(a)
    if a_key == 0.0:
        # The BCS limit.  Here the coherence factors have the integrable 1/sqrt
        # peak, which the table stops 1e-6 of Delta short of.  The Dynes
        # integrals resolve it analytically, and at Gamma -> 0 they are this model.
        return complex_conductivity(T, Delta, 0.0, omega)
    e, weights = _panel_nodes(_breakpoints(w, a_key), t, w)
    k1, k2 = _integrands(e, t, w, _coherence_interpolators(a_key))
    sigma1 = math.fsum(weights * _finite_or_zero(k1))
    sigma2_raw = math.fsum(weights * _finite_or_zero(k2))
    return float(sigma1), float(-sigma2_raw)


@functools.lru_cache(maxsize=4096)
def usadel_delta0_and_alpha(
    T_c: float,
    alpha_over_Delta0: float,
    Theta_D: float = 252.0,
    *,
    T_zero: float = 1e-3,
    max_iter: int = 60,
    tol: float = 1e-12,
) -> tuple[float, float]:
    """Zero-temperature order parameter and pair-breaking rate.

    Parameters
    ----------
    T_c : float
        Clean (pair-breaking-free) critical temperature [K], the ``T_c`` argument of
        :func:`mkidtools.models.usadel.gap_self_consistent`.  It is not the measured
        ``T_c``: with ``alpha > 0`` the film's actual transition is lower, and
        :func:`mkidtools.models.usadel.suppressed_tc` computes it.
    alpha_over_Delta0 : float
        The single free pair-breaking parameter, ``alpha/Delta_0``.
    Theta_D : float, optional
        Debye temperature [K].  Default 252 (hafnium).
    T_zero : float, optional
        Temperature used to stand in for T = 0 [K].  Default 1 mK.
    max_iter, tol : optional
        Fixed-point controls.

    Returns
    -------
    Delta_0 : float
        Order parameter at T -> 0 [J].
    alpha : float
        Pair-breaking rate [J].

    Notes
    -----
    ``alpha`` is specified relative to ``Delta_0``, but ``Delta_0`` itself depends
    on ``alpha`` through the self-consistency relation, so the pair is found by
    fixed-point iteration seeded at the clean BCS value.  This is the step that
    removes the free gap ratio: the caller supplies ``T_c`` and one pair-breaking
    parameter, and the gap follows.  Because ``T_c`` is the clean value, a gap ratio
    meant for comparison with measurement should be formed with
    ``suppressed_tc(T_c, alpha)``, not with ``T_c``.
    """
    Delta_0 = BCS_RATIO * K_B * T_c
    for _ in range(max_iter):
        new = gap_self_consistent(
            T_zero, T_c, alpha_over_Delta0 * Delta_0,
            Theta_D=Theta_D, Delta_guess=Delta_0,
        )
        if new <= 0:
            return 0.0, 0.0
        if abs(new - Delta_0) <= tol * Delta_0:
            Delta_0 = new
            break
        Delta_0 = new
    return float(Delta_0), float(alpha_over_Delta0 * Delta_0)


@functools.lru_cache(maxsize=8192)
def complex_conductivity_usadel_from_physical(
    T: float,
    T_c: float,
    alpha_over_Delta0: float,
    f_probe: float,
    Theta_D: float = 252.0,
) -> tuple[float, float]:
    """Conductivity ratios from physical parameters, with no free gap ratio.

    Parameters
    ----------
    T : float
        Temperature [K].
    T_c : float
        Clean (pair-breaking-free) critical temperature [K]; see
        :func:`usadel_delta0_and_alpha`.  The measured ``T_c`` of the modelled film is
        :func:`mkidtools.models.usadel.suppressed_tc` of it, lower when ``alpha > 0``.
    alpha_over_Delta0 : float
        Pair breaking ``alpha/Delta_0``.  Zero recovers clean BCS.
    f_probe : float
        Probe frequency [Hz].
    Theta_D : float, optional
        Debye temperature [K].  Default 252.

    Returns
    -------
    sigma1_over_sigma_n, sigma2_over_sigma_n : float

    Notes
    -----
    Memoised for the same reason as the Dynes version: a least-squares fitter
    re-requests identical conductivities whenever it perturbs a parameter that
    does not enter sigma.

    ``Delta(T)`` is solved self-consistently at each temperature, so the gap
    closes on its own as ``T -> T_c`` rather than being imposed.
    """
    Delta_0, alpha = usadel_delta0_and_alpha(T_c, alpha_over_Delta0, Theta_D)
    if Delta_0 <= 0:
        return 1.0, 0.0
    Delta_T = gap_self_consistent(T, T_c, alpha, Theta_D=Theta_D, Delta_guess=Delta_0)
    if Delta_T <= 0:
        return 1.0, 0.0
    return complex_conductivity_usadel(T, Delta_T, alpha, 2.0 * np.pi * f_probe)


__all__ = [
    "complex_conductivity_usadel",
    "complex_conductivity_usadel_from_physical",
    "usadel_delta0_and_alpha",
]
