"""BCS superconducting gap equation Δ(T).

The reduced gap dr = Δ(T)/Δ₀ satisfies the BCS self-consistency equation
(Li et al. Sec. 4, Zobrist Sec. 2.1):

    ∫₀^{ω_c/Δ₀} tanh(√(x² + dr²) / (2t)) / √(x² + dr²) dx = arcsinh(ω_c/Δ₀)

where t = k_BT/Δ₀ is the reduced temperature and ω_c = 100Δ₀ is the
Debye cutoff.  The right-hand side is the T = 0 value (where dr = 1 and
tanh → 1).

The Dynes parameter Γ does NOT enter this equation — Δ(T) is the
underlying BCS pair potential.

A precomputed interpolation table makes gap lookups ~microseconds,
which is critical since the gap is evaluated thousands of times during
a temperature-dependence fit.

References
----------
- J. Bardeen, L. N. Cooper and J. R. Schrieffer, Phys. Rev. 108, 1175 (1957)
- D. C. Mattis and J. Bardeen, Phys. Rev. 111, 412 (1958)
- Li et al., arXiv:2502.19818v2, Sec. 4 (supplement)
- N. Zobrist, *Improving the Resolving Power of Ultraviolet to Near-Infrared
  Microwave Kinetic Inductance Detectors*, PhD thesis,
  University of California, Santa Barbara (2022), Sec. 2.1
- N. Zobrist, superconductivity, https://github.com/zobristnicholas/superconductivity (MIT):
  the tabulated reduced gap follows ``gap_functions.reduced_delta_bcs``
  (https://github.com/zobristnicholas/superconductivity/blob/1a87c7dbc540652ead6e1803ecae243c5728c4ac/src/superconductivity/gap_functions.py#L71-L117).
"""

from __future__ import annotations

import numpy as np
import scipy.integrate
import scipy.interpolate
import scipy.optimize
from numpy.typing import NDArray

# Boltzmann constant [J/K]
K_B: float = 1.380649e-23

# BCS weak-coupling gap ratio Δ₀/(k_B T_c)
BCS_RATIO: float = np.pi / np.exp(np.euler_gamma)  # ≈ 1.7639

# Debye cutoff in units of Δ₀
_CUTOFF = 100.0
_ARCSINH_CUTOFF = float(np.arcsinh(_CUTOFF))  # ≈ 5.2983

# Reduced temperature below which Δ(T) = Δ₀ to machine precision
_T_LOW = 0.005

# Number of points in the precomputed table
_TABLE_N = 2000

# Module-level cache for the interpolation table
_gap_interpolator: scipy.interpolate.CubicSpline | None = None


def _gap_equation_rhs(dr: float, t: float) -> float:
    """Evaluate the RHS of the gap equation minus arcsinh(cutoff).

    Parameters
    ----------
    dr : float
        Reduced gap Δ(T)/Δ₀, in (0, 1].
    t : float
        Reduced temperature k_BT/Δ₀.

    Returns
    -------
    float
        RHS integral − arcsinh(cutoff).  Zero when dr solves the gap equation.
    """
    def integrand(x: float) -> float:
        denom = np.sqrt(x * x + dr * dr)
        arg = denom / (2.0 * t)
        # tanh saturates to 1 for large arguments; avoid overflow
        if arg > 350.0:
            return 1.0 / denom
        return np.tanh(arg) / denom

    result, _ = scipy.integrate.quad(integrand, 0.0, _CUTOFF, limit=100)
    return result - _ARCSINH_CUTOFF


def _solve_gap_at_t(t: float) -> float:
    """Solve the BCS gap equation for dr at a single reduced temperature.

    Parameters
    ----------
    t : float
        Reduced temperature k_BT/Δ₀.

    Returns
    -------
    float
        dr = Δ(T)/Δ₀.
    """
    if t <= _T_LOW:
        return 1.0

    # Check whether T > T_c (no solution with dr > 0).
    # At dr → 0: the integral I(0, t) = ∫ tanh(x/(2t))/x dx is finite.
    # If I(0, t) < arcsinh(100), we are above T_c and dr = 0.
    # If I(0, t) > arcsinh(100), there exists a dr ∈ (0, 1) solving the equation.
    val_at_eps = _gap_equation_rhs(1e-10, t)
    if val_at_eps <= 0:
        # Above T_c: integral at dr→0 is below target
        return 0.0

    # Check upper bound: at dr = 1, is the integral still above target?
    val_at_one = _gap_equation_rhs(1.0, t)
    if val_at_one >= 0:
        # Gap hasn't deviated from Δ₀ at this temperature
        return 1.0

    # Root is in (0, 1) — find it
    dr = scipy.optimize.brentq(_gap_equation_rhs, 1e-10, 1.0, args=(t,), xtol=1e-12)
    return float(dr)


def _build_table() -> scipy.interpolate.CubicSpline:
    """Build the precomputed gap interpolation table.

    Returns
    -------
    CubicSpline
        Interpolator mapping t → dr = Δ(T)/Δ₀.
    """
    # Find t_c first (where dr → 0)
    # t_c = 1/BCS_RATIO for the standard cutoff
    t_c = 1.0 / BCS_RATIO  # ≈ 0.5668

    # Compute on a grid from 0 to slightly past t_c
    t_vals = np.linspace(0, t_c * 1.01, _TABLE_N)
    dr_vals = np.empty_like(t_vals)
    for i, t in enumerate(t_vals):
        dr_vals[i] = _solve_gap_at_t(t)

    return scipy.interpolate.CubicSpline(t_vals, dr_vals, extrapolate=False)


def _get_interpolator() -> scipy.interpolate.CubicSpline:
    """Return the cached interpolation table, building it on first call."""
    global _gap_interpolator
    if _gap_interpolator is None:
        _gap_interpolator = _build_table()
    return _gap_interpolator


def bcs_gap_reduced(t: float | NDArray) -> float | NDArray:
    """Compute the reduced BCS gap Δ(T)/Δ₀.

    Parameters
    ----------
    t : float or array_like
        Reduced temperature k_BT/Δ₀.

    Returns
    -------
    float or ndarray
        dr = Δ(T)/Δ₀, in [0, 1].
    """
    t = np.asarray(t, dtype=np.float64)
    scalar = t.ndim == 0
    t = np.atleast_1d(t)

    interp = _get_interpolator()
    t_c = interp.x[-1]

    dr = np.empty_like(t)

    # Below table range: gap is exactly Δ₀
    low = t <= _T_LOW
    # Above T_c: gap is zero
    high = t >= t_c
    # In range: interpolate
    mid = ~low & ~high

    dr[low] = 1.0
    dr[high] = 0.0
    if mid.any():
        dr[mid] = interp(t[mid])
        # Clamp to [0, 1] to prevent interpolation overshoot
        np.clip(dr[mid], 0.0, 1.0, out=dr[mid])

    if scalar:
        return float(dr[0])
    return dr


def bcs_gap(
    T: float | NDArray,
    T_c: float,
    bcs_ratio: float = BCS_RATIO,
) -> float | NDArray:
    """Compute the BCS gap Δ(T) in Joules.

    Parameters
    ----------
    T : float or array_like
        Temperature [K].
    T_c : float
        Critical temperature [K].
    bcs_ratio : float, optional
        Gap ratio Δ₀/(k_B T_c).  Default: BCS weak-coupling value ≈ 1.764.

    Returns
    -------
    float or ndarray
        Δ(T) [J].
    """
    Delta_0 = bcs_ratio * K_B * T_c
    T = np.asarray(T, dtype=np.float64)
    t = K_B * T / Delta_0  # reduced temperature
    dr = bcs_gap_reduced(t)
    return Delta_0 * dr
