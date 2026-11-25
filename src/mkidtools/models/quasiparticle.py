"""Steady-state quasiparticle density under readout-power heating.

The readout tone deposits power in the quasiparticle (qp) system, which
raises the qp density above its low-power value n_qp0.  This module gives
the steady-state density ratio ν = n_qp/n_qp0 as a function of the
resonator photon number n̄, and the resulting quasiparticle contributions to
1/Q_i and to the fractional detuning.  It contains pure physics building
blocks only (no solver, no fitting).

Model
-----
Rothwarf–Taylor (RT) rate balance with phonon trapping folded into an
effective recombination constant R (the phonon bottleneck renormalises R but
does not change the n_qp² form of the loss):

    dn_qp/dt = G_0 + G_ro − R n_qp² − n_qp/τ_t = 0,

where

- G_0 is the power-independent generation (residual pair breaking by stray
  radiation/phonons plus the thermal generation at the bath temperature);
- G_ro is readout generation.  The resonator dissipates the power
  P_qp = ωU/Q_qp into quasiparticles (U = n̄ħω the stored energy, 1/Q_qp the
  quasiparticle part of 1/Q_i).  A fixed fraction η of that power ends up
  breaking pairs, which creates η P_qp/Δ quasiparticles per second in the
  inductor volume V, so G_ro = η P_qp/(Δ V) per unit volume.  Because
  1/Q_qp ∝ n_qp in the small-signal Mattis–Bardeen limit, G_ro ∝ n̄·n_qp:
  readout generation
  is itself proportional to the qp density (positive feedback);
- R n_qp² is recombination and n_qp/τ_t a linear loss channel (trapping in
  vortices/normal-metal traps, out-diffusion), which carries a fraction
  r = (n_qp0/τ_t)/G_0 of the low-power loss flux.  r = 0 is pure
  recombination;
- optionally a second, *direct* readout generation channel G_d ∝ U,
  proportional to the stored energy itself rather than to the power
  absorbed by quasiparticles.  It describes sub-gap photons breaking pairs
  through the Dynes tails of the density of states (both final states in
  the tails, rate ∝ (Γ/Δ)²) or generation proportional to the total
  absorbed power (de Rooij et al., Phys. Rev. Applied 24, 024007 (2025):
  excess n_qp ∝ √(P_abs/(Q_i V))).

Dividing by G_0 = R n_qp0² + n_qp0/τ_t gives the dimensionless balance

    (1 − r) ν² + (r − s) ν − (1 + s_d) = 0,   s = n̄/n_h,   s_d = n̄/n_d,

where n_h is the heating photon scale: the photon number at which readout
generation evaluated at ν = 1 equals the total low-power generation G_0, and
n_d the same for the direct channel (``n_d = inf``, the default, switches
it off and recovers the one-channel model exactly).  The microscopic map
from (η, R, τ_t, volume, ...) to n_h and r is derived in
``docs/background/readout-heating.md``.

Limits
------
- s → 0: ν = 1 + s/(2 − r) + O(s²).
- r = 0 (pure recombination): ν = [s + √(s² + 4)]/2, ν ≈ s for s ≫ 1.
- s ≫ 1: ν ≈ s/(1 − r).  Readout generation dominates; every qp generated
  raises the absorbed power in proportion.
- r → 1 (pure linear loss): ν → 1/(1 − s) for s < 1, a runaway at s = 1
  because generation and loss are both linear in n_qp.  Any recombination
  (r < 1) regularises the runaway by the n_qp² term.
- Direct channel only (n_h = ∞): r = 0 gives ν = √(1 + s_d), i.e. the
  excess density grows as √n̄ at large drive (the de Rooij scaling); for
  r → 1 and s_d ≪ r²/(4(1 − r)) it is linear, ν ≈ (1 + s_d)/r.

Response conventions
--------------------
With x_qp = n_qp/(2N_0Δ_0) (see :mod:`mkidtools.models.mb_response`),
δ(1/Q) = α S_1 x_qp and δf_r/f_r = −(α/2) S_2 x_qp, so

    1/Q_qp(n̄)   = ν(n̄)/Q_qp0,
    δx_qp(n̄)    = (β/2) (ν − 1)/Q_qp0,     β = S_2/S_1,

where δx is the fractional detuning shift relative to low power, positive
meaning the resonance moves DOWN in frequency (the x = x_g + δx convention
of the Swenson model, where x_n > x_g for a > 0).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _validate(n_h: ArrayLike, r: float, n_d: ArrayLike = np.inf) -> None:
    """Check the heating scales and linear-loss fraction."""
    if not (0.0 <= r < 1.0):
        raise ValueError(f"r must lie in [0, 1), got {r}")
    if np.any(np.asarray(n_h, dtype=np.float64) <= 0.0):
        raise ValueError(f"n_h must be > 0, got {n_h}")
    if np.any(~(np.asarray(n_d, dtype=np.float64) > 0.0)):
        raise ValueError(f"n_d must be > 0 (np.inf to disable), got {n_d}")


def _has_direct(n_d: ArrayLike) -> bool:
    """True if any direct-channel scale is finite."""
    return bool(np.any(np.isfinite(np.asarray(n_d, dtype=np.float64))))


def _as_output(value: NDArray[np.float64]) -> float | NDArray[np.float64]:
    """Return a Python float for 0-d results, the array otherwise."""
    return float(value) if value.ndim == 0 else value


def _root_parts(
    n: ArrayLike, n_h: ArrayLike, r: float, n_d: ArrayLike = np.inf
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return (ν, D) with D = √(b² + 4(1 − r)(1 + s_d)), b = r − n/n_h, s_d = n/n_d."""
    _validate(n_h, r, n_d)
    n = np.asarray(n, dtype=np.float64)
    s = n / np.asarray(n_h, dtype=np.float64)
    b = r - s
    one_minus_r = 1.0 - r
    if not _has_direct(n_d):
        # One-channel model: kept operation-for-operation as before.
        D = np.sqrt(b * b + 4.0 * one_minus_r)
        # Branch-stable quadratic root: no cancellation on either branch.
        with np.errstate(divide="ignore", invalid="ignore"):
            nu = np.where(b >= 0.0, 2.0 / (b + D), (D - b) / (2.0 * one_minus_r))
        return nu, D
    c = 1.0 + n / np.asarray(n_d, dtype=np.float64)
    D = np.sqrt(b * b + 4.0 * one_minus_r * c)
    with np.errstate(divide="ignore", invalid="ignore"):
        nu = np.where(b >= 0.0, 2.0 * c / (b + D), (D - b) / (2.0 * one_minus_r))
    return nu, D


def rt_density_ratio(
    n: ArrayLike, n_h: ArrayLike, r: float = 0.0, n_d: ArrayLike = np.inf
) -> float | NDArray[np.float64]:
    """Steady-state Rothwarf–Taylor quasiparticle density ratio ν = n_qp/n_qp0.

    Parameters
    ----------
    n : array_like
        Resonator photon number n̄ = U/(ħω) (dimensionless, ≥ 0).
    n_h : float or array_like
        Heating photon scale (dimensionless, > 0).  ``np.inf`` switches
        heating off (ν = 1).
    r : float, optional
        Fraction of the low-power qp loss flux carried by a linear loss
        channel, in [0, 1).  Default 0 (pure recombination).
    n_d : float or array_like, optional
        Direct-generation photon scale (dimensionless, > 0): readout
        generation ∝ n̄ independent of ν.  Default ``np.inf`` (off), which
        reproduces the one-channel result bit for bit.

    Returns
    -------
    nu : float or ndarray
        ν ≥ 1, the positive root of (1 − r)ν² + (r − s)ν − (1 + s_d) = 0
        with s = n/n_h and s_d = n/n_d.

    Raises
    ------
    ValueError
        If r is outside [0, 1), n_h ≤ 0 or n_d ≤ 0.

    Notes
    -----
    See the module docstring for the rate equation.  The root is evaluated
    in a branch-stable form: with b = r − s, c = 1 + s_d and
    D = √(b² + 4(1 − r)c), ν = 2c/(b + D) for b ≥ 0 and
    ν = (D − b)/(2(1 − r)) for b < 0, so there is no subtractive
    cancellation for any s, s_d (tested for s, s_d ∈ [1e-8, 1e8]).
    Limits: ν(0) = 1; r = 0 gives ν = [s + √(s² + 4c)]/2; s ≫ 1 gives
    ν ≈ s/(1 − r); r → 1 gives ν → 1/(1 − s) (thermal runaway at s = 1);
    n_h = ∞, r = 0 gives ν = √(1 + s_d).
    """
    nu, _ = _root_parts(n, n_h, r, n_d)
    return _as_output(nu)


def rt_density_ratio_derivative(
    n: ArrayLike, n_h: ArrayLike, r: float = 0.0, n_d: ArrayLike = np.inf
) -> float | NDArray[np.float64]:
    """Derivative dν/dn̄ of the steady-state density ratio.

    Parameters
    ----------
    n : array_like
        Resonator photon number n̄ (dimensionless).
    n_h : float or array_like
        Heating photon scale (dimensionless, > 0).
    r : float, optional
        Linear-loss fraction in [0, 1).
    n_d : float or array_like, optional
        Direct-generation photon scale (default ``np.inf``: off).

    Returns
    -------
    dnu_dn : float or ndarray
        dν/dn̄ = (ν/n_h + 1/n_d)/D with D = √((r − s)² + 4(1 − r)(1 + s_d))
        [per photon].

    Notes
    -----
    Implicit differentiation of F(ν, n̄) = (1 − r)ν² + (r − s)ν − (1 + s_d):
    ∂F/∂ν = 2(1 − r)ν + (r − s) = D on the positive root and
    ∂F/∂n̄ = −ν/n_h − 1/n_d.  At n̄ = 0, D = 2 − r and
    dν/dn̄ = (1/n_h + 1/n_d)/(2 − r).
    """
    nu, D = _root_parts(n, n_h, r, n_d)
    if not _has_direct(n_d):
        return _as_output(nu / (np.asarray(n_h, dtype=np.float64) * D))
    rate = nu / np.asarray(n_h, dtype=np.float64) + 1.0 / np.asarray(n_d, dtype=np.float64)
    return _as_output(rate / D)


def qp_inverse_q(
    n: ArrayLike,
    inv_Q_qp0: ArrayLike,
    n_h: ArrayLike,
    r: float = 0.0,
    n_d: ArrayLike = np.inf,
) -> float | NDArray[np.float64]:
    """Quasiparticle loss 1/Q_qp at photon number n̄.

    Parameters
    ----------
    n : array_like
        Resonator photon number n̄ (dimensionless).
    inv_Q_qp0 : float or array_like
        Low-power quasiparticle loss 1/Q_qp0 (dimensionless).
    n_h : float or array_like
        Heating photon scale (dimensionless, > 0).
    r : float, optional
        Linear-loss fraction in [0, 1).
    n_d : float or array_like, optional
        Direct-generation photon scale (default ``np.inf``: off).

    Returns
    -------
    inv_Q_qp : float or ndarray
        1/Q_qp = ν(n̄)/Q_qp0.

    Notes
    -----
    Small-signal Mattis–Bardeen: 1/Q_qp = α S_1 x_qp ∝ n_qp at fixed
    distribution shape, so the loss scales with the density ratio ν.
    """
    nu, _ = _root_parts(n, n_h, r, n_d)
    return _as_output(nu * np.asarray(inv_Q_qp0, dtype=np.float64))


def qp_detuning(
    n: ArrayLike,
    inv_Q_qp0: ArrayLike,
    n_h: ArrayLike,
    r: float = 0.0,
    *,
    beta: ArrayLike,
    n_d: ArrayLike = np.inf,
) -> float | NDArray[np.float64]:
    """Fractional detuning shift from readout-generated quasiparticles.

    Parameters
    ----------
    n : array_like
        Resonator photon number n̄ (dimensionless).
    inv_Q_qp0 : float or array_like
        Low-power quasiparticle loss 1/Q_qp0 (dimensionless).
    n_h : float or array_like
        Heating photon scale (dimensionless, > 0).
    r : float, optional
        Linear-loss fraction in [0, 1).
    beta : float or array_like
        Keyword-only.  Frequency-to-dissipation response ratio
        β = S_2/S_1 (see :func:`mkidtools.models.mb_response.qp_response_ratio`).
        No default: β depends on f_r, Δ₀ and the qp distribution (≈ 2–3
        for Hf at 4 GHz), so a silent default would bias the model.
    n_d : float or array_like, optional
        Keyword-only.  Direct-generation photon scale (default ``np.inf``:
        off).

    Returns
    -------
    delta_x : float or ndarray
        δx = (β/2)(ν − 1)/Q_qp0, the extra fractional detuning relative to
        low power.  Positive means f_r moves DOWN (x = x_g + δx, the Swenson
        convention in which x_n > x_g for a > 0).

    Notes
    -----
    From δf_r/f_r = −(α/2) S_2 δx_qp and δ(1/Q) = α S_1 δx_qp,
    −δf_r/f_r = (β/2) δ(1/Q_qp) with δ(1/Q_qp) = (ν − 1)/Q_qp0.  The shift
    is referenced to low power, so δx(0) = 0.
    """
    nu, _ = _root_parts(n, n_h, r, n_d)
    beta_arr = np.asarray(beta, dtype=np.float64)
    return _as_output(0.5 * beta_arr * (nu - 1.0) * np.asarray(inv_Q_qp0, dtype=np.float64))


def heating_scale_from_slope(
    K_h: ArrayLike, inv_Q_qp0: ArrayLike, r: float = 0.0
) -> float | NDArray[np.float64]:
    """Heating photon scale n_h from the low-power slope of 1/Q_qp.

    Parameters
    ----------
    K_h : float or array_like
        Low-power slope K_h = d(1/Q_qp)/dn̄ at n̄ → 0 [per photon].  K_h = 0
        maps to n_h = ∞ (no heating).
    inv_Q_qp0 : float or array_like
        Low-power quasiparticle loss 1/Q_qp0.
    r : float, optional
        Linear-loss fraction in [0, 1).

    Returns
    -------
    n_h : float or ndarray
        n_h = (1/Q_qp0) / ((2 − r) K_h).

    Notes
    -----
    From dν/dn̄|₀ = 1/(n_h (2 − r)) and 1/Q_qp = ν/Q_qp0.  K_h is the
    well-conditioned fit parameter at low power (it is what a linear
    1/Q_i-vs-n̄ slope measures); n_h follows once 1/Q_qp0 and r are known.
    """
    if not (0.0 <= r < 1.0):
        raise ValueError(f"r must lie in [0, 1), got {r}")
    K_h = np.asarray(K_h, dtype=np.float64)
    with np.errstate(divide="ignore"):
        n_h = np.asarray(inv_Q_qp0, dtype=np.float64) / ((2.0 - r) * K_h)
    return _as_output(n_h)


def heating_slope_from_scale(
    n_h: ArrayLike, inv_Q_qp0: ArrayLike, r: float = 0.0
) -> float | NDArray[np.float64]:
    """Low-power slope K_h = d(1/Q_qp)/dn̄|₀ from the heating scale n_h.

    Parameters
    ----------
    n_h : float or array_like
        Heating photon scale (dimensionless, > 0; ``np.inf`` gives K_h = 0).
    inv_Q_qp0 : float or array_like
        Low-power quasiparticle loss 1/Q_qp0.
    r : float, optional
        Linear-loss fraction in [0, 1).

    Returns
    -------
    K_h : float or ndarray
        K_h = (1/Q_qp0) / ((2 − r) n_h) [per photon].

    Notes
    -----
    Inverse of :func:`heating_scale_from_slope`.
    """
    _validate(n_h, r)
    K_h = np.asarray(inv_Q_qp0, dtype=np.float64) / ((2.0 - r) * np.asarray(n_h, dtype=np.float64))
    return _as_output(K_h)
