"""Synthetic resonator trajectories and raw records for tests and estimator studies.

:func:`zeta_trajectory` integrates the single-mode coupled-mode equation in the frame of
the tone (the convention of :func:`mkidtools.models.iq_inversion.invert_s21_state_dynamic`),

    dζ/dt = −(ω/2) (w ζ − 1/Q̂_c),     w = 1/Q_r + 2iy,

exactly for a w(t) that is piecewise constant on a fine grid: over a step h with constant w,
ζ(t + h) = ζ_ss + (ζ(t) − ζ_ss) exp(−ωwh/2) with ζ_ss = 1/(Q̂_c w).  Sampling the fine
trajectory gives ring-down-limited records with no discretisation error in the dynamics.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from mkidtools.models.s21 import mixer
from mkidtools.pulses.loop import LoopParams

__all__ = ["zeta_trajectory", "double_exponential", "raw_from_s21"]


def zeta_trajectory(
    w: NDArray[np.complex128],
    Q_c: float,
    asym: float,
    f_tone: float,
    h: float,
    zeta0: complex | None = None,
) -> NDArray[np.complex128]:
    """Exact ζ(t) for a piecewise-constant w on a uniform fine grid.

    Parameters
    ----------
    w : ndarray, complex, shape (..., n)
        w = 1/Q_r + 2iy on the fine grid (time on the last axis).
    Q_c, asym : float
        Coupling Q and asymmetry 2 Q_c x_a.
    f_tone : float
        Tone frequency [Hz].
    h : float
        Fine step [s].
    zeta0 : complex, optional
        Initial ζ; default the steady state of the first w.

    Returns
    -------
    ndarray, complex
        ζ at the grid points (same shape as ``w``).
    """
    w = np.asarray(w, dtype=np.complex128)
    iqc = complex(1.0, -float(asym)) / float(Q_c)
    omega = 2.0 * np.pi * float(f_tone)
    zss = iqc / w
    dec = np.exp(-0.5 * omega * w * h)
    out = np.empty_like(w)
    z = zss[..., 0].copy() if zeta0 is None else np.full(w.shape[:-1], zeta0, dtype=complex)
    for k in range(w.shape[-1]):
        out[..., k] = z
        z = zss[..., k] + (z - zss[..., k]) * dec[..., k]
    return out


def double_exponential(
    t: NDArray[np.float64], t0: float, tau_rise: float, tau_decay: float
) -> NDArray[np.float64]:
    """Unit-peak pulse shape (1 − e^{−(t−t0)/τ_r}) e^{−(t−t0)/τ_d} for t ≥ t0, else 0.

    Parameters
    ----------
    t : ndarray
        Times [s].
    t0 : float
        Onset [s].
    tau_rise, tau_decay : float
        Rise and decay times [s] (τ_rise = 0 gives an instantaneous rise).

    Returns
    -------
    ndarray
        Shape normalised to a maximum of 1.
    """
    x = np.clip(np.asarray(t, dtype=np.float64) - t0, 0.0, None)
    rise = 1.0 - np.exp(-x / tau_rise) if tau_rise > 0 else (x > 0).astype(float)
    y = np.where(np.asarray(t) >= t0, rise * np.exp(-x / tau_decay), 0.0)
    m = y.max()
    return y / m if m > 0 else y


def raw_from_s21(s21: NDArray[np.complex128], loop: LoopParams, f: float) -> NDArray[np.complex128]:
    """Forward readout chain: raw mixer output from resonator-only S₂₁ at tone f.

    Parameters
    ----------
    s21 : ndarray, complex
        Resonator-only (calibrated) S₂₁, any shape.
    loop : LoopParams
        Readout-chain parameters (baseline and mixer α, β, γ, δ).
    f : float
        Tone frequency [Hz].

    Returns
    -------
    ndarray, complex
        Raw mixer output I + iQ (raw units), same shape as ``s21``: mixer(g(f)·S₂₁), the
        inverse of :meth:`LoopParams.calibrate`.
    """
    g = loop.baseline(np.array([float(f)]))[0]
    return mixer(
        g * np.asarray(s21, dtype=np.complex128),
        alpha=loop.alpha,
        beta=loop.beta,
        gamma=loop.gamma,
        delta=loop.delta,
    )
