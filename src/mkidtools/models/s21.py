"""S21 forward model for a shunt-coupled superconducting resonator.

The full measured S₂₁(f) is:

    S₂₁(f) = mixer[ baseline(f) × resonance(f) ]

where:

    baseline(f) = (g₀ + g₁·x_m + g₂·x_m²) · exp[i·(φ₀ + φ₁·x_m)]

    resonance(f) = (Q_c + 2i·Q_i·Q_c·(x_n + x_a)) / (Q_i + Q_c + 2i·Q_i·Q_c·x_n)

    mixer(z) = Re z + γ + i·[α·(Re z·sin β + Im z·cos β) + δ]

with x_m = (f − f_m)/f_m (fractional offset from band center) and x_n the
(possibly nonlinear) detuning from resonance.  The mixer term models an
IQ (homodyne) readout: amplitude imbalance α and phase imbalance β of the Q
channel referenced to the I channel, and a DC offset γ + iδ.  It is the
identity at the defaults α = 1, β = γ = δ = 0, which is what a VNA measures;
the mixer is opt-in and leaves the VNA model bit-for-bit unchanged.

Convention map to ``loopfit`` / ``mkidcalculator`` (same author, same model [1]_ [2]_;
mkidcalculator ``models/s21.py`` L19–212, ``S21.baseline`` through ``S21.model``
(https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/s21.py#L19-L212),
and loopfit ``src/loopfit/ceres_fit.hpp`` L29–110, ``detuning`` through ``calibrate``
(https://github.com/zobristnicholas/loopfit/blob/300216b0212b57abb8a240a596887bbd14772bea/src/loopfit/ceres_fit.hpp#L29-L110)):
``f_r``↔``f0`` (low-power resonance, Hz in this package vs GHz there), ``Q_i``↔``qi``,
``Q_c``↔``qc``, ``x_a``↔``xa``, ``a``↔``a`` (= ``a_sqrt²``), ``g0..g2``↔
``gain0..gain2``, ``phi0, phi1``↔``phase0, phase1`` (``phase2`` = 0),
``f_m``↔``fm``, and ``alpha, beta, gamma, delta`` identical.  Their derived
``fr = f0(1 − a/q0)`` is the nonlinearly shifted resonance; ``tau`` there is
in ns because frequencies are in GHz.

References
----------
.. [1] N. Zobrist, mkidcalculator, https://github.com/zobristnicholas/mkidcalculator
       (GPL-3.0); the S₂₁ model, IQ-mixer distortion and calibration here follow
       ``S21.baseline``, ``S21.resonance``, ``S21.mixer``, ``S21.mixer_inverse``,
       ``S21.calibrate`` and ``S21.model`` in ``mkidcalculator/models/s21.py``.
.. [2] N. Zobrist, loopfit, https://github.com/zobristnicholas/loopfit (MIT); the same
       model in C++ (``baseline``, ``resonance``, ``mixer``, ``model`` and ``calibrate`` in
       ``src/loopfit/ceres_fit.hpp``), whose parameter names are mapped above.
.. [3] N. Zobrist, *Improving the Resolving Power of Ultraviolet to Near-Infrared
       Microwave Kinetic Inductance Detectors*, PhD thesis,
       University of California, Santa Barbara (2022), Appendix B, Eqs. B.5–B.6.
.. [4] M. S. Khalil, M. J. A. Stoutimore, F. C. Wellstood and K. D. Osborn,
       J. Appl. Phys. 111, 054510 (2012).
.. [5] Li et al., arXiv:2502.19818v2, Sec. 8.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mkidtools.models.nonlinearity import solve_nonlinear_detuning


def baseline(
    f: ArrayLike,
    f_m: float,
    g0: float,
    g1: float,
    g2: float,
    phi0: float,
    phi1: float,
) -> NDArray[np.complex128]:
    """Gain polynomial × phase rotation for the readout chain.

    Parameters
    ----------
    f : array_like
        Probe frequencies [Hz].
    f_m : float
        Measurement band center frequency [Hz].
    g0, g1, g2 : float
        Gain polynomial coefficients (constant, linear, quadratic).
    phi0, phi1 : float
        Phase offset [rad] and linear phase slope [rad].
        Cable delay τ = −φ₁/(2π·f_m).

    Returns
    -------
    ndarray, complex128
    """
    f = np.asarray(f, dtype=np.float64)
    x_m = (f - f_m) / f_m
    gain = g0 + g1 * x_m + g2 * x_m**2
    phase = np.exp(1j * (phi0 + phi1 * x_m))
    return gain * phase


def resonance(
    f: ArrayLike,
    f_r: float,
    Q_i: float,
    Q_c: float,
    x_a: float = 0.0,
    a: float = 0.0,
    forward_sweep: bool = True,
) -> NDArray[np.complex128]:
    """Normalized S₂₁ of a shunt-coupled resonator.

    Parameters
    ----------
    f : array_like
        Probe frequencies [Hz].
    f_r : float
        Resonant frequency [Hz].
    Q_i : float
        Internal quality factor.
    Q_c : float
        Coupling quality factor.
    x_a : float, optional
        Asymmetry detuning from impedance mismatch.  Default: 0.
    a : float, optional
        Nonlinearity parameter (0 = linear, bifurcation at ~0.77).
        Default: 0.
    forward_sweep : bool, optional
        Sweep direction for nonlinear branch selection.  Default: True.

    Returns
    -------
    ndarray, complex128
        Normalized S₂₁ (no baseline).

    Notes
    -----
    On resonance (f = f_r, x_a = 0, a = 0):  S₂₁ = Q_c / (Q_i + Q_c) = 1 − Q/Q_c.
    Far from resonance:  S₂₁ → 1.
    """
    f = np.asarray(f, dtype=np.float64)
    x_g = (f - f_r) / f_r
    Q = Q_i * Q_c / (Q_i + Q_c)

    x_n = x_g if a == 0.0 else solve_nonlinear_detuning(x_g, Q, a, forward_sweep=forward_sweep)

    return resonance_from_detuning(x_n, Q_i, Q_c, x_a=x_a)


def resonance_from_detuning(
    x_n: ArrayLike,
    Q_i: float | ArrayLike,
    Q_c: float,
    x_a: float = 0.0,
) -> NDArray[np.complex128]:
    """Normalized S₂₁ of a shunt-coupled resonator, given the detuning directly.

    This is the algebraic core of :func:`resonance`, factored out so that it can
    be evaluated directly from a (possibly nonlinear) detuning ``x_n`` without
    recomputing it from a frequency array.  Accepts per-point arrays for
    ``x_n`` and ``Q_i`` (broadcasting).

    Parameters
    ----------
    x_n : array_like
        (Possibly nonlinear) fractional detuning from resonance.
    Q_i : float or array_like
        Internal quality factor.  May vary per point (e.g. per temperature).
    Q_c : float
        Coupling quality factor.
    x_a : float, optional
        Asymmetry detuning from impedance mismatch.  Default: 0.

    Returns
    -------
    ndarray, complex128
        Normalized S₂₁ (no baseline).
    """
    x_n = np.asarray(x_n, dtype=np.float64)
    Q_i = np.asarray(Q_i, dtype=np.float64)

    numerator = Q_c + 2j * Q_i * Q_c * (x_n + x_a)
    denominator = Q_i + Q_c + 2j * Q_i * Q_c * x_n
    return numerator / denominator


def mixer(
    z: ArrayLike,
    alpha: float = 1.0,
    beta: float = 0.0,
    gamma: float = 0.0,
    delta: float = 0.0,
) -> NDArray[np.complex128]:
    """Distortion of an ideal complex signal by an imperfect IQ mixer.

    Parameters
    ----------
    z : array_like, complex
        Ideal (undistorted) complex signal I + iQ, any shape, in readout
        units (e.g. ADC volts).
    alpha : float, optional
        Amplitude imbalance: gain of the Q channel relative to I.  Default 1.
    beta : float, optional
        Phase imbalance [rad] of the Q channel relative to I.  Default 0.
        β ≈ π means the Q channel is sign-inverted (a conjugated record).
    gamma, delta : float, optional
        DC offsets of the I and Q channels, in the units of ``z``.  Default 0.

    Returns
    -------
    ndarray, complex128
        Measured signal

            I_m = I + γ,
            Q_m = α·(I·sin β + Q·cos β) + δ.

    Notes
    -----
    Identical to ``mkidcalculator.models.s21.S21.mixer`` (mkidcalculator
    ``models/s21.py`` L120–136,
    https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/s21.py#L120-L136)
    and to ``loopfit``'s ``mixer`` (loopfit ``src/loopfit/ceres_fit.hpp`` L67–81,
    https://github.com/zobristnicholas/loopfit/blob/300216b0212b57abb8a240a596887bbd14772bea/src/loopfit/ceres_fit.hpp#L67-L81),
    including the order of floating-point operations.  The
    map is linear in (I, Q) plus a constant, with determinant α·cos β, so it is
    invertible except at cos β = 0; see :func:`mixer_inverse`.  The imbalance is
    applied only when (α, β) ≠ (1, 0) and the offset only when (γ, δ) ≠ (0, 0),
    so the defaults return ``z`` unchanged (bit for bit).
    """
    z = np.asarray(z, dtype=np.complex128)
    if alpha != 1.0 or beta != 0.0:
        z = z.real + 1j * alpha * (z.real * np.sin(beta) + z.imag * np.cos(beta))
    if gamma != 0.0 or delta != 0.0:
        z = z + (gamma + 1j * delta)
    return z


def mixer_inverse(
    z: ArrayLike,
    alpha: float = 1.0,
    beta: float = 0.0,
    gamma: float = 0.0,
    delta: float = 0.0,
) -> NDArray[np.complex128]:
    """Undo :func:`mixer`: recover the ideal signal from the mixer output.

    Parameters
    ----------
    z : array_like, complex
        Measured complex signal I_m + iQ_m, any shape.
    alpha, beta, gamma, delta : float, optional
        Mixer parameters (see :func:`mixer`).  Defaults are the identity.

    Returns
    -------
    ndarray, complex128
        I + iQ with I = I_m − γ and Q = [(Q_m − δ)/α − I·sin β]/cos β.

    Notes
    -----
    Same formula as ``mkidcalculator`` ``S21.mixer_inverse`` (mkidcalculator
    ``models/s21.py`` L139–161,
    https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/s21.py#L139-L161)
    and ``loopfit`` ``calibrate`` (loopfit ``src/loopfit/ceres_fit.hpp`` L92–110,
    https://github.com/zobristnicholas/loopfit/blob/300216b0212b57abb8a240a596887bbd14772bea/src/loopfit/ceres_fit.hpp#L92-L110):
    first subtract the offset, then z → I + i·(−I·tan β + Q_m/(α·cos β)).
    Singular at cos β = 0 (a mixer with no Q information).
    """
    z = np.asarray(z, dtype=np.complex128)
    if gamma != 0.0 or delta != 0.0:
        z = z - (gamma + 1j * delta)
    if alpha != 1.0 or beta != 0.0:
        z = z.real + 1j * (-z.real * np.tan(beta) + z.imag / np.cos(beta) / alpha)
    return z


def s21_model(
    f: ArrayLike,
    f_r: float,
    Q_i: float,
    Q_c: float,
    f_m: float,
    g0: float,
    g1: float,
    g2: float,
    phi0: float,
    phi1: float,
    x_a: float = 0.0,
    a: float = 0.0,
    forward_sweep: bool = True,
    alpha: float = 1.0,
    beta: float = 0.0,
    gamma: float = 0.0,
    delta: float = 0.0,
) -> NDArray[np.complex128]:
    """Full measured S₂₁ = mixer[baseline × resonance].

    Parameters
    ----------
    f : array_like
        Probe frequencies [Hz].
    f_r : float
        Resonant frequency [Hz].  With ``a`` > 0 this is the low-power
        resonance (``loopfit``'s ``f0``); the response peaks near
        f_r·(1 − a/Q).
    Q_i : float
        Internal quality factor.
    Q_c : float
        Coupling quality factor.
    f_m : float
        Measurement band center frequency [Hz] (fixed, not fit).
    g0, g1, g2 : float
        Gain polynomial coefficients.
    phi0, phi1 : float
        Phase offset and linear phase slope [rad].
    x_a : float, optional
        Asymmetry detuning.  Default: 0.
    a : float, optional
        Nonlinearity parameter.  Default: 0.
    forward_sweep : bool, optional
        Sweep direction.  Default: True (low → high frequency).
    alpha, beta, gamma, delta : float, optional
        IQ-mixer amplitude imbalance, phase imbalance [rad] and I/Q offsets
        (see :func:`mixer`).  Defaults (1, 0, 0, 0) are the identity, i.e. the
        VNA model.

    Returns
    -------
    ndarray, complex128
    """
    bl = baseline(f, f_m, g0, g1, g2, phi0, phi1)
    res = resonance(f, f_r, Q_i, Q_c, x_a=x_a, a=a, forward_sweep=forward_sweep)
    return mixer(bl * res, alpha=alpha, beta=beta, gamma=gamma, delta=delta)


#: Keys of the readout-chain calibration read by :func:`calibrate_iq`.
CALIBRATION_KEYS: tuple[str, ...] = ("f_m", "g0", "g1", "g2", "phi0", "phi1")
#: Mixer keys read by :func:`calibrate_iq`; missing keys take the identity value.
MIXER_DEFAULTS: dict[str, float] = {"alpha": 1.0, "beta": 0.0, "gamma": 0.0, "delta": 0.0}


def _param_values(params: Any) -> dict[str, float]:
    """Plain {name: value} from a mapping or an ``lmfit.Parameters``-like object."""
    if hasattr(params, "valuesdict"):
        return dict(params.valuesdict())
    if isinstance(params, Mapping):
        return {k: (v.value if hasattr(v, "value") else v) for k, v in params.items()}
    raise TypeError(f"params must be a mapping or lmfit.Parameters, got {type(params)!r}")


def calibrate_iq(
    z: ArrayLike,
    f: ArrayLike,
    params: Any,
    *,
    mixer_correction: bool = True,
) -> NDArray[np.complex128]:
    """Remove the IQ mixer, gain polynomial and cable delay from measured data.

    Parameters
    ----------
    z : array_like, complex
        Measured I + iQ in raw readout units, any shape (a sweep, or pulse /
        noise records of shape (n_records, n_samples)).
    f : array_like or float
        Probe frequency [Hz] for each element of ``z``, broadcastable against
        it: the sweep frequencies, or the scalar tone frequency of a timestream.
    params : mapping or lmfit.Parameters
        Fit parameters with at least ``f_m, g0, g1, g2, phi0, phi1`` (the
        :func:`fit_s21 <mkidtools.fitting.s21_fit.fit_s21>` names).
        ``alpha, beta, gamma, delta`` are used when present (identity otherwise).
    mixer_correction : bool, optional
        Undo the mixer before dividing by the baseline (default True).

    Returns
    -------
    ndarray, complex128
        Resonator-only S₂₁ = mixer⁻¹(z)/baseline(f), normalised so that it tends
        to 1 far from resonance.  This is the ``s21`` (with ``g`` = 1) expected by
        :func:`mkidtools.models.iq_inversion.invert_s21_state` and
        :func:`~mkidtools.models.iq_inversion.zeta_from_s21`.

    Notes
    -----
    Equivalent to ``mkidcalculator`` ``S21.calibrate(params, z, f,
    center=False)`` (mkidcalculator ``models/s21.py`` L164–190,
    https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/s21.py#L164-L190),
    which is what mkidcalculator applies to pulse and noise records before
    computing phase and dissipation (``compute_phase_and_dissipation`` in
    mkidcalculator ``io/utils.py`` L132–136,
    https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/io/utils.py#L132-L136,
    calls ``S21.phase_and_dissipation``, which calibrates at ``models/s21.py`` L296
    and L318,
    https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/s21.py#L296
    and https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/s21.py#L318),
    and to ``loopfit.calibrate(center=False)``.
    The operation is per sample and stateless, so it can be applied chunk by
    chunk to a memory-mapped pulse file.
    """
    vals = _param_values(params)
    missing = [k for k in CALIBRATION_KEYS if k not in vals]
    if missing:
        raise KeyError(f"params lack calibration keys {missing}")
    z = np.asarray(z, dtype=np.complex128)
    if mixer_correction:
        mix = {k: float(vals.get(k, d)) for k, d in MIXER_DEFAULTS.items()}
        z = mixer_inverse(z, **mix)
    bl = baseline(
        f, vals["f_m"], vals["g0"], vals["g1"], vals["g2"], vals["phi0"], vals["phi1"]
    )
    return z / bl
