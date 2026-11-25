"""Exact sample-by-sample inversion of S₂₁ at a fixed tone to the resonator state.

A notch resonator with asymmetric coupling (Khalil et al. 2012; the convention of
:func:`mkidtools.models.s21.resonance_from_detuning`) transmits

    S₂₁ = 1 − (1/Q̂_c) / (1/Q_r + 2i y),     1/Q̂_c = (1 − i·asym)/Q_c,

with asym = 2 Q_c x_a, 1/Q_r = 1/Q_i + 1/Q_c and y = (f_tone − f_r)/f_r.  S₂₁ is a
Möbius map of w ≡ 1/Q_r + 2i y, so with ζ ≡ 1 − S₂₁/g (g the readout-chain
baseline at the tone) it inverts exactly:

    1/(Q̂_c ζ) = 1/Q_r + 2i y,
    1/Q_i = Re[1/(Q̂_c ζ)] − 1/Q_c,     y = Im[1/(Q̂_c ζ)]/2.

This is the (δx, δQ_i⁻¹) transform of Zobrist et al., JATIS 7, 010501 (2021),
Eqs. (10a)–(10b) of arXiv:2012.05192v1, written in complex form.  The additions here are
the stored energy and the kinetic-inductance (KI) step:

- The radiated field is proportional to the intracavity field, a ∝ ζ, at every instant
  and for any history (coupled-mode theory with an arbitrary lossless background).  At
  fixed drive, n̄(t)/n̄_op = |ζ(t)|²/|ζ_op|².  Asymmetry and the coupling constant c_U
  cancel in the ratio.
- The KI shift is δx_KI = n̄/n_KI.  So δx_qp(t) = δy(t) − x_KI,op·(n̄(t)/n̄_op − 1) with
  x_KI,op = n̄_op/n_KI.  The Swenson cubic is needed only in the forward direction; in
  the inverse direction the stored energy is observed directly.

The derivations, validity conditions (slaved field, ring-down correction, channeliser),
calibration error propagation and noise properties are in
``docs/background/iq-inversion.md`` and are verified in
``docs/derivations/iq_inversion_d1.py``.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mkidtools.models.tls import HBAR

__all__ = [
    "zeta_from_s21",
    "invert_s21_state",
    "invert_s21_state_dynamic",
    "s21_from_state",
    "stored_energy_ratio",
    "photon_number_from_zeta",
    "ki_corrected_detuning",
]


def _inv_qc_hat(Q_c: float, asym: float) -> complex:
    """1/Q̂_c = (1 − i·asym)/Q_c, after validating Q_c."""
    Q_c = float(Q_c)
    if not (np.isfinite(Q_c) and Q_c > 0.0):
        raise ValueError(f"Q_c must be finite and > 0, got {Q_c}")
    asym = float(asym)
    if not np.isfinite(asym):
        raise ValueError(f"asym must be finite, got {asym}")
    return complex(1.0, -asym) / Q_c


def zeta_from_s21(s21: ArrayLike, g: complex | ArrayLike = 1.0) -> NDArray[np.complex128]:
    """Radiated-field coordinate ζ = 1 − S₂₁/g.

    Parameters
    ----------
    s21 : array_like, complex
        Measured transmission at the tone (any shape), in the same units as ``g``.
    g : complex or array_like, optional
        Readout-chain baseline at the tone (gain × e^{i·phase} × background transmission),
        so that S₂₁/g → 1 far from resonance.  Default 1 (``s21`` already normalised).

    Returns
    -------
    zeta : ndarray, complex128
        ζ = 1 − S₂₁/g (dimensionless).  ζ is proportional to the intracavity field:
        ζ = −d₂ a/(C₂₁ s_in) in coupled-mode theory (see Notes of
        :func:`stored_energy_ratio`).
    """
    return 1.0 - np.asarray(s21, dtype=np.complex128) / np.asarray(g, dtype=np.complex128)


def invert_s21_state(
    s21: ArrayLike,
    Q_c: float,
    asym: float = 0.0,
    g: complex | ArrayLike = 1.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Internal loss and detuning from S₂₁ at a fixed tone (exact, quasi-static).

    Parameters
    ----------
    s21 : array_like, complex
        Transmission at the tone, e.g. a calibrated IQ timestream (any shape).
    Q_c : float
        Coupling quality factor, Q_c = 1/Re(1/Q̂_c) (the package's fitted ``Q_c``).
    asym : float, optional
        Coupling asymmetry, asym = 2 Q_c x_a with x_a the fitted impedance-mismatch
        parameter of :func:`mkidtools.models.s21.resonance`.  Default 0.
    g : complex or array_like, optional
        Baseline at the tone (see :func:`zeta_from_s21`).  Default 1.

    Returns
    -------
    inv_Qi : ndarray, float64
        Instantaneous internal loss 1/Q_i (dimensionless).
    y : ndarray, float64
        Instantaneous fractional detuning y = (f_tone − f_r)/f_r.  y increases when f_r
        moves down (quasiparticles, KI), matching the x = x_g + δx convention of
        :mod:`mkidtools.models.self_consistent`.  f_r = f_tone/(1 + y).

    Notes
    -----
    With ζ = 1 − S₂₁/g, S₂₁/g = 1 − (1/Q̂_c)/w is the Möbius map of w = 1/Q_r + 2iy, whose
    inverse is w = 1/(Q̂_c ζ) with no small-signal expansion.  Hence
    1/Q_i = Re w − 1/Q_c and y = Im w/2.  Equivalent to Zobrist et al. (2021),
    Eqs. (10a)–(10b), where the bracketed quantities are y and 1/Q_i.

    Assumptions: the intracavity field follows the parameters adiabatically (they change
    slowly compared with the field time 2Q_r/ω).  :func:`invert_s21_state_dynamic` removes
    this.  The drive amplitude and phase are constant and the background is flat across
    the channel bandwidth.  The relation holds for any instantaneous (Q_i, f_r), so
    power-dependent (nonlinear) resonators are covered.  1/Q_i can come out negative
    from noise; no clipping is applied.
    """
    w = _inv_qc_hat(Q_c, asym) / zeta_from_s21(s21, g)
    return w.real - 1.0 / float(Q_c), 0.5 * w.imag


def s21_from_state(
    inv_Qi: ArrayLike,
    y: ArrayLike,
    Q_c: float,
    asym: float = 0.0,
    g: complex | ArrayLike = 1.0,
) -> NDArray[np.complex128]:
    """Steady-state S₂₁ at the tone for a resonator state (inverse of :func:`invert_s21_state`).

    Parameters
    ----------
    inv_Qi : array_like
        Internal loss 1/Q_i (may be ≤ 0; only 1/Q_r = 1/Q_i + 1/Q_c enters).
    y : array_like
        Fractional detuning (f_tone − f_r)/f_r.
    Q_c : float
        Coupling quality factor.
    asym : float, optional
        Coupling asymmetry 2 Q_c x_a.  Default 0.
    g : complex or array_like, optional
        Baseline at the tone.  Default 1.

    Returns
    -------
    s21 : ndarray, complex128
        g·[1 − (1/Q̂_c)/(1/Q_i + 1/Q_c + 2iy)].  Equal to
        ``g * resonance_from_detuning(y, 1/inv_Qi, Q_c, x_a=asym/(2*Q_c))``.

    Notes
    -----
    Evaluated as g·(w − 1/Q̂_c)/w with w − 1/Q̂_c = 1/Q_i + i(2y + asym/Q_c) formed
    directly.  The literal 1 − (1/Q̂_c)/w cancels to ~eps absolute, so it loses
    relative accuracy where |S₂₁/g| ≪ 1 (over-coupled, on resonance: |S₂₁/g| ≈ Q_c/Q_i).
    """
    iqc = _inv_qc_hat(Q_c, asym)
    inv_Qi = np.asarray(inv_Qi, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    w = inv_Qi + 1.0 / float(Q_c) + 2j * y
    v = inv_Qi + 1j * (2.0 * y - iqc.imag)  # w - 1/Q̂_c with Re(1/Q̂_c) = 1/Q_c cancelled
    return np.asarray(g, dtype=np.complex128) * (v / w)


def invert_s21_state_dynamic(
    s21: ArrayLike,
    Q_c: float,
    asym: float,
    f_tone: float,
    sample_rate: float,
    g: complex | ArrayLike = 1.0,
    axis: int = -1,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Internal loss and detuning including the resonator ring-down (field not slaved).

    Parameters
    ----------
    s21 : array_like, complex
        Uniformly sampled transmission at the tone; time runs along ``axis``.
    Q_c : float
        Coupling quality factor.
    asym : float
        Coupling asymmetry 2 Q_c x_a.
    f_tone : float
        Tone frequency [Hz].  Sets ω in the ring-down term; ω vs ω_r differs by O(y).
    sample_rate : float
        Sampling rate of ``s21`` [Hz].
    g : complex or array_like, optional
        Baseline at the tone.  Default 1.
    axis : int, optional
        Time axis.  Default −1.

    Returns
    -------
    inv_Qi, y : ndarray, float64
        As in :func:`invert_s21_state`.

    Notes
    -----
    Single-mode coupled-mode theory at constant drive gives, in the frame of the tone
    (e^{+iωt} convention, the one in which the steady-state loop is the Khalil form
    with +2iy),

        dζ/dt = −(ω/2)(w ζ − 1/Q̂_c),

    for arbitrary time dependence of w(t) = 1/Q_r(t) + 2iy(t).  This inverts exactly to

        w = [1/Q̂_c − (2/ω) dζ/dt] / ζ.

    The quasi-static estimate 1/(Q̂_c ζ) equals w filtered by the one-pole response
    1/(1 + sτ_c), with complex τ_c = 2/(ω w).  To first order it lags,
    w_qs ≈ w − τ_c dw/dt.  Off resonance Im τ_c ≠ 0, and the lag leaks dy/dt into 1/Q_i
    and d(1/Q_i)/dt into y.

    dζ/dt is taken by second-order central differences (``numpy.gradient``).  The
    derivative amplifies white noise ∝ frequency.  Apply this to band-limited data, or
    low-pass the result, and deconvolve the channeliser response from ζ (ζ is linear in
    the field) before calling it.  If the data had to be complex-conjugated to match the
    Khalil loop, conjugate them before calling this function.
    """
    zeta = zeta_from_s21(s21, g)
    if not (np.isfinite(sample_rate) and sample_rate > 0.0):
        raise ValueError(f"sample_rate must be finite and > 0, got {sample_rate}")
    if not (np.isfinite(f_tone) and f_tone > 0.0):
        raise ValueError(f"f_tone must be finite and > 0, got {f_tone}")
    dzeta_dt = np.gradient(zeta, 1.0 / float(sample_rate), axis=axis)
    omega = 2.0 * np.pi * float(f_tone)
    w = (_inv_qc_hat(Q_c, asym) - (2.0 / omega) * dzeta_dt) / zeta
    return w.real - 1.0 / float(Q_c), 0.5 * w.imag


def stored_energy_ratio(
    zeta: ArrayLike,
    zeta_op: complex,
    *,
    noise_var: float = 0.0,
    power_ratio: float | ArrayLike = 1.0,
) -> NDArray[np.float64]:
    """Stored energy relative to an operating point, n̄/n̄_op, from ζ.

    Parameters
    ----------
    zeta : array_like, complex
        ζ = 1 − S₂₁/g (:func:`zeta_from_s21`).
    zeta_op : complex
        Reference ζ at the operating point.  It should be noise-averaged, e.g. the mean
        of ζ over dark or pre-pulse data (mean, not |·| of samples).
    noise_var : float, optional
        Variance E|ν|² of the additive (amplifier) noise on ζ, i.e. E|δS₂₁|²/|g|², over
        the bandwidth of ``zeta``.  It is subtracted from |ζ|² to remove the bias
        E|ζ + ν|² = |ζ|² + E|ν|².  Default 0 (no correction).  Do not include resonator
        (TLS, generation–recombination) noise here: those are real fluctuations of the
        stored energy.
    power_ratio : float or array_like, optional
        P_g/P_g,op, the drive power relative to the operating point (the same tone).
        Default 1 (fixed drive, the pulse-analysis case).

    Returns
    -------
    n_ratio : ndarray, float64
        n̄/n̄_op = (P_g/P_g,op)(|ζ|² − noise_var)/|ζ_op|².

    Notes
    -----
    In coupled-mode theory with a lossless reciprocal background C and couplings d, the
    output is s_out = C₂₁ s_in + d₂ a.  So ζ = −d₂ a/(C₂₁ s_in) at every instant, whether
    or not the field is in steady state, and U = |a|² = (|C₂₁|²/|d₂|²) P_g |ζ|².  The
    constant equals c_U·2Q_c/(ω(1 + asym²)), with c_U = 2κ₁/κ_c the coupling factor of
    ``docs/derivations/qp_heating_d1_energy.py``.  It cancels in the ratio.

    With additive noise the ratio is unbiased when ``noise_var`` is the variance of the
    noise in the data actually squared (after any filtering).  The bias is constant, so it
    drops out of pulse heights measured from a pre-pulse baseline.  It matters for the
    absolute n̄.
    """
    z = np.asarray(zeta, dtype=np.complex128)
    z_op = complex(zeta_op)
    if z_op == 0:
        raise ValueError("zeta_op must be nonzero")
    return (
        np.asarray(power_ratio, dtype=np.float64)
        * (np.abs(z) ** 2 - float(noise_var))
        / abs(z_op) ** 2
    )


def photon_number_from_zeta(
    zeta: ArrayLike,
    P_g_W: float | ArrayLike,
    Q_c: float,
    asym: float,
    f_r: float,
    *,
    c_U: float = 1.0,
    noise_var: float = 0.0,
) -> NDArray[np.float64]:
    """Absolute photon number n̄ = U/(ħω) from ζ and the incident power.

    Parameters
    ----------
    zeta : array_like, complex
        ζ = 1 − S₂₁/g.
    P_g_W : float or array_like
        Incident feedline power at the device [W].
    Q_c : float
        Coupling quality factor.
    asym : float
        Coupling asymmetry 2 Q_c x_a.
    f_r : float
        Frequency in ω = 2πf_r [Hz].  The package convention
        (:mod:`mkidtools.models.self_consistent`) is the low-power f_r0.  Using the
        tone instead changes n̄ by O(y).
    c_U : float, optional
        Coupling factor 2κ₁/κ_c (not fixed by S₂₁).  It is absorbed by the attenuation
        calibration.  Default 1, the convention of
        :func:`mkidtools.models.energy.stored_energy`.
    noise_var : float, optional
        Additive-noise variance on ζ to subtract (see :func:`stored_energy_ratio`).

    Returns
    -------
    n_bar : ndarray, float64
        n̄ = c_U·2P_g Q_c (|ζ|² − noise_var)/(ħω²(1 + asym²)).

    Notes
    -----
    With |ζ|² = (1 + asym²) Q_r²/(Q_c²(1 + 4Q_r²y²)), this equals D Q_r²/(1 + 4Q_r²y²),
    D = 2P_g/(Q_c ħω²): the closure of :mod:`mkidtools.models.self_consistent`
    evaluated at the observed state.
    """
    Q_c = float(Q_c)
    _inv_qc_hat(Q_c, asym)
    omega = 2.0 * np.pi * float(f_r)
    z2 = np.abs(np.asarray(zeta, dtype=np.complex128)) ** 2 - float(noise_var)
    return (
        float(c_U)
        * 2.0
        * np.asarray(P_g_W, dtype=np.float64)
        * Q_c
        * z2
        / (HBAR * omega**2 * (1.0 + float(asym) ** 2))
    )


def ki_corrected_detuning(
    y: ArrayLike,
    n_ratio: ArrayLike,
    x_ki_op: float,
) -> NDArray[np.float64]:
    """Detuning with the kinetic-inductance shift held at its operating-point value.

    Parameters
    ----------
    y : array_like
        Instantaneous detuning from :func:`invert_s21_state`.
    n_ratio : array_like
        Stored-energy ratio n̄/n̄_op from :func:`stored_energy_ratio`.
    x_ki_op : float
        KI detuning at the operating point, x_KI,op = n̄_op/n_KI (dimensionless).  Take
        it from a heating-aware power-sweep fit
        (:class:`mkidtools.models.self_consistent.PowerResponseModel`: ``n_KI`` and
        the model n̄ at the operating point).  A Swenson-only fit gives
        x_KI,op = (a/Q_r)/(1 + 4Q_r²y_op²), but for resonators with readout heating
        (e.g. Hf) its ``a`` absorbs the slow quasiparticle shift, and using it here
        over-corrects.

    Returns
    -------
    y_qp : ndarray, float64
        y − x_KI,op·(n̄/n̄_op − 1).  Subtract its operating-point value to get
        δx_qp(t) = δy(t) − δx_KI(t), the detuning change not due to KI.

    Notes
    -----
    δx_KI = n̄/n_KI at every instant (KI responds to the current on the field time
    scale).  Since n̄(t) is observed through |ζ(t)|², the subtraction is explicit.  It
    needs neither the Swenson cubic nor a separate real-time Q_i.  The Swenson term
    (a/Q)/(1 + 4Q²x²), with a ∝ Q³ at fixed drive and evaluated at the instantaneous
    (Q, x), equals x_KI,op|ζ|²/|ζ_op|² identically.  At small signal the map
    (1/Q_i, y) → (1/Q_i, y_qp) is linear and invertible, with Jacobian
    1 + 4Q_r x_KI u/(1 + u²), u = 2Q_r y, which vanishes only at the Swenson fold.  So it
    does not change the information in a two-coordinate optimal filter.
    """
    return np.asarray(y, dtype=np.float64) - float(x_ki_op) * (
        np.asarray(n_ratio, dtype=np.float64) - 1.0
    )
