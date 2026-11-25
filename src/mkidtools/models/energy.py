"""Stored energy, photon number and dissipated power of a notch resonator.

Photon units: the resonator state at each frequency point is the stored
energy U [J], or equivalently the mean photon number n̄ = U/(ħω) with
ω = 2π f_r.  All power-dependent physics (TLS saturation, kinetic
inductance nonlinearity, quasiparticle heating) is written in terms of n̄
divided by a model scale (n_c, n_KI, n_h), which is what makes the
input-line attenuation degenerate with those scales (see
:func:`rescale_for_attenuation`).

For a shunt (notch) coupled resonator driven by an incident feedline power
P_g at fractional detuning x = (f − f_r)/f_r,

    U(x) = 2 Q_t² P_g / (Q_c ω (1 + 4 Q_t² x²)),

with Q_t = (1/Q_i + 1/Q_c)⁻¹ the total (loaded) Q.  Energy conservation
closes this: the power missing from the transmitted and reflected waves,
P_g (1 − |S₂₁|² − |S₁₁|²), equals the internal dissipation ωU/Q_i.

References
----------
- Zmuidzinas, Annu. Rev. Condens. Matter Phys. 3, 169 (2012).
- Swenson et al., J. Appl. Phys. 113, 104501 (2013).
- Probst et al., Rev. Sci. Instrum. 86, 024706 (2015).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mkidtools.models.tls import HBAR


def _as_output(value: NDArray[np.float64]) -> float | NDArray[np.float64]:
    """Return a Python float for 0-d results, the array otherwise."""
    return float(value) if value.ndim == 0 else value


def _omega(f_r: ArrayLike) -> NDArray[np.float64]:
    """Angular frequency 2πf [rad/s]."""
    return 2.0 * np.pi * np.asarray(f_r, dtype=np.float64)


def stored_energy(
    P_g_W: ArrayLike,
    Q_t: ArrayLike,
    Q_c: ArrayLike,
    x: ArrayLike,
    f_r: ArrayLike,
) -> float | NDArray[np.float64]:
    """Energy stored in a notch-coupled resonator.

    Parameters
    ----------
    P_g_W : array_like
        Incident feedline power at the device [W].
    Q_t : array_like
        Total (loaded) quality factor (1/Q_i + 1/Q_c)⁻¹.
    Q_c : array_like
        Coupling quality factor.
    x : array_like
        Fractional detuning (f − f_r)/f_r of the drive from the (possibly
        power-shifted) resonance.
    f_r : array_like
        Resonance frequency [Hz].

    Returns
    -------
    U : float or ndarray
        Stored energy U = 2 Q_t² P_g / (Q_c ω (1 + 4 Q_t² x²)) [J].

    Notes
    -----
    On resonance U = 2Q_t²P_g/(Q_c ω), i.e. U·ω = P_int, the circulating
    power of :func:`mkidtools.models.tls.internal_power_dbm`.  The
    Lorentzian factor 1/(1 + 4Q_t²x²) is |a|² of the intracavity amplitude
    a ∝ 1/(1 + 2iQ_t x).  When a nonlinearity or heating shifts f_r, pass
    the self-consistent detuning x_n, not the generator detuning.
    """
    Q_t = np.asarray(Q_t, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    U = (
        2.0
        * Q_t**2
        * np.asarray(P_g_W, dtype=np.float64)
        / (np.asarray(Q_c, dtype=np.float64) * _omega(f_r) * (1.0 + 4.0 * Q_t**2 * x**2))
    )
    return _as_output(U)


def energy_to_photons(U: ArrayLike, f_r: ArrayLike) -> float | NDArray[np.float64]:
    """Convert stored energy to mean photon number.

    Parameters
    ----------
    U : array_like
        Stored energy [J].
    f_r : array_like
        Resonance frequency [Hz].

    Returns
    -------
    n : float or ndarray
        n̄ = U/(ħω), ω = 2πf_r (dimensionless).

    Notes
    -----
    Uses the resonance frequency, not the drive frequency; the two differ by
    ~1/Q, far below any other uncertainty in n̄.
    """
    return _as_output(np.asarray(U, dtype=np.float64) / (HBAR * _omega(f_r)))


def photons_to_energy(n: ArrayLike, f_r: ArrayLike) -> float | NDArray[np.float64]:
    """Convert mean photon number to stored energy.

    Parameters
    ----------
    n : array_like
        Mean photon number n̄ (dimensionless).
    f_r : array_like
        Resonance frequency [Hz].

    Returns
    -------
    U : float or ndarray
        U = n̄ ħω [J].

    Notes
    -----
    Inverse of :func:`energy_to_photons`.
    """
    return _as_output(np.asarray(n, dtype=np.float64) * HBAR * _omega(f_r))


def dissipated_power(U: ArrayLike, Q_i: ArrayLike, f_r: ArrayLike) -> float | NDArray[np.float64]:
    """Power dissipated inside the resonator.

    Parameters
    ----------
    U : array_like
        Stored energy [J].
    Q_i : array_like
        Internal quality factor (or a partial Q, e.g. Q_qp, to get the power
        absorbed by that channel alone).
    f_r : array_like
        Resonance frequency [Hz].

    Returns
    -------
    P_diss : float or ndarray
        P = ωU/Q_i [W].

    Notes
    -----
    Definition of Q: energy lost per radian is U/Q.  With Q_i → Q_qp this is
    the power P_qp = ωU/Q_qp delivered to quasiparticles, which drives the
    readout-heating model in :mod:`mkidtools.models.quasiparticle`.
    """
    return _as_output(
        _omega(f_r) * np.asarray(U, dtype=np.float64) / np.asarray(Q_i, dtype=np.float64)
    )


def peak_photon_number(
    P_g_W: ArrayLike, Q_t: ArrayLike, Q_c: ArrayLike, f_r: ArrayLike
) -> float | NDArray[np.float64]:
    """On-resonance mean photon number.

    Parameters
    ----------
    P_g_W : array_like
        Incident feedline power at the device [W].
    Q_t : array_like
        Total (loaded) quality factor.
    Q_c : array_like
        Coupling quality factor.
    f_r : array_like
        Resonance frequency [Hz].

    Returns
    -------
    n_peak : float or ndarray
        n̄(x = 0) = 2 Q_t² P_g / (Q_c ħω²).

    Notes
    -----
    Identical to ``photon_number(internal_power_dbm(P_dbm, Q_i, Q_c), f_r)``
    in :mod:`mkidtools.models.tls`.
    """
    Q_t = np.asarray(Q_t, dtype=np.float64)
    omega = _omega(f_r)
    n = (
        2.0
        * Q_t**2
        * np.asarray(P_g_W, dtype=np.float64)
        / (np.asarray(Q_c, dtype=np.float64) * HBAR * omega**2)
    )
    return _as_output(n)


def swenson_a_from_ki_scale(
    P_g_W: ArrayLike,
    Q_t: ArrayLike,
    Q_c: ArrayLike,
    f_r: ArrayLike,
    n_KI: ArrayLike,
) -> float | NDArray[np.float64]:
    """Swenson nonlinearity parameter a from a kinetic-inductance photon scale.

    Parameters
    ----------
    P_g_W : array_like
        Incident feedline power at the device [W].
    Q_t : array_like
        Total (loaded) quality factor (the Q in the Swenson equation).
    Q_c : array_like
        Coupling quality factor.
    f_r : array_like
        Resonance frequency [Hz].
    n_KI : array_like
        Kinetic-inductance photon scale: the KI detuning is δx = n̄/n_KI
        (dimensionless).

    Returns
    -------
    a : float or ndarray
        a = 2 Q_t³ P_g / (Q_c ħω² n_KI) = Q_t n_peak / n_KI.

    Notes
    -----
    Swenson et al. (2013): Q x_n = Q x_g + a/(1 + 4Q²x_n²).  Writing the
    KI shift as δx = n̄(x_n)/n_KI with n̄(x_n) = n_peak/(1 + 4Q_t²x_n²)
    gives Q_t δx = (Q_t n_peak/n_KI)/(1 + 4Q_t²x_n²), identifying a.
    n_KI is a material/geometry property; a is a per-power fit parameter.
    """
    n_peak = np.asarray(peak_photon_number(P_g_W, Q_t, Q_c, f_r), dtype=np.float64)
    return _as_output(
        np.asarray(Q_t, dtype=np.float64) * n_peak / np.asarray(n_KI, dtype=np.float64)
    )


def ki_scale_from_swenson_a(
    a: ArrayLike,
    P_g_W: ArrayLike,
    Q_t: ArrayLike,
    Q_c: ArrayLike,
    f_r: ArrayLike,
) -> float | NDArray[np.float64]:
    """Kinetic-inductance photon scale n_KI from a fitted Swenson a.

    Parameters
    ----------
    a : array_like
        Swenson nonlinearity parameter (dimensionless, > 0).
    P_g_W : array_like
        Incident feedline power at the device [W].
    Q_t : array_like
        Total (loaded) quality factor.
    Q_c : array_like
        Coupling quality factor.
    f_r : array_like
        Resonance frequency [Hz].

    Returns
    -------
    n_KI : float or ndarray
        n_KI = 2 Q_t³ P_g / (Q_c ħω² a) (dimensionless).

    Notes
    -----
    Inverse of :func:`swenson_a_from_ki_scale`.  A power sweep whose a ∝ P_g
    yields a constant n_KI; a drift in n_KI across powers flags a shift
    that is not kinetic inductance (e.g. quasiparticle heating or TLS).
    """
    n_peak = np.asarray(peak_photon_number(P_g_W, Q_t, Q_c, f_r), dtype=np.float64)
    return _as_output(np.asarray(Q_t, dtype=np.float64) * n_peak / np.asarray(a, dtype=np.float64))


def rescale_for_attenuation(
    value: ArrayLike,
    assumed_dB: float,
    new_dB: float,
    power: float = 1.0,
) -> float | NDArray[np.float64]:
    """Convert a fitted power-axis quantity to a different line attenuation.

    Parameters
    ----------
    value : array_like
        Quantity derived with input attenuation ``assumed_dB`` (e.g. a
        photon scale n_h, n_KI, n_c, a stored energy, or a per-photon slope).
    assumed_dB : float
        Input-line attenuation used to compute ``value`` [dB, positive =
        loss].
    new_dB : float
        Attenuation to convert to [dB].
    power : float, optional
        Power of P_g carried by ``value``: +1 for energies, photon numbers
        and photon scales (default); −1 for per-photon slopes such as
        K_h = d(1/Q)/dn̄.

    Returns
    -------
    rescaled : float or ndarray
        value · 10^{power·(assumed_dB − new_dB)/10}.

    Notes
    -----
    The device power is P_g = P_VNA · 10^{−A/10}.  Every photon number the
    model computes is n̄ ∝ P_g, so changing A multiplies every n̄ at every
    power and detuning by the same constant c = 10^{(A_assumed − A_new)/10}.
    Each power-dependent term depends on n̄ only through a ratio n̄/n_X
    (TLS n_c, KI n_KI, heating n_h; the Swenson a is itself ∝ P_g/n_KI), so
    the S₂₁ model is exactly invariant under n̄ → c n̄, n_X → c n_X: the
    attenuation is exactly degenerate with all energy scales and no fit to
    S₂₁ can determine it.  A fitted scale is therefore only meaningful
    together with the attenuation it was quoted at, and converting it is
    this rescaling.  The degeneracy is broken only by an independent
    absolute energy reference (a microscopic prediction of n_h, a
    calibrated line, a photon-number-resolved measurement).
    """
    factor = 10.0 ** (power * (assumed_dB - new_dB) / 10.0)
    return _as_output(np.asarray(value, dtype=np.float64) * factor)
