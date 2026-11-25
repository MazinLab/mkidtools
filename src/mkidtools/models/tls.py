"""Two-level system (TLS) contributions to f_r and Q_i.

The TLS bath couples to the resonator's electric field and produces
temperature- and power-dependent shifts to both the resonant frequency and
the internal loss.  The standard form (Gao; Pappas et al.), parameterised as in
mkidcalculator (one F·tanδ amplitude, P_c in dB):

    δf_TLS(T, P)/f = (F·tanδ / π)
                     · [Re ψ(½ + iℏω/(2π k_B T)) − ln(ℏω/(2π k_B T))]
                     / √(1 + P/P_c)

    1/Q_TLS(T, P)  = F·tanδ · tanh(ℏω/(2 k_B T)) / √(1 + P/P_c)

where ω = 2π f_probe, F is the participation ratio (filling factor) of the
TLS-hosting dielectric, tanδ is the intrinsic loss tangent at zero
temperature and zero drive, and P_c is the saturation power scale.

Important: P here is the **internal (circulating) power** in the
resonator — not the feedline power and not the power at the device.  For
a shunt-coupled resonator on resonance,

    P_int = (2 Q_l² / Q_c) · P_feed_at_device,
    Q_l = (1/Q_i + 1/Q_c)⁻¹

(Bruno et al. 2015, Probst et al. 2015 / Zmuidzinas 2012 convention).
Use :func:`internal_power_dbm` to convert and :func:`photon_number` to
recover the mean photon occupation ⟨n⟩ = P_int / (ℏω²) for plotting.

Limits
------
- P → 0:  1/Q_TLS → F·tanδ · tanh(ℏω/2k_BT); δf_TLS reaches its full
  unsaturated value.
- P → ∞:  both contributions → 0 (TLS saturated).
- T → 0:  Re ψ(½ + iy) − ln(y) → 0 (no TLS shift relative to T = 0).
- T → ∞:  1/Q_TLS → 0 (TLS thermally depopulated).

References
----------
- N. Zobrist, mkidcalculator, https://github.com/zobristnicholas/mkidcalculator
  (GPL-3.0): ``Fr.two_level_systems`` (``models/fr.py`` L74–107,
  https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/fr.py#L74-L107)
  and ``Qi.two_level_systems`` (``models/qi.py`` L64–95,
  https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/qi.py#L64-L95).
  The loss term and the parameterisation are the same.  The frequency shift here subtracts
  ln(hf/2πk_BT), so the TLS bracket vanishes as T → 0; mkidcalculator (and Pappas et al.)
  subtract ln(hf/k_BT).  The two differ by the constant −(F·tanδ/π) ln 2π, which cancels when
  f_r is referenced to a base temperature, as in the temperature fits.  See
  ``docs/background/relation-to-mkidcalculator.md``.
- J. Gao, PhD thesis, California Institute of Technology (2008), Ch. 3.
- Pappas et al., IEEE Trans. Appl. Supercond. 21, 871 (2011).
- Bruno et al., Appl. Phys. Lett. 106, 182601 (2015).
- Probst et al., Rev. Sci. Instrum. 86, 024706 (2015).
- Zmuidzinas, Annu. Rev. Condens. Matter Phys. 3, 169 (2012), Eq. 35.
"""

from __future__ import annotations

import numpy as np
import scipy.special
from numpy.typing import ArrayLike, NDArray

# Planck constant [J·s], reduced [J·s], Boltzmann constant [J/K].
H_PLANCK: float = 6.62607015e-34
HBAR: float = H_PLANCK / (2.0 * np.pi)
K_B: float = 1.380649e-23


# ---------------------------------------------------------------------------
# Power conversions
# ---------------------------------------------------------------------------


def dbm_to_watts(p_dbm: ArrayLike) -> NDArray[np.float64]:
    """Convert power in dBm to linear watts.  0 dBm = 1 mW = 1e-3 W."""
    return np.power(10.0, (np.asarray(p_dbm, dtype=np.float64) - 30.0) / 10.0)


def watts_to_dbm(p_w: ArrayLike) -> NDArray[np.float64]:
    """Convert power in watts to dBm."""
    return 10.0 * np.log10(np.asarray(p_w, dtype=np.float64)) + 30.0


def internal_power_dbm(
    P_feed_dbm: ArrayLike,
    Q_i: ArrayLike,
    Q_c: ArrayLike,
) -> NDArray[np.float64]:
    """Internal (circulating) power for a shunt-coupled resonator on resonance.

    Parameters
    ----------
    P_feed_dbm : array_like
        Feedline power *at the device* [dBm] (i.e. VNA power minus the
        input-line attenuation).  Shape (N,) or scalar.
    Q_i : array_like
        Measured internal quality factor at each data point (from the per-sweep
        resonator fits).
    Q_c : array_like
        Measured coupling quality factor at each data point (from the per-sweep
        resonator fits).

    Returns
    -------
    P_int_dbm : ndarray
        Cycle-averaged circulating power [dBm], shape matching the inputs.

    Notes
    -----
    P_int = (2 Q_l² / Q_c) · P_feed where Q_l = (1/Q_i + 1/Q_c)⁻¹ is the
    total (loaded) quality factor.  This is the standard expression from
    input-output theory for a side-coupled λ/4 or λ/2 resonator driven on
    resonance.
    """
    P_feed_dbm = np.asarray(P_feed_dbm, dtype=np.float64)
    Q_i = np.asarray(Q_i, dtype=np.float64)
    Q_c = np.asarray(Q_c, dtype=np.float64)
    Q_l = 1.0 / (1.0 / Q_i + 1.0 / Q_c)
    gain_db = 10.0 * np.log10(2.0 * Q_l**2 / Q_c)
    return P_feed_dbm + gain_db


def photon_number(
    P_int_dbm: ArrayLike,
    f_probe: float,
) -> NDArray[np.float64]:
    """Mean photon occupation ⟨n⟩ corresponding to a given internal power.

    Parameters
    ----------
    P_int_dbm : array_like
        Internal (circulating) power [dBm].
    f_probe : float
        Probe frequency [Hz].

    Returns
    -------
    ndarray
        Mean photon number ⟨n⟩ = P_int / (ℏ ω²).

    Notes
    -----
    Useful for plotting TLS data on a photon-number axis.  Not used inside
    the fit itself.
    """
    P_int_W = dbm_to_watts(P_int_dbm)
    omega = 2.0 * np.pi * float(f_probe)
    return P_int_W / (HBAR * omega**2)


def pc_dbm_from_photon_number(
    n_c: ArrayLike,
    f_probe: float,
) -> NDArray[np.float64]:
    """Inverse of :func:`photon_number` — Pc [dBm] for a given ⟨n_c⟩.

    Parameters
    ----------
    n_c : array_like
        TLS saturation photon number.  Typical MKID resonators have
        n_c in the 1–100 range.
    f_probe : float
        Probe frequency [Hz].

    Returns
    -------
    ndarray
        Pc in dBm.
    """
    omega = 2.0 * np.pi * float(f_probe)
    P_W = np.asarray(n_c, dtype=np.float64) * HBAR * omega**2
    return watts_to_dbm(P_W)


# ---------------------------------------------------------------------------
# Saturation factor and TLS model
# ---------------------------------------------------------------------------


def _saturation_factor(
    P_int_dbm: ArrayLike, Pc_dbm: float
) -> NDArray[np.float64]:
    """Return 1/√(1 + P/P_c) computed in dB space to avoid overflow.

    Parameters
    ----------
    P_int_dbm : array_like
        Internal power [dBm].
    Pc_dbm : float
        Saturation power [dBm].
    """
    delta_dB = np.asarray(P_int_dbm, dtype=np.float64) - float(Pc_dbm)
    p_over_pc = np.power(10.0, delta_dB / 10.0)
    return 1.0 / np.sqrt(1.0 + p_over_pc)


def tls_frequency_shift(
    f_probe: float,
    T: ArrayLike,
    P_int_dbm: ArrayLike,
    F_tan_delta: float,
    Pc_dbm: float,
) -> NDArray[np.float64]:
    """Fractional TLS frequency shift δf/f.

    Parameters
    ----------
    f_probe : float
        Probe frequency [Hz].
    T : float or array_like
        Temperature [K].  Must be strictly positive.
    P_int_dbm : float or array_like
        Internal (circulating) power [dBm].  Use :func:`internal_power_dbm`
        to convert from feedline power and the measured (Q_i, Q_c).
    F_tan_delta : float
        Combined filling factor × intrinsic loss tangent (F · tanδ_TLS⁰),
        dimensionless.  Typical values 1e-6 to 1e-3.
    Pc_dbm : float
        TLS internal-power saturation scale [dBm].

    Returns
    -------
    ndarray
        Fractional frequency shift δf/f (dimensionless), broadcast to the
        shape of ``T``/``P_int_dbm``.

    Notes
    -----
    The bracket ``Re ψ(½ + iy) − ln(y)`` with y = ℏω/(2π k_B T) vanishes
    at T → 0, dips below zero near y ~ 1, and grows positive at T ≫
    ℏω/k_B.  Combined with the convention that f_r_base equals f_r at the
    fit's reference data point, a positive F_tan_delta reproduces the
    standard MKID phenomenology of f_r rising with T from its low-T value.
    """
    T = np.asarray(T, dtype=np.float64)
    if F_tan_delta == 0.0:
        out_shape = np.broadcast_shapes(T.shape, np.shape(P_int_dbm))
        return np.zeros(out_shape, dtype=np.float64)

    y = (H_PLANCK * f_probe) / (2.0 * np.pi * K_B * T)
    psi_real = np.real(scipy.special.digamma(0.5 + 1j * y))
    bracket = psi_real - np.log(y)
    sat = _saturation_factor(P_int_dbm, Pc_dbm)
    return (F_tan_delta / np.pi) * bracket * sat


def tls_inverse_q(
    f_probe: float,
    T: ArrayLike,
    P_int_dbm: ArrayLike,
    F_tan_delta: float,
    Pc_dbm: float,
) -> NDArray[np.float64]:
    """TLS contribution to the inverse internal quality factor 1/Q_TLS.

    Parameters
    ----------
    f_probe : float
        Probe frequency [Hz].
    T : float or array_like
        Temperature [K].  Must be strictly positive.
    P_int_dbm : float or array_like
        Internal (circulating) power [dBm].
    F_tan_delta : float
        Combined filling factor × intrinsic loss tangent.
    Pc_dbm : float
        TLS internal-power saturation scale [dBm].

    Returns
    -------
    ndarray
        1/Q_TLS broadcast to the shape of ``T``/``P_int_dbm``.
    """
    T = np.asarray(T, dtype=np.float64)
    if F_tan_delta == 0.0:
        out_shape = np.broadcast_shapes(T.shape, np.shape(P_int_dbm))
        return np.zeros(out_shape, dtype=np.float64)

    hf_over_2kT = (H_PLANCK * f_probe) / (2.0 * K_B * T)
    sat = _saturation_factor(P_int_dbm, Pc_dbm)
    return F_tan_delta * np.tanh(hf_over_2kT) * sat


# ---------------------------------------------------------------------------
# Generalised TLS form: temperature-dependent amplitude and saturation scale
# ---------------------------------------------------------------------------
# The functions above implement the ideal standard-tunneling-model (STM) result:
# a constant amplitude, a constant saturation scale, and a square-root approach
# to saturation.  That form is documented to fail for high-Q resonators (Burnett,
# Faoro & Lindström, Supercond. Sci. Technol. 29, 044008 (2016)).
#
# The functions below implement the composite form assembled by Crowley et al.,
# Phys. Rev. X 13, 041005 (2023), Eqs. (A2)-(A6) and (H1)-(H2), which is now
# standard in the field:
#
#     1/Q_TLS = A tanh(hf/2kT) / sqrt[ 1 + (n/n_sat)^beta2 tanh(hf/2kT) ]
#     n_sat(T) = (D T^beta1)^(1/beta2)
#
# The saturation photon number is temperature dependent because n_sat ~ 1/(T1 T2)
# with T1 ~ tanh(hf/2kT) (Gao, Caltech thesis 2008) and 1/T2 ~ k_B T^beta1
# (Burnett et al., Nat. Commun. 5, 4119 (2014)); beta2 on the photon number
# accounts for mode shapes saturating the ensemble differently (Wang et al.,
# Appl. Phys. Lett. 95, 233508 (2009)).
#
# One addition beyond Crowley et al., who hold the amplitude constant: an exponent
# ``p`` giving A(T) = A_ref (T/T_ref)^p.  See
# ``docs/background/tls.md`` for the motivation -- setting p = 0
# recovers their published form exactly.
#
# Conventions when comparing with the literature: beta2 sits INSIDE the square
# root, so the STM ideal is beta2 = 1 (not 1/2), and an exponent quoted on the
# whole bracket equals beta2/2.  n_sat is parameterised by its value at T_ref
# rather than by Crowley's D because D and beta2 are correlated by construction;
# their Appendix H fits D^(1/beta2) for the same reason.


def tls_amplitude(
    T: ArrayLike,
    A_ref: float,
    T_ref: float,
    p: float = 0.0,
) -> NDArray[np.float64]:
    """Unsaturated TLS loss amplitude A(T) = A_ref (T/T_ref)^p.

    Parameters
    ----------
    T : float or array_like
        Temperature [K].  Must be strictly positive.
    A_ref : float
        Amplitude at the reference temperature [dimensionless].  This is
        F·tanδ evaluated at ``T_ref``, i.e. the unsaturated 1/Q_TLS there
        before the ``tanh`` factor.
    T_ref : float
        Reference temperature [K], conventionally the lowest measured one, so
        that ``A_ref`` is directly readable from the data.
    p : float, optional
        Temperature exponent.  Default 0.0, a constant amplitude, which is the
        published Crowley et al. form.

    Returns
    -------
    ndarray
        A(T), broadcast to the shape of ``T``.

    Notes
    -----
    p > 0 means the loss *falls* as the temperature falls, opposite to the
    ``tanh(hf/2k_BT)`` factor of the ideal model.  That behaviour is observed in
    the few-photon, sub-100 mK regime and is attributed to a discrete (finite)
    TLS ensemble whose response bandwidth narrows below the TLS-photon detuning
    (Tai, Cai & Anlage, Adv. Quantum Technol. 7, 2200145 (2024)).
    """
    T = np.asarray(T, dtype=np.float64)
    return A_ref * (T / T_ref) ** p


def tls_saturation_photon_number(
    T: ArrayLike,
    n_sat_ref: float,
    T_ref: float,
    beta1: float = 0.0,
    beta2: float = 1.0,
) -> NDArray[np.float64]:
    """Saturation photon number n_sat(T) = n_sat_ref (T/T_ref)^(beta1/beta2).

    Parameters
    ----------
    T : float or array_like
        Temperature [K].
    n_sat_ref : float
        Saturation photon number at ``T_ref`` [photons].
    T_ref : float
        Reference temperature [K].
    beta1 : float, optional
        Exponent of the TLS decoherence rate, 1/T2 ∝ k_B T^beta1.  Default 0.0,
        a temperature-independent saturation scale.  May be negative; Crowley
        et al. Table I and Alexander et al. (APL Quantum 2, 036102 (2025)) Table I
        both report negative values,
        interpreted as a change in TLS-TLS interactions.
    beta2 : float, optional
        Saturation exponent on photon number.  Default 1.0, the STM ideal.

    Returns
    -------
    ndarray
        n_sat(T) [photons], broadcast to the shape of ``T``.

    Notes
    -----
    Equivalent to Crowley et al. Eq. (H2), n_sat = (D T^beta1)^(1/beta2), with
    D absorbed into ``n_sat_ref`` to decorrelate it from ``beta2``.
    """
    T = np.asarray(T, dtype=np.float64)
    return n_sat_ref * (T / T_ref) ** (beta1 / beta2)


def tls_saturation_denominator(
    f_probe: float,
    T: ArrayLike,
    n_bar: ArrayLike,
    n_sat_ref: float,
    T_ref: float,
    beta1: float = 0.0,
    beta2: float = 1.0,
) -> NDArray[np.float64]:
    """Saturation denominator sqrt[1 + (n/n_sat(T))^beta2 tanh(hf/2k_BT)].

    Parameters
    ----------
    f_probe : float
        Probe frequency [Hz].
    T : float or array_like
        Temperature [K].
    n_bar : float or array_like
        Intracavity photon number [photons].
    n_sat_ref, T_ref, beta1, beta2
        See :func:`tls_saturation_photon_number`.

    Returns
    -------
    ndarray
        The denominator, ≥ 1, broadcast over ``T`` and ``n_bar``.

    Notes
    -----
    Crowley et al. Eq. (A6).  The ``tanh`` inside the radical is not decorative:
    it follows from T1 ∝ tanh(hf/2k_BT) in n_sat ∝ 1/(T1 T2), and it is why this
    form is not simply ``(1 + n/n_c)**-beta`` with a redefined exponent.
    """
    T = np.asarray(T, dtype=np.float64)
    n_bar = np.asarray(n_bar, dtype=np.float64)
    thermal = np.tanh((H_PLANCK * f_probe) / (2.0 * K_B * T))
    n_sat = tls_saturation_photon_number(T, n_sat_ref, T_ref, beta1, beta2)
    return np.sqrt(1.0 + (n_bar / n_sat) ** beta2 * thermal)


def tls_inverse_q_general(
    f_probe: float,
    T: ArrayLike,
    n_bar: ArrayLike,
    A_ref: float,
    n_sat_ref: float,
    T_ref: float,
    p: float = 0.0,
    beta1: float = 0.0,
    beta2: float = 1.0,
) -> NDArray[np.float64]:
    """TLS loss with temperature-dependent amplitude and saturation scale.

        1/Q_TLS = A(T) tanh(hf/2kT) / sqrt[1 + (n/n_sat(T))^beta2 tanh(hf/2kT)]

    Parameters
    ----------
    f_probe : float
        Probe frequency [Hz].
    T : float or array_like
        Temperature [K].  Must be strictly positive.
    n_bar : float or array_like
        Intracavity photon number [photons].  Use
        :func:`photon_number` to convert from internal power.
    A_ref : float
        Unsaturated amplitude at ``T_ref`` [dimensionless].
    n_sat_ref : float
        Saturation photon number at ``T_ref`` [photons].
    T_ref : float
        Reference temperature [K].
    p : float, optional
        Amplitude exponent, A(T) = A_ref (T/T_ref)^p.  Default 0.0.
    beta1 : float, optional
        Saturation-scale exponent.  Default 0.0.
    beta2 : float, optional
        Saturation exponent on photon number.  Default 1.0 (STM ideal).

    Returns
    -------
    ndarray
        1/Q_TLS, broadcast over ``T`` and ``n_bar``.

    Notes
    -----
    ``p = beta1 = 0``, ``beta2 = 1`` is Crowley et al. with constant TLS
    parameters.  It is NOT identical to :func:`tls_inverse_q`, which omits the
    ``tanh`` inside the radical; the two agree wherever
    ``tanh(hf/2k_BT) → 1``, i.e. for ``k_BT ≪ hf/2``.
    """
    if A_ref == 0.0:
        shape = np.broadcast_shapes(np.shape(T), np.shape(n_bar))
        return np.zeros(shape, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    thermal = np.tanh((H_PLANCK * f_probe) / (2.0 * K_B * T))
    sat = tls_saturation_denominator(
        f_probe, T, n_bar, n_sat_ref, T_ref, beta1, beta2
    )
    return tls_amplitude(T, A_ref, T_ref, p) * thermal / sat


def tls_frequency_shift_general(
    f_probe: float,
    T: ArrayLike,
    n_bar: ArrayLike,
    A_ref: float,
    n_sat_ref: float,
    T_ref: float,
    p: float = 0.0,
    beta1: float = 0.0,
    beta2: float = 1.0,
) -> NDArray[np.float64]:
    """Fractional TLS frequency shift for the generalised form.

        df/f = (A(T)/pi) [Re psi(1/2 + i hf/(2 pi k_B T)) - ln(hf/(2 pi k_B T))]
               / sqrt[1 + (n/n_sat(T))^beta2 tanh(hf/2kT)]

    Takes the same parameters as :func:`tls_inverse_q_general`.

    Returns
    -------
    ndarray
        Fractional frequency shift δf/f, broadcast over ``T`` and ``n_bar``.
        Absolute, not referenced to any data point -- callers that need a
        reference-subtracted shift must subtract the value at their reference
        cell, as :func:`mkidtools.models.temperature_model.predict_fr_qi`
        does.

    Notes
    -----
    Same digamma expression as :func:`tls_frequency_shift`; only the amplitude
    and saturation denominator differ.
    """
    if A_ref == 0.0:
        shape = np.broadcast_shapes(np.shape(T), np.shape(n_bar))
        return np.zeros(shape, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    y = (HBAR * 2.0 * np.pi * f_probe) / (2.0 * np.pi * K_B * T)
    bracket = np.real(scipy.special.digamma(0.5 + 1j * y)) - np.log(y)
    sat = tls_saturation_denominator(
        f_probe, T, n_bar, n_sat_ref, T_ref, beta1, beta2
    )
    return tls_amplitude(T, A_ref, T_ref, p) * bracket / (np.pi * sat)
