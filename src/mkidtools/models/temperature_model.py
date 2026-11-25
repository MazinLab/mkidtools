"""Resonator observables f_r and Q_i as functions of temperature and power.

Predicts the resonant frequency and internal quality factor from two
contributions:

* Dynes-broadened Mattis-Bardeen complex conductivity (temperature-driven)
* Two-level system (TLS) dielectric response (temperature- and power-driven)

The full model is

    f_r(T, P) = f_r_base · {1 + (α γ/2) [σ₂(T)/σ₂(T₀) − 1]
                              + δf_TLS(T,P)/f − δf_TLS(T₀,P₀)/f }

    1/Q_i(T, P) = 1/Q_i_floor
                  + α γ [σ₁(T)/σ₂(T) − σ₁(T₀)/σ₂(T₀)]
                  + 1/Q_TLS(T, P)

where (T₀, P₀) is the data point at index ``ref_index`` (default: 0), α is
the kinetic inductance fraction, and γ is the geometric current
distribution factor (= 1 for thin films).  ``f_r_base`` is the resonant
frequency at the reference data point; both differential terms vanish
there by construction.

References
----------
- N. Zobrist, *Improving the Resolving Power of Ultraviolet to Near-Infrared
  Microwave Kinetic Inductance Detectors*, PhD thesis,
  University of California, Santa Barbara (2022), Eq. 2.25, Sec. 6.3
- Li et al., arXiv:2502.19818v2, Sec. 2
- N. Zobrist, mkidcalculator, https://github.com/zobristnicholas/mkidcalculator
  (GPL-3.0): the ``Fr`` and ``Qi`` models (``models/fr.py``, ``models/qi.py``) combine
  the same Dynes Mattis-Bardeen and TLS terms.  ``Qi.mattis_bardeen``
  (https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/qi.py#L21-L62)
  is the same α σ₁/σ₂ (γ = 1, before the reference subtraction).  ``Fr.mattis_bardeen``
  (https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/fr.py#L28-L72)
  uses the thin-film form −(α/2) Im(1/σ − 1/σ₀)/Im(1/σ₀) referenced to T = 0, which
  agrees with the σ₂ ratio here to first order in σ₁/σ₂ and in the shift.
- See :mod:`mkidtools.models.tls` for the TLS formulae and references.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from mkidtools.models.conductivity import complex_conductivity_from_physical
from mkidtools.models.tls import (
    photon_number,
    tls_frequency_shift,
    tls_frequency_shift_general,
    tls_inverse_q,
    tls_inverse_q_general,
)


def _mb_terms(
    temperatures: NDArray[np.float64],
    T_c: float,
    bcs_ratio: float,
    gamma_ratio: float,
    f_probe: float,
    alpha: float,
    gamma_geom: float,
    ref_index: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Reference-subtracted Mattis-Bardeen frequency shift and loss.

    Returns ``(df_mb, dloss_mb)``, both zero at ``ref_index`` by construction, so
    the absolute level of the loss must be supplied by a separate floor term.

    Shared by :func:`predict_fr_qi` and :func:`predict_fr_qi_general` so the two
    cannot drift apart.  The conductivity integrals are cached by unique
    temperature: in (T, P) mode the same T repeats once per power column and
    ``quad()`` dominates the cost, so this turns an N-point residual into one
    quad call per unique T (typically ~10x fewer than N).
    """
    unique_T, inv = np.unique(temperatures, return_inverse=True)
    s1_uniq = np.empty(unique_T.size)
    s2_uniq = np.empty(unique_T.size)
    for i, T in enumerate(unique_T):
        s1_uniq[i], s2_uniq[i] = complex_conductivity_from_physical(
            T, T_c, bcs_ratio, gamma_ratio, f_probe
        )
    sigma1 = s1_uniq[inv]
    sigma2 = s2_uniq[inv]
    s1_0 = sigma1[ref_index]
    s2_0 = sigma2[ref_index]
    ag = alpha * gamma_geom
    return (
        (ag / 2.0) * (sigma2 / s2_0 - 1.0),
        ag * (sigma1 / sigma2 - s1_0 / s2_0),
    )


def predict_fr_qi(
    temperatures: NDArray[np.float64],
    T_c: float,
    bcs_ratio: float,
    gamma_ratio: float,
    f_probe: float,
    f_r_base: float,
    Q_i_floor_inv: float,
    alpha: float,
    gamma_geom: float = 1.0,
    powers_int_dbm: NDArray[np.float64] | None = None,
    F_tan_delta: float = 0.0,
    Pc_dbm: float = 0.0,
    ref_index: int = 0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Predict f_r and Q_i from the Mattis-Bardeen + TLS model.

    Parameters
    ----------
    temperatures : ndarray
        Temperatures [K], shape (N,).
    T_c : float
        Critical temperature [K].
    bcs_ratio : float
        Gap ratio Δ₀/(k_B T_c).
    gamma_ratio : float
        Dynes broadening Γ/Δ₀ (dimensionless).
    f_probe : float
        Probe frequency [Hz].
    f_r_base : float
        Resonant frequency at the reference data point [Hz].
    Q_i_floor_inv : float
        Temperature- and power-independent inverse quality factor 1/Q_floor
        (residual cable, radiation, ohmic loss).
    alpha : float
        Kinetic inductance fraction L_k/L_total, in (0, 1].
    gamma_geom : float, optional
        Geometric current distribution factor.  Default: 1.0 (thin film).
    powers_int_dbm : ndarray or None, optional
        Internal (circulating) power at each data point [dBm], shape (N,).
        If None, all TLS terms are zero (pure Mattis-Bardeen).
    F_tan_delta : float, optional
        TLS strength F·tanδ.  Default: 0.0 (TLS disabled).
    Pc_dbm : float, optional
        TLS internal-power saturation scale [dBm].  Used only when both
        ``powers_int_dbm`` is provided and ``F_tan_delta != 0``.
    ref_index : int, optional
        Index of the reference (T₀, P₀) data point used for normalization.
        Default: 0.

    Returns
    -------
    f_r_model : ndarray, shape (N,)
        Model resonant frequency [Hz] at each data point.
    Q_i_model : ndarray, shape (N,)
        Model internal quality factor at each data point.
    """
    temperatures = np.asarray(temperatures, dtype=np.float64)
    df_mb, dloss_mb = _mb_terms(
        temperatures, T_c, bcs_ratio, gamma_ratio, f_probe, alpha,
        gamma_geom, ref_index,
    )

    # TLS contributions (only if powers and TLS strength both supplied)
    if powers_int_dbm is not None and F_tan_delta != 0.0:
        powers_int_dbm = np.asarray(powers_int_dbm, dtype=np.float64)
        df_tls_full = tls_frequency_shift(
            f_probe, temperatures, powers_int_dbm, F_tan_delta, Pc_dbm
        )
        loss_tls_full = tls_inverse_q(
            f_probe, temperatures, powers_int_dbm, F_tan_delta, Pc_dbm
        )
        # Subtract the value at the reference so f_r_base is the resonant
        # frequency at the reference data point.
        df_tls = df_tls_full - df_tls_full[ref_index]
        loss_tls = loss_tls_full  # absolute; Q_i_floor absorbs constants
    else:
        df_tls = 0.0
        loss_tls = 0.0

    f_r_model = f_r_base * (1.0 + df_mb + df_tls)

    Q_i_inv = Q_i_floor_inv + dloss_mb + loss_tls
    Q_i_inv = np.maximum(Q_i_inv, 1e-10)
    Q_i_model = 1.0 / Q_i_inv

    return f_r_model, Q_i_model


def predict_fr_qi_general(
    temperatures: NDArray[np.float64],
    T_c: float,
    bcs_ratio: float,
    gamma_ratio: float,
    f_probe: float,
    f_r_base: float,
    Q_i_floor_inv: float,
    alpha: float,
    gamma_geom: float = 1.0,
    powers_int_dbm: NDArray[np.float64] | None = None,
    A_ref: float = 0.0,
    n_sat_ref: float = 1.0,
    T_ref: float | None = None,
    p: float = 0.0,
    beta1: float = 0.0,
    beta2: float = 1.0,
    ref_index: int = 0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Predict f_r and Q_i with the generalised (Crowley) TLS term.

    Identical to :func:`predict_fr_qi` in its Mattis-Bardeen and floor terms --
    both call the same helper -- but the TLS contribution uses
    :func:`mkidtools.models.tls.tls_inverse_q_general`, whose amplitude and
    saturation photon number are power laws in temperature and whose saturation
    exponent is free.

    Parameters
    ----------
    temperatures : ndarray
        Temperatures [K], shape (N,).
    T_c : float
        Critical temperature [K].
    bcs_ratio : float
        Gap ratio Δ₀/(k_B T_c).
    gamma_ratio : float
        Dynes broadening Γ/Δ₀ (dimensionless).
    f_probe : float
        Probe frequency [Hz].
    f_r_base : float
        Resonant frequency at the reference data point [Hz].
    Q_i_floor_inv : float
        Temperature- and power-independent inverse quality factor.
    alpha : float
        Kinetic inductance fraction L_k/L_total, in (0, 1].
    gamma_geom : float, optional
        Geometric current distribution factor.  Default 1.0 (thin film).
    powers_int_dbm : ndarray or None, optional
        Internal (circulating) power at each data point [dBm], shape (N,).
        If None, or if ``A_ref`` is zero, all TLS terms vanish.
    A_ref : float, optional
        Unsaturated TLS amplitude at ``T_ref`` [dimensionless].  Default 0.0,
        i.e. TLS disabled.
    n_sat_ref : float, optional
        Saturation photon number at ``T_ref`` [photons].  Default 1.0.
    T_ref : float or None, optional
        Reference temperature [K] for the two power laws.  If None, the
        temperature of ``ref_index`` is used, which makes ``A_ref`` and
        ``n_sat_ref`` the values at the reference data point.
    p : float, optional
        Amplitude exponent.  Default 0.0 (Crowley et al. exactly).
    beta1 : float, optional
        Saturation-scale exponent.  Default 0.0.
    beta2 : float, optional
        Saturation exponent on photon number.  Default 1.0 (STM ideal).
    ref_index : int, optional
        Index of the reference (T₀, P₀) data point.  Default 0.

    Returns
    -------
    f_r_model : ndarray, shape (N,)
        Model resonant frequency [Hz].
    Q_i_model : ndarray, shape (N,)
        Model internal quality factor.

    Notes
    -----
    ``p = beta1 = 0`` and ``beta2 = 1`` recovers the published Crowley et al.
    form; see :func:`mkidtools.models.tls.tls_inverse_q_general` for why
    that is not bit-identical to :func:`predict_fr_qi` with the ideal TLS term.
    """
    temperatures = np.asarray(temperatures, dtype=np.float64)
    df_mb, dloss_mb = _mb_terms(
        temperatures, T_c, bcs_ratio, gamma_ratio, f_probe, alpha,
        gamma_geom, ref_index,
    )

    if powers_int_dbm is not None and A_ref != 0.0:
        if T_ref is None:
            T_ref = float(temperatures[ref_index])
        n_bar = photon_number(np.asarray(powers_int_dbm, dtype=np.float64), f_probe)
        kw = dict(A_ref=A_ref, n_sat_ref=n_sat_ref, T_ref=T_ref, p=p,
                  beta1=beta1, beta2=beta2)
        loss_tls = tls_inverse_q_general(f_probe, temperatures, n_bar, **kw)
        df_full = tls_frequency_shift_general(f_probe, temperatures, n_bar, **kw)
        # Subtract the reference so f_r_base is the frequency at that data point.
        df_tls = df_full - df_full[ref_index]
    else:
        loss_tls = 0.0
        df_tls = 0.0

    Q_i_inv = np.maximum(Q_i_floor_inv + dloss_mb + loss_tls, 1e-10)
    return f_r_base * (1.0 + df_mb + df_tls), 1.0 / Q_i_inv
