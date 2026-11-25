"""Fit f_r and Q_i sweeps to a Dynes-broadened Mattis-Bardeen + TLS model.

The unified entry point :func:`fit_resonator_sweep` accepts a flat list of
(T, P_feed, f_r, Q_i, Q_c) observations and auto-detects which axis(es)
vary:

* ``mode == "T"`` — temperature sweep at fixed power.
* ``mode == "P"`` — power sweep at fixed temperature.
* ``mode == "TP"`` — both axes vary; full 2-D fit.

The internal (circulating) power that drives TLS saturation is computed
from the measured (Q_i, Q_c) at each data point using
:func:`mkidtools.models.tls.internal_power_dbm`.  Q_c is therefore a
required input whenever TLS is being fit.

The MB + TLS forward model lives in
:mod:`mkidtools.models.temperature_model`; this module wraps it in an
lmfit residual with the reparameterisations

* Γ:  ``gamma_sqrt`` free, ``gamma_ratio = gamma_sqrt²`` derived.
* α:  ``scaled_alpha = tan(π(α − 0.5))`` free, ``alpha`` derived.

References
----------
- Li et al., arXiv:2502.19818v2
- Zobrist (2022), Ch. 2 and Ch. 4
- N. Zobrist, mkidcalculator, https://github.com/zobristnicholas/mkidcalculator (GPL-3.0):
  the reparameterisations above (``scaled_alpha``, the Dynes parameter through its square
  root, starting at α = 0.5 and Γ/Δ₀ = 0.01) and fitting the gap ratio at fixed T_c follow its
  temperature models: ``models/utils.py`` L10–15
  (https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/utils.py#L10-L15),
  ``models/fr.py`` L197–283 (https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/fr.py#L197-L283)
  and ``models/qi.py`` L187–291 (https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/qi.py#L187-L291).
- See :mod:`mkidtools.models.tls` for the TLS formulae.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass

import lmfit
import numpy as np
import scipy.optimize
from numpy.typing import NDArray

from mkidtools.models.gap import BCS_RATIO, K_B, bcs_gap
from mkidtools.models.temperature_model import (
    predict_fr_qi,
    predict_fr_qi_general,
)
from mkidtools.models.tls import H_PLANCK, internal_power_dbm, photon_number

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Parameter bounds
# ---------------------------------------------------------------------------

#: Default upper bound on the fitted Δ₀/(k_B T_c).  The most strongly coupled
#: conventional superconductors (Pb, Hg, Pb–Bi) reach ≈ 2.2–2.5.  The extra
#: headroom allows for an assumed T_c that is too low.
BCS_RATIO_MAX_DEFAULT: float = 3.0

#: The default lower bound on Δ₀/(k_B T_c) keeps 2Δ(T) at least this factor above
#: the probe photon energy at every fitted temperature.  See
#: :func:`bcs_ratio_pair_breaking_floor`.
PAIR_BREAKING_MARGIN: float = 1.1

#: Parameters whose lower bound of zero is a physical limit, not a range cut.
#: Γ = 0 is the BCS limit, 1/Q_floor = 0 means no floor, and F·tanδ = 0 means no
#: TLS.  Ending there says "consistent with zero" (the nested model), which is a
#: valid estimate, so it is not reported as a bound hit.
_ZERO_IS_PHYSICAL = frozenset({"gamma_sqrt", "Q_i_floor_inv", "F_tan_delta"})

#: Relative tolerance for "ended on a bound".  It is scaled by |bound|, or by
#: the bound span when the bound is zero.  lmfit's bound transform approaches an
#: edge quadratically, so a railed parameter usually sits well inside this.
_BOUND_RTOL = 1e-3


class ParameterAtBoundWarning(UserWarning):
    """A fitted parameter ended on one of its bounds.

    lmfit clips silently at bounds and still reports the fit as converged, so
    a value on a bound is the edge of the allowed range, not a minimum of the
    model.  Neither the value nor its stderr is a valid estimate.  To make it
    an error, use ``warnings.simplefilter("error", ParameterAtBoundWarning)``.
    """


def bcs_ratio_pair_breaking_floor(
    f_probe: float,
    T_c: float,
    T_max: float,
    margin: float = PAIR_BREAKING_MARGIN,
) -> float:
    """Smallest Δ₀/(k_B T_c) the Mattis–Bardeen model can be evaluated at.

    Parameters
    ----------
    f_probe : float
        Probe (readout) frequency [Hz].
    T_c : float
        Assumed critical temperature [K].  The ratio is defined relative to it.
    T_max : float
        Highest temperature in the data [K].
    margin : float, optional
        Required factor 2Δ(T_max) / (h f_probe).  Default
        :data:`PAIR_BREAKING_MARGIN`.

    Returns
    -------
    float
        The lower limit on the ratio, rounded up to 1e-3.

    Notes
    -----
    The conductivity integrals implement the sub-gap regime h f < 2Δ(T) only,
    and raise outside it (:func:`mkidtools.models.conductivity.complex_conductivity`).
    Readout photons above 2Δ would break pairs directly, so no resonator the
    model describes can have a gap below that.  Δ(T) falls with T, so the
    condition is set by the hottest point.

    Δ(T) depends only on Δ₀ (``bcs_gap`` uses t = k_B T / Δ₀), so this floor
    is really a floor on Δ₀.  In ratio units it scales as 1/T_c.  For 5 GHz
    readout of a T_c = 0.5 K film measured up to 50 mK it is 0.292, far below
    anything a mis-assumed T_c is likely to produce.  When the data reach a
    sizeable fraction of T_c it rises (1.14 for 5 GHz, T_c = 0.4 K, T_max =
    0.25 K), since a smaller gap would already have closed.
    """
    target = 0.5 * margin * H_PLANCK * f_probe  # required Δ(T_max) [J]
    ratio_lo = target / (K_B * T_c)  # Δ₀ = target, so Δ(T_max) <= target

    def excess(ratio: float) -> float:
        return float(bcs_gap(T_max, T_c, ratio)) - target

    ratio_hi = 2.0 * ratio_lo
    while excess(ratio_hi) <= 0.0:
        ratio_hi *= 2.0
    root = scipy.optimize.brentq(excess, ratio_lo, ratio_hi, xtol=1e-9)
    return float(np.ceil(root * 1e3) / 1e3)


def _add_bounded(
    params: lmfit.Parameters,
    name: str,
    value: float,
    bounds: tuple[float, float],
    vary: bool,
) -> None:
    """Add a bounded parameter, refusing an initial value lmfit would clip.

    ``lmfit.Parameter`` silently clips its value into ``[min, max]``, so an
    out-of-range initial value would silently start the fit elsewhere.  A
    fixed parameter would be held at the wrong value, which changes the model.
    A free parameter that starts exactly on a bound cannot move off it, because
    lmfit's bound transform has zero derivative there.  A fixed parameter
    outside the bounds keeps its value and the bounds are widened to include it.
    Bounds do not constrain a fixed parameter anyway.
    """
    lo, hi = bounds
    if vary:
        if not lo < value < hi:
            raise ValueError(
                f"{name} initial value {value!r} is not strictly inside its bounds "
                f"({lo!r}, {hi!r}). lmfit would clip it silently or leave it stuck "
                "on the bound. Change the initial value or the bounds."
            )
    else:
        lo, hi = min(lo, value), max(hi, value)
    params.add(name, value=value, min=lo, max=hi, vary=vary)


def _params_at_bounds(params: lmfit.Parameters) -> list[tuple[str, str, float, float]]:
    """Free parameters that ended on a bound: ``(name, 'lower'|'upper', edge, value)``.

    Zero lower bounds in :data:`_ZERO_IS_PHYSICAL` are skipped.  The tolerance
    is relative to the bound itself, not to the span.  A span-relative test
    would flag a well-determined small F·tanδ as sitting at zero whenever the
    bounds are much wider than its natural scale.
    """
    hits = []
    for name, p in params.items():
        if not p.vary or p.expr is not None or p.value is None:
            continue
        span = p.max - p.min
        for side, edge in (("lower", p.min), ("upper", p.max)):
            if not np.isfinite(edge):
                continue
            if edge == 0.0 and side == "lower" and name in _ZERO_IS_PHYSICAL:
                continue
            scale = abs(edge) if edge != 0.0 else (span if np.isfinite(span) else 1.0)
            if abs(p.value - edge) <= _BOUND_RTOL * scale:
                hits.append((name, side, float(edge), float(p.value)))
    return hits


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass
class ResonatorFitResult:
    """Result of a unified f_r/Q_i fit (T-only, P-only, or T+P).

    Attributes
    ----------
    params : lmfit.Parameters
        Best-fit parameters.
    lmfit_result : lmfit.MinimizerResult
    mode : str
        One of ``"T"``, ``"P"``, ``"TP"``.
    temperatures, powers_vna_dbm, powers_device_dbm, powers_int_dbm : ndarray
        Input arrays after sorting by (T, P).  ``powers_int_dbm`` is the
        computed circulating power used in the TLS terms (None if no
        TLS).
    f_r_data, Q_i_data, Q_c_data : ndarray
        Input data after sorting.
    f_r_model, Q_i_model : ndarray
        Best-fit predictions at the data points.
    success : bool
        Whether the fit converged and the covariance was estimated.
    params_at_bounds : tuple of str
        Free parameters that ended on a bound, each already reported by a
        :class:`ParameterAtBoundWarning`.  A zero floor on Γ, 1/Q_floor or
        F·tanδ does not count, because zero is a physical value there.  Treat
        a non-empty tuple as a failed fit, whatever ``success`` says.
    """

    params: lmfit.Parameters
    lmfit_result: lmfit.MinimizerResult
    mode: str
    temperatures: NDArray[np.float64]
    powers_vna_dbm: NDArray[np.float64] | None
    powers_device_dbm: NDArray[np.float64] | None
    powers_int_dbm: NDArray[np.float64] | None
    f_r_data: NDArray[np.float64]
    Q_i_data: NDArray[np.float64]
    Q_c_data: NDArray[np.float64] | None
    f_r_model: NDArray[np.float64]
    Q_i_model: NDArray[np.float64]
    success: bool
    params_at_bounds: tuple[str, ...] = ()

    @property
    def gamma_ratio(self) -> float:
        return self.params["gamma_ratio"].value

    @property
    def bcs_ratio(self) -> float:
        return self.params["bcs_ratio"].value

    @property
    def alpha(self) -> float:
        return self.params["alpha"].value

    @property
    def Q_i_floor(self) -> float:
        v = self.params["Q_i_floor_inv"].value
        return float("inf") if v <= 0 else 1.0 / v

    @property
    def F_tan_delta(self) -> float:
        return self.params["F_tan_delta"].value

    @property
    def Pc_dbm(self) -> float:
        return self.params["Pc_dbm"].value

    @property
    def p(self) -> float:
        """TLS amplitude exponent, A(T) = A_ref (T/T_ref)**p.

        Zero unless the fit used ``tls_form='general'`` with ``fit_p=True``.
        """
        return self.params["p"].value

    @property
    def beta1(self) -> float:
        """TLS saturation-scale exponent, n_sat(T) proportional to T**(beta1/beta2)."""
        return self.params["beta1"].value

    @property
    def beta2(self) -> float:
        """TLS saturation exponent on photon number.  The STM ideal is 1.0."""
        return self.params["beta2"].value

    @property
    def redchi(self) -> float:
        return self.lmfit_result.redchi

    def param_summary(self) -> dict[str, tuple[float, float | None]]:
        """Return ``{name: (value, stderr)}`` for the key physics parameters."""
        names = [
            "gamma_ratio",
            "bcs_ratio",
            "alpha",
            "T_c",
            "Q_i_floor_inv",
            "F_tan_delta",
            "Pc_dbm",
            "p",
            "beta1",
            "beta2",
        ]
        out: dict[str, tuple[float, float | None]] = {}
        for name in names:
            if name in self.params:
                p = self.params[name]
                out[name] = (p.value, p.stderr)
        return out


# ---------------------------------------------------------------------------
# Mode inference
# ---------------------------------------------------------------------------


def _infer_mode(
    temperatures: NDArray,
    powers_vna_dbm: NDArray | None,
) -> str:
    """Return ``"T"``, ``"P"``, or ``"TP"`` based on which axes vary."""
    T_varies = np.unique(np.round(temperatures, 6)).size > 1
    P_varies = powers_vna_dbm is not None and np.unique(np.round(powers_vna_dbm, 3)).size > 1
    if T_varies and P_varies:
        return "TP"
    if T_varies:
        return "T"
    if P_varies:
        return "P"
    raise ValueError(
        "Both temperature and power are constant — nothing to fit."
    )


# ---------------------------------------------------------------------------
# Residual
# ---------------------------------------------------------------------------


def _residual(
    params: lmfit.Parameters,
    temperatures: NDArray,
    powers_int_dbm: NDArray | None,
    f_r_data: NDArray,
    Q_i_data: NDArray,
    f_r_err: NDArray,
    Q_i_err: NDArray,
    f_probe: float,
    gamma_geom: float,
    tls_form: str = "ideal",
    T_ref: float | None = None,
) -> NDArray[np.float64]:
    """Joint (f_r, 1/Q_i) weighted residual."""
    f_r_base = params["f_r_base"].value
    f_r_model, Q_i_model = _predict(
        params, temperatures, powers_int_dbm, f_probe, f_r_base, gamma_geom,
        tls_form, T_ref,
    )
    r_fr = (f_r_model - f_r_data) / f_r_err
    r_qi = (1.0 / Q_i_model - 1.0 / Q_i_data) / Q_i_err
    return np.concatenate([r_fr, r_qi])


def _predict(
    params: lmfit.Parameters,
    temperatures: NDArray,
    powers_int_dbm: NDArray | None,
    f_probe: float,
    f_r_base: float,
    gamma_geom: float,
    tls_form: str,
    T_ref: float | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Evaluate the chosen model.  One place, so residual and result agree."""
    common = dict(
        T_c=params["T_c"].value,
        bcs_ratio=params["bcs_ratio"].value,
        gamma_ratio=params["gamma_ratio"].value,
        f_probe=f_probe,
        f_r_base=f_r_base,
        Q_i_floor_inv=params["Q_i_floor_inv"].value,
        alpha=params["alpha"].value,
        gamma_geom=gamma_geom,
        powers_int_dbm=powers_int_dbm,
        ref_index=0,
    )
    if tls_form == "general":
        return predict_fr_qi_general(
            temperatures,
            A_ref=params["F_tan_delta"].value,
            n_sat_ref=float(photon_number(params["Pc_dbm"].value, f_probe)),
            T_ref=T_ref,
            p=params["p"].value,
            beta1=params["beta1"].value,
            beta2=params["beta2"].value,
            **common,
        )
    return predict_fr_qi(
        temperatures,
        F_tan_delta=params["F_tan_delta"].value,
        Pc_dbm=params["Pc_dbm"].value,
        **common,
    )


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def fit_resonator_sweep(
    temperatures: NDArray,
    f_r: NDArray,
    Q_i: NDArray,
    *,
    Q_c: NDArray | None = None,
    powers_vna_dbm: NDArray | None = None,
    input_attenuation_dB: float = 0.0,
    T_c: float,
    f_probe: float | None = None,
    f_r_err: NDArray | None = None,
    Q_i_err: NDArray | None = None,
    fit_alpha: bool = False,
    fit_bcs_ratio: bool = False,
    fit_T_c: bool = False,
    fit_tls: bool | None = None,
    fit_Pc: bool | None = None,
    fit_f_r_base: bool = False,
    alpha_init: float = 0.5,
    bcs_ratio_init: float = BCS_RATIO,
    bcs_ratio_bounds: tuple[float, float] | None = None,
    gamma_ratio_init: float = 0.01,
    gamma_geom: float = 1.0,
    F_tan_delta_init: float = 1e-5,
    F_tan_delta_bounds: tuple[float, float] = (0.0, 1e-2),
    # Defaults assume Pc corresponds to ~10 photons at the probe frequency
    # used for typical MKID readout (~5 GHz); at 5 GHz the bounds cover ~0.1–1e5
    # photons (n = P_int/(ħω²), `mkidtools.models.tls.photon_number`).
    # Use `mkidtools.models.tls.pc_dbm_from_photon_number(n_c, f_probe)`
    # to set these from a target n_c when the probe frequency is far from 5 GHz.
    Pc_dbm_init: float = -90.0,
    Pc_dbm_bounds: tuple[float, float] = (-110.0, -50.0),
    # Generalised (Crowley et al.) TLS term.  tls_form="ideal" is the standard
    # TLS model; "general" enables p, beta1 and beta2.
    tls_form: str = "ideal",
    fit_p: bool = False,
    fit_beta1: bool = False,
    fit_beta2: bool = False,
    p_init: float = 0.0,
    p_bounds: tuple[float, float] = (-2.0, 4.0),
    beta1_init: float = 0.0,
    beta1_bounds: tuple[float, float] = (-3.0, 3.0),
    beta2_init: float = 1.0,
    beta2_bounds: tuple[float, float] = (0.05, 2.0),
    method: str = "leastsq",
) -> ResonatorFitResult:
    """Fit a resonator (T, P) sweep to the Mattis-Bardeen + TLS model.

    Parameters
    ----------
    temperatures : ndarray, shape (N,)
        Temperature at each data point [K].
    f_r : ndarray, shape (N,)
        Measured resonant frequency at each data point [Hz].
    Q_i : ndarray, shape (N,)
        Measured internal quality factor at each data point.
    Q_c : ndarray or None, shape (N,)
        Measured coupling quality factor at each data point.  Required when
        TLS is being fit (used to convert feedline power to internal
        circulating power).
    powers_vna_dbm : ndarray or None, shape (N,)
        VNA-reported readout power at each data point [dBm].  If None or
        all values equal, the fit runs in pure-temperature mode and TLS is
        disabled by default.
    input_attenuation_dB : float, optional
        Total VNA-to-device attenuation [dB], subtracted from
        ``powers_vna_dbm`` before computing internal power.  Default 0.0.
    T_c : float
        Critical temperature [K].  Fixed by default; ``fit_T_c=True`` to
        free it within ±20%.  The model depends on ``T_c`` and ``bcs_ratio``
        only through Δ₀ = bcs_ratio·k_B·T_c (see Notes), so free at most one
        of them.
    f_probe : float, optional
        Probe frequency for the conductivity integrals [Hz].  Defaults to
        the f_r value at the reference data point.
    f_r_err, Q_i_err : ndarray, optional
        Uncertainties on f_r [Hz] and 1/Q_i.  Default to 1e-7·f_r and
        0.05/Q_i, respectively.
    fit_alpha, fit_bcs_ratio, fit_T_c : bool, optional
        Whether to free α, Δ₀/k_BT_c, and T_c.  Defaults False.  Do not set
        ``fit_bcs_ratio`` and ``fit_T_c`` together: the two are exactly
        degenerate (see Notes) and the fit's Jacobian is singular.
    fit_tls : bool or None, optional
        If None (default), TLS is fit iff ``Q_c`` is provided.  Set
        explicitly to override.
    fit_Pc : bool or None, optional
        If None (default), Pc is varied only when P also varies and T
        varies (``mode == "TP"``).  In T-only mode Pc is degenerate with
        F_tan_delta and is held fixed; a warning is emitted in that case.
    fit_f_r_base : bool, optional
        Whether to free the overall frequency scale ``f_r_base``.  Default
        False, which fixes it at ``f_r[0]`` so the model passes exactly
        through the reference datum.  Set True when the reference point
        carries a systematic comparable to the residuals — otherwise that
        one point's error propagates as a rigid offset into every f_r
        residual.  Recommended for publication fits.
    alpha_init, bcs_ratio_init, gamma_ratio_init : float, optional
        Initial values for the MB parameters.  A parameter that is not fitted
        is held at its init.  A free parameter's init must lie strictly
        inside its bounds (ValueError otherwise), because lmfit would clip it
        silently.
    bcs_ratio_bounds : (float, float) or None, optional
        (min, max) for a free Δ₀/(k_B T_c).  The fit determines Δ₀; the ratio
        also carries the assumed ``T_c``, which is a systematic.  A DC T_c
        from another wafer, or an onset T_c, can be tens of percent to a
        factor ~2 away from the T_c that goes with the microwave gap, and
        fitted ratios well below the BCS 1.764 (≈ 0.85 with an assumed DC T_c)
        occur in practice.  So the default range is set by physics, not by BCS:

        * lower: :func:`bcs_ratio_pair_breaking_floor`, the smallest gap
          for which readout photons do not break pairs (2Δ(T_max) ≥ 1.1 h
          f_probe).  The model is undefined below it.  For 4–7 GHz readout of
          0.35–0.9 K films measured up to ~0.2 T_c it is 0.3–0.4.  It rises
          toward BCS when the data approach T_c, because the gap must still be
          open at the hottest point.  If ``fit_T_c`` is set, it is evaluated
          at the lowest allowed T_c.
        * upper: :data:`BCS_RATIO_MAX_DEFAULT` = 3.0.

        A fixed range such as (1.0, 2.5) is not used because fits whose
        minimum lies below 1.0 would rail silently at the bound.
    F_tan_delta_init, F_tan_delta_bounds : optional
        Initial value and (min, max) bounds for F·tanδ.
    Pc_dbm_init, Pc_dbm_bounds : optional
        Initial value and bounds for the TLS saturation scale [dBm].
    gamma_geom : float, optional
        Geometric current distribution factor.  Default 1.0 (thin film).
    method : str, optional
        lmfit minimizer method.  Default ``"leastsq"`` (Levenberg-Marquardt).

    tls_form : {'ideal', 'general'}, optional
        ``'ideal'`` (default) uses the standard-tunneling-model TLS term with a
        constant amplitude, a constant saturation scale and a square-root
        approach to saturation.
        ``'general'`` uses the composite form of Crowley et al., Phys. Rev. X
        13, 041005 (2023), in which the amplitude and the saturation photon
        number are power laws in temperature and the saturation exponent is
        free; see
        :func:`mkidtools.models.tls.tls_inverse_q_general`.  In that mode
        ``F_tan_delta`` is the amplitude at the reference temperature and
        ``Pc_dbm`` the saturation scale there.
    fit_p, fit_beta1, fit_beta2 : bool, optional
        Free the generalised-form exponents.  Ignored unless
        ``tls_form='general'``.  Defaults False, i.e. ``p = beta1 = 0`` and
        ``beta2 = 1``, which is Crowley et al. with constant TLS parameters.
    p_init, p_bounds : optional
        Amplitude exponent, A(T) = A_ref (T/T_ref)**p.
    beta1_init, beta1_bounds : optional
        Saturation-scale exponent, n_sat(T) ∝ T**(beta1/beta2).  May be
        negative.
    beta2_init, beta2_bounds : optional
        Saturation exponent on photon number.  The STM ideal is 1.0, not 0.5:
        beta2 sits inside the square root, so an exponent quoted on the whole
        bracket equals beta2/2.

    Returns
    -------
    ResonatorFitResult

    Warns
    -----
    ParameterAtBoundWarning
        If a free parameter ends on a bound (see
        ``ResonatorFitResult.params_at_bounds``).  lmfit reports such fits as
        converged.  Widen the bound or change the starting values; do not
        quote the value.

    Notes
    -----
    The data are sorted lexicographically by (T, P).  The reference point
    is index 0 after sorting (lowest T, lowest P).  Both the MB and the
    TLS frequency-shift contributions vanish at the reference by
    construction, so the fit parameter ``f_r_base = f_r[0]`` is preserved
    exactly there.

    ``T_c`` and ``bcs_ratio`` enter the model only through the zero-temperature
    gap Δ₀ = bcs_ratio·k_B·T_c: the gap Δ(T) is a function of k_B T/Δ₀ and the
    pair-breaking energy is Γ = gamma_ratio·Δ₀.  Freeing both therefore leaves
    a direction in parameter space along which the residual does not change,
    so the Jacobian is singular and the uncertainties are undefined.  Free only
    one of them; the fit then determines Δ₀ and the other stays at its assumed
    value.  (``T_c`` also sets the pair-breaking floor on the ``bcs_ratio``
    bounds, but that does not enter the residual.)
    """
    temperatures = np.asarray(temperatures, dtype=np.float64)
    f_r = np.asarray(f_r, dtype=np.float64)
    Q_i = np.asarray(Q_i, dtype=np.float64)
    if Q_c is not None:
        Q_c = np.asarray(Q_c, dtype=np.float64)
    if powers_vna_dbm is not None:
        powers_vna_dbm = np.asarray(powers_vna_dbm, dtype=np.float64)

    n = temperatures.size
    for name, arr in [("f_r", f_r), ("Q_i", Q_i)]:
        if arr.size != n:
            raise ValueError(f"{name} length {arr.size} != temperatures length {n}")
    if Q_c is not None and Q_c.size != n:
        raise ValueError(f"Q_c length {Q_c.size} != temperatures length {n}")
    if powers_vna_dbm is not None and powers_vna_dbm.size != n:
        raise ValueError(
            f"powers_vna_dbm length {powers_vna_dbm.size} != temperatures length {n}"
        )

    # ── Determine mode and TLS activation ─────────────────────────────────
    mode = _infer_mode(temperatures, powers_vna_dbm)

    if fit_tls is None:
        fit_tls = Q_c is not None
    if fit_tls and Q_c is None:
        raise ValueError("fit_tls=True requires Q_c to be supplied.")
    if fit_tls and powers_vna_dbm is None:
        # TLS still fittable if T varies (degenerate with Pc); use uniform power.
        powers_vna_dbm = np.zeros(n, dtype=np.float64)

    # ── Sort data lexicographically by (T, P) ─────────────────────────────
    if powers_vna_dbm is None:
        sort_idx = np.argsort(temperatures, kind="mergesort")
    else:
        sort_idx = np.lexsort((powers_vna_dbm, temperatures))
    temperatures = temperatures[sort_idx]
    f_r = f_r[sort_idx]
    Q_i = Q_i[sort_idx]
    if Q_c is not None:
        Q_c = Q_c[sort_idx]
    if powers_vna_dbm is not None:
        powers_vna_dbm = powers_vna_dbm[sort_idx]

    if f_probe is None:
        f_probe = float(f_r[0])

    # ── Default uncertainties (when none are given) ──────────────────────
    if f_r_err is None:  # noqa: SIM108
        f_r_err = 1e-7 * f_r
    else:
        f_r_err = np.asarray(f_r_err, dtype=np.float64)[sort_idx]
    if Q_i_err is None:
        Q_i_err = (1.0 / Q_i) * 0.05
    else:
        Q_i_err = np.asarray(Q_i_err, dtype=np.float64)[sort_idx]

    # ── Power chain: VNA → at-device feedline → internal ─────────────────
    if powers_vna_dbm is not None:
        powers_device_dbm = powers_vna_dbm - input_attenuation_dB
    else:
        powers_device_dbm = None

    if fit_tls:  # noqa: SIM108
        powers_int_dbm = internal_power_dbm(powers_device_dbm, Q_i, Q_c)
    else:
        powers_int_dbm = None

    # ── Decide Pc variability ─────────────────────────────────────────────
    if fit_Pc is None:
        if fit_tls and mode == "TP":  # noqa: SIM114
            fit_Pc = True
        elif fit_tls and mode == "P":
            fit_Pc = True
        else:
            fit_Pc = False
    if fit_tls and not fit_Pc and mode != "T":
        # OK: user explicitly chose to fix Pc.
        pass
    if fit_tls and mode == "T":
        warnings.warn(
            "TLS fit in T-only mode: P_c is degenerate with F·tanδ, so "
            "P_c is held fixed at the supplied init.  F·tanδ recovered "
            "from this fit is effectively F·tanδ / √(1 + P/P_c).",
            UserWarning,
            stacklevel=2,
        )

    # ── Build lmfit Parameters ────────────────────────────────────────────
    params = lmfit.Parameters()

    # MB parameters: in P-only mode, T is constant so MB shape parameters
    # are degenerate; freeze them at their inits.
    mb_active = mode != "P"

    gamma_sqrt_init = float(np.sqrt(max(gamma_ratio_init, 1e-6)))
    params.add("gamma_sqrt", value=gamma_sqrt_init, min=0.0, vary=mb_active)
    params.add("gamma_ratio", expr="gamma_sqrt**2")

    # Δ₀/(k_B T_c) bounds: pair-breaking floor to strong coupling by default.
    # Δ₀ ∝ ratio·T_c, so a free T_c lowers the floor's Δ₀ by up to 20%.
    T_c_lowest = T_c * 0.8 if (fit_T_c and mb_active) else T_c
    ratio_floor = bcs_ratio_pair_breaking_floor(
        f_probe, T_c_lowest, float(np.max(temperatures))
    )
    if bcs_ratio_bounds is None:
        bcs_ratio_bounds = (ratio_floor, BCS_RATIO_MAX_DEFAULT)
        if ratio_floor >= BCS_RATIO_MAX_DEFAULT:
            raise ValueError(
                f"the pair-breaking floor on bcs_ratio ({ratio_floor:.3f} for "
                f"f_probe = {f_probe:.4g} Hz, T_c = {T_c_lowest:.4g} K) is above "
                f"the default upper bound {BCS_RATIO_MAX_DEFAULT}; pass bcs_ratio_bounds."
            )
    else:
        bcs_ratio_bounds = (float(bcs_ratio_bounds[0]), float(bcs_ratio_bounds[1]))
        if not 0.0 < bcs_ratio_bounds[0] < bcs_ratio_bounds[1]:
            raise ValueError(f"bcs_ratio_bounds must satisfy 0 < min < max, got {bcs_ratio_bounds}")
        if bcs_ratio_bounds[0] < ratio_floor and fit_bcs_ratio and mb_active:
            warnings.warn(
                f"bcs_ratio lower bound {bcs_ratio_bounds[0]:g} is below the pair-breaking "
                f"floor {ratio_floor:.3f} (2Δ(T_max) = {PAIR_BREAKING_MARGIN} h f_probe). "
                "If the fit goes there, the conductivity model raises ValueError.",
                UserWarning,
                stacklevel=2,
            )
    _add_bounded(params, "bcs_ratio", bcs_ratio_init, bcs_ratio_bounds,
                 vary=(fit_bcs_ratio and mb_active))

    if fit_T_c and mb_active:
        _add_bounded(params, "T_c", T_c, (T_c * 0.8, T_c * 1.2), vary=True)
    else:
        params.add("T_c", value=T_c, vary=False)

    Q_i_floor_inv_init = 1.0 / float(np.max(Q_i))  # smallest 1/Q (least-lossy point)
    params.add("Q_i_floor_inv", value=Q_i_floor_inv_init, min=0.0)

    # Overall frequency scale.  Fixed at the reference datum by default; see
    # the ``fit_f_r_base`` docstring for why publication fits should free it.
    params.add("f_r_base", value=float(f_r[0]), vary=fit_f_r_base)

    if fit_alpha and mb_active:
        scaled_alpha_init = float(np.tan(np.pi * (alpha_init - 0.5)))
        params.add("scaled_alpha", value=scaled_alpha_init)
        params.add("alpha", expr="arctan(scaled_alpha) / 3.141592653589793 + 0.5")
    else:
        params.add("alpha", value=alpha_init, vary=False)

    # TLS parameters
    _add_bounded(params, "F_tan_delta", F_tan_delta_init if fit_tls else 0.0,
                 F_tan_delta_bounds, vary=fit_tls)
    general = tls_form == "general"
    if tls_form not in ("ideal", "general"):
        raise ValueError(f"tls_form must be 'ideal' or 'general', got {tls_form!r}")
    _add_bounded(params, "p", p_init, p_bounds, vary=general and fit_p and fit_tls)
    _add_bounded(params, "beta1", beta1_init, beta1_bounds,
                 vary=general and fit_beta1 and fit_tls)
    _add_bounded(params, "beta2", beta2_init if general else 1.0, beta2_bounds,
                 vary=general and fit_beta2 and fit_tls)
    _add_bounded(params, "Pc_dbm", Pc_dbm_init, Pc_dbm_bounds, vary=fit_Pc)

    # ── Fit ───────────────────────────────────────────────────────────────
    # Reference cell after the (T, P) sort, so that in the generalised form
    # F_tan_delta and Pc_dbm are the amplitude and saturation scale *there*.
    T_ref = float(temperatures[0])

    result = lmfit.minimize(
        _residual,
        params,
        args=(
            temperatures,
            powers_int_dbm,
            f_r,
            Q_i,
            f_r_err,
            Q_i_err,
            f_probe,
            gamma_geom,
            tls_form,
            T_ref,
        ),
        method=method,
        max_nfev=10000,
    )

    # ── Evaluate best-fit model ──────────────────────────────────────────
    best = result.params
    f_r_model, Q_i_model = _predict(
        best, temperatures, powers_int_dbm, f_probe, best["f_r_base"].value,
        gamma_geom, tls_form, T_ref,
    )

    success = result.success and result.errorbars
    if not success:
        logger.warning(
            "Resonator sweep fit may not have converged or covariance estimation "
            "failed.  Check ResonatorFitResult.lmfit_result for details."
        )

    hits = _params_at_bounds(best)
    for name, side, edge, value in hits:
        hint = " (set via bcs_ratio_bounds)" if name == "bcs_ratio" else ""
        warnings.warn(
            f"{name} ended at its {side} bound {edge:.6g}{hint} (value {value:.6g}). "
            "lmfit clips at bounds, so this is the edge of the allowed range, not a "
            "minimum of the model; neither the value nor its stderr is valid. "
            "Widen the bound or change the starting values.",
            ParameterAtBoundWarning,
            stacklevel=2,
        )

    return ResonatorFitResult(
        params=best,
        lmfit_result=result,
        mode=mode,
        temperatures=temperatures,
        powers_vna_dbm=powers_vna_dbm,
        powers_device_dbm=powers_device_dbm,
        powers_int_dbm=powers_int_dbm,
        f_r_data=f_r,
        Q_i_data=Q_i,
        Q_c_data=Q_c,
        f_r_model=f_r_model,
        Q_i_model=Q_i_model,
        success=success,
        params_at_bounds=tuple(dict.fromkeys(h[0] for h in hits)),
    )
