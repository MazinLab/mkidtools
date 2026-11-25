"""Parameterisation of the joint power-sweep model.

The fit parameters are chosen so that what small-signal data pin down
(the low-power loss floor, the heating slope, the KI scale) are single
parameters, while the weakly identified directions (the split of the floor
between quasiparticles and other loss, the linear-loss fraction r) are
separate parameters whose uncertainties are reported honestly
(``docs/background/readout-heating.md``, identifiability and parameterisation).

========================  ===================================================
name                      meaning
========================  ===================================================
``df_r0_ppm``             f_r0 = f_ref (1 + 1e-6 df_r0_ppm)
``log10_Qc``              Q_c = 10^v
``asym``                  2 Q_c x_a (asymmetry; tan of the Khalil angle)
``log10_Qfloor``          1/Q_floor = 1/Q_other + 1/Q_qp0 (low-power, non-TLS)
``phi1``                  cable-delay phase slope [rad per unit x_m]
``f_qp``                  (1/Q_qp0) Q_floor ∈ [1e-4, 1] (heating/direct)
``log10_Kh``              K_h = d(1/Q_qp)/dn̄ at n̄ → 0 [per photon], the
                          *total* small-signal slope of both generation
                          channels (heating/direct)
``f_direct``              fraction of K_h carried by the direct channel
                          (direct specs only: fixed 1 without heating, free
                          in [0, 1] with it)
``log10_one_minus_r``     r = 1 − 10^v, v ∈ [−8, 0] (heating; fixed 0 unless
                          ``fit_r``; the solver is tested to 1 − r = 1e-8)
``beta_qp``               Mattis–Bardeen β = S₂/S₁ (heating; fixed unless
                          ``fit_beta``)
``log10_nKI``             KI photon scale n_KI, δx_KI = n̄/n_KI (KI)
``log10_Atls``            unsaturated TLS loss at T_bath (incl. tanh) (TLS)
``log10_nsat``            effective TLS saturation photon number n_s (TLS)
``tls_beta``              TLS saturation exponent (TLS; fixed at the STM
                          value 1 unless ``fit_tls_beta``)
========================  ===================================================

Derived: 1/Q_qp0 = f_qp/Q_floor, 1/Q_other = (1 − f_qp)/Q_floor and
n_h = (1/Q_qp0)/((2 − r) K_h)
(:func:`mkidtools.models.quasiparticle.heating_scale_from_slope`).

Direct generation channel (``ModelSpec(direct=True)``): readout generation
∝ n̄ itself, (1 − r)ν² + (r − s)ν − (1 + s_d) = 0 with s_d = n̄/n_d
(:func:`mkidtools.models.quasiparticle.rt_density_ratio`).  At small n̄
ν ≈ 1 + (n̄/n_h + n̄/n_d)/(2 − r), so both channels add to the one slope the
data pin, K_h = (1/Q_qp0)(1/n_h + 1/n_d)/(2 − r).  K_h therefore stays the
total slope and ``f_direct`` splits it:

    1/n_h = (1 − f_direct)(2 − r) K_h Q_qp0,   1/n_d = f_direct (2 − r) K_h Q_qp0.

f_direct = 0 is the qp-absorption model, 1 the direct-only model, so
heating-only ⊂ mixed ⊃ direct-only are nested at fixed small-signal slope;
the channels differ only in curvature (ν ≈ s for s ≫ 1 versus
ν ≈ √(1 + s_d) at r = 0).

lmfit silently clips a value to [min, max] in ``Parameters.add`` and
``Parameter.set``.  Every parameter here is created and changed through
:func:`checked_add` / :func:`checked_set`, which raise instead.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import lmfit
import numpy as np

from mkidtools.models.quasiparticle import heating_slope_from_scale
from mkidtools.models.self_consistent import PowerResponseModel

CORE_NAMES: tuple[str, ...] = ("df_r0_ppm", "log10_Qc", "asym", "log10_Qfloor", "phi1")
HEATING_NAMES: tuple[str, ...] = ("f_qp", "log10_Kh", "log10_one_minus_r", "beta_qp")
DIRECT_NAMES: tuple[str, ...] = ("f_direct",)
KI_NAMES: tuple[str, ...] = ("log10_nKI",)
TLS_NAMES: tuple[str, ...] = ("log10_Atls", "log10_nsat", "tls_beta")

#: Default bounds of every fit parameter (``df_r0_ppm`` is set from the data).
DEFAULT_BOUNDS: dict[str, tuple[float, float]] = {
    "df_r0_ppm": (-np.inf, np.inf),
    "log10_Qc": (2.0, 9.0),
    "asym": (-20.0, 20.0),
    "log10_Qfloor": (2.0, 10.0),
    "phi1": (-np.inf, np.inf),
    "f_qp": (1e-4, 1.0),
    "log10_Kh": (-30.0, 0.0),
    "log10_one_minus_r": (-8.0, 0.0),
    "beta_qp": (0.0, 20.0),
    "log10_nKI": (-5.0, 25.0),
    "log10_Atls": (-12.0, -1.0),
    "log10_nsat": (-8.0, 15.0),
    "tls_beta": (0.05, 2.0),
    "f_direct": (0.0, 1.0),
}

#: The standard-tunnelling-model exponent: tls_beta = 1 reproduces
#: :func:`mkidtools.models.tls.tls_inverse_q` (see ``PowerResponseModel``).
TLS_BETA_STM: float = 1.0


# ---------------------------------------------------------------------------
# Model specification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelSpec:
    """Which power-dependent mechanisms a joint power-sweep fit includes.

    Parameters
    ----------
    name : str
        Label (e.g. ``"tls+ki+heating"``), used in ladder tables.
    ki : bool, optional
        Kinetic-inductance (Duffing) detuning δx = n̄/n_KI.  Default False.
    heating : bool, optional
        Readout quasiparticle heating (Rothwarf–Taylor ν(n̄), loss and
        pull) with generation ∝ the power absorbed by quasiparticles
        (scale n_h).  Default False.
    tls : bool, optional
        Saturable TLS loss.  Default True.
    fit_r : bool, optional
        Free the linear-loss fraction r (heating only).  Default False
        (r = 0, pure recombination).
    fit_beta : bool, optional
        Free the Mattis–Bardeen ratio β (heating only).  Default False
        (β fixed at the exact Boltzmann value at T_bath).
    fit_tls_beta : bool, optional
        Free the TLS saturation exponent (TLS only).  Default False
        (fixed at the STM value 1).
    direct : bool, optional
        Direct readout generation ∝ the stored energy (scale n_d; Dynes
        sub-gap pair breaking, or generation ∝ total absorbed power).
        Without ``heating`` the qp-absorption channel is off (n_h = ∞) and
        ``f_direct`` is fixed at 1; with it ``f_direct`` is free.  Uses the
        same quasiparticle loss/pull parameters as heating.  Default False.
    """

    name: str
    ki: bool = False
    heating: bool = False
    tls: bool = True
    fit_r: bool = False
    fit_beta: bool = False
    fit_tls_beta: bool = False
    direct: bool = False

    def __post_init__(self) -> None:
        if (self.fit_r or self.fit_beta) and not self.qp:
            raise ValueError(
                f"spec {self.name!r}: fit_r/fit_beta require heating=True or direct=True"
            )
        if self.fit_tls_beta and not self.tls:
            raise ValueError(f"spec {self.name!r}: fit_tls_beta requires tls=True")

    @property
    def qp(self) -> bool:
        """True if readout quasiparticle generation (either channel) is on."""
        return self.heating or self.direct

    def parameter_names(self) -> list[str]:
        """Names of all parameters (free or fixed) of this spec, in fit order."""
        names = list(CORE_NAMES)
        if self.tls:
            names += TLS_NAMES
        if self.qp:
            names += HEATING_NAMES
        if self.direct:
            names += DIRECT_NAMES
        if self.ki:
            names += KI_NAMES
        return names

    def default_vary(self, name: str) -> bool:
        """Whether ``name`` is free by default under this spec."""
        if name == "f_direct":
            return self.heating and self.direct
        if name == "log10_one_minus_r":
            return self.fit_r
        if name == "beta_qp":
            return self.fit_beta
        if name == "tls_beta":
            return self.fit_tls_beta
        return True


# ---------------------------------------------------------------------------
# Guarded lmfit access
# ---------------------------------------------------------------------------


def _check_in_bounds(name: str, value: float, lo: float, hi: float) -> None:
    if not np.isfinite(value):
        raise ValueError(f"parameter {name!r}: value must be finite, got {value}")
    if lo > hi:
        raise ValueError(f"parameter {name!r}: min {lo} > max {hi}")
    if not (lo <= value <= hi):
        raise ValueError(
            f"parameter {name!r}: value {value!r} outside [{lo!r}, {hi!r}] "
            "(lmfit would clip it silently)"
        )


def checked_add(
    params: lmfit.Parameters,
    name: str,
    value: float,
    *,
    min: float = -np.inf,  # noqa: A002 - mirrors the lmfit keyword
    max: float = np.inf,  # noqa: A002
    vary: bool = True,
) -> lmfit.Parameter:
    """``params.add`` that raises instead of clipping an out-of-bounds value.

    Parameters
    ----------
    params : lmfit.Parameters
        Parameter set to extend.
    name : str
        Parameter name.
    value : float
        Initial value; must be finite and within [min, max].
    min, max : float, optional
        Bounds (default unbounded).
    vary : bool, optional
        Whether the parameter is free (default True).

    Returns
    -------
    param : lmfit.Parameter

    Raises
    ------
    ValueError
        If ``value`` is not finite or lies outside [min, max].
    """
    value = float(value)
    _check_in_bounds(name, value, float(min), float(max))
    params.add(name, value=value, min=float(min), max=float(max), vary=bool(vary))
    p = params[name]
    if p.value != value:  # pragma: no cover - defensive; lmfit changed the value
        raise RuntimeError(f"lmfit altered {name!r}: {value!r} -> {p.value!r}")
    return p


def checked_set(
    param: lmfit.Parameter,
    value: float | None = None,
    *,
    vary: bool | None = None,
    min: float | None = None,  # noqa: A002
    max: float | None = None,  # noqa: A002
) -> lmfit.Parameter:
    """``Parameter.set`` that raises instead of clipping.

    Parameters
    ----------
    param : lmfit.Parameter
        Parameter to modify in place.
    value : float, optional
        New value (default: keep).
    vary : bool, optional
        New vary flag (default: keep).
    min, max : float, optional
        New bounds (default: keep).

    Returns
    -------
    param : lmfit.Parameter

    Raises
    ------
    ValueError
        If the resulting value is not finite or lies outside the resulting
        bounds (``set(min=...)`` alone would otherwise clip the current value).
    """
    new_value = float(param.value if value is None else value)
    lo = float(param.min if min is None else min)
    hi = float(param.max if max is None else max)
    _check_in_bounds(param.name, new_value, lo, hi)
    param.set(value=new_value, vary=vary, min=lo, max=hi)
    if param.value != new_value:  # pragma: no cover - defensive
        raise RuntimeError(f"lmfit altered {param.name!r}: {new_value!r} -> {param.value!r}")
    return param


# ---------------------------------------------------------------------------
# Parameter map
# ---------------------------------------------------------------------------


def one_minus_r(v: float) -> float:
    """1 − r = 10^v for the ``log10_one_minus_r`` parameter v."""
    return float(10.0**v)


def derived_quantities(
    values: Mapping[str, float], spec: ModelSpec, f_ref: float
) -> dict[str, float]:
    """Physical quantities implied by a set of fit-parameter values.

    Parameters
    ----------
    values : mapping
        Fit-parameter values (at least ``spec.parameter_names()``).
    spec : ModelSpec
        Which mechanisms are active.
    f_ref : float
        Reference frequency of ``df_r0_ppm`` [Hz].

    Returns
    -------
    q : dict
        ``f_r0`` [Hz], ``Q_c``, ``x_a``, ``inv_Q_floor``, ``Q_floor``,
        ``inv_Q_other``, ``inv_Q_qp0``, ``Q_qp0`` (inf without heating),
        ``K_h`` [per photon, total small-signal slope], ``r``, ``f_direct``,
        ``n_h`` and ``n_d`` [photons; inf when that channel is off],
        ``beta_qp``, ``n_KI``
        [photons], ``tls_A_eff``, ``tls_n_sat`` [photons], ``tls_beta``,
        ``inv_Qi0`` (1/Q_i at n̄ → 0), ``Q_i0``, ``Q_t0``.

    Notes
    -----
    Pure formulas (no validation), so it can be finite-differenced at the
    edges of the parameter box for delta-method uncertainties.
    """
    v = values
    Q_c = 10.0 ** v["log10_Qc"]
    inv_floor = 10.0 ** (-v["log10_Qfloor"])
    q: dict[str, float] = {
        "f_r0": f_ref * (1.0 + 1e-6 * v["df_r0_ppm"]),
        "Q_c": Q_c,
        "x_a": v["asym"] / (2.0 * Q_c),
        "inv_Q_floor": inv_floor,
        "Q_floor": 1.0 / inv_floor,
    }
    if spec.qp:
        f_qp = v["f_qp"]
        omr = one_minus_r(v["log10_one_minus_r"])
        K_h = 10.0 ** v["log10_Kh"]
        inv_qp0 = f_qp * inv_floor
        f_d = (v["f_direct"] if spec.heating else 1.0) if spec.direct else 0.0
        n_tot = inv_qp0 / ((1.0 + omr) * K_h)  # 1/n_tot = 1/n_h + 1/n_d
        q.update(
            inv_Q_other=(1.0 - f_qp) * inv_floor,
            inv_Q_qp0=inv_qp0,
            Q_qp0=1.0 / inv_qp0,
            K_h=K_h,
            r=1.0 - omr,
            f_direct=f_d,
            n_h=n_tot / (1.0 - f_d) if f_d != 1.0 else np.inf,
            n_d=n_tot / f_d if f_d != 0.0 else np.inf,
            beta_qp=v["beta_qp"],
        )
    else:
        q.update(
            inv_Q_other=inv_floor,
            inv_Q_qp0=0.0,
            Q_qp0=np.inf,
            K_h=0.0,
            r=0.0,
            f_direct=0.0,
            n_h=np.inf,
            n_d=np.inf,
            beta_qp=0.0,
        )
    q["n_KI"] = 10.0 ** v["log10_nKI"] if spec.ki else np.inf
    if spec.tls:
        q.update(
            tls_A_eff=10.0 ** v["log10_Atls"],
            tls_n_sat=10.0 ** v["log10_nsat"],
            tls_beta=v["tls_beta"],
        )
    else:
        q.update(tls_A_eff=0.0, tls_n_sat=np.inf, tls_beta=TLS_BETA_STM)
    q["inv_Qi0"] = inv_floor + q["tls_A_eff"]
    q["Q_i0"] = 1.0 / q["inv_Qi0"]
    q["Q_t0"] = 1.0 / (q["inv_Qi0"] + 1.0 / Q_c)
    return q


def values_to_model(
    values: Mapping[str, float], spec: ModelSpec, f_ref: float
) -> PowerResponseModel:
    """Build the :class:`PowerResponseModel` for a set of fit-parameter values.

    Parameters
    ----------
    values : mapping
        Fit-parameter values.
    spec : ModelSpec
        Active mechanisms.
    f_ref : float
        Reference frequency of ``df_r0_ppm`` [Hz].

    Returns
    -------
    model : PowerResponseModel

    Raises
    ------
    ValueError
        From the model constructor for unphysical combinations (e.g. a TLS
        exponent so steep that the energy peak is not unique).
    """
    q = derived_quantities(values, spec, f_ref)
    return PowerResponseModel(
        f_r0=q["f_r0"],
        Q_c=q["Q_c"],
        x_a=q["x_a"],
        inv_Q_other=max(q["inv_Q_other"], 0.0),
        tls_A_eff=q["tls_A_eff"],
        tls_n_sat=q["tls_n_sat"],
        tls_beta=q["tls_beta"],
        inv_Q_qp0=q["inv_Q_qp0"],
        n_h=q["n_h"],
        r=q["r"],
        beta_qp=q["beta_qp"],
        n_KI=q["n_KI"],
        n_d=q["n_d"],
    )


def model_to_values(
    model: PowerResponseModel, spec: ModelSpec, f_ref: float, phi1: float = 0.0
) -> dict[str, float]:
    """Inverse of :func:`values_to_model` (fit-parameter values of a model).

    Parameters
    ----------
    model : PowerResponseModel
        Model whose mechanisms match ``spec`` (e.g. ``inv_Q_qp0 > 0`` and a
        finite ``n_h`` when ``spec.heating``, a finite ``n_d`` when
        ``spec.direct``).
    spec : ModelSpec
        Active mechanisms.
    f_ref : float
        Reference frequency [Hz].
    phi1 : float, optional
        Cable-delay slope (not part of the model), default 0.

    Returns
    -------
    values : dict
        One value per ``spec.parameter_names()``.
    """
    inv_floor = model.inv_Q_other + (model.inv_Q_qp0 if spec.qp else 0.0)
    v: dict[str, float] = {
        "df_r0_ppm": (model.f_r0 / f_ref - 1.0) * 1e6,
        "log10_Qc": math.log10(model.Q_c),
        "asym": 2.0 * model.Q_c * model.x_a,
        "log10_Qfloor": -math.log10(inv_floor),
        "phi1": float(phi1),
    }
    if spec.tls:
        v.update(
            log10_Atls=math.log10(model.tls_A_eff),
            log10_nsat=math.log10(model.tls_n_sat),
            tls_beta=float(model.tls_beta),
        )
    if spec.qp:
        rate_h = 1.0 / model.n_h if spec.heating else 0.0
        rate_d = 1.0 / model.n_d if spec.direct else 0.0
        if spec.direct:
            K_h = model.inv_Q_qp0 * (rate_h + rate_d) / (2.0 - model.r)
            v["f_direct"] = rate_d / (rate_h + rate_d)
        else:
            K_h = float(heating_slope_from_scale(model.n_h, model.inv_Q_qp0, model.r))
        v.update(
            f_qp=model.inv_Q_qp0 / inv_floor,
            log10_Kh=math.log10(K_h),
            log10_one_minus_r=math.log10(1.0 - model.r),
            beta_qp=float(model.beta_qp),
        )
    if spec.ki:
        v["log10_nKI"] = math.log10(model.n_KI)
    return v


def build_parameters(
    spec: ModelSpec,
    values: Mapping[str, float],
    *,
    df_bounds_ppm: tuple[float, float] = (-np.inf, np.inf),
    fixed: Mapping[str, float] | None = None,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    beta_qp_default: float | None = None,
    tls_beta_default: float = TLS_BETA_STM,
) -> lmfit.Parameters:
    """lmfit Parameters for ``spec`` (every value checked against its bounds).

    Parameters
    ----------
    spec : ModelSpec
        Active mechanisms.
    values : mapping
        Starting values of the free parameters (extra keys ignored).
    df_bounds_ppm : (float, float), optional
        Bounds of ``df_r0_ppm`` (normally the data frequency range).
    fixed : mapping, optional
        Parameters to pin, name → value (vary=False).
    bounds : mapping, optional
        Bound overrides, name → (min, max).
    beta_qp_default : float, optional
        Value of ``beta_qp`` when it is not free (required with heating
        unless given in ``fixed`` or free).
    tls_beta_default : float, optional
        Value of ``tls_beta`` when not free (default 1, the STM value).

    Returns
    -------
    params : lmfit.Parameters

    Raises
    ------
    ValueError
        If a value is missing, not finite, or outside its bounds, or if
        ``fixed`` names an unknown parameter.
    """
    fixed = dict(fixed or {})
    bnd = dict(DEFAULT_BOUNDS)
    bnd["df_r0_ppm"] = (float(df_bounds_ppm[0]), float(df_bounds_ppm[1]))
    bnd.update(bounds or {})
    names = spec.parameter_names()
    unknown = set(fixed) - set(names)
    if unknown:
        raise ValueError(f"fixed parameters not in spec {spec.name!r}: {sorted(unknown)}")
    params = lmfit.Parameters()
    for name in names:
        vary = spec.default_vary(name) and name not in fixed
        if name in fixed:
            value = fixed[name]
        elif vary:
            if name not in values:
                raise ValueError(f"no starting value for free parameter {name!r}")
            value = values[name]
        elif name == "log10_one_minus_r":
            value = 0.0
        elif name == "beta_qp":
            if beta_qp_default is None:
                raise ValueError("beta_qp is fixed but no beta_qp_default was given")
            value = beta_qp_default
        elif name == "tls_beta":
            value = tls_beta_default
        elif name == "f_direct":
            value = 1.0  # direct channel alone
        else:  # pragma: no cover - every non-default-vary name is handled above
            value = values[name]
        lo, hi = bnd[name]
        checked_add(params, name, value, min=lo, max=hi, vary=vary)
    return params
