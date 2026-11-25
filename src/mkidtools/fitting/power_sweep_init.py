"""Automatic starting values for the joint power-sweep fit.

Strategy (``docs/background/readout-heating.md``, identifiability and parameterisation):

1. Fit every power separately with the Swenson model,
   :func:`mkidtools.fitting.s21_fit.fit_s21` (``nonlinear=True``).
2. f_ref, Q_c, x_a and the cable-delay slope φ₁ are medians over the lowest
   third of the powers (smallest KI/heating pull, cleanest circles).
3. The peak photon number of each power, n̄_p = photon_number(P_int), uses
   the per-power Q_i, Q_c and the device power at the assumed attenuation.
4. A quick 1-D fit of 1/Q_i(n̄_p) = L0 + A/√(1 + (n̄/n_s)^β) + K_h n̄ gives
   the TLS amplitude and saturation scale, the heating slope K_h and the
   floor 1/Q_floor = L0 (each term only where the spec has it).
5. The KI scale comes from the unclipped Swenson a_p (0.02 < a < 0.7;
   ``fit_s21`` caps a near 0.77): a measures the total pull per photon,
   1/n_eff = 1/n_KI + β K_h/2, so the heating pull is subtracted.
6. Powers whose raw data contain a discontinuity (a bifurcation
   jump) are flagged; the fit does those last (power homotopy).
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import scipy.optimize
from numpy.typing import NDArray

from mkidtools.data import MultiPowerSweep
from mkidtools.fitting._noise import _estimate_sigma, estimate_sigma
from mkidtools.fitting._power_sweep_params import (
    DEFAULT_BOUNDS,
    TLS_BETA_STM,
    ModelSpec,
)
from mkidtools.fitting.s21_fit import S21FitResult, fit_s21
from mkidtools.models.energy import ki_scale_from_swenson_a
from mkidtools.models.tls import dbm_to_watts, internal_power_dbm, photon_number

logger = logging.getLogger(__name__)

#: Swenson a range used for the KI scale (fit_s21 caps a at 0.77).
A_VALID: tuple[float, float] = (0.02, 0.7)
#: Starting f_qp: neutral between "all quasiparticle" and "all other loss".
F_QP_START: float = 0.5
#: Starting f_direct for a two-channel fit (neutral split of the slope).
F_DIRECT_START: float = 0.5
#: Weak-KI fallback: n_KI such that the Swenson a at the top power is this.
A_WEAK: float = 0.01


def detect_jump(z_cal: NDArray[np.complex128], sigma: float | None = None) -> tuple[bool, int]:
    """Locate a bifurcation jump (single-step discontinuity) in a sweep.

    Parameters
    ----------
    z_cal : ndarray, complex, shape (N,)
        Baseline-calibrated S₂₁ in sweep order.
    sigma : float, optional
        Per-component noise of ``z_cal`` (default :func:`_estimate_sigma`).

    Returns
    -------
    jumped : bool
        True if a step is both > 6√2 σ_eff (6 Rayleigh scales: probability
        e⁻¹⁸ per step for noise alone) and > 3× the median of its six
        neighbouring steps (a smooth but steep line shape has neighbours of
        similar size; a jump does not).
    index : int
        Index k of the largest such step (between points k and k + 1), −1
        if none.

    Notes
    -----
    σ_eff = max(σ, median|Δz|/(2√ln2)): for noise-dominated steps
    median|Δz| = σ√2 · √(2 ln 2), so the median step guards against an
    underestimated σ (the minimum-window estimator is biased low on noisy
    data).  Near a cusp a small jump and a single-valued line steeper than
    the sampling look the same, so a detection is a *candidate* jump.
    """
    z = np.asarray(z_cal, dtype=np.complex128)
    if z.size < 8:
        return False, -1
    if sigma is None:
        sigma = float(_estimate_sigma(z))
    d = np.abs(np.diff(z))
    n = d.size
    sigma = max(float(sigma), float(np.median(d)) / (2.0 * np.sqrt(np.log(2.0))))
    ok = np.zeros(n, dtype=bool)
    for k in np.flatnonzero(d > 6.0 * np.sqrt(2.0) * sigma):
        nb = np.concatenate([d[max(k - 3, 0) : k], d[k + 1 : min(k + 4, n)]])
        ok[k] = nb.size > 0 and d[k] > 3.0 * np.median(nb)
    if not ok.any():
        return False, -1
    k = int(np.flatnonzero(ok)[np.argmax(d[ok])])
    return True, k


def _tls_g(n: NDArray[np.float64], n_s: float, beta: float) -> NDArray[np.float64]:
    return 1.0 / np.sqrt(1.0 + (n / n_s) ** beta)


def fit_loss_vs_photons(
    n: NDArray[np.float64],
    inv_qi: NDArray[np.float64],
    err: NDArray[np.float64],
    *,
    tls: bool,
    heating: bool,
    tls_beta: float = TLS_BETA_STM,
) -> dict[str, float]:
    """Quick fit of 1/Q_i(n̄) = L0 + A g(n̄) + K_h n̄ across powers.

    Parameters
    ----------
    n : ndarray
        Peak photon number per power.
    inv_qi : ndarray
        1/Q_i per power (from per-power fits).
    err : ndarray
        1σ uncertainty of 1/Q_i per power.
    tls : bool
        Include A/√(1 + (n̄/n_s)^β).
    heating : bool
        Include K_h n̄.
    tls_beta : float, optional
        TLS exponent β (fixed; default 1).

    Returns
    -------
    fit : dict
        ``L0``, ``A``, ``n_s``, ``K_h`` (0/inf where the term is absent).

    Notes
    -----
    Log-parameterised with a soft-L1 loss (the per-power Q_i of bifurcated
    or strongly heated sweeps are biased).  K_h is bounded below by
    1e-3 L0/max n̄ (heating that changes the loss by < 0.1 % is not
    resolvable), A by 1e-3 L0.
    """
    n = np.asarray(n, dtype=np.float64)
    y = np.asarray(inv_qi, dtype=np.float64)
    e = np.maximum(np.asarray(err, dtype=np.float64), 1e-3 * np.abs(y))
    order = np.argsort(n)
    n, y, e = n[order], y[order], e[order]
    n_max = float(n.max())
    L0 = float(max(np.min(y), 1e-12))
    out = {"L0": L0, "A": 0.0, "n_s": np.inf, "K_h": 0.0}
    if not (tls or heating):
        out["L0"] = float(np.average(y, weights=1.0 / e**2))
        return out
    k_lo = 1e-3 * L0 / n_max
    k_hi = 10.0 * L0 / n_max
    lo_n = max(float(n.min()) / 100.0, 1e-6)
    hi_n = n_max * 100.0
    x0, lb, ub = [np.log(L0)], [np.log(L0 * 1e-3)], [np.log(max(y.max(), L0) * 10.0)]
    if tls:
        third = max(1, n.size // 3)
        A0 = max(float(np.mean(y[:third])) - L0, 0.05 * L0)
        half = L0 + 0.5 * A0
        cross = np.flatnonzero(y < half)
        n_s0 = float(n[cross[0]]) if cross.size else float(np.sqrt(n.min() * n_max))
        n_s0 = float(np.clip(n_s0, lo_n * 1.01, hi_n / 1.01))
        x0 += [np.log(A0), np.log(n_s0)]
        lb += [np.log(1e-3 * L0), np.log(lo_n)]
        ub += [np.log(max(y.max(), L0) * 10.0), np.log(hi_n)]
    if heating:
        K0 = float(np.clip((y[-1] - L0) / n_max, 2.0 * k_lo, 0.5 * k_hi))
        x0 += [np.log(K0)]
        lb += [np.log(k_lo)]
        ub += [np.log(k_hi)]
    x0 = np.clip(np.array(x0), np.array(lb) + 1e-9, np.array(ub) - 1e-9)

    def unpack(th: NDArray[np.float64]) -> tuple[float, float, float, float]:
        i = 1
        L, A, ns, K = np.exp(th[0]), 0.0, np.inf, 0.0
        if tls:
            A, ns = np.exp(th[1]), np.exp(th[2])
            i = 3
        if heating:
            K = np.exp(th[i])
        return L, A, ns, K

    def resid(th: NDArray[np.float64]) -> NDArray[np.float64]:
        L, A, ns, K = unpack(th)
        m = L + (A * _tls_g(n, ns, tls_beta) if tls else 0.0) + K * n
        return (m - y) / e

    sol = scipy.optimize.least_squares(
        resid, x0, bounds=(np.array(lb), np.array(ub)), loss="soft_l1", f_scale=3.0
    )
    L, A, ns, K = unpack(sol.x)
    out.update(L0=float(L), A=float(A), n_s=float(ns), K_h=float(K))
    return out


@dataclass
class PowerSweepInit:
    """Starting values for :func:`~mkidtools.fitting.power_sweep_fit.fit_power_sweep`.

    Attributes
    ----------
    f_ref : float
        Reference frequency of ``df_r0_ppm`` [Hz] (low-power median f_r).
    powers_vna_dbm : ndarray
        VNA powers used, ascending [dBm].
    P_g_W : ndarray
        Device powers at the assumed attenuation [W].
    input_attenuation_dB : float
        Assumed VNA-to-device attenuation [dB].
    per_power : list of S21FitResult or None
        Per-power Swenson fits (None where the fit raised).
    f_r, Q_i, Q_c, a : ndarray
        Per-power fitted values (NaN where unavailable).
    n_peak : ndarray
        Per-power peak photon number from the per-power fits.
    sigma : ndarray
        Per-power noise estimate of the raw data (per component).
    data_jump : ndarray of bool
        Whether each power's calibrated data contain a jump.
    data_jump_f : ndarray
        Frequency of the jump (midpoint of the step) [Hz], NaN if none.
    core : dict
        ``log10_Qc``, ``asym``, ``phi1`` and the low-power loaded ``Q_t0``
        (f_ref enters via ``df_r0_ppm`` = 0).
    loss_fits : dict
        (tls, qp) → output of :func:`fit_loss_vs_photons` (qp: a K_h n̄ term
        for either generation channel).
    inv_n_eff : float
        Median total pull per photon from the valid Swenson a (NaN if none).
    beta_qp : float or None
        β used to split the pull into KI and heating.
    tls_beta : float
        TLS exponent used in the 1-D loss fit.
    notes : list of str
        Fallbacks taken (reported, never silent).
    """

    f_ref: float
    powers_vna_dbm: NDArray[np.float64]
    P_g_W: NDArray[np.float64]
    input_attenuation_dB: float
    per_power: list[S21FitResult | None]
    f_r: NDArray[np.float64]
    Q_i: NDArray[np.float64]
    Q_c: NDArray[np.float64]
    a: NDArray[np.float64]
    n_peak: NDArray[np.float64]
    sigma: NDArray[np.float64]
    data_jump: NDArray[np.bool_]
    data_jump_f: NDArray[np.float64]
    core: dict[str, float]
    loss_fits: dict[tuple[bool, bool], dict[str, float]]
    inv_n_eff: float
    beta_qp: float | None
    tls_beta: float = TLS_BETA_STM
    notes: list[str] = field(default_factory=list)

    def ki_scale_guess(self, K_h: float = 0.0, beta_qp: float | None = None) -> float:
        """Starting n_KI given the heating slope already attributed to heating.

        Parameters
        ----------
        K_h : float, optional
            Heating slope K_h [per photon] (0 without heating).
        beta_qp : float, optional
            β (default: the value stored in the init).

        Returns
        -------
        n_KI : float
            1/n_KI = 1/n_eff − β K_h/2 from the Swenson a; if that is ≤ 0 or
            no a was usable, the weak-KI start n_KI = Q_t0 max(n̄)/A_WEAK
            (Swenson a = 0.01 at the top power).
        """
        beta = self.beta_qp if beta_qp is None else beta_qp
        inv = self.inv_n_eff
        if np.isfinite(inv) and K_h > 0.0 and beta is not None:
            inv = inv - 0.5 * beta * K_h
        if np.isfinite(inv) and inv > 0.0:
            return float(1.0 / inv)
        return float(self.core["Q_t0"] * np.nanmax(self.n_peak) / A_WEAK)

    def values(self, spec: ModelSpec) -> dict[str, float]:
        """Starting fit-parameter values for ``spec``.

        Parameters
        ----------
        spec : ModelSpec
            Mechanisms of the fit.

        Returns
        -------
        values : dict
            One value per free parameter of ``spec`` (fixed ones are filled
            by :func:`~mkidtools.fitting._power_sweep_params.build_parameters`),
            clipped into :data:`DEFAULT_BOUNDS` with a note if necessary.
        """
        lf = self.loss_fits[(spec.tls, spec.qp)]
        v: dict[str, float] = {
            "df_r0_ppm": 0.0,
            "log10_Qc": self.core["log10_Qc"],
            "asym": self.core["asym"],
            "log10_Qfloor": -np.log10(lf["L0"]),
            "phi1": self.core["phi1"],
        }
        if spec.tls:
            v["log10_Atls"] = np.log10(lf["A"])
            v["log10_nsat"] = np.log10(lf["n_s"])
            v["tls_beta"] = self.tls_beta
        if spec.qp:
            # K_h is the total small-signal slope of either generation
            # channel (both give ν ≈ 1 + n̄/((2 − r) n_tot) at small n̄).
            v["f_qp"] = F_QP_START
            v["log10_Kh"] = np.log10(lf["K_h"])
            v["log10_one_minus_r"] = 0.0
            if self.beta_qp is not None:
                v["beta_qp"] = self.beta_qp
        if spec.direct:
            v["f_direct"] = F_DIRECT_START if spec.heating else 1.0
        if spec.ki:
            K_h = lf["K_h"] if spec.qp else 0.0
            v["log10_nKI"] = np.log10(self.ki_scale_guess(K_h))
        for name, val in list(v.items()):
            lo, hi = DEFAULT_BOUNDS[name]
            if not np.isfinite(val) or not (lo <= val <= hi):
                new = float(np.clip(np.nan_to_num(val, nan=0.5 * (lo + hi)), lo, hi))
                note = f"{spec.name}: start {name}={val!r} clipped to {new!r}"
                if note not in self.notes:
                    self.notes.append(note)
                v[name] = new
        return v


def initial_guess(
    sweep: MultiPowerSweep,
    *,
    powers: list[float] | None = None,
    input_attenuation_dB: float | None = None,
    beta_qp: float | None = None,
    tls_beta: float = TLS_BETA_STM,
    noise: str | Callable[[NDArray[np.complex128]], float] = "second_difference",
) -> PowerSweepInit:
    """Automatic initialisation of a joint power-sweep fit.

    Parameters
    ----------
    sweep : MultiPowerSweep
        Power sweep at one bath temperature.
    powers : list of float, optional
        VNA powers to use [dBm] (default all).
    input_attenuation_dB : float, optional
        VNA-to-device attenuation [dB] (default ``sweep.input_attenuation_dB``).
    beta_qp : float, optional
        Mattis–Bardeen β used to split the frequency pull between KI and
        heating in the KI start value.
    tls_beta : float, optional
        TLS exponent of the 1-D loss fit (default 1).
    noise : str or callable, optional
        Per-power σ estimator (see
        :func:`mkidtools.fitting._noise.estimate_sigma`; default
        ``"second_difference"``), used for ``sigma`` and the jump detector.

    Returns
    -------
    init : PowerSweepInit

    Raises
    ------
    RuntimeError
        If no per-power fit succeeds.
    """
    atten = float(
        sweep.input_attenuation_dB if input_attenuation_dB is None else input_attenuation_dB
    )
    pw = np.array(sorted(sweep.vna_powers if powers is None else powers), dtype=np.float64)
    N = pw.size
    fits: list[S21FitResult | None] = []
    f_r, Q_i, Q_c, a, x_a, phi1 = (np.full(N, np.nan) for _ in range(6))
    err_qi = np.full(N, np.nan)
    sigma = np.empty(N)
    jump = np.zeros(N, dtype=bool)
    jump_f = np.full(N, np.nan)
    notes: list[str] = []
    for i, P in enumerate(pw):
        sd = sweep.at_power(float(P))
        sigma[i] = estimate_sigma(sd.s21, noise)
        # The baseline is smooth, so a jump in the raw data is a jump.
        jumped, k = detect_jump(sd.s21, sigma[i])
        if jumped:
            jump[i] = True
            jump_f[i] = 0.5 * (sd.freqs[k] + sd.freqs[k + 1])
            # The Swenson fit of a bifurcated sweep is slow and its a is
            # capped (unusable for n_KI); a linear fit gives f_r, Q's, φ₁.
            notes.append(f"data jump at {P} dBm: linear per-power fit only")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = fit_s21(sd, nonlinear=not jumped)
        except Exception as exc:  # noqa: BLE001 - reported in notes
            notes.append(f"per-power fit at {P} dBm failed: {exc!r}")
            fits.append(None)
            continue
        fits.append(r)
        p = r.params
        f_r[i], Q_i[i], Q_c[i] = p["f_r"].value, p["Q_i"].value, p["Q_c"].value
        a[i], x_a[i], phi1[i] = p["a"].value, p["x_a"].value, p["phi1"].value
        se = p["Q_i"].stderr
        err_qi[i] = se / Q_i[i] ** 2 if se is not None and np.isfinite(se) else np.nan
    good = np.isfinite(f_r)
    if not good.any():
        raise RuntimeError("no per-power S21 fit succeeded; cannot initialise")
    idx = np.flatnonzero(good)
    low = idx[: max(1, int(np.ceil(idx.size / 3)))]
    f_ref = float(np.median(f_r[low]))
    Qc0 = float(np.median(Q_c[low]))
    core = {
        "log10_Qc": float(np.log10(Qc0)),
        "asym": float(2.0 * Qc0 * np.median(x_a[low])),
        "phi1": float(np.median(phi1[low])),
        "Q_t0": float(np.median(1.0 / (1.0 / Q_i[low] + 1.0 / Q_c[low]))),
    }
    P_g = dbm_to_watts(pw - atten)
    n_pk = np.full(N, np.nan)
    n_pk[good] = photon_number(internal_power_dbm(pw[good] - atten, Q_i[good], Q_c[good]), f_ref)
    inv_qi = 1.0 / Q_i[good]
    e = err_qi[good]
    e = np.where(np.isfinite(e), e, 0.02 * inv_qi)
    loss_fits = {}
    for tls in (True, False):
        for heating in (True, False):
            loss_fits[(tls, heating)] = fit_loss_vs_photons(
                n_pk[good], inv_qi, e, tls=tls, heating=heating, tls_beta=tls_beta
            )
    valid = good & (a > A_VALID[0]) & (a < A_VALID[1])
    if valid.any():
        Q_t = 1.0 / (1.0 / Q_i[valid] + 1.0 / Q_c[valid])
        n_eff = np.asarray(
            ki_scale_from_swenson_a(a[valid], P_g[valid], Q_t, Q_c[valid], f_r[valid])
        )
        inv_n_eff = float(np.median(1.0 / n_eff))
    else:
        inv_n_eff = np.nan
        notes.append(
            f"no per-power Swenson a in {A_VALID}; KI starts weak (a = {A_WEAK} at top power)"
        )
    init = PowerSweepInit(
        f_ref=f_ref,
        powers_vna_dbm=pw,
        P_g_W=np.asarray(P_g, dtype=np.float64),
        input_attenuation_dB=atten,
        per_power=fits,
        f_r=f_r,
        Q_i=Q_i,
        Q_c=Q_c,
        a=a,
        n_peak=n_pk,
        sigma=sigma,
        data_jump=jump,
        data_jump_f=jump_f,
        core=core,
        loss_fits=loss_fits,
        inv_n_eff=inv_n_eff,
        beta_qp=beta_qp,
        tls_beta=tls_beta,
        notes=notes,
    )
    for msg in notes:
        logger.info(msg)
    return init
