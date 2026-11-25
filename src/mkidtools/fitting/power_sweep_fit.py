"""Joint power-sweep fit of complex S₂₁ with a self-consistent power response.

All powers of one resonator at one bath temperature are fitted
simultaneously, directly to complex S₂₁:

    S₂₁,p(f) = B_p(f) · R_p(f),

where R_p is the self-consistent response of
:func:`mkidtools.models.self_consistent.s21_self_consistent` for the
device power P_g,p = P_VNA,p − attenuation (one batched solver call for all
powers), and B_p = (c0_p + c1_p x̂) e^{iφ₁x_m} is a per-power complex gain with
a shared cable-delay slope φ₁ (fixed by default when c1 is free, see
``fit_phi1`` of :func:`fit_power_sweep`).  The c's are eliminated by variable
projection (:mod:`mkidtools.fitting._varpro`); the nonlinear lmfit
parameters are listed in :mod:`mkidtools.fitting._power_sweep_params`.

Mechanisms (``docs/background/readout-heating.md``, model): saturable TLS loss,
kinetic-inductance (Duffing) detuning, and readout quasiparticle heating
(Rothwarf–Taylor ν(n̄) with loss ν/Q_qp0 and pull (β/2)(ν − 1)/Q_qp0), with
generation ∝ the power absorbed by quasiparticles (``heating``, scale n_h)
and/or ∝ the stored energy (``direct``, scale n_d; the split of the total
small-signal slope K_h between them is ``f_direct``).  A
:class:`ModelSpec` picks the mechanisms; :func:`fit_power_sweep_ladder` fits
the nested sequence tls → {tls+ki, tls+heating} → tls+ki+heating → +r → +β
and ranks it by BIC.

Identifiability (``docs/background/readout-heating.md``, identifiability and
parameterisation): the weak directions are (Q_other, Q_qp0, U_h, r) and
(β, U_KI).  r enters only at third order in the small-signal expansion, so
f_qp and r are poorly determined unless the data reach strong heating
(s = n̄/n_h ≳ 1).  Their uncertainties are reported as they come out of the
covariance; use :func:`profile_parameter` for honest intervals.

Energy scales (n_h, n_KI, n_sat, U_h, U_KI) are exactly degenerate with the
input attenuation (same section) and are quoted "at the assumed attenuation";
:meth:`PowerSweepFitResult.rescaled_to_attenuation` converts them exactly.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import time
import warnings
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import lmfit
import numpy as np
import scipy.stats
from numpy.typing import ArrayLike, NDArray

from mkidtools.data import MultiPowerSweep, SweepData
from mkidtools.fitting._noise import _estimate_sigma, estimate_sigma
from mkidtools.fitting._power_sweep_params import (
    TLS_BETA_STM,
    ModelSpec,
    build_parameters,
    checked_set,
    derived_quantities,
    values_to_model,
)
from mkidtools.fitting._varpro import (
    BASELINE_MODES,
    baseline_coordinates,
    n_linear_real,
    projected_residual,
)
from mkidtools.fitting.power_sweep_init import (
    F_QP_START,
    PowerSweepInit,
    detect_jump,
    initial_guess,
)
from mkidtools.models.energy import rescale_for_attenuation
from mkidtools.models.gap import BCS_RATIO
from mkidtools.models.mb_response import boltzmann_response_coefficients, qp_response_ratio
from mkidtools.models.self_consistent import (
    PowerResponseModel,
    SelfConsistentSolution,
    s21_self_consistent,
)
from mkidtools.models.tls import HBAR, K_B, dbm_to_watts

logger = logging.getLogger(__name__)

_LN10 = math.log(10.0)
_E_CHARGE = 1.602176634e-19  # J per eV
_SOLVER_ERRORS = (ValueError, RuntimeError, FloatingPointError, ZeroDivisionError)

#: A custom linear-elimination step (see ``projector`` of :func:`fit_power_sweep`):
#: (Z, R, w, x_hat, phase) → (resid, coeffs, B), the signature of
#: :func:`mkidtools.fitting._varpro.projected_residual` without ``mode``.
Projector = Callable[
    [
        NDArray[np.complex128],
        NDArray[np.complex128],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.complex128],
    ],
    tuple[NDArray[np.float64], NDArray[np.complex128], NDArray[np.complex128]],
]


def _smoothstep(u: NDArray[np.float64] | float) -> NDArray[np.float64]:
    """3u² − 2u³ on u clipped to [0, 1] (C¹, 0 at u ≤ 0, 1 at u ≥ 1)."""
    u = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


# ---------------------------------------------------------------------------
# Residual machinery
# ---------------------------------------------------------------------------


@dataclass
class _Evaluation:
    values: dict[str, float]
    model: PowerResponseModel
    solution: SelfConsistentSolution
    R: NDArray[np.complex128]
    coeffs: NDArray[np.complex128]
    B: NDArray[np.complex128]
    taper: NDArray[np.float64]
    n_tapered: NDArray[np.int64]
    resid: NDArray[np.float64]


class _Problem:
    """Data, model spec and projected residual of one joint fit."""

    def __init__(
        self,
        f: NDArray[np.float64],
        Z: NDArray[np.complex128],
        P_g_W: NDArray[np.float64],
        sigma: NDArray[np.float64],
        spec: ModelSpec,
        f_ref: float,
        *,
        forward_sweep: bool,
        baseline: str,
        taper: bool,
        n_grid: int,
        fd_rel_step: float,
        point_weights: NDArray[np.float64] | None = None,
        projector: Projector | None = None,
        projector_n_linear: int | None = None,
    ) -> None:
        self.f = f
        self.Z = Z
        self.P_g = P_g_W
        self.sigma = sigma
        self.spec = spec
        self.f_ref = float(f_ref)
        self.forward = bool(forward_sweep)
        self.baseline = baseline
        self.taper = bool(taper)
        self.n_grid = int(n_grid)
        self.fd_rel_step = float(fd_rel_step)
        self.point_weights = (
            None if point_weights is None else np.asarray(point_weights, dtype=np.float64)
        )
        self.projector = projector
        self.projector_n_linear = projector_n_linear
        self.x_m, self.x_hat, self.f_m, self.x_max = baseline_coordinates(f)
        self.step_hz = float(np.median(np.abs(np.diff(f)))) if f.size > 1 else 1.0
        self.names = spec.parameter_names()
        self.n_fail = 0
        self._last_good: NDArray[np.float64] | None = None
        self._cache_key: tuple[float, ...] | None = None
        self._cache: tuple[NDArray[np.float64], _Evaluation | None] | None = None

    # -- model evaluation ---------------------------------------------------

    def _taper(
        self, sol: SelfConsistentSolution, f_r0: float
    ) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        n_p = self.Z.shape[0]
        w = np.ones(self.Z.shape)
        n_tap = np.zeros(n_p, dtype=np.int64)
        if not self.taper:
            return w, n_tap
        dx_step = self.step_hz / f_r0
        for p in range(n_p):
            jumps = np.asarray(sol.jump_x_g[p], dtype=np.float64)
            if jumps.size == 0:
                continue
            folds = np.asarray(sol.fold_x_g[p], dtype=np.float64)
            xg = sol.x_g[p]
            for X in jumps:
                # A newborn fold pair (cusp) has zero width and zero jump:
                # scale the taper depth with the bistable window width so the
                # residual stays continuous when a jump appears.
                if folds.size >= 2:
                    k = int(np.argmin(np.abs(folds - X)))
                    nb = [abs(folds[k] - folds[j]) for j in (k - 1, k + 1) if 0 <= j < folds.size]
                    width = min(nb)
                else:  # pragma: no cover - a jump always sits at a fold of a pair
                    width = np.inf
                amp = float(_smoothstep(width / (2.0 * dx_step)))
                d = np.abs(xg - X) / dx_step
                w[p] *= 1.0 - amp * (1.0 - _smoothstep(0.5 * (d - 1.0)))
            n_tap[p] = int(np.count_nonzero(w[p] < 1.0))
        return w, n_tap

    def evaluate(self, values: Mapping[str, float]) -> _Evaluation:
        """Model, baseline and projected residual at ``values`` (may raise)."""
        vals = {n: float(values[n]) for n in self.names}
        model = values_to_model(vals, self.spec, self.f_ref)
        R, sol = s21_self_consistent(self.f, model, self.P_g, self.forward, n_grid=self.n_grid)
        R = np.atleast_2d(R)
        phase = np.exp(1j * vals["phi1"] * self.x_m)
        taper, n_tap = self._taper(sol, model.f_r0)
        w = taper / self.sigma[:, None]
        if self.point_weights is not None:
            w = w * self.point_weights
        if self.projector is not None:
            resid, coeffs, B = self.projector(self.Z, R, w, self.x_hat, phase)
        else:
            resid, coeffs, B = projected_residual(self.Z, R, w, self.x_hat, phase, self.baseline)
        if not np.all(np.isfinite(resid)):
            raise FloatingPointError("non-finite residual")
        return _Evaluation(vals, model, sol, R, coeffs, B, taper, n_tap, resid)

    def residual_values(self, values: Mapping[str, float]) -> NDArray[np.float64]:
        """Projected residual; a solver failure returns a penalty (10× last good)."""
        key = tuple(float(values[n]) for n in self.names)
        if key == self._cache_key and self._cache is not None:
            return self._cache[0]
        try:
            ev = self.evaluate(values)
            r = ev.resid
            self._last_good = r
        except _SOLVER_ERRORS as exc:
            self.n_fail += 1
            logger.debug("model evaluation failed at %s: %r", key, exc)
            if self._last_good is None:
                raise
            ev = None
            r = 10.0 * self._last_good + np.sign(self._last_good) * 10.0
        self._cache_key, self._cache = key, (r, ev)
        return r

    def cached_evaluation(self, values: Mapping[str, float]) -> _Evaluation:
        key = tuple(float(values[n]) for n in self.names)
        if key == self._cache_key and self._cache is not None and self._cache[1] is not None:
            return self._cache[1]
        ev = self.evaluate(values)
        self._cache_key, self._cache = key, (ev.resid, ev)
        return ev

    # -- lmfit interface ----------------------------------------------------

    def lmfit_residual(self, params: lmfit.Parameters) -> NDArray[np.float64]:
        return self.residual_values(params.valuesdict())

    def _fd_step(self, name: str, v: Mapping[str, float]) -> float:
        rel = self.fd_rel_step
        if name == "df_r0_ppm":
            Q_t0 = derived_quantities(v, self.spec, self.f_ref)["Q_t0"]
            return rel * 1e6 / Q_t0  # fraction of the low-power linewidth
        if name.startswith("log10_"):
            return rel / _LN10  # relative change of the physical quantity
        if name == "f_qp":
            return rel * max(float(v[name]), 1e-4)
        if name == "phi1":
            return rel / max(self.x_max, 1e-15)  # radians across the band
        if name == "beta_qp":
            return rel * max(1.0, abs(float(v[name])))
        return rel

    def lmfit_jacobian(self, params: lmfit.Parameters) -> NDArray[np.float64]:
        """Forward-difference projected Jacobian with per-parameter natural steps."""
        base = params.valuesdict()
        r0 = self.residual_values(base)
        var = [n for n, p in params.items() if p.vary and not p.expr]
        J = np.empty((r0.size, len(var)))
        for j, name in enumerate(var):
            p = params[name]
            h = self._fd_step(name, base)
            col = None
            for step in (h, -h) if base[name] + h <= p.max else (-h, h):
                if not (p.min <= base[name] + step <= p.max):
                    continue
                trial = dict(base)
                trial[name] = base[name] + step
                n_before = self.n_fail
                rj = self.residual_values(trial)
                if self.n_fail == n_before:
                    col = (rj - r0) / step
                    break
            J[:, j] = 0.0 if col is None else col
        # Leave the cache on the base point (lmfit's next call is usually there).
        self.residual_values(base)
        return J


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------


def _stat(chisqr: float, ndata: int, k: int) -> tuple[float, float, float]:
    """(redchi, AIC, BIC) with lmfit's conventions but the full parameter count."""
    nfree = max(ndata - k, 1)
    neg2ll = ndata * math.log(max(chisqr, 1e-300) / ndata)
    return chisqr / nfree, neg2ll + 2.0 * k, neg2ll + math.log(ndata) * k


@dataclass
class PowerSweepFitResult:
    """Result of a joint power-sweep fit.

    Attributes
    ----------
    spec : ModelSpec
        Mechanisms fitted.
    params : lmfit.Parameters
        Best-fit parameters (see :mod:`~mkidtools.fitting._power_sweep_params`);
        ``stderr`` is from the projected-Jacobian covariance scaled by the
        reduced χ² that counts the projected baseline coefficients.
    lmfit_result : lmfit.minimizer.MinimizerResult
        Raw lmfit result (its ``redchi``, ``aic``, ``bic`` ignore the
        projected coefficients; use this object's statistics instead).
    model : PowerResponseModel
        Best-fit physics model.
    sweep : MultiPowerSweep
        The input data.
    f_ref : float
        Reference frequency of ``df_r0_ppm`` [Hz].
    f_m : float
        Baseline band centre [Hz].
    freqs : ndarray
        Frequencies [Hz], shape (N_f,).
    powers_vna_dbm, powers_device_dbm : ndarray
        VNA powers and device powers at the assumed attenuation [dBm], (N_P,).
    P_g_W : ndarray
        Device powers [W], (N_P,).
    input_attenuation_dB : float
        Assumed VNA-to-device attenuation [dB].
    forward_sweep : bool
        Sweep direction assumed for branch selection.
    T_bath : float
        Bath temperature [K].
    Delta0 : float or None
        Gap [J] used for the default β (None if not given).
    baseline : str
        Baseline mode (``"linear"`` or ``"scale_only"``).
    s21_data, s21_model : ndarray, complex, (N_P, N_f)
        Data and best-fit model B·R.
    s21_calibrated : ndarray, complex, (N_P, N_f)
        Data divided by the fitted baseline (compare with ``s21_resonance``).
    s21_resonance : ndarray, complex, (N_P, N_f)
        Best-fit normalised response R.
    baseline_coeffs : ndarray, complex, (N_P, 2)
        Projected (c0_p, c1_p).
    sigma : ndarray
        Per-power noise per real component of the raw data (N_P,).
    weights : ndarray, (N_P, N_f)
        Jump-taper weights in [0, 1] times any ``point_weights`` of the fit
        (the residual weight is weights/σ_p).
    solution : SelfConsistentSolution
        Self-consistent state at the best fit (n̄, ν, Q_i, δx, folds, jumps).
    chisqr, redchi, aic, bic : float
        χ² = Σ residual²; redchi = χ²/(N − k); AIC/BIC use lmfit's
        convention N ln(χ²/N) + 2k (+ k ln N), with k counting the
        projected coefficients.
    ndata : int
        N = 2 × (number of points with non-zero weight).
    nvarys, n_linear, n_params : int
        Free nonlinear parameters, projected real coefficients, and their
        sum k.
    n_tapered : int
        Points whose weight was reduced by the jump taper.
    n_tapered_per_power : ndarray of int
    covariance : ndarray or None
        Scaled covariance of ``var_names``.
    var_names : list of str
        Free parameters, in covariance order.
    data_jump_f : ndarray
        Jump frequency detected in the calibrated data per power [Hz], NaN
        if none.
    success : bool
        Optimiser converged and the covariance is positive definite.
    n_solver_failures : int
        Model evaluations that raised (replaced by a penalty residual).
    runtime_s : float
        Wall time of the fit [s].
    fit_options : dict
        Options needed to refit (used by :func:`profile_parameter`).
    init_notes : list of str
        Fallbacks taken by the initialisation.
    """

    spec: ModelSpec
    params: lmfit.Parameters
    lmfit_result: Any
    model: PowerResponseModel
    sweep: MultiPowerSweep
    f_ref: float
    f_m: float
    freqs: NDArray[np.float64]
    powers_vna_dbm: NDArray[np.float64]
    powers_device_dbm: NDArray[np.float64]
    P_g_W: NDArray[np.float64]
    input_attenuation_dB: float
    forward_sweep: bool
    T_bath: float
    Delta0: float | None
    baseline: str
    s21_data: NDArray[np.complex128]
    s21_model: NDArray[np.complex128]
    s21_calibrated: NDArray[np.complex128]
    s21_resonance: NDArray[np.complex128]
    baseline_coeffs: NDArray[np.complex128]
    sigma: NDArray[np.float64]
    weights: NDArray[np.float64]
    solution: SelfConsistentSolution
    chisqr: float
    redchi: float
    aic: float
    bic: float
    ndata: int
    nvarys: int
    n_linear: int
    n_params: int
    n_tapered: int
    n_tapered_per_power: NDArray[np.int64]
    covariance: NDArray[np.float64] | None
    var_names: list[str]
    data_jump_f: NDArray[np.float64]
    success: bool
    n_solver_failures: int
    runtime_s: float
    fit_options: dict[str, Any] = field(default_factory=dict)
    init_notes: list[str] = field(default_factory=list)

    # -- basic accessors ----------------------------------------------------

    @property
    def values(self) -> dict[str, float]:
        """All parameter values (free and fixed), name → value."""
        return {n: float(p.value) for n, p in self.params.items()}

    def derived(self) -> dict[str, float]:
        """Physical quantities at the best fit (see ``derived_quantities``)."""
        return derived_quantities(self.values, self.spec, self.f_ref)

    @property
    def converged(self) -> bool:
        """True if the optimiser reported convergence (covariance not required)."""
        mr = self.lmfit_result
        return bool(getattr(mr, "success", False)) and not bool(getattr(mr, "aborted", False))

    @property
    def covariance_ok(self) -> bool:
        """True if the scaled covariance is finite and positive on its diagonal."""
        return self.covariance is not None

    def unconstrained_parameters(self) -> list[str]:
        """Free parameters whose linearised error is meaningless.

        Returns
        -------
        names : list of str
            Free parameters with no finite error, a log10 parameter with a
            1σ error above 1 dex (10^v is then not known to an order of
            magnitude, and linear propagation of it is meaningless), or a
            bounded linear parameter whose 1σ exceeds half its allowed range.
        """
        if self.covariance is None:
            return list(self.var_names)
        out = []
        for j, name in enumerate(self.var_names):
            p = self.params[name]
            c = self.covariance[j, j]
            s = math.sqrt(c) if np.isfinite(c) and c > 0 else np.inf
            if not np.isfinite(s):
                out.append(name)
            elif name.startswith("log10_"):
                if s > 1.0:
                    out.append(name)
            elif np.isfinite(p.min) and np.isfinite(p.max) and s > 0.5 * (p.max - p.min):
                out.append(name)
        return out

    def _fd_step_propagate(self, name: str, base: Mapping[str, float]) -> float:
        """Natural central-difference step for error propagation (stderr-free)."""
        v = float(base[name])
        if name.startswith("log10_"):
            # 1e-6 dex: d10^v/dv = ln10·10^v is reproduced to ~1e-12 and the
            # step can never overflow, however unconstrained the parameter.
            return 1e-6
        if name == "df_r0_ppm":
            return 1e-6 * 1e6 / derived_quantities(base, self.spec, self.f_ref)["Q_t0"]
        if name in ("f_qp", "f_direct"):
            return 1e-7 * max(abs(v), 1e-4)
        if name == "phi1":
            x_max = float(np.max(np.abs(self.freqs - self.f_m)) / self.f_m)
            return 1e-6 / max(x_max, 1e-15)
        return 1e-6 * max(1.0, abs(v))

    def _propagate_full(
        self, fn: Callable[[Mapping[str, float]], dict[str, float]]
    ) -> dict[str, tuple[float, float | None, bool]]:
        """Delta-method (value, 1σ, unconstrained) of ``fn`` from the covariance.

        Derivatives are central differences with small natural steps (see
        ``_fd_step_propagate``), capped inside the parameter bounds (one-sided
        at a bound) and independent of the parameter's stderr, so a
        parameter with a huge error cannot produce an overflowing step.  A
        quantity is flagged unconstrained, and its error set to ``inf``, when
        its error is not finite or is dominated (≥ half) by a parameter from
        :meth:`unconstrained_parameters`.  Never raises: a failed evaluation
        makes that derivative NaN (→ unconstrained).
        """
        base = self.values
        with np.errstate(all="ignore"):
            out0 = fn(base)
        keys = list(out0)
        if self.covariance is None or not self.var_names:
            return {k: (float(out0[k]), None, False) for k in keys}
        C = self.covariance
        bad = set(self.unconstrained_parameters())
        G = np.zeros((len(keys), len(self.var_names)))
        for j, name in enumerate(self.var_names):
            p = self.params[name]
            h = self._fd_step_propagate(name, base)
            x0 = float(base[name])
            hi = min(x0 + h, p.max) if np.isfinite(p.max) else x0 + h
            lo = max(x0 - h, p.min) if np.isfinite(p.min) else x0 - h
            if hi <= lo:
                G[:, j] = 0.0
                continue
            vp, vm = dict(base), dict(base)
            vp[name], vm[name] = hi, lo
            try:
                with np.errstate(all="ignore"):
                    fp, fm = fn(vp), fn(vm)
                G[:, j] = [(fp[k] - fm[k]) / (hi - lo) for k in keys]
            except (OverflowError, ValueError, ZeroDivisionError, FloatingPointError):
                G[:, j] = np.nan
        sd = np.sqrt(np.clip(np.diag(C), 0.0, np.inf))
        with np.errstate(all="ignore"):
            var = np.einsum("ij,jk,ik->i", G, C, G)
            contrib = np.abs(G) * sd[None, :]
        bad_idx = [j for j, n in enumerate(self.var_names) if n in bad]
        res: dict[str, tuple[float, float | None, bool]] = {}
        for i, k in enumerate(keys):
            v = float(out0[k])
            err = float(math.sqrt(var[i])) if np.isfinite(var[i]) and var[i] >= 0.0 else np.inf
            flag = not np.isfinite(err)
            if not flag and bad_idx:
                with np.errstate(all="ignore"):
                    flag = bool(np.nanmax(contrib[i, bad_idx]) >= 0.5 * err) and err > 0.0
            if not np.isfinite(v):
                flag = True
            res[k] = (v, np.inf if flag else err, flag)
        return res

    def _propagate(
        self, fn: Callable[[Mapping[str, float]], dict[str, float]]
    ) -> dict[str, tuple[float, float | None]]:
        """(value, 1σ) of ``fn``; 1σ = ``inf`` flags an unconstrained quantity."""
        return {k: (v, e) for k, (v, e, _) in self._propagate_full(fn).items()}

    # -- summaries ----------------------------------------------------------

    def param_summary(self) -> dict[str, dict[str, Any]]:
        """Fit parameters and derived physical quantities with 1σ errors.

        Returns
        -------
        summary : dict
            name → {"value", "stderr", "status", "unconstrained"} with status
            ``"free"``, ``"fixed"`` or ``"derived"``.  ``unconstrained`` marks
            a free parameter from :meth:`unconstrained_parameters` or a
            derived quantity dominated by one; its ``stderr`` is then ``inf``
            (the raw linearised value is kept as ``"stderr_linear"``).
            Derived quantities: f_r0 [Hz], Q_c,
            x_a, Q_floor, Q_i0, Q_qp0, Q_other, K_h [per photon], r, n_h,
            beta_qp, (direct specs) n_d, n_KI, tls_A_eff,
            tls_n_sat (photon scales at the assumed attenuation) and
            tau_cable_s (cable delay −φ₁/(2πf_m) [s]).
            Errors are linear propagation of the covariance (use
            :func:`profile_parameter` for the weak directions f_qp and r).
        """
        out: dict[str, dict[str, Any]] = {}
        bad = set(self.unconstrained_parameters()) if self.covariance is not None else set()
        idx = {n: j for j, n in enumerate(self.var_names)}
        for n, p in self.params.items():
            se = None if p.stderr is None else float(p.stderr)
            if self.covariance is not None and n in idx:
                c = float(self.covariance[idx[n], idx[n]])
                se = math.sqrt(c) if np.isfinite(c) and c >= 0.0 else np.inf
            out[n] = {
                "value": float(p.value),
                "stderr": np.inf if n in bad else se,
                "status": "free" if p.vary else "fixed",
                "unconstrained": n in bad,
                "stderr_linear": se,
            }
        keys = ["f_r0", "Q_c", "x_a", "Q_floor", "Q_i0"]
        if self.spec.qp:
            keys += ["Q_qp0", "Q_other", "K_h", "r"]
            keys += (["n_h"] if self.spec.heating else []) + ["beta_qp"]
        if self.spec.direct:
            keys += ["n_d"]
        if self.spec.ki:
            keys += ["n_KI"]
        if self.spec.tls:
            keys += ["tls_A_eff", "tls_n_sat"]

        def fn(v: Mapping[str, float]) -> dict[str, float]:
            q = derived_quantities(v, self.spec, self.f_ref)
            q["Q_other"] = 1.0 / q["inv_Q_other"] if q["inv_Q_other"] > 0 else np.inf
            d = {k: q[k] for k in keys}
            d["tau_cable_s"] = -v["phi1"] / (2.0 * np.pi * self.f_m)
            return d

        for k, (val, err, flag) in self._propagate_full(fn).items():
            out[k] = {"value": val, "stderr": err, "status": "derived", "unconstrained": flag}
        return out

    def energy_scales(self) -> dict[str, tuple[float, float | None]]:
        """Photon and energy scales at the assumed attenuation.

        Returns
        -------
        scales : dict
            name → (value, 1σ).  ``assumed_attenuation_dB`` (the attenuation
            these are quoted at), and for the active mechanisms: ``n_h``,
            ``U_h_J``, ``K_h`` [per photon], ``P_c_W`` (Sun/Thomas scaling
            power Q_qp0 ω U_h/(2Q_c²)), ``P_h_W`` (qp-absorbed power at
            U = U_h, ω U_h/Q_qp0); ``n_d``, ``U_d_J`` (direct channel;
            ``K_h`` is then the total slope of both channels); ``n_KI``,
            ``U_KI_J``; ``n_sat``, ``U_sat_J`` (effective TLS saturation
            scale at T_bath).

        Notes
        -----
        Exactly degenerate with the attenuation (``docs/background/readout-heating.md``,
        identifiability and parameterisation): n, U and P scale as
        10^{(A_assumed − A)/10}, K_h inversely.  A 1σ of ``inf`` marks an
        unconstrained scale (see :meth:`param_summary`).
        """
        spec = self.spec

        def fn(v: Mapping[str, float]) -> dict[str, float]:
            q = derived_quantities(v, spec, self.f_ref)
            omega = 2.0 * np.pi * q["f_r0"]
            hw = HBAR * omega
            d: dict[str, float] = {}
            if spec.heating:
                U_h = q["n_h"] * hw
                d.update(
                    n_h=q["n_h"],
                    U_h_J=U_h,
                    K_h=q["K_h"],
                    P_c_W=q["Q_qp0"] * omega * U_h / (2.0 * q["Q_c"] ** 2),
                    P_h_W=omega * U_h / q["Q_qp0"],
                )
            if spec.direct:
                d.update(n_d=q["n_d"], U_d_J=q["n_d"] * hw, K_h=q["K_h"])
            if spec.ki:
                d.update(n_KI=q["n_KI"], U_KI_J=q["n_KI"] * hw)
            if spec.tls:
                d.update(n_sat=q["tls_n_sat"], U_sat_J=q["tls_n_sat"] * hw)
            return d

        out: dict[str, tuple[float, float | None]] = {
            "assumed_attenuation_dB": (float(self.input_attenuation_dB), None)
        }
        out.update(self._propagate(fn))
        return out

    def per_power_summary(self) -> list[dict[str, Any]]:
        """Per-power state at the peak of the measured sweep.

        Returns
        -------
        rows : list of dict
            One per power: ``power_vna_dbm``, ``power_device_dbm``,
            ``P_g_W``; ``n_peak`` (max n̄ along the measured sweep),
            ``n_peak_curve`` (max of the response curve), ``f_at_peak_Hz``,
            ``Q_i_at_peak``, ``nu_at_peak``, ``pull_at_peak`` (δx, fractional;
            positive = f_r pulled down), ``pull_at_peak_linewidths`` (δx·Q_t0),
            ``pull_at_peak_Hz`` (−f_r0 δx); ``model_fold_f_Hz``,
            ``model_jump_f_Hz`` (arrays), ``data_jump_f_Hz`` (NaN if none);
            ``n_tapered``, ``n_fast_unstable``, ``chisqr``, ``redchi`` (χ²
            over 2 × weighted points of that power).
        """
        sol = self.solution
        f_r0 = self.model.f_r0
        Q_t0 = self.derived()["Q_t0"]
        n_p = self.s21_data.shape[0]
        res = self.weights / self.sigma[:, None] * (self.s21_data - self.s21_model)
        rows = []
        for p in range(n_p):
            k = int(np.argmax(sol.n_bar[p]))
            chi2_p = float(np.sum(res[p].real ** 2 + res[p].imag ** 2))
            n_eff = 2 * int(np.count_nonzero(self.weights[p] > 0))
            dx = float(sol.delta_x[p, k])
            rows.append(
                {
                    "power_vna_dbm": float(self.powers_vna_dbm[p]),
                    "power_device_dbm": float(self.powers_device_dbm[p]),
                    "P_g_W": float(self.P_g_W[p]),
                    "n_peak": float(sol.n_bar[p, k]),
                    "n_peak_curve": float(sol.n_peak[p]),
                    "f_at_peak_Hz": float(self.freqs[k]),
                    "Q_i_at_peak": float(sol.Q_i[p, k]),
                    "nu_at_peak": float(sol.nu[p, k]),
                    "pull_at_peak": dx,
                    "pull_at_peak_linewidths": dx * Q_t0,
                    "pull_at_peak_Hz": -f_r0 * dx,
                    "model_fold_f_Hz": f_r0 * (1.0 + np.asarray(sol.fold_x_g[p])),
                    "model_jump_f_Hz": f_r0 * (1.0 + np.asarray(sol.jump_x_g[p])),
                    "data_jump_f_Hz": float(self.data_jump_f[p]),
                    "n_tapered": int(self.n_tapered_per_power[p]),
                    "n_fast_unstable": int(np.count_nonzero(sol.fast_unstable[p])),
                    "chisqr": chi2_p,
                    "redchi": chi2_p / max(n_eff, 1),
                }
            )
        return rows

    def physical_parameters(
        self,
        volume_um3: float,
        N0_per_eV_um3: float,
        Delta0_J: float | None = None,
        alpha: float = 1.0,
        tau_qp_s: float | None = None,
        S1: float | None = None,
    ) -> dict[str, tuple[float, float | None]]:
        """Microscopic quantities from the heating parameters.

        The parameter map is derived in ``docs/background/readout-heating.md`` (parameter map to
        microscopic quantities) and ``docs/derivations/qp_heating_d2_rothwarf_taylor.py``.

        Parameters
        ----------
        volume_um3 : float
            Active (inductor) volume V [µm³].
        N0_per_eV_um3 : float
            Single-spin density of states at the Fermi level N₀ [eV⁻¹ µm⁻³].
        Delta0_J : float, optional
            Gap Δ₀ [J] (default: the value used in the fit).
        alpha : float, optional
            Kinetic-inductance fraction α (default 1; thick films: use γα).
        tau_qp_s : float, optional
            Measured small-signal quasiparticle lifetime τ_qp [s]: the slow
            (low-power) relaxation rate λ_ad = 2R_eff n₀ + 1/τ_t =
            (2 − r) G_eff/n₀ seen in a pulse response or the noise roll-off
            at low readout power (``docs/background/readout-heating.md``, Rothwarf–Taylor steady
            state) — *not* the single-particle
            recombination time 1/(R n₀).  Enables ``b_eta_2Delta`` (heating
            channel) and ``direct_rate_per_photon_Hz`` (direct channel).
        S1 : float, optional
            Mattis–Bardeen S₁ (default: exact Boltzmann value at T_bath, Δ₀,
            f_r0 — the μ* shape, :func:`boltzmann_response_coefficients`).

        Returns
        -------
        phys : dict
            name → (value, 1σ from the fit covariance only; V, N₀, α, τ_qp
            and S₁ are taken as exact):

            - ``S1`` (used), ``x_qp0`` = (1/Q_qp0)/(α S₁);
            - ``n_qp0_per_um3`` = 2 N₀ Δ₀ x_qp0, ``N_qp0`` = n_qp0 V;
            - with ``tau_qp_s``: ``b_eta_2Delta`` =
              2N₀Δ₀²V / [(2 − r) α S₁ ω τ_qp U_h] (U_h = n_h ħω, so this is
              **at the assumed attenuation** and scales as 10^{(A − A_assumed)/10});
            - direct channel with ``tau_qp_s``: ``direct_rate_per_photon_Hz`` =
              N_qp0/((2 − r) τ_qp n_d), the quasiparticles created per second
              per stored photon (G_d = G_eff n̄/n_d with
              G_eff = n₀/((2 − r)τ_qp)); also at the assumed attenuation
              (∝ 1/n_d).

        Raises
        ------
        ValueError
            If the spec has no qp generation (Q_qp0 undefined) or no Δ₀ is
            known.
        """
        if not self.spec.qp:
            raise ValueError("physical_parameters needs a heating/direct spec (Q_qp0, n_h/n_d)")
        Delta0 = self.Delta0 if Delta0_J is None else float(Delta0_J)
        if Delta0 is None:
            raise ValueError("Delta0_J is required (the fit was run without T_c/Delta0)")
        f_r0 = self.model.f_r0
        if S1 is None:
            S1 = float(boltzmann_response_coefficients(self.T_bath, Delta0, f_r0)[0])
        V = float(volume_um3)
        N0 = float(N0_per_eV_um3)
        D_eV = Delta0 / _E_CHARGE

        def fn(v: Mapping[str, float]) -> dict[str, float]:
            q = derived_quantities(v, self.spec, self.f_ref)
            x0 = q["inv_Q_qp0"] / (alpha * S1)
            n0 = 2.0 * N0 * D_eV * x0
            d = {"x_qp0": x0, "n_qp0_per_um3": n0, "N_qp0": n0 * V}
            if tau_qp_s is not None and self.spec.heating:
                omega = 2.0 * np.pi * q["f_r0"]
                U_h = q["n_h"] * HBAR * omega
                num = 2.0 * N0 * D_eV**2 * V * _E_CHARGE  # [J]
                d["b_eta_2Delta"] = num / ((2.0 - q["r"]) * alpha * S1 * omega * tau_qp_s * U_h)
            if tau_qp_s is not None and self.spec.direct:
                d["direct_rate_per_photon_Hz"] = n0 * V / ((2.0 - q["r"]) * tau_qp_s * q["n_d"])
            return d

        out: dict[str, tuple[float, float | None]] = {"S1": (float(S1), None)}
        out.update(self._propagate(fn))
        return out

    # -- attenuation --------------------------------------------------------

    def rescaled_to_attenuation(self, new_attenuation_dB: float) -> PowerSweepFitResult:
        """The same fit expressed at a different input attenuation (exact).

        Parameters
        ----------
        new_attenuation_dB : float
            Attenuation to convert to [dB].

        Returns
        -------
        result : PowerSweepFitResult
            Copy with P_g, the photon scales (n_KI, n_sat: power +1) and
            K_h (power −1; n_h and n_d follow from it, f_direct is
            attenuation-free) converted by
            :func:`mkidtools.models.energy.rescale_for_attenuation`; the
            solution is recomputed (S₂₁ is unchanged to rounding).  The
            covariance is unchanged (log-parameters shift by a constant).
            ``lmfit_result`` still refers to the original fit.
        """
        A0 = float(self.input_attenuation_dB)
        A1 = float(new_attenuation_dB)
        params = self.params.copy()
        for name, power in (("log10_Kh", -1.0), ("log10_nKI", 1.0), ("log10_nsat", 1.0)):
            if name not in params:
                continue
            p = params[name]
            new = math.log10(float(rescale_for_attenuation(10.0**p.value, A0, A1, power)))
            shift = new - p.value
            checked_set(p, value=new, min=p.min + shift, max=p.max + shift)
        P_g = np.asarray(rescale_for_attenuation(self.P_g_W, A0, A1, 1.0), dtype=np.float64)
        model = values_to_model(params.valuesdict(), self.spec, self.f_ref)
        R, sol = s21_self_consistent(
            self.freqs,
            model,
            P_g,
            self.forward_sweep,
            n_grid=int(self.fit_options.get("n_grid", 2049)),
        )
        R = np.atleast_2d(R)
        if self.fit_options.get("projector") is not None:
            # A custom projector's baseline is B = model/R (S₂₁ is unchanged).
            B = self.s21_model / self.s21_resonance
        else:
            x_m, x_hat, _, _ = baseline_coordinates(self.freqs, self.f_m)
            phase = np.exp(1j * params["phi1"].value * x_m)
            B = (self.baseline_coeffs[:, 0:1] + self.baseline_coeffs[:, 1:2] * x_hat) * phase
        opts = dict(self.fit_options)
        opts["input_attenuation_dB"] = A1
        return dataclasses.replace(
            self,
            params=params,
            model=model,
            sweep=dataclasses.replace(self.sweep, input_attenuation_dB=A1),
            powers_device_dbm=self.powers_vna_dbm - A1,
            P_g_W=P_g,
            input_attenuation_dB=A1,
            s21_model=B * R,
            s21_resonance=R,
            solution=sol,
            fit_options=opts,
        )


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------


def _sigma_of(z: NDArray[np.complex128], noise: Any) -> float:
    """Per-power σ.  The default goes through this module's ``_estimate_sigma``
    (identical to ``estimate_sigma(z, "second_difference")``) so that scripts
    which monkeypatch ``power_sweep_fit._estimate_sigma`` keep working."""
    if isinstance(noise, str) and noise == "second_difference":
        return float(_estimate_sigma(z))
    return float(estimate_sigma(z, noise))


def _resolve_gap(T_c: float | None, Delta0: float | None) -> float | None:
    if T_c is not None and Delta0 is not None:
        raise ValueError("give T_c or Delta0, not both")
    if Delta0 is not None:
        return float(Delta0)
    if T_c is not None:
        return float(BCS_RATIO * K_B * T_c)
    return None


def _seed_from(
    init: Any,
    spec: ModelSpec,
    auto: Callable[[], PowerSweepInit],
) -> tuple[dict[str, float], float, PowerSweepInit | None]:
    """Starting values, f_ref and (if any) the automatic init for ``init``."""
    if init is None:
        init = auto()
    if isinstance(init, PowerSweepInit):
        return init.values(spec), init.f_ref, init
    if isinstance(init, PowerSweepFitResult):
        return init.values, init.f_ref, None
    if isinstance(init, lmfit.Parameters):
        vals = init.valuesdict()
    elif isinstance(init, Mapping):
        vals = dict(init)
    else:
        raise TypeError(f"unsupported init type {type(init).__name__}")
    if "f_ref" not in vals:
        raise ValueError("a mapping/Parameters init must include 'f_ref' [Hz]")
    f_ref = float(vals.pop("f_ref"))
    return {k: float(v) for k, v in vals.items()}, f_ref, None


def _minimize(
    problem: _Problem,
    params: lmfit.Parameters,
    *,
    method: str,
    loss: str,
    f_scale: float,
    max_nfev: int | None,
    fit_kws: Mapping[str, Any] | None,
) -> Any:
    mini = lmfit.Minimizer(problem.lmfit_residual, params, scale_covar=False, nan_policy="raise")
    nv = sum(1 for p in params.values() if p.vary)
    if max_nfev is None:
        max_nfev = 100 * (nv + 1)
    kws = dict(fit_kws or {})
    if method == "least_squares":
        kws.setdefault("Dfun", problem.lmfit_jacobian)
        kws.setdefault("x_scale", "jac")
        kws.setdefault("loss", loss)
        kws.setdefault("f_scale", f_scale)
        kws.setdefault("ftol", 1e-9)
        kws.setdefault("xtol", 1e-9)
        kws.setdefault("gtol", 1e-9)
    elif loss != "linear":
        raise ValueError("a robust loss requires method='least_squares'")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return mini.minimize(method=method, max_nfev=max_nfev, **kws)


def _assemble(
    problem: _Problem,
    minres: Any,
    *,
    sweep: MultiPowerSweep,
    powers: NDArray[np.float64],
    atten: float,
    T_bath: float,
    Delta0: float | None,
    runtime: float,
    fit_options: dict[str, Any],
    init_notes: list[str],
) -> PowerSweepFitResult:
    params = minres.params
    ev = problem.cached_evaluation(params.valuesdict())
    chisqr = float(np.sum(ev.resid**2))
    wt = ev.taper if problem.point_weights is None else ev.taper * problem.point_weights
    ndata = 2 * int(np.count_nonzero(wt > 0.0))
    var_names = list(minres.var_names)
    nvarys = len(var_names)
    if problem.projector is not None:
        n_lin = int(problem.projector_n_linear) * problem.Z.shape[0]
    else:
        n_lin = n_linear_real(problem.Z.shape[0], problem.baseline)
    k = nvarys + n_lin
    redchi, aic, bic = _stat(chisqr, ndata, k)
    cov = None
    ok_cov = False
    if getattr(minres, "covar", None) is not None:
        cov = np.asarray(minres.covar, dtype=np.float64) * redchi
        ok_cov = bool(np.all(np.isfinite(cov)) and np.all(np.diag(cov) > 0.0))
    for p in params.values():
        p.stderr, p.correl = None, None
    if cov is not None and ok_cov:
        sd = np.sqrt(np.diag(cov))
        for i, n in enumerate(var_names):
            params[n].stderr = float(sd[i])
            params[n].correl = {
                m: float(cov[i, j] / (sd[i] * sd[j])) for j, m in enumerate(var_names) if j != i
            }
    elif cov is not None:
        cov = None
    z_cal = problem.Z / ev.B
    jump_f = np.full(problem.Z.shape[0], np.nan)
    for p in range(problem.Z.shape[0]):
        s_cal = problem.sigma[p] / max(abs(ev.coeffs[p, 0]), 1e-300)
        jumped, kk = detect_jump(z_cal[p], s_cal)
        if jumped:
            jump_f[p] = 0.5 * (problem.f[kk] + problem.f[kk + 1])
    success = bool(minres.success) and ok_cov
    return PowerSweepFitResult(
        spec=problem.spec,
        params=params,
        lmfit_result=minres,
        model=ev.model,
        sweep=sweep,
        f_ref=problem.f_ref,
        f_m=problem.f_m,
        freqs=problem.f,
        powers_vna_dbm=powers,
        powers_device_dbm=powers - atten,
        P_g_W=problem.P_g,
        input_attenuation_dB=atten,
        forward_sweep=problem.forward,
        T_bath=T_bath,
        Delta0=Delta0,
        baseline=problem.baseline,
        s21_data=problem.Z,
        s21_model=ev.B * ev.R,
        s21_calibrated=z_cal,
        s21_resonance=ev.R,
        baseline_coeffs=ev.coeffs,
        sigma=problem.sigma,
        weights=wt,
        solution=ev.solution,
        chisqr=chisqr,
        redchi=redchi,
        aic=aic,
        bic=bic,
        ndata=ndata,
        nvarys=nvarys,
        n_linear=n_lin,
        n_params=k,
        n_tapered=int(ev.n_tapered.sum()),
        n_tapered_per_power=ev.n_tapered,
        covariance=cov,
        var_names=var_names,
        data_jump_f=jump_f,
        success=success,
        n_solver_failures=problem.n_fail,
        runtime_s=runtime,
        fit_options=fit_options,
        init_notes=list(init_notes),
    )


def fit_power_sweep(
    sweep: MultiPowerSweep,
    spec: ModelSpec,
    *,
    T_bath: float | None = None,
    T_c: float | None = None,
    Delta0: float | None = None,
    forward_sweep: bool = True,
    init: PowerSweepInit
    | PowerSweepFitResult
    | Mapping[str, float]
    | lmfit.Parameters
    | None = None,
    baseline: str = "linear",
    method: str = "least_squares",
    powers: Iterable[float] | None = None,
    loss: str = "linear",
    f_scale: float = 3.0,
    taper: bool = True,
    homotopy: bool | None = None,
    fixed: Mapping[str, float] | None = None,
    bounds: Mapping[str, tuple[float, float]] | None = None,
    fit_phi1: bool | None = None,
    beta_qp: float | None = None,
    tls_beta: float = TLS_BETA_STM,
    input_attenuation_dB: float | None = None,
    n_grid: int = 2049,
    fd_rel_step: float = 1e-6,
    max_nfev: int | None = None,
    fit_kws: Mapping[str, Any] | None = None,
    noise: str | Callable[[NDArray[np.complex128]], float] = "second_difference",
    point_weights: Mapping[float, ArrayLike] | None = None,
    projector: Projector | None = None,
    projector_n_linear: int | None = None,
) -> PowerSweepFitResult:
    """Fit all powers of one resonator jointly to complex S₂₁.

    Parameters
    ----------
    sweep : MultiPowerSweep
        Power sweep at one bath temperature (shared frequency grid).
    spec : ModelSpec
        Mechanisms to fit.
    T_bath : float, optional
        Bath temperature [K] (default ``sweep.temperature``); sets the
        default β.
    T_c, Delta0 : float, optional
        Critical temperature [K] (Δ₀ = 1.764 k_B T_c) or gap [J]; one is
        required for heating specs unless ``beta_qp`` is given.
    forward_sweep : bool, optional
        Frequency swept upward (default True); selects branches in bistable
        windows.
    init : PowerSweepInit, PowerSweepFitResult, mapping or lmfit.Parameters, optional
        Starting point.  None (default) runs :func:`initial_guess`.  A
        result seeds from its values (they must cover ``spec``); a mapping
        or Parameters must also carry ``"f_ref"`` [Hz].
    baseline : {"linear", "scale_only"}, optional
        Per-power baseline projected out (see :mod:`~mkidtools.fitting._varpro`).
    method : str, optional
        lmfit method (default ``"least_squares"``, scipy TRF with the
        projected finite-difference Jacobian and ``x_scale="jac"``).
    powers : iterable of float, optional
        VNA powers to include [dBm] (default all).
    loss : str, optional
        scipy loss (``"linear"`` default; ``"soft_l1"`` for robustness
        against noise-triggered early switching near folds).
    f_scale : float, optional
        Soft-loss scale in units of σ (default 3).
    taper : bool, optional
        Down-weight points within 3 frequency steps of a model jump with a
        smoothstep w(d) (w = 0 for d ≤ 1, 1 for d ≥ 3; its depth rises with
        the bistable-window width so that a newborn fold is continuous).
        Keeps the residual continuous in the parameters (default True).
    homotopy : bool, optional
        Fit the powers without data jumps first, then all powers (default:
        True for an automatic init).
    fixed : mapping, optional
        Parameters pinned at given values.
    bounds : mapping, optional
        Bound overrides, name → (min, max).
    fit_phi1 : bool, optional
        Free the shared cable-delay slope φ₁.  Default: free for
        ``baseline="scale_only"``; fixed at its starting value (the median
        per-power delay of the automatic init, or the seed's value) for
        ``baseline="linear"``.  With a complex c1_p per power the linear
        phase slope is already projected out power by power, so φ₁ enters
        only through the second-order curvature (φ₁x_m)²: a nearly flat,
        non-quadratic direction along which TRF crawls (hundreds of
        iterations for a negligible Δχ² on measured data) while its error bar
        exceeds its value.
    beta_qp : float, optional
        β = S₂/S₁ when fixed (default: exact Boltzmann value
        :func:`~mkidtools.models.mb_response.qp_response_ratio` at
        T_bath, Δ₀, f_ref; ≈ 2.06 for hafnium at 15 mK).
    tls_beta : float, optional
        TLS exponent when fixed (default 1, the STM value).
    input_attenuation_dB : float, optional
        Assumed attenuation [dB] (default ``sweep.input_attenuation_dB``).
    n_grid : int, optional
        Solver response-curve samples per power (fold resolution only).
    fd_rel_step : float, optional
        Finite-difference step in natural units (fraction of a linewidth
        for df_r0_ppm, relative change for log-parameters, radians across
        the band for φ₁).  Default 1e-6.
    max_nfev : int, optional
        Maximum residual evaluations (default 100 × (n_free + 1)).
    fit_kws : mapping, optional
        Extra keywords for the lmfit method (e.g. ``ftol``).
    noise : str or callable, optional
        Per-power σ estimator (:func:`mkidtools.fitting._noise.estimate_sigma`):
        ``"second_difference"`` (default; white-noise σ from the second
        differences of the outer quarters of the band, unbiased),
        ``"second_difference_robust"`` (MAD version) or ``"min_window"``
        (the earlier window-minimum estimator, deprecated and kept for
        comparison only: ≈ 0.49σ on white noise, with a power-dependent bias).
    point_weights : mapping, optional
        VNA power [dBm] → per-frequency weight factors (shape (N_f,), ≥ 0)
        multiplying the residual weight taper/σ_p of that power, e.g.
        σ_p/σ_eff(f) for a frequency-dependent noise model (resonance
        frequency jitter inflates the scatter where |dS₂₁/df| is large).
        A missing power gets weight 1.  Default None (all weights 1).
    projector : callable, optional
        Replaces the variable projection of the baseline: called as
        ``projector(Z, R, w, x_hat, phase)`` with the data Z (N_P, N_f), the
        normalised response R, the residual weights w (taper/σ_p ×
        ``point_weights``), x̂ and e^{iφ₁x_m}, it must return the projected
        residual vector (shape (2 N_P N_f,), real parts then imaginary
        parts), coefficients (N_P, ≥ 1; column 0 a complex gain scale, used to
        scale σ for the data-jump detector) and the effective baseline
        B = model/R (N_P, N_f).  Use it for readout chains that are not a
        complex gain, e.g. an IQ-mixer imbalance eliminated per power.  The
        automatic init assumes a complex baseline, so pass ``init`` with a
        projector whose data are not of that form.  Default None (the
        ``baseline`` mode of :mod:`~mkidtools.fitting._varpro`).
    projector_n_linear : int, optional
        Real linear coefficients the projector eliminates per power
        (counted in k for χ²_ν, AIC and BIC).  Required with ``projector``.

    Returns
    -------
    result : PowerSweepFitResult

    Notes
    -----
    Uncertainties: lmfit's covariance (JᵀJ)⁻¹ of the *projected* Jacobian
    (finite differences of the VarPro residual), which at the minimum is
    the Schur complement of the full Gauss–Newton matrix, i.e. the
    covariance of the nonlinear parameters marginalised over the baseline
    coefficients.  It is scaled by the reduced χ² computed with
    k = n_free + n_linear (lmfit's own redchi ignores the projected
    coefficients).  Points tapered to zero weight are excluded from N.
    """
    t0 = time.perf_counter()
    if baseline not in BASELINE_MODES:
        raise ValueError(f"baseline must be one of {BASELINE_MODES}, got {baseline!r}")
    T_bath = float(sweep.temperature if T_bath is None else T_bath)
    gap = _resolve_gap(T_c, Delta0)
    atten = float(
        sweep.input_attenuation_dB if input_attenuation_dB is None else input_attenuation_dB
    )
    pw = np.array(sorted(sweep.vna_powers if powers is None else powers), dtype=np.float64)
    missing = [p for p in pw if float(p) not in sweep.s21_by_power]
    if missing:
        raise KeyError(f"powers not in sweep: {missing}")

    auto_holder: dict[str, PowerSweepInit] = {}

    def auto() -> PowerSweepInit:
        if "init" not in auto_holder:
            auto_holder["init"] = initial_guess(
                sweep, powers=list(pw), input_attenuation_dB=atten, tls_beta=tls_beta, noise=noise
            )
        return auto_holder["init"]

    values, f_ref, pinit = _seed_from(init, spec, auto)

    beta_default = beta_qp
    if spec.qp and beta_default is None and not spec.fit_beta:
        if "beta_qp" in (fixed or {}):
            beta_default = float(fixed["beta_qp"])  # type: ignore[index]
        elif gap is None:
            raise ValueError(
                "heating specs need T_c or Delta0 (for the default beta_qp) or beta_qp"
            )
        else:
            beta_default = qp_response_ratio(T_bath, gap, f_ref, method="boltzmann")
    if spec.qp and "beta_qp" not in values:
        if beta_default is None and gap is not None:
            beta_default = qp_response_ratio(T_bath, gap, f_ref, method="boltzmann")
        if beta_default is None:
            raise ValueError("fit_beta needs a starting beta: give beta_qp, T_c or Delta0")
        values["beta_qp"] = beta_default
    if pinit is not None:
        pinit.beta_qp = beta_default if pinit.beta_qp is None else pinit.beta_qp
        if spec.ki and spec.qp:
            # Recompute the KI start with the heating pull removed.
            values["log10_nKI"] = math.log10(
                pinit.ki_scale_guess(10.0 ** values["log10_Kh"], values["beta_qp"])
            )

    if fit_phi1 is None:
        fit_phi1 = baseline == "scale_only"
    fixed = dict(fixed or {})
    if not fit_phi1:
        fixed.setdefault("phi1", float(values["phi1"]))

    f = np.asarray(sweep.freqs, dtype=np.float64)
    Z = np.vstack([sweep.s21_by_power[float(p)] for p in pw]).astype(np.complex128)
    sigma = np.array([_sigma_of(z, noise) for z in Z])
    if projector is not None and (projector_n_linear is None or int(projector_n_linear) < 0):
        raise ValueError("projector requires projector_n_linear (real coefficients per power)")
    W: NDArray[np.float64] | None = None
    if point_weights is not None:
        W = np.ones(Z.shape)
        pw_map = {float(k): v for k, v in point_weights.items()}
        for i, p in enumerate(pw):
            if float(p) in pw_map:
                wi = np.asarray(pw_map[float(p)], dtype=np.float64)
                if wi.shape != (f.size,) or not np.all(np.isfinite(wi)) or np.any(wi < 0.0):
                    raise ValueError(
                        f"point_weights[{p}] must be finite, >= 0 and of shape ({f.size},)"
                    )
                W[i] = wi
    P_g = np.asarray(dbm_to_watts(pw - atten), dtype=np.float64)
    df_bounds = ((f.min() / f_ref - 1.0) * 1e6, (f.max() / f_ref - 1.0) * 1e6)
    params = build_parameters(
        spec,
        values,
        df_bounds_ppm=df_bounds,
        fixed=fixed,
        bounds=bounds,
        beta_qp_default=beta_default,
        tls_beta_default=tls_beta,
    )

    def problem_for(sel: NDArray[np.bool_]) -> _Problem:
        return _Problem(
            f,
            Z[sel],
            P_g[sel],
            sigma[sel],
            spec,
            f_ref,
            forward_sweep=forward_sweep,
            baseline=baseline,
            taper=taper,
            n_grid=n_grid,
            fd_rel_step=fd_rel_step,
            point_weights=None if W is None else W[sel],
            projector=projector,
            projector_n_linear=projector_n_linear,
        )

    mkw = dict(method=method, loss=loss, f_scale=f_scale, max_nfev=max_nfev, fit_kws=fit_kws)
    if homotopy is None:
        homotopy = pinit is not None
    notes = list(pinit.notes) if pinit is not None else []
    if homotopy and pinit is not None:
        jump = np.array([pinit.data_jump[list(pinit.powers_vna_dbm).index(p)] for p in pw])
        if jump.any() and (~jump).any():
            # A warm start only: loose tolerances, few evaluations (the
            # jump-free subset may not constrain every parameter).
            nv = sum(1 for p in params.values() if p.vary)
            skw = dict(mkw, max_nfev=20 * (nv + 1))
            skw["fit_kws"] = {"ftol": 1e-6, "xtol": 1e-6, "gtol": 1e-6, **(fit_kws or {})}
            sub = _minimize(problem_for(~jump), params, **skw)
            for n in sub.var_names:
                checked_set(params[n], value=float(sub.params[n].value))
            notes.append(f"homotopy: {int((~jump).sum())} jump-free powers fitted first")
    problem = problem_for(np.ones(pw.size, dtype=bool))
    minres = _minimize(problem, params, **mkw)
    fit_options = dict(
        T_bath=T_bath,
        Delta0=gap,
        forward_sweep=forward_sweep,
        baseline=baseline,
        method=method,
        powers=list(pw),
        loss=loss,
        f_scale=f_scale,
        taper=taper,
        fixed={k: v for k, v in fixed.items() if not (k == "phi1" and not fit_phi1)},
        bounds=dict(bounds or {}),
        fit_phi1=fit_phi1,
        beta_qp=beta_default,
        tls_beta=tls_beta,
        input_attenuation_dB=atten,
        n_grid=n_grid,
        fd_rel_step=fd_rel_step,
        max_nfev=max_nfev,
        fit_kws=dict(fit_kws or {}),
        noise=noise,
        point_weights=None if point_weights is None else dict(point_weights),
        projector=projector,
        projector_n_linear=projector_n_linear,
    )
    return _assemble(
        problem,
        minres,
        sweep=sweep,
        powers=pw,
        atten=atten,
        T_bath=T_bath,
        Delta0=gap,
        runtime=time.perf_counter() - t0,
        fit_options=fit_options,
        init_notes=notes,
    )


def fit_s21_self_consistent(
    sweep: SweepData, spec: ModelSpec | None = None, **kwargs: Any
) -> PowerSweepFitResult:
    """Fit one sweep with the self-consistent model (one-power joint fit).

    Parameters
    ----------
    sweep : SweepData
        Single-power sweep.
    spec : ModelSpec, optional
        Mechanisms (default KI only, ``ModelSpec("ki", ki=True, tls=False)``,
        the self-consistent equivalent of the Swenson fit; one power cannot
        separate TLS or heating from the floor except through the n̄
        variation along the line).
    **kwargs
        Passed to :func:`fit_power_sweep` (``homotopy`` defaults to False).

    Returns
    -------
    result : PowerSweepFitResult
    """
    spec = ModelSpec("ki", ki=True, tls=False) if spec is None else spec
    ms = MultiPowerSweep(
        freqs=sweep.freqs,
        s21_by_power={float(sweep.power_vna_dbm): sweep.s21},
        temperature=sweep.temperature,
        input_attenuation_dB=sweep.input_attenuation_dB,
        resonator_freq_nominal=sweep.resonator_freq_nominal,
        source_file=sweep.source_file,
    )
    kwargs.setdefault("homotopy", False)
    return fit_power_sweep(ms, spec, **kwargs)


# ---------------------------------------------------------------------------
# Profile likelihood
# ---------------------------------------------------------------------------


@dataclass
class ProfileResult:
    """χ² profile of one parameter (all others re-optimised).

    Attributes
    ----------
    name : str
        Profiled parameter.
    values : ndarray
        Pinned values, ascending.
    chisqr : ndarray
        Minimum χ² found at each value (the lowest over all passes and seeds).
    delta_chisqr : ndarray
        chisqr − best χ² of the *profiled* fit.  Divide by the best fit's
        redchi for a noise-rescaled profile; Δχ² = 1 is the 1σ interval.
        If ``below_best`` this is negative somewhere: use
        :attr:`delta_chisqr_vs_minimum` (or refit, see ``new_best``).
    best_value, best_chisqr : float
        The best fit being profiled.
    results : list of PowerSweepFitResult
        Refits, aligned with ``values``.
    below_best : bool
        True if some pinned refit beat the best fit by more than ``tol``:
        the "best fit" was **not the minimum**.  A warning is issued.
    tol : float
        Tolerance used for ``below_best`` and for accepting re-seeded refits.
    n_passes : int
        Number of walks (1 = no re-seeding was needed).
    new_best : PowerSweepFitResult or None
        When ``below_best``: a free refit started from the lowest profile
        point (the parameter released again), i.e. the improved best fit.
    """

    name: str
    values: NDArray[np.float64]
    chisqr: NDArray[np.float64]
    delta_chisqr: NDArray[np.float64]
    best_value: float
    best_chisqr: float
    results: list[PowerSweepFitResult]
    below_best: bool
    tol: float
    n_passes: int = 1
    new_best: PowerSweepFitResult | None = None

    @property
    def min_chisqr(self) -> float:
        """Lowest χ² reached: over the profile and ``new_best``."""
        m = float(np.min(self.chisqr)) if self.chisqr.size else np.inf
        if self.new_best is not None:
            m = min(m, float(self.new_best.chisqr))
        return min(m, self.best_chisqr)

    @property
    def delta_chisqr_vs_minimum(self) -> NDArray[np.float64]:
        """chisqr − :attr:`min_chisqr` (≥ 0; the profile against the true minimum)."""
        return self.chisqr - self.min_chisqr

    def summary(self) -> str:
        """Text summary; a BELOW-BEST warning leads when the fit was not the minimum."""
        lines = []
        if self.below_best:
            nb = "" if self.new_best is None else f"; free refit reaches {self.new_best.chisqr:.8g}"
            lines.append(
                f"!!! BELOW BEST: profile of {self.name} reached chi2 {np.min(self.chisqr):.8g} "
                f"< best fit {self.best_chisqr:.8g}{nb}.  The profiled fit was not the minimum."
            )
        lines.append(f"profile of {self.name} (best {self.best_value:.6g}, passes {self.n_passes})")
        for v, c, d in zip(self.values, self.chisqr, self.delta_chisqr, strict=True):
            lines.append(f"  {v:14.6g}  chi2 {c:14.8g}  dchi2 {d:+12.5g}")
        return "\n".join(lines)


def profile_parameter(
    result: PowerSweepFitResult,
    name: str,
    values: Iterable[float],
    *,
    tol: float | None = None,
    max_passes: int = 5,
    extra_seeds: Iterable[PowerSweepFitResult] = (),
    refit_new_best: bool = True,
    **overrides: Any,
) -> ProfileResult:
    """Profile χ² of one parameter by refitting with it pinned.

    Parameters
    ----------
    result : PowerSweepFitResult
        Best fit to profile.
    name : str
        Parameter to pin (free or fixed in ``result``; e.g.
        ``"log10_one_minus_r"`` on a spec with r fixed at 0).
    values : iterable of float
        Values to pin it at (within its bounds).
    tol : float, optional
        χ² tolerance for ``below_best`` and for accepting a re-seeded refit
        (default 1e-6 χ²_best + 1e-6).
    max_passes : int, optional
        Maximum number of re-seeded walks after the first (default 5).
    extra_seeds : iterable of PowerSweepFitResult, optional
        Further starting points (same spec, e.g. a better refit or another
        seed of a ladder rung) tried at every profile point in the first
        walk; the lowest χ² is kept.
    refit_new_best : bool, optional
        When the profile goes below the best fit, run a free refit from the
        lowest profile point and return it as ``new_best`` (default True).
    **overrides
        Fit options overriding ``result.fit_options``.

    Returns
    -------
    profile : ProfileResult

    Notes
    -----
    The first walk goes outward from the best-fit value in both directions,
    warm-starting each refit from its neighbour, so the profile follows the
    valley instead of restarting from the global initial guess.  If a
    profile point ends below the best χ² (the original fit had not reached
    the minimum — a known trap with stalled least squares), the walk is
    repeated outward from the *lowest* profile point, re-seeding every
    neighbour from it and keeping a refit only if it lowers that point's
    χ²; this iterates until no point improves (or ``max_passes``).  Such a
    profile is flagged ``below_best`` with a warning, and ``new_best``
    holds the improved free fit.
    """
    if name not in result.params:
        raise KeyError(f"{name!r} is not a parameter of spec {result.spec.name!r}")
    best = float(result.params[name].value)
    vals = np.sort(np.asarray(list(values), dtype=np.float64))
    n = vals.size
    opts = dict(result.fit_options)
    opts.update(overrides)
    base_fixed = dict(opts.pop("fixed", None) or {})
    opts.pop("homotopy", None)
    tol = 1e-6 * result.chisqr + 1e-6 if tol is None else float(tol)
    extra = list(extra_seeds)

    def refit(v: float, seed: PowerSweepFitResult) -> PowerSweepFitResult:
        fx = dict(base_fixed)
        fx[name] = float(v)
        return fit_power_sweep(
            result.sweep, result.spec, init=seed, fixed=fx, homotopy=False, **opts
        )

    fits: list[PowerSweepFitResult | None] = [None] * n
    up = [j for j in range(n) if vals[j] >= best]
    down = [j for j in range(n - 1, -1, -1) if vals[j] < best]
    for branch in (up, down):
        seed: PowerSweepFitResult = result
        for j in branch:
            r = refit(vals[j], seed)
            for es in extra:
                r2 = refit(vals[j], es)
                if r2.chisqr < r.chisqr:
                    r = r2
            fits[j] = r
            seed = r

    def chis() -> NDArray[np.float64]:
        return np.array([f.chisqr for f in fits])  # type: ignore[union-attr]

    passes = 1
    ref = float(result.chisqr)
    while n and passes <= max_passes:
        chi = chis()
        k = int(np.argmin(chi))
        if not chi[k] < ref - tol:
            break
        ref = float(chi[k])
        passes += 1
        changed = False
        for idx in (range(k + 1, n), range(k - 1, -1, -1)):
            seed = fits[k]  # type: ignore[assignment]
            for j in idx:
                r = refit(vals[j], seed)
                if r.chisqr < fits[j].chisqr - tol:  # type: ignore[union-attr]
                    fits[j] = r
                    changed = True
                seed = fits[j]  # type: ignore[assignment]
        if not changed:
            break
    chi = chis() if n else np.array([])
    below = bool(np.any(chi < result.chisqr - tol))
    new_best = None
    if below:
        if refit_new_best:
            k = int(np.argmin(chi))
            ob = dict(opts)
            new_best = fit_power_sweep(
                result.sweep,
                result.spec,
                init=fits[k],
                fixed=base_fixed or None,
                homotopy=False,
                **ob,
            )
        nb = "" if new_best is None else f"; a free refit from there reaches {new_best.chisqr:.8g}"
        warnings.warn(
            f"BELOW BEST: profile of {name!r} reached chi2 {chi.min():.8g} < best fit "
            f"{result.chisqr:.8g}{nb}.  The profiled fit was not the minimum; use "
            "ProfileResult.new_best (or refit from the profile point).",
            stacklevel=2,
        )
    return ProfileResult(
        name=name,
        values=vals,
        chisqr=chi,
        delta_chisqr=chi - result.chisqr,
        best_value=best,
        best_chisqr=float(result.chisqr),
        results=list(fits),  # type: ignore[arg-type]
        below_best=below,
        tol=tol,
        n_passes=passes,
        new_best=new_best,
    )


# ---------------------------------------------------------------------------
# Model ladder
# ---------------------------------------------------------------------------

#: Rungs of the default ladder, in fit order, with their parents.
LADDER: tuple[tuple[ModelSpec, tuple[str, ...]], ...] = (
    (ModelSpec("tls", tls=True), ()),
    (ModelSpec("tls+ki", ki=True, tls=True), ("tls",)),
    (ModelSpec("tls+heating", heating=True, tls=True), ("tls",)),
    (ModelSpec("tls+ki+heating", ki=True, heating=True, tls=True), ("tls+ki", "tls+heating")),
    (
        ModelSpec("tls+ki+heating+r", ki=True, heating=True, tls=True, fit_r=True),
        ("tls+ki+heating",),
    ),
    (
        ModelSpec(
            "tls+ki+heating+r+beta", ki=True, heating=True, tls=True, fit_r=True, fit_beta=True
        ),
        ("tls+ki+heating+r",),
    ),
)
#: Optional rungs with the direct generation channel (``direct=True``).
LADDER_DIRECT: tuple[tuple[ModelSpec, tuple[str, ...]], ...] = (
    (ModelSpec("tls+ki+direct", ki=True, direct=True, tls=True), ("tls+ki",)),
    (
        ModelSpec("tls+ki+heating+direct", ki=True, heating=True, direct=True, tls=True),
        ("tls+ki+heating", "tls+ki+direct"),
    ),
)
#: Optional rungs without TLS.
LADDER_NO_TLS: tuple[tuple[ModelSpec, tuple[str, ...]], ...] = (
    (ModelSpec("ki", ki=True, tls=False), ()),
    (ModelSpec("heating", heating=True, tls=False), ()),
    (ModelSpec("ki+heating", ki=True, heating=True, tls=False), ("ki", "heating")),
)


@dataclass
class LadderResult:
    """Fits of a nested model ladder and their comparison.

    Attributes
    ----------
    results : dict
        Rung name → PowerSweepFitResult.
    parents : dict
        Rung name → parent rung names.
    table : list of dict
        One row per rung: ``name``, ``parent`` (the lower-χ² parent),
        ``k``, ``nvarys``, ``chisqr``, ``redchi``, ``aic``, ``bic``,
        ``dchi2`` (parent χ² − χ²), ``dbic`` (BIC − best BIC), ``p_value``
        (only for the nested one-parameter extensions: +r and
        heating+direct vs one channel use the boundary mixture ½χ²₀ + ½χ²₁
        because r = 0 and f_direct = 0 or 1 are on the boundary; +β uses χ²₁;
        all on Δχ²/redchi of the larger model), ``seed``, ``success``
        (converged *and* covariance available), ``converged``,
        ``covariance_ok``, ``runtime_s``.
    best : str
        Rung with the lowest BIC among the converged fits (all fits if none
        converged), whether or not its covariance is available: a singular
        covariance limits the error bars, not the fit.  A warning is issued
        when the selected rung's covariance is singular, and
        :meth:`format_table` marks such rungs with "!".
    init : PowerSweepInit
        The shared automatic initialisation.
    """

    results: dict[str, PowerSweepFitResult]
    parents: dict[str, tuple[str, ...]]
    table: list[dict[str, Any]]
    best: str
    init: PowerSweepInit

    def __getitem__(self, name: str) -> PowerSweepFitResult:
        return self.results[name]

    @property
    def best_result(self) -> PowerSweepFitResult:
        """The BIC-selected fit."""
        return self.results[self.best]

    def format_table(self) -> str:
        """The comparison table as fixed-width text.

        ``*`` marks the BIC-selected rung, ``!`` a rung whose covariance is
        singular (no error bars), ``?`` one that did not converge.
        """
        head = (
            f"{'rung':<28}{'k':>5}{'chi2':>13}{'redchi':>9}{'AIC':>12}{'BIC':>12}"
            f"{'dchi2':>11}{'dBIC':>9}{'p':>10}  seed"
        )
        lines = [head, "-" * len(head)]
        for r in self.table:
            p = "" if not np.isfinite(r["p_value"]) else f"{r['p_value']:.3g}"
            d = "" if not np.isfinite(r["dchi2"]) else f"{r['dchi2']:.4g}"
            mark = " *" if r["name"] == self.best else ""
            if not r.get("covariance_ok", True):
                mark += " !"
            if not r.get("converged", True):
                mark += " ?"
            lines.append(
                f"{r['name'] + mark:<28}{r['k']:>5}{r['chisqr']:>13.6g}{r['redchi']:>9.4g}"
                f"{r['aic']:>12.6g}{r['bic']:>12.6g}{d:>11}{r['dbic']:>9.3g}{p:>10}  {r['seed']}"
            )
        if any(not r.get("covariance_ok", True) for r in self.table):
            lines.append("! singular covariance (no error bars)")
        return "\n".join(lines)


def _select_best(results: Mapping[str, Any], names: list[str]) -> str:
    """Lowest-BIC rung among the converged fits (all if none converged).

    A singular covariance (railed or degenerate parameter) limits the error
    bars, not the fit, so it does not disqualify a rung; a warning is issued
    when the selected rung has one.
    """
    conv = [n for n in names if results[n].converged]
    pool = conv or list(names)
    best = min(pool, key=lambda n: results[n].bic)
    if not results[best].covariance_ok:
        warnings.warn(
            f"ladder: the BIC-selected rung {best!r} has a singular covariance; its "
            "error bars are unavailable (check railed/degenerate parameters, or use "
            "profile_parameter)",
            stacklevel=3,
        )
    return best


def _railed(result: PowerSweepFitResult, rel_tol: float = 1e-6) -> list[str]:
    """Free log10 scale parameters of ``result`` sitting on a bound.

    ``log10_one_minus_r`` is excluded (r = 0 is a physical boundary value).
    """
    out = []
    for n in result.var_names:
        if not n.startswith("log10_") or n == "log10_one_minus_r":
            continue
        p = result.params[n]
        span = p.max - p.min
        if not np.isfinite(span):
            continue
        if min(p.value - p.min, p.max - p.value) <= rel_tol * span:
            out.append(n)
    return out


def _parent_seeds(
    child: ModelSpec, parent: PowerSweepFitResult, init: PowerSweepInit
) -> list[tuple[str, dict[str, float]]]:
    """Seeds of a child rung from one parent: inherited, un-railed, TLS from init.

    The first seed is the parent's values (:func:`_child_values`) with any
    railed log10 parameter (:func:`_railed`) replaced by its automatic
    initial value, so a bound hit by a parent that lacks a mechanism is not
    inherited.  For TLS rungs a second seed takes the TLS parameters from
    the init (the low-power estimate), unless they already agree with the
    first seed to 0.05 dex: TLS cannot re-enter from a railed parent
    otherwise.
    """
    base = _child_values(child, parent, init)
    iv = init.values(child)
    label = parent.spec.name
    railed = [n for n in _railed(parent) if n in base and n in iv]
    if railed:
        base = dict(base, **{n: iv[n] for n in railed})
        label = f"{label} (unrailed {','.join(railed)})"
    seeds = [(label, base)]
    if child.tls:
        tls_names = ("log10_Atls", "log10_nsat")
        if all(n in iv for n in tls_names) and any(abs(base[n] - iv[n]) > 0.05 for n in tls_names):
            seeds.append(
                (f"{parent.spec.name} (TLS from init)", dict(base, **{n: iv[n] for n in tls_names}))
            )
    return seeds


def _child_values(
    child: ModelSpec,
    parent: PowerSweepFitResult,
    init: PowerSweepInit,
) -> dict[str, float]:
    """Seed a child rung from a parent fit plus init values for new terms."""
    v = dict(parent.values)
    pspec = parent.spec
    iv = init.values(child)
    q = parent.derived()
    beta = v.get("beta_qp", init.beta_qp)
    if child.tls and not pspec.tls:
        for n in ("log10_Atls", "log10_nsat", "tls_beta"):
            v[n] = iv[n]
    if child.qp and not pspec.qp:
        v["f_qp"] = F_QP_START
        v["log10_Kh"] = iv["log10_Kh"]
        v["log10_one_minus_r"] = 0.0
        if beta is not None:
            v["beta_qp"] = beta
        if pspec.ki and beta is not None:
            # Hand the heating pull β K_h/2 back from KI to heating.
            inv_p = 1.0 / q["n_KI"]
            inv = max(inv_p - 0.5 * beta * 10.0 ** iv["log10_Kh"], 0.1 * inv_p)
            v["log10_nKI"] = -math.log10(inv)
    if child.ki and not pspec.ki:
        K_h = q["K_h"] if pspec.qp else 0.0
        v["log10_nKI"] = math.log10(init.ki_scale_guess(K_h, beta))
    if child.direct:
        # Start at the parent's own split of the slope (its optimum lies in
        # the child's space), or at the init's neutral split.
        v["f_direct"] = q["f_direct"] if pspec.qp else iv["f_direct"]
    names = child.parameter_names()
    out = {n: v[n] for n in names if n in v}
    out["f_ref"] = parent.f_ref
    return out


def fit_power_sweep_ladder(
    sweep: MultiPowerSweep,
    *,
    T_bath: float | None = None,
    T_c: float | None = None,
    Delta0: float | None = None,
    include_no_tls: bool = False,
    direct: bool = False,
    rungs: Iterable[str] | None = None,
    r_starts: Iterable[float] = (0.0, -0.5, -2.0),
    seed_from_init: bool = True,
    init: PowerSweepInit | None = None,
    **fit_kwargs: Any,
) -> LadderResult:
    """Fit the nested model ladder and rank the rungs by BIC.

    Parameters
    ----------
    sweep : MultiPowerSweep
        Power sweep at one bath temperature.
    T_bath, T_c, Delta0 : float, optional
        As in :func:`fit_power_sweep` (T_c or Δ₀ needed for heating rungs).
    include_no_tls : bool, optional
        Also fit ``ki``, ``heating`` and ``ki+heating`` (default False).
    direct : bool, optional
        Also fit the direct-generation rungs ``tls+ki+direct`` (qp-absorption
        channel off, n_h = ∞) and ``tls+ki+heating+direct`` (both channels,
        ``f_direct`` free; seeded from both parents and the init).  Default
        False (only the default ladder is fitted).
    rungs : iterable of str, optional
        Subset of rungs to fit (their parents are added automatically).
    r_starts : iterable of float, optional
        Starting values of ``log10_one_minus_r`` for the +r rung (the lowest
        χ² is kept).  Default (0, −0.5, −2): r = 0 (the parent optimum),
        0.68 and 0.99 — r can approach 1 (``docs/background/readout-heating.md``, parameter map:
        a measured low-power τ_qp much shorter than the Kaplan recombination time τ_rec
        implies r → 1, and r ≈ 0.99 at τ_qp ≈ τ_rec/50; a lifetime of order 100 µs in a
        low-T_c film can be in this regime unless τ₀ is far below Kaplan scaling).
    seed_from_init : bool, optional
        Also start every rung that adds a mechanism from the automatic
        init (default True).  A parent that lacks a mechanism present in
        the data distorts its other parameters (e.g. a TLS-only fit of KI
        data pushes the TLS amplitude to its bound), which can trap the
        child in a local minimum.
    init : PowerSweepInit, optional
        Shared initialisation (default :func:`initial_guess`).
    **fit_kwargs
        Passed to every :func:`fit_power_sweep` call.

    Returns
    -------
    ladder : LadderResult

    Notes
    -----
    tls → {tls+ki, tls+heating} → tls+ki+heating (seeded from both parents
    and the init; the lowest χ² is kept) → +r → +β.  Every parent seed
    replaces railed log10 parameters by their initial values, and TLS rungs
    are also seeded with the TLS parameters of the init (a TLS-only parent
    typically rails them, and they could never re-enter otherwise).  When
    heating is added to a KI parent the heating pull β K_h/2 per photon is
    removed from the KI scale, and vice versa, so the child starts with the
    parent's total pull.
    """
    gap = _resolve_gap(T_c, Delta0)
    T_b = float(sweep.temperature if T_bath is None else T_bath)
    specs = list(LADDER) + (list(LADDER_NO_TLS) if include_no_tls else [])
    specs += list(LADDER_DIRECT) if direct else []
    parents = {s.name: par for s, par in specs}
    wanted = {s.name for s, _ in specs} if rungs is None else set(rungs)
    unknown = wanted - set(parents)
    if unknown:
        raise ValueError(f"unknown rungs: {sorted(unknown)}")
    stack = list(wanted)
    while stack:
        n = stack.pop()
        for p in parents[n]:
            if p not in wanted:
                wanted.add(p)
                stack.append(p)
    if init is None:
        beta0 = None
        if gap is not None:
            # β at f_ref is only known after the init; use the nominal centre.
            f0 = sweep.resonator_freq_nominal or float(np.mean(sweep.freqs))
            beta0 = qp_response_ratio(T_b, gap, f0, method="boltzmann")
        init = initial_guess(
            sweep,
            powers=fit_kwargs.get("powers"),
            input_attenuation_dB=fit_kwargs.get("input_attenuation_dB"),
            beta_qp=beta0,
            tls_beta=fit_kwargs.get("tls_beta", TLS_BETA_STM),
            noise=fit_kwargs.get("noise", "second_difference"),
        )
    kw = dict(fit_kwargs, T_bath=T_b, Delta0=gap)
    kw_seed = {k: v for k, v in kw.items() if k != "homotopy"}
    results: dict[str, PowerSweepFitResult] = {}
    seeds: dict[str, str] = {}
    for spec, par in specs:
        if spec.name not in wanted:
            continue
        if not par:
            results[spec.name] = fit_power_sweep(sweep, spec, init=init, **kw)
            seeds[spec.name] = "init"
            continue
        cands: list[tuple[str, PowerSweepFitResult]] = []
        adds = any(
            (spec.ki and not results[p].spec.ki)
            or (spec.heating and not results[p].spec.heating)
            or (spec.direct and not results[p].spec.direct)
            or (spec.tls and not results[p].spec.tls)
            for p in par
        )
        if adds and seed_from_init:
            try:
                cands.append(("init", fit_power_sweep(sweep, spec, init=init, **kw)))
            except _SOLVER_ERRORS as exc:
                logger.warning("rung %s from init failed: %r", spec.name, exc)
        for pname in par:
            variants = _parent_seeds(spec, results[pname], init)
            starts: list[float | None] = [None]
            if spec.fit_r and not results[pname].spec.fit_r:
                starts = list(r_starts)
            for iv, (label0, seed_v) in enumerate(variants):
                # Extra variants (TLS from init) only with the first r start.
                for v0 in starts if iv == 0 else starts[:1]:
                    sv = dict(seed_v)
                    label = label0
                    if v0 is not None:
                        sv["log10_one_minus_r"] = float(v0)
                        label = f"{label0} (log10(1-r)={v0:g})"
                    try:
                        cands.append(
                            (
                                label,
                                fit_power_sweep(sweep, spec, init=sv, homotopy=False, **kw_seed),
                            )
                        )
                    except _SOLVER_ERRORS as exc:
                        logger.warning("rung %s from %s failed: %r", spec.name, label, exc)
        if not cands:
            raise RuntimeError(f"every seed of rung {spec.name!r} failed")
        label, best = min(cands, key=lambda c: c[1].chisqr)
        results[spec.name] = best
        seeds[spec.name] = label

    table = []
    fitted = [s for s, _ in specs if s.name in results]
    best_name = _select_best(results, [s.name for s in fitted])
    bic_best = results[best_name].bic
    for spec in fitted:
        r = results[spec.name]
        par = parents[spec.name]
        pr = min((results[p] for p in par), key=lambda x: x.chisqr) if par else None
        dchi2 = pr.chisqr - r.chisqr if pr is not None else np.nan
        p_value = np.nan
        if pr is not None:
            stat = max(dchi2, 0.0) / r.redchi
            both = spec.heating and spec.direct
            boundary = (spec.fit_r and not pr.spec.fit_r) or (
                both and pr.spec.heating != pr.spec.direct and spec.ki == pr.spec.ki
            )
            if boundary:
                # One extra parameter on its boundary (r = 0; f_direct = 0 or 1).
                p_value = 0.5 * float(scipy.stats.chi2.sf(stat, 1)) if stat > 0 else 1.0
            elif spec.fit_beta and not pr.spec.fit_beta:
                p_value = float(scipy.stats.chi2.sf(stat, 1))
        table.append(
            {
                "name": spec.name,
                "parent": pr.spec.name if pr is not None else "",
                "k": r.n_params,
                "nvarys": r.nvarys,
                "chisqr": r.chisqr,
                "redchi": r.redchi,
                "aic": r.aic,
                "bic": r.bic,
                "dchi2": dchi2,
                "dbic": r.bic - bic_best,
                "p_value": p_value,
                "seed": seeds[spec.name],
                "success": r.success,
                "converged": r.converged,
                "covariance_ok": r.covariance_ok,
                "runtime_s": r.runtime_s,
            }
        )
    return LadderResult(
        results=results,
        parents={k: parents[k] for k in results},
        table=table,
        best=best_name,
        init=init,
    )
