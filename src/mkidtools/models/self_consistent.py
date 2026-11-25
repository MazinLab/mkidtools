"""Self-consistent power response of a notch-coupled resonator.

At every drive frequency the resonator settles into a state whose stored
energy U = n̄ħω (ω = 2πf_r0) sets the power-dependent loss and detuning,
which in turn set U.  This module solves that closure exactly for the
combination of three mechanisms, each written in terms of the photon number
n̄ with the existing building blocks:

- two-level systems: a saturating loss 1/Q_TLS(n̄) = A_eff g(n̄) at the bath
  temperature, g(n̄) = [1 + (n̄/n_s)^β]^(−1/2) (Crowley et al. 2023 form at
  fixed T, :func:`mkidtools.models.tls.tls_inverse_q_general`);
- readout heating of quasiparticles: 1/Q_qp = ν(n̄)/Q_qp0 and
  δx_qp = (β_qp/2)(ν − 1)/Q_qp0 with the Rothwarf–Taylor density ratio ν
  (:mod:`mkidtools.models.quasiparticle`), generated through the
  quasiparticle-absorbed power (scale n_h) and optionally directly ∝ n̄
  (scale n_d);
- kinetic inductance: δx_KI = n̄/n_KI (the Swenson nonlinearity,
  :func:`mkidtools.models.energy.swenson_a_from_ki_scale`).

Totals: 1/Q_i(n̄) = 1/Q_other + 1/Q_TLS + ν/Q_qp0, δx(n̄) = n̄/n_KI + δx_qp,
x = x_g + δx with x_g = (f − f_r0)/f_r0, and Q_t = (1/Q_i + 1/Q_c)⁻¹.

Closure (energy balance, :mod:`mkidtools.models.energy`)
--------------------------------------------------------------
    n̄ = A(n̄) cos²θ,   A(n̄) = D Q_t(n̄)²,   D = 2P_g/(Q_c ħω²),
    tanθ = 2 Q_t(n̄) x(n̄),

with P_g the power incident at the device.  A(n̄) is the on-resonance photon
number the resonator would hold if its loss were frozen at the value for n̄.
KI only, this reduces to the Swenson cubic (y = Q x, y₀ = Q x_g,
a = Q n_peak/n_KI): y₀ = tanθ/2 − a cos²θ.

Algorithm (parametric response curve)
-------------------------------------
1. Peak.  n_pk solves ln A(n) = ln n.  This root is unique when
   d ln A/d ln n̄ < 1 for all n̄: heating makes the slope negative, KI does
   not enter A, and the TLS contribution β (Q_t/Q_TLS) u/(1 + u) < β is
   bounded by :meth:`PowerResponseModel.tls_max_log_slope` (checked in the
   constructor; automatic for β ≤ 1).
2. Curve.  With t = tan θ̃ and n̄ = n_pk cos²θ̃ = n_pk/(1 + t²), every root
   at every x_g lies on the curve

       x_g(t) = t √ρ(t) /(2 Q_t(n̄)) − δx(n̄),
       ρ = (A(n̄) − n̄)/(n_pk − n̄) = 1 − κ (L + L_pk)/L²,

   L = 1/Q_t, κ = [L(n̄) − L(n_pk)]/sin²θ̃, evaluated without cancellation
   (see ``_evaluate``); tanθ = t√ρ.  KI only, ρ ≡ 1.
3. Folds are the extrema of x_g(θ̃) on a θ̃ grid (uniform, then
   redistributed so that no cell spans a large change of ν, 1/Q_t or δx),
   refined by golden section; cells where the slope nearly vanishes are
   searched for fold pairs hidden inside one cell.  Pieces between folds are
   monotone and alternate in direction; both tails increase.
4. Stability.  Along the curve dx_g/dθ̃ = −c ∂(F − n̄)/∂n̄ with c > 0 and
   F(n̄) = A(n̄) cos²θ(n̄; x_g), so "x_g increasing" is exactly stability under
   the slaved relaxation dn̄/dt ∝ F − n̄ (KI only, heating only: exact).  With
   KI and heating together, and quasiparticles slow, it is necessary but not
   sufficient (``docs/derivations/qp_heating_d4_closure_stability.py``):
   the field at frozen ν must also be stable,

       m = 1 − (d ln A/d ln n̄)_TLS + 4Q_t²x² + 8Q_t² x n̄/n_KI > 0

   (dG/dU > 0 for G = U(κ²/4 + D²) − |F|²; TLS and KI respond instantly).
   Roots with m ≤ 0 on increasing pieces are flagged ``fast_unstable``: the
   dynamics there relaxation-oscillates, which this module does not model.
5. Continuation in the sweep direction.  The sweep starts on the stable root
   of lowest energy at its first x_g (the state reached by switching the
   drive on).  When the active piece ends at a fold (x_j, n_j) the state
   relaxes from n_j: with k = number of other roots below n_j, n̄ grows if k
   is even and falls if k is odd, landing on the first root in that
   direction that is stable (fast-unstable roots are passed over).  Jumps
   therefore sit exactly at folds, independent of the frequency grid.
6. Each data point is bracketed on its active piece's grid cell, seeded by
   inverse quadratic interpolation and solved by Illinois regula falsi in t
   (bisection-safeguarded, as is the peak solve in ln n̄; non-convergence
   raises) to |Δt| ≤ 4ε|t|, so the result is a smooth function of the model
   parameters (finite-difference Jacobians are free of solver noise).

References
----------
- Swenson et al., J. Appl. Phys. 113, 104501 (2013).
- Crowley et al., Phys. Rev. X 13, 041005 (2023), Eqs. (A2)–(A6).
- de Visser, Withington & Goldie, J. Appl. Phys. 108, 114504 (2010).
- Goldie & Withington, Supercond. Sci. Technol. 26, 015004 (2013).
- Thomas, Withington, Sun, Skyrme & Goldie, New J. Phys. 22, 073028 (2020)
  (heating bistability; corrections in ``docs/background/readout-heating.md``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mkidtools.models.energy import peak_photon_number
from mkidtools.models.quasiparticle import qp_detuning, qp_inverse_q, rt_density_ratio
from mkidtools.models.s21 import resonance_from_detuning
from mkidtools.models.tls import (
    H_PLANCK,
    HBAR,
    K_B,
    tls_amplitude,
    tls_saturation_photon_number,
)

_EPS: float = float(np.finfo(np.float64).eps)
_GOLDEN: float = (np.sqrt(5.0) - 1.0) / 2.0
_GOLDEN_ITER: int = 30
_MAX_BUILD_ATTEMPTS: int = 10
# Grid redistribution: target at most this change per cell in ln ν, ln(1/Q_t)
# and δx in units of the peak linewidth.
_CELL_CHANGE: float = 0.1


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PowerResponseModel:
    """Power-dependent loss and detuning of a resonator as functions of n̄.

    Parameters
    ----------
    f_r0 : float
        Low-power resonance frequency [Hz].  Sets ω = 2πf_r0 for the photon
        number and x_g = (f − f_r0)/f_r0.
    Q_c : float
        Coupling quality factor (> 0).
    x_a : float, optional
        Impedance-mismatch asymmetry.  Enters S₂₁ only (not the energy
        balance; see ``docs/derivations/qp_heating_d1_energy.py``).
    inv_Q_other : float, optional
        Power-independent internal loss 1/Q_other (≥ 0).
    tls_A_eff : float, optional
        Unsaturated TLS loss at the bath temperature, 1/Q_TLS(n̄ → 0),
        including the tanh(ħω/2k_BT) factor (≥ 0).  Default 0 (no TLS).
    tls_n_sat : float, optional
        Effective TLS saturation photon number n_s in
        1/Q_TLS = A_eff [1 + (n̄/n_s)^β]^(−1/2) (> 0; ``np.inf`` = no
        saturation).  For the Crowley form n_s = n_sat(T) tanh^(−1/β); use
        :meth:`from_crowley_tls` to build it from the ``tls.py`` parameters.
        For the STM form :func:`mkidtools.models.tls.tls_inverse_q`,
        n_s is the photon number of P_c (``tls.photon_number(Pc_dbm, f)``)
        and β = 1.
    tls_beta : float, optional
        Saturation exponent β (Crowley β₂; 1 = standard tunnelling model).
        Must lie in (0, 2] (TLS-absorbed power ωU/Q_TLS non-decreasing in
        n̄); the constructor also requires ``tls_max_log_slope() < 1``,
        which holds automatically for β ≤ 1.
    inv_Q_qp0 : float, optional
        Low-power quasiparticle loss 1/Q_qp0 (≥ 0).
    n_h : float, optional
        Heating photon scale (> 0; ``np.inf`` = no heating).
    r : float, optional
        Linear-loss fraction of the Rothwarf–Taylor balance, in [0, 1).
    beta_qp : float, optional
        Quasiparticle frequency-to-dissipation ratio β = S₂/S₁ (≈ 2 for a
        hafnium resonator at a few GHz and 15 mK).  Positive means heating pulls f_r down.
    n_KI : float, optional
        Kinetic-inductance photon scale, δx_KI = n̄/n_KI (> 0; ``np.inf`` =
        no KI nonlinearity).
    n_d : float, optional
        Direct quasiparticle-generation photon scale (> 0; ``np.inf``, the
        default, = off): readout generation ∝ n̄ itself, s_d = n̄/n_d in
        (1 − r)ν² + (r − s)ν − (1 + s_d) = 0 (Dynes sub-gap pair breaking;
        generation ∝ total absorbed power).  Active only with
        ``inv_Q_qp0 > 0``; may be used with ``n_h = np.inf`` (direct channel
        alone).  See :func:`~mkidtools.models.quasiparticle.rt_density_ratio`.

    Notes
    -----
    All photon scales (n_s, n_h, n_KI, n_d) enter only as n̄/scale, so the model
    is invariant under P_g → cP_g together with every scale → c·scale (the
    attenuation degeneracy of
    :func:`mkidtools.models.energy.rescale_for_attenuation`).
    """

    f_r0: float
    Q_c: float
    x_a: float = 0.0
    inv_Q_other: float = 0.0
    tls_A_eff: float = 0.0
    tls_n_sat: float = np.inf
    tls_beta: float = 1.0
    inv_Q_qp0: float = 0.0
    n_h: float = np.inf
    r: float = 0.0
    beta_qp: float = 0.0
    n_KI: float = np.inf
    n_d: float = np.inf

    def __post_init__(self) -> None:
        def finite(name: str) -> float:
            v = float(getattr(self, name))
            if not np.isfinite(v):
                raise ValueError(f"{name} must be finite, got {v}")
            return v

        if finite("f_r0") <= 0.0:
            raise ValueError(f"f_r0 must be > 0, got {self.f_r0}")
        if finite("Q_c") <= 0.0:
            raise ValueError(f"Q_c must be > 0, got {self.Q_c}")
        finite("x_a")
        finite("beta_qp")
        for name in ("inv_Q_other", "tls_A_eff", "inv_Q_qp0"):
            if finite(name) < 0.0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}")
        for name in ("tls_n_sat", "n_h", "n_KI", "n_d"):
            v = float(getattr(self, name))
            if not (v > 0.0) or np.isnan(v):
                raise ValueError(f"{name} must be > 0 (np.inf to disable), got {v}")
        if not (0.0 <= float(self.r) < 1.0):
            raise ValueError(f"r must lie in [0, 1), got {self.r}")
        if not (0.0 < finite("tls_beta") <= 2.0):
            raise ValueError(
                f"tls_beta must lie in (0, 2] (TLS-absorbed power must not fall "
                f"with n̄), got {self.tls_beta}"
            )
        slope = self.tls_max_log_slope()
        if not slope < 1.0:
            raise ValueError(
                f"TLS saturation too steep for a unique energy peak: "
                f"sup d ln A/d ln n̄ from TLS = {slope:.6g} >= 1 (tls_beta="
                f"{self.tls_beta}).  TLS-induced multistability is not supported; "
                f"tls_beta <= 1 always satisfies the condition."
            )

    # -- construction from the tls.py parameterisation ---------------------

    @classmethod
    def from_crowley_tls(
        cls,
        f_r0: float,
        Q_c: float,
        *,
        T_bath: float,
        A_ref: float,
        n_sat_ref: float,
        T_ref: float,
        p: float = 0.0,
        beta1: float = 0.0,
        beta2: float = 1.0,
        **kwargs: float,
    ) -> PowerResponseModel:
        """Build a model whose TLS term equals ``tls_inverse_q_general`` at T_bath.

        Parameters
        ----------
        f_r0 : float
            Resonance frequency [Hz] (also the TLS probe frequency).
        Q_c : float
            Coupling quality factor.
        T_bath : float
            Bath temperature [K] (> 0).
        A_ref, n_sat_ref, T_ref, p, beta1, beta2
            Parameters of :func:`mkidtools.models.tls.tls_inverse_q_general`
            (amplitude at T_ref, saturation photon number at T_ref [photons],
            reference temperature [K], amplitude and saturation exponents).
        **kwargs
            Remaining :class:`PowerResponseModel` fields (x_a, inv_Q_other,
            inv_Q_qp0, n_h, r, beta_qp, n_KI).

        Returns
        -------
        model : PowerResponseModel

        Notes
        -----
        With th = tanh(hf/2k_BT), Crowley's
        A(T) th / √(1 + (n̄/n_sat(T))^β₂ th) equals A_eff/√(1 + (n̄/n_s)^β₂)
        with A_eff = A(T) th and n_s = n_sat(T) th^(−1/β₂).
        """
        thermal = float(np.tanh(H_PLANCK * f_r0 / (2.0 * K_B * T_bath)))
        A_eff = float(tls_amplitude(T_bath, A_ref, T_ref, p)) * thermal
        n_sat = float(tls_saturation_photon_number(T_bath, n_sat_ref, T_ref, beta1, beta2))
        n_s = n_sat * thermal ** (-1.0 / beta2)
        return cls(f_r0=f_r0, Q_c=Q_c, tls_A_eff=A_eff, tls_n_sat=n_s, tls_beta=beta2, **kwargs)

    # -- derived flags -------------------------------------------------------

    @property
    def omega(self) -> float:
        """Angular resonance frequency 2πf_r0 [rad/s]."""
        return 2.0 * np.pi * float(self.f_r0)

    @property
    def _tls_saturable(self) -> bool:
        return self.tls_A_eff > 0.0 and np.isfinite(self.tls_n_sat)

    @property
    def _heating(self) -> bool:
        return self.inv_Q_qp0 > 0.0 and (np.isfinite(self.n_h) or self._direct)

    @property
    def _direct(self) -> bool:
        """True if the direct generation channel is on (finite n_d)."""
        return bool(np.isfinite(self.n_d))

    def _nu(self, n: ArrayLike) -> NDArray[np.float64]:
        """Rothwarf–Taylor density ratio ν(n̄) for this model.

        With the direct channel off the call is exactly the one-channel
        ``rt_density_ratio(n, n_h, r)`` (looked up in this module's namespace).
        """
        if self._direct:
            return np.asarray(rt_density_ratio(n, self.n_h, self.r, self.n_d), dtype=np.float64)
        return np.asarray(rt_density_ratio(n, self.n_h, self.r), dtype=np.float64)

    @property
    def _ki(self) -> bool:
        return bool(np.isfinite(self.n_KI))

    @property
    def _loss_dependent(self) -> bool:
        """True if 1/Q_t depends on n̄ (so A(n̄) is not constant)."""
        return self._tls_saturable or self._heating

    @property
    def _L_fixed(self) -> float:
        """The n̄-independent part of 1/Q_t."""
        L = 1.0 / self.Q_c + self.inv_Q_other
        if not self._tls_saturable:
            L += self.tls_A_eff
        if not self._heating:
            L += self.inv_Q_qp0
        return L

    @property
    def _L_floor(self) -> float:
        """Lower bound of 1/Q_t over n̄ (TLS saturated, ν = 1)."""
        L = self._L_fixed
        if self._heating:
            L += self.inv_Q_qp0
        return L

    # -- physics as functions of n̄ ------------------------------------------

    def tls_max_log_slope(self) -> float:
        """Supremum over n̄ of the TLS contribution to d ln A/d ln n̄.

        Returns
        -------
        slope : float
            sup_u β (u/(1 + u)) T/(c + T), T = A_eff (1 + u)^(−1/2),
            u = (n̄/n_s)^β, c = 1/Q_c + 1/Q_other + 1/Q_qp0.  The energy-peak
            equation ln A(n̄) = ln n̄ has a unique root if this is < 1.

        Notes
        -----
        d ln A/d ln n̄ = −2 d ln(1/Q_t)/d ln n̄.  TLS gives
        −2 (1/Q_TLS)/(1/Q_t) · d ln(1/Q_TLS)/d ln n̄ with
        d ln(1/Q_TLS)/d ln n̄ = −(β/2) u/(1 + u) ∈ (−β/2, 0], so the slope is
        below β (T/(c + T)) < β: always < 1 for β ≤ 1, i.e. when the TLS loss
        falls no faster than n̄^(−1/2).  Heating only lowers the slope (it is
        negative and raises 1/Q_t), so using ν = 1 in c is conservative.
        For β > 1 the supremum is located on a log grid and refined by
        golden section.
        """
        if not self._tls_saturable:
            return 0.0
        beta = float(self.tls_beta)
        c = 1.0 / self.Q_c + self.inv_Q_other + self.inv_Q_qp0
        A = float(self.tls_A_eff)

        def F(lu: NDArray[np.float64]) -> NDArray[np.float64]:
            u = np.exp(lu)
            T = A / np.sqrt(1.0 + u)
            return beta * (u / (1.0 + u)) * T / (c + T)

        lu = np.linspace(-40.0, 80.0, 4001)
        vals = F(lu)
        k = int(np.argmax(vals))
        lo = lu[max(k - 1, 0)]
        hi = lu[min(k + 1, lu.size - 1)]
        a, b = np.array([lo]), np.array([hi])
        best, _ = _golden_max(F, a, b, 60)
        return float(max(vals[k], F(best)[0]))

    def tls_inverse_q(self, n_bar: ArrayLike) -> NDArray[np.float64]:
        """TLS loss 1/Q_TLS = A_eff [1 + (n̄/n_s)^β]^(−1/2).

        Parameters
        ----------
        n_bar : array_like
            Photon number (≥ 0).

        Returns
        -------
        inv_Q_tls : ndarray
            TLS contribution to 1/Q_i at the bath temperature.
        """
        n = np.asarray(n_bar, dtype=np.float64)
        if self.tls_A_eff == 0.0:
            return np.zeros(n.shape)
        if not np.isfinite(self.tls_n_sat):
            return np.full(n.shape, float(self.tls_A_eff))
        return self.tls_A_eff / np.sqrt(1.0 + (n / self.tls_n_sat) ** self.tls_beta)

    def inverse_qi_components(self, n_bar: ArrayLike) -> dict[str, NDArray[np.float64]]:
        """Internal-loss components at photon number n̄.

        Parameters
        ----------
        n_bar : array_like
            Photon number (≥ 0).

        Returns
        -------
        components : dict
            ``"other"`` (1/Q_other), ``"tls"`` (1/Q_TLS) and ``"qp"``
            (ν/Q_qp0 via :func:`~mkidtools.models.quasiparticle.qp_inverse_q`),
            each an array shaped like ``n_bar``.
        """
        n = np.asarray(n_bar, dtype=np.float64)
        return {
            "other": np.full(n.shape, float(self.inv_Q_other)),
            "tls": self.tls_inverse_q(n),
            "qp": np.asarray(
                qp_inverse_q(n, self.inv_Q_qp0, self.n_h, self.r, self.n_d)
                if self._direct
                else qp_inverse_q(n, self.inv_Q_qp0, self.n_h, self.r),
                dtype=float,
            )
            * np.ones(n.shape),
        }

    def inverse_qi(self, n_bar: ArrayLike) -> NDArray[np.float64]:
        """Total internal loss 1/Q_i(n̄) = 1/Q_other + 1/Q_TLS + ν/Q_qp0.

        Parameters
        ----------
        n_bar : array_like
            Photon number (≥ 0).

        Returns
        -------
        inv_Q_i : ndarray
        """
        c = self.inverse_qi_components(n_bar)
        return c["other"] + c["tls"] + c["qp"]

    def detuning_shift(self, n_bar: ArrayLike) -> NDArray[np.float64]:
        """Fractional detuning shift δx(n̄) = n̄/n_KI + (β_qp/2)(ν − 1)/Q_qp0.

        Parameters
        ----------
        n_bar : array_like
            Photon number (≥ 0).

        Returns
        -------
        delta_x : ndarray
            Positive means f_r moves down (x = x_g + δx).
        """
        n = np.asarray(n_bar, dtype=np.float64)
        if self._direct:
            qp = qp_detuning(n, self.inv_Q_qp0, self.n_h, self.r, beta=self.beta_qp, n_d=self.n_d)
        else:
            qp = qp_detuning(n, self.inv_Q_qp0, self.n_h, self.r, beta=self.beta_qp)
        return n / self.n_KI + np.asarray(qp, dtype=float)


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SelfConsistentSolution:
    """Self-consistent state along a frequency sweep.

    Array fields have shape (N_P, N_f) (one row per power), or (N_f,) when
    the power was given as a scalar.

    Attributes
    ----------
    x_g : ndarray
        Generator detuning (f − f_r0)/f_r0.
    n_bar : ndarray
        Resonator photon number n̄.
    nu : ndarray
        Quasiparticle density ratio ν (1 without heating).
    inv_Qi_other, inv_Qi_tls, inv_Qi_qp : ndarray
        Internal-loss components.
    Q_i, Q_t : ndarray
        Internal and total quality factors.
    x : ndarray
        Self-consistent detuning x = x_g + δx(n̄).
    delta_x : ndarray
        δx(n̄) (positive = resonance pulled down).
    fast_margin : ndarray
        m = 1 − (d ln A/d ln n̄)_TLS + 4Q_t²x² + 8Q_t² x n̄/n_KI, the
        frozen-ν field stability margin (normalised dG/dU; > 0 stable).
    fast_unstable : ndarray of bool
        True where m ≤ 0: the steady state is not dynamically stable (the
        field is unstable at frozen quasiparticle density; with slow
        quasiparticles the response relaxation-oscillates).  The returned
        state is still the steady state of the chosen branch.
    n_roots : ndarray of int
        Number of steady states at each x_g (1 outside bistable windows).
    n_peak : ndarray
        Peak photon number of the response curve, per power.
    fold_x_g : ndarray or tuple of ndarray
        x_g of every fold of the response curve (per power), ordered along
        the curve from the low-frequency tail.
    jump_x_g : ndarray or tuple of ndarray
        x_g at which this sweep jumped, in sweep order (per power).
    forward_sweep : bool
        Sweep direction (True: increasing frequency).
    f_r0 : float
        Resonance frequency used for ω [Hz].
    P_g_W : ndarray
        Incident power at the device [W], per power.
    """

    x_g: NDArray[np.float64]
    n_bar: NDArray[np.float64]
    nu: NDArray[np.float64]
    inv_Qi_other: NDArray[np.float64]
    inv_Qi_tls: NDArray[np.float64]
    inv_Qi_qp: NDArray[np.float64]
    Q_i: NDArray[np.float64]
    Q_t: NDArray[np.float64]
    x: NDArray[np.float64]
    delta_x: NDArray[np.float64]
    fast_margin: NDArray[np.float64]
    fast_unstable: NDArray[np.bool_]
    n_roots: NDArray[np.int64]
    n_peak: NDArray[np.float64]
    fold_x_g: NDArray[np.float64] | tuple[NDArray[np.float64], ...]
    jump_x_g: NDArray[np.float64] | tuple[NDArray[np.float64], ...]
    forward_sweep: bool
    f_r0: float
    P_g_W: NDArray[np.float64]

    @property
    def energy_J(self) -> NDArray[np.float64]:
        """Stored energy U = n̄ħω [J], ω = 2πf_r0."""
        return self.n_bar * HBAR * 2.0 * np.pi * self.f_r0

    @property
    def inv_Qi(self) -> NDArray[np.float64]:
        """Total internal loss 1/Q_i."""
        return self.inv_Qi_other + self.inv_Qi_tls + self.inv_Qi_qp


@dataclass(frozen=True)
class RootEnumeration:
    """All steady states at each drive point.

    Root arrays have shape (N_P, N_f, K) (or (N_f, K) for a scalar power),
    sorted by increasing n̄ and NaN-padded beyond ``n_roots``.

    Attributes
    ----------
    x_g : ndarray
        Generator detuning, shape (N_P, N_f) (or (N_f,)).
    n_bar : ndarray
        Photon number of each root.
    x : ndarray
        Self-consistent detuning of each root.
    Q_i : ndarray
        Internal quality factor of each root.
    slow_stable : ndarray of bool
        True on pieces where x_g increases along the curve: stable under the
        slaved relaxation dn̄/dt ∝ F(n̄) − n̄.
    fast_unstable : ndarray of bool
        Frozen-ν field instability (fast margin ≤ 0).
    stable : ndarray of bool
        ``slow_stable & ~fast_unstable`` (False on padding).
    n_roots : ndarray of int
        Number of roots at each drive point.
    """

    x_g: NDArray[np.float64]
    n_bar: NDArray[np.float64]
    x: NDArray[np.float64]
    Q_i: NDArray[np.float64]
    slow_stable: NDArray[np.bool_]
    fast_unstable: NDArray[np.bool_]
    stable: NDArray[np.bool_]
    n_roots: NDArray[np.int64]


# ---------------------------------------------------------------------------
# Vectorised scalar solvers
# ---------------------------------------------------------------------------

Residual = Callable[
    [NDArray[np.float64], NDArray[np.intp] | None],
    tuple[NDArray[np.float64], NDArray[np.float64]],
]


def _illinois(
    fun: Residual,
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    fa: NDArray[np.float64],
    fb: NDArray[np.float64],
    x0: NDArray[np.float64] | None = None,
    max_iter: int = 200,
) -> NDArray[np.float64]:
    """Bracketed secant / Illinois regula falsi, elementwise, for a < b, fa ≤ 0 ≤ fb.

    ``fun(c, idx)`` returns (residual, noise) at the flat element indices
    ``idx`` (``None``: all elements), noise being the magnitude of the terms
    whose rounding sets the residual's floor; only unconverged elements are
    evaluated.  The
    first iterate is ``x0`` when it lies strictly inside the bracket, the
    next ones are secant steps through the last two iterates whenever those
    land strictly inside the (shrinking) bracket, and Illinois-modified
    regula falsi otherwise, so the bracket is never lost.  From the third
    iterate on, a step not smaller than half the step before last is
    replaced by bisection (Brent's safeguard), so the step length at least
    halves every two iterations.  An element stops
    when its last step is ≤ 4ε|x|, when |f| ≤ 4ε(|x f'| + noise) (the
    Newton step is then ≤ 4ε|x| or the residual is at its rounding floor),
    when the bracket has collapsed, or when the residual is exactly zero.

    Raises
    ------
    RuntimeError
        If any element is still unconverged after ``max_iter`` iterations.

    Notes
    -----
    Without the safeguard, secant steps on a residual that is flat on one
    side of the root and nearly vertical on the other (the runaway of ν(n̄)
    at r → 1) settle into a cycle of two short steps from the flat side and
    one long step back to near the steep end, shrinking the bracket by
    ~0.1 % per cycle; the solve then exhausts ``max_iter`` and the last
    iterate, far from the root, is returned.
    """
    shape = np.shape(a)
    a = np.array(a, dtype=np.float64).ravel()
    b = np.array(b, dtype=np.float64).ravel()
    fa = np.array(fa, dtype=np.float64).ravel()
    fb = np.array(fb, dtype=np.float64).ravel()
    n_all = a.size
    at_a = fa == 0.0
    x = np.where(at_a, a, b)
    fx = np.where(at_a, fa, fb)
    xp = np.where(at_a, b, a)
    fxp = np.where(at_a, fb, fa)
    side = np.zeros(n_all, dtype=np.int8)
    # |last step| and |step before last| (Brent's safeguard; inf: no check yet).
    e1 = np.full(n_all, np.inf)
    e2 = np.full(n_all, np.inf)
    act = np.flatnonzero(~((fa == 0.0) | (fb == 0.0)))
    tol = 4.0 * _EPS
    if x0 is not None:
        x0 = np.asarray(x0, dtype=np.float64).ravel()
    for it in range(max_iter):
        if act.size == 0:
            break
        full = act.size == n_all
        if full:
            A, B, FA, FB, S, X, FX, XP, FXP = a, b, fa, fb, side, x, fx, xp, fxp
            E1, E2 = e1, e2
        else:
            A, B, FA, FB, S = a[act], b[act], fa[act], fb[act], side[act]
            X, FX, XP, FXP = x[act], fx[act], xp[act], fxp[act]
            E1, E2 = e1[act], e2[act]
        with np.errstate(divide="ignore", invalid="ignore"):
            c = B - FB * ((B - A) / (FB - FA))
            if it >= 1:
                sec = X - FX * ((X - XP) / (FX - FXP))
                c = np.where((sec > A) & (sec < B), sec, c)
        if it == 0 and x0 is not None:
            g = x0 if full else x0[act]
            c = np.where((g > A) & (g < B), g, c)
        c = np.where((c >= A) & (c <= B), c, 0.5 * (A + B))
        c = np.where(np.abs(c - X) > 0.5 * E2, 0.5 * (A + B), c)
        E2, E1 = E1, np.abs(c - X)
        fc, noise = fun(c, None if full else act)
        pos = fc > 0.0
        neg = fc < 0.0
        FA = np.where(pos & (S == 1), 0.5 * FA, FA)
        FB = np.where(neg & (S == -1), 0.5 * FB, FB)
        B = np.where(pos, c, B)
        FB = np.where(pos, fc, FB)
        A = np.where(neg, c, A)
        FA = np.where(neg, fc, FA)
        S = np.where(pos, np.int8(1), np.where(neg, np.int8(-1), S))
        with np.errstate(divide="ignore", invalid="ignore"):
            slope = (fc - FX) / (c - X)
        ac = tol * np.abs(c)
        conv = (
            ~(pos | neg)  # exact zero (or NaN: give up)
            | (np.abs(c - X) <= ac)
            | (np.abs(fc) <= ac * np.abs(slope) + tol * noise)
            | (tol * np.maximum(np.abs(A), np.abs(B)) >= B - A)
        )
        if full:
            a, b, fa, fb, side = A, B, FA, FB, S
            xp, fxp, x, fx = X, FX, c, fc
            e1, e2 = E1, E2
        else:
            a[act], b[act], fa[act], fb[act], side[act] = A, B, FA, FB, S
            xp[act], fxp[act], x[act], fx[act] = X, FX, c, fc
            e1[act], e2[act] = E1, E2
        act = act[~conv]
    if act.size:
        raise RuntimeError(
            f"bracketed root solve did not converge in {max_iter} iterations for "
            f"{act.size} of {n_all} elements (largest remaining bracket "
            f"{np.max(b[act] - a[act]):.3g})"
        )
    return x.reshape(shape)


def _parabolic_max(
    fun: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    a: NDArray[np.float64],
    m: NDArray[np.float64],
    b: NDArray[np.float64],
    fa: NDArray[np.float64],
    fm: NDArray[np.float64],
    fb: NDArray[np.float64],
    n_iter: int = 10,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Safeguarded successive parabolic interpolation for a bracketed maximum.

    Requires a < m < b and fm ≥ fa, fb elementwise.  The parabola vertex
    through the bracketing triple is used when strictly inside the bracket,
    a golden step into the larger half otherwise; the triple always brackets
    the maximum.  Returns the best abscissa and value.
    """
    a, m, b = (np.array(v, dtype=np.float64) for v in (a, m, b))
    fa, fm, fb = (np.array(v, dtype=np.float64) for v in (fa, fm, fb))
    cg = 1.0 - _GOLDEN
    for _ in range(n_iter):
        with np.errstate(divide="ignore", invalid="ignore"):
            p = (m - a) ** 2 * (fm - fb) - (m - b) ** 2 * (fm - fa)
            q = (m - a) * (fm - fb) - (m - b) * (fm - fa)
            v = m - 0.5 * p / q
        width = b - a
        gold = np.where(m - a > b - m, m - cg * (m - a), m + cg * (b - m))
        v = np.where((v > a) & (v < b) & (np.abs(v - m) > 1e-3 * _EPS * width), v, gold)
        fv = fun(v)
        up = fv >= fm
        left = v < m
        a2 = np.where(up, np.where(left, a, m), np.where(left, v, a))
        fa2 = np.where(up, np.where(left, fa, fm), np.where(left, fv, fa))
        b2 = np.where(up, np.where(left, m, b), np.where(left, b, v))
        fb2 = np.where(up, np.where(left, fm, fb), np.where(left, fb, fv))
        m = np.where(up, v, m)
        fm = np.where(up, fv, fm)
        a, fa, b, fb = a2, fa2, b2, fb2
    return m, fm


def _golden_max(
    fun: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    n_iter: int = _GOLDEN_ITER,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Elementwise golden-section maximisation on [a, b].

    Returns the best abscissa and value seen.
    """
    a = np.array(a, dtype=np.float64)
    b = np.array(b, dtype=np.float64)
    c = b - _GOLDEN * (b - a)
    d = a + _GOLDEN * (b - a)
    fc = fun(c)
    fd = fun(d)
    for _ in range(n_iter):
        left = fc >= fd
        a2 = np.where(left, a, c)
        b2 = np.where(left, d, b)
        xn = np.where(left, b2 - _GOLDEN * (b2 - a2), a2 + _GOLDEN * (b2 - a2))
        fn = fun(xn)
        c, fc, d, fd = (
            np.where(left, xn, d),
            np.where(left, fn, fd),
            np.where(left, c, xn),
            np.where(left, fc, fn),
        )
        a, b = a2, b2
    best = np.where(fc >= fd, c, d)
    return best, np.maximum(fc, fd)


# ---------------------------------------------------------------------------
# Peak and parametric curve
# ---------------------------------------------------------------------------


def _loss_of_n(model: PowerResponseModel, n: NDArray[np.float64]) -> NDArray[np.float64]:
    """1/Q_t(n̄) (direct evaluation, used for the peak)."""
    L = model._L_fixed + np.zeros_like(n)
    if model._tls_saturable:
        L = L + model.tls_A_eff / np.sqrt(1.0 + (n / model.tls_n_sat) ** model.tls_beta)
    if model._heating:
        L = L + model.inv_Q_qp0 * model._nu(n)
    return L


def _peak_params(model: PowerResponseModel, P_g: NDArray[np.float64]) -> dict[str, NDArray]:
    """Per-power quantities at the energy peak of the response curve."""
    D = np.atleast_1d(
        np.asarray(peak_photon_number(P_g, 1.0, model.Q_c, model.f_r0), dtype=np.float64)
    )
    L_floor = model._L_floor
    A_max = D / L_floor**2
    if not model._loss_dependent:
        n_pk = A_max.copy()
    else:
        L_ceil = L_floor
        if model._tls_saturable:
            L_ceil = L_ceil + model.tls_A_eff
        if model._heating:
            L_ceil = L_ceil + model.inv_Q_qp0 * (model._nu(A_max) - 1.0)
        A_min = D / L_ceil**2

        def resid(
            lv: NDArray[np.float64], idx: NDArray[np.intp] | None
        ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
            n = np.exp(lv)
            L = _loss_of_n(model, n)
            Dv = D if idx is None else D[idx]
            return np.log(n * L * L / Dv), np.ones_like(lv)  # increasing in ln n̄

        lo = np.log(A_min)
        hi = np.log(A_max)
        # Rounding can put a degenerate bracket's residuals on the wrong side.
        f_lo = np.minimum(resid(lo, None)[0], 0.0)
        f_hi = np.maximum(resid(hi, None)[0], 0.0)
        hi = np.where(hi <= lo, lo + 1e-300, hi)
        n_pk = np.exp(_illinois(resid, lo, hi, f_lo, f_hi, max_iter=200))
    L_pk = _loss_of_n(model, n_pk)
    P: dict[str, NDArray] = {"D": D, "n_pk": n_pk, "L_pk": L_pk}
    if model._tls_saturable:
        u_pk = (n_pk / model.tls_n_sat) ** model.tls_beta
        P["u_pk"] = u_pk
        P["g_pk"] = 1.0 / np.sqrt(1.0 + u_pk)
    if model._heating:
        P["nu_pk"] = model._nu(n_pk)
    P["dx_pk"] = model.detuning_shift(n_pk)
    return P


def _full(v: float | NDArray, shape: tuple[int, ...]) -> NDArray[np.float64]:
    """``v`` as a writable array of ``shape``."""
    if np.shape(v) == shape:
        return np.asarray(v, dtype=np.float64)
    return np.broadcast_to(np.asarray(v, dtype=np.float64), shape).copy()


def _evaluate(
    model: PowerResponseModel,
    P: dict[str, NDArray],
    t: NDArray[np.float64],
    full: bool | str = False,
    noise: bool = False,
) -> (
    NDArray[np.float64]
    | tuple[NDArray[np.float64], NDArray[np.float64]]
    | dict[str, NDArray[np.float64]]
):
    """x_g on the response curve at t = tan θ̃ (n̄ = n_pk/(1 + t²)).

    ``P`` holds the per-power peak quantities broadcastable against ``t``.
    With ``noise=True`` also returns |x| + |δx| (the rounding scale of
    x_g = x − δx); with ``full=True`` returns a dict of the whole state and
    with ``full="grid"`` only x_g, ρ, ν and 1/Q_t (possibly unbroadcast).

    Notes
    -----
    κ = [L(n̄) − L(n_pk)]/sin²θ̃ (L = 1/Q_t) is formed from exact difference
    identities, so ρ = 1 − κ(L + L_pk)/L² has no cancellation near the peak:

    - TLS, u = (n̄/n_s)^β = u_pk e^(−βw), w = ln(1 + t²):
      g − g_pk = u_pk(1 − e^(−βw)) g² g_pk²/(g + g_pk), and
      (1 − e^(−βw))/sin²θ̃ = −expm1(−βw)(1 + t²)/t² → β at t = 0;
    - heating, from s = (1 − r)ν + r − 1/ν:
      ν − ν_pk = (s − s_pk) ν ν_pk/(1 + (1 − r)ν ν_pk) with
      s − s_pk = −(n_pk/n_h) sin²θ̃.

    1/Q_qp = ν/Q_qp0 and δx_qp = (β_qp/2)(ν − 1)/Q_qp0 are
    :func:`~mkidtools.models.quasiparticle.qp_inverse_q` and
    :func:`~mkidtools.models.quasiparticle.qp_detuning` written in
    terms of one shared ν (unit-tested against them).
    """
    t2 = t * t
    c2 = 1.0 / (1.0 + t2)
    n_pk = P["n_pk"]
    n = n_pk * c2
    L = model._L_fixed
    kappa = None
    inv_tls = None
    z_tls = None
    nu = None
    if model._tls_saturable:
        beta = float(model.tls_beta)
        w = np.log1p(t2)
        em = np.expm1(-beta * w)
        u_pk = P["u_pk"]
        g_pk = P["g_pk"]
        u = u_pk * (1.0 + em)
        g = 1.0 / np.sqrt(1.0 + u)
        s2 = t2 * c2
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(t2 > 0.0, -em / s2, beta)
        inv_tls = model.tls_A_eff * g
        kappa = model.tls_A_eff * u_pk * ratio * (g * g) * (g_pk * g_pk) / (g + g_pk)
        L = L + inv_tls
        if full:
            z_tls = u / (1.0 + u)
    if model._heating:
        nu = model._nu(n)
        nn = nu * P["nu_pk"]
        if model._direct:
            # ν − ν_pk = (Δs ν_pk + Δs_d) ν / (1 + s_d + (1 − r) ν ν_pk), with
            # Δs = −(n_pk/n_h) sin²θ̃ and Δs_d = −(n_pk/n_d) sin²θ̃.
            k_qp = (
                model.inv_Q_qp0
                * n_pk
                * (P["nu_pk"] / model.n_h + 1.0 / model.n_d)
                * nu
                / (1.0 + n / model.n_d + (1.0 - model.r) * nn)
            )
        else:
            k_qp = model.inv_Q_qp0 * (n_pk / model.n_h) * nn / (1.0 + (1.0 - model.r) * nn)
        kappa = -k_qp if kappa is None else kappa - k_qp
        L = L + model.inv_Q_qp0 * nu
        dx = (0.5 * model.beta_qp * model.inv_Q_qp0) * (nu - 1.0)
    else:
        dx = 0.0
    if model._ki:
        dx = dx + n / model.n_KI
    if kappa is None:
        tan_th = t
        rho = None
    else:
        rho = 1.0 - kappa * (L + P["L_pk"]) / (L * L)
        tan_th = t * np.sqrt(np.maximum(rho, 0.0))
    half_L = 0.5 * L
    x = tan_th * half_L
    x_g = x - dx
    if not full:
        if noise:
            return x_g, np.abs(x) + np.abs(dx)
        return x_g
    if full == "grid":
        return {
            "x_g": x_g,
            "rho": 1.0 if rho is None else rho,
            "nu": 1.0 if nu is None else nu,
            "L": L,
        }
    shape = np.shape(x_g)
    return {
        "x_g": x_g,
        "x": _full(x, shape),
        "n": _full(n, shape),
        "nu": _full(1.0 if nu is None else nu, shape),
        "inv_other": _full(model.inv_Q_other, shape),
        "inv_tls": _full(model.tls_A_eff if inv_tls is None else inv_tls, shape),
        "z_tls": _full(0.0 if z_tls is None else z_tls, shape),
        "inv_qp": _full(model.inv_Q_qp0 if nu is None else model.inv_Q_qp0 * nu, shape),
        "L": _full(L, shape),
        "dx": _full(dx, shape),
        "rho": _full(1.0 if rho is None else rho, shape),
    }


def _fast_margin(
    model: PowerResponseModel, st: dict[str, NDArray], x: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Frozen-ν field stability margin m (normalised dG/dU; stable if > 0).

    m = 1 − β (Q_t/Q_TLS) u/(1 + u) + 4Q_t²x² + 8Q_t² x n̄/n_KI.  The TLS
    term is (d ln A/d ln n̄)_TLS; KI enters through D dD/dU (the Duffing
    condition); quasiparticles are frozen, so ν only sets Q_t and x.
    """
    L = st["L"]
    qx = x / L
    m = 1.0 + 4.0 * qx * qx
    if model._tls_saturable:
        m = m - model.tls_beta * (st["inv_tls"] / L) * st["z_tls"]
    if model._ki:
        m = m + 8.0 * qx * st["n"] / (model.n_KI * L)
    return m


def _take(P: dict[str, NDArray], rows: NDArray[np.intp]) -> dict[str, NDArray]:
    return {k: v[rows] for k, v in P.items()}


def _col(P: dict[str, NDArray]) -> dict[str, NDArray]:
    return {k: v[:, None] for k, v in P.items()}


@dataclass
class _Piece:
    theta: NDArray[np.float64]
    x: NDArray[np.float64]
    increasing: bool
    x_min: float
    x_max: float


@dataclass
class _Curve:
    P: dict[str, NDArray]
    theta: NDArray[np.float64]
    xg: NDArray[np.float64]
    fold_theta: list[NDArray[np.float64]]
    fold_x: list[NDArray[np.float64]]
    pieces: list[list[_Piece]]


def _initial_extent(
    model: PowerResponseModel,
    P: dict[str, NDArray],
    x_lo: NDArray[np.float64] | None,
    x_hi: NDArray[np.float64] | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """|t| at the two ends of the grid.

    Far from the peak x_g ≈ t L_pk/2 − δx(n̄) (exact as |t| → ∞), which sets
    the extent needed to cover the data.  A floor keeps the grid beyond the
    tail fold: with δx ≤ c_max n̄ the far-tail curve is Swenson-like with
    a_eff = c_max D/L(0)³, whose fold sits at |t| ≈ (4 c_max D)^(1/3)/L_pk.
    """
    L_pk = P["L_pk"]
    c_max = 0.0
    if model._ki:
        c_max += 1.0 / model.n_KI
    if model._heating:
        c_max += 0.5 * abs(model.beta_qp) * model.inv_Q_qp0 / ((1.0 - model.r) * model.n_h)
        if model._direct:
            # dν/dn̄ ≤ 1/((1 − r) n_h) + 1/(2√(1 − r) n_d)  (D ≥ 2√(1 − r))
            c_max += (
                0.5
                * abs(model.beta_qp)
                * model.inv_Q_qp0
                / (2.0 * np.sqrt(1.0 - model.r) * model.n_d)
            )
    t_fold = (4.0 * c_max * P["D"]) ** (1.0 / 3.0) / L_pk
    t_min = 3.0 * np.maximum(t_fold, 2.0)
    t_lo = t_min.copy()
    t_hi = t_min.copy()
    if x_lo is not None:
        dx_pk = P["dx_pk"]
        need_hi = 2.5 * np.maximum(x_hi + np.maximum(dx_pk, 0.0), 0.0) / L_pk
        need_lo = 2.5 * np.maximum(-x_lo + np.minimum(dx_pk, 0.0), 0.0) / L_pk
        t_hi = np.maximum(t_hi, need_hi)
        t_lo = np.maximum(t_lo, need_lo)
    return t_lo, t_hi


def _redistribute(
    theta: NDArray[np.float64], st: dict[str, NDArray], n_out: int
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Equidistribute grid nodes against the per-cell change of ν and 1/Q_t.

    Rows whose cells all change ln ν and ln(1/Q_t) by less than
    ``_CELL_CHANGE`` keep a uniform grid.  Others get node density
    ∝ 1 + change/_CELL_CHANGE (monotone quantities, so a narrow feature
    shows up as a large increment across its cell however narrow it is).
    """
    shape = theta.shape
    dl = np.abs(np.diff(np.log(np.broadcast_to(st["nu"], shape)), axis=1)) + np.abs(
        np.diff(np.log(np.broadcast_to(st["L"], shape)), axis=1)
    )
    w = 1.0 + dl / _CELL_CHANGE
    redo = np.max(dl, axis=1) > _CELL_CHANGE
    if not redo.any():
        return theta, redo
    cdf = np.concatenate([np.zeros((theta.shape[0], 1)), np.cumsum(w, axis=1)], axis=1)
    cdf /= cdf[:, -1:]
    q = np.linspace(0.0, 1.0, n_out)
    new = np.empty((theta.shape[0], n_out))
    for i in range(theta.shape[0]):
        if redo[i]:
            new[i] = np.interp(q, cdf[i], theta[i])
        else:
            new[i] = theta[i, 0] + (theta[i, -1] - theta[i, 0]) * q
    new[:, 0] = theta[:, 0]
    new[:, -1] = theta[:, -1]
    return new, redo


def _detect_folds(
    model: PowerResponseModel,
    P: dict[str, NDArray],
    theta: NDArray[np.float64],
    xg: NDArray[np.float64],
) -> tuple[list[NDArray], list[NDArray], NDArray[np.bool_]]:
    """Locate and refine the folds (extrema of x_g in θ̃) of every row.

    Returns per-row fold θ̃ and x_g (sorted by θ̃) and a validity flag
    (folds alternate max/min starting with a maximum).
    """
    n_rows, n_pts = xg.shape
    d = np.diff(xg, axis=1)
    inc = d > 0.0

    rows_l: list[NDArray] = []
    th_l: list[NDArray] = []
    x_l: list[NDArray] = []
    kind_l: list[NDArray] = []

    # (i) discrete extrema: slope sign changes between adjacent cells.  The
    # middle node is the largest of the triple (times kind), so parabolic
    # interpolation starts from a valid bracket at no extra cost.
    rows, js = np.nonzero(inc[:, :-1] != inc[:, 1:])
    if rows.size:
        k = js + 1
        kind = np.where(inc[rows, js], 1.0, -1.0)
        Pr = _take(P, rows)

        def objective(th: NDArray[np.float64]) -> NDArray[np.float64]:
            return kind * _evaluate(model, Pr, np.tan(th))

        th_b, v_b = _parabolic_max(
            objective,
            theta[rows, k - 1],
            theta[rows, k],
            theta[rows, k + 1],
            kind * xg[rows, k - 1],
            kind * xg[rows, k],
            kind * xg[rows, k + 1],
        )
        rows_l.append(rows)
        th_l.append(th_b)
        x_l.append(kind * v_b)
        kind_l.append(kind)

    # (ii) fold pairs hidden inside a cell: local minima of the slope
    # magnitude whose parabolic extrapolation (corrected for cell averaging)
    # is near zero.  Slopes are per unit θ̃ (the grid may be non-uniform).
    if n_pts >= 5:
        h_cell = np.diff(theta, axis=1)
        ad = np.abs(d) / h_cell
        dm, d0, dp = ad[:, :-2], ad[:, 1:-1], ad[:, 2:]
        same = (inc[:, :-2] == inc[:, 1:-1]) & (inc[:, 1:-1] == inc[:, 2:])
        curv = dp - 2.0 * d0 + dm
        with np.errstate(divide="ignore", invalid="ignore"):
            vertex = d0 - (dp - dm) ** 2 / (8.0 * curv) - curv / 24.0
        cand = same & (d0 <= dm) & (d0 <= dp) & (vertex < 0.5 * d0)
        rows2, j2 = np.nonzero(cand)
        if rows2.size:
            cell = j2 + 1
            lo = theta[rows2, cell - 1]
            hi = theta[rows2, cell + 2]
            sigma = np.where(inc[rows2, cell], 1.0, -1.0)
            Pr2 = _take(P, rows2)
            h = 1e-3 * h_cell[rows2, cell]

            def neg_slope(th: NDArray[np.float64]) -> NDArray[np.float64]:
                xp = _evaluate(model, Pr2, np.tan(th + h))
                xmn = _evaluate(model, Pr2, np.tan(th - h))
                return -sigma * (xp - xmn) / (2.0 * h)

            th_min, v = _golden_max(neg_slope, lo, hi, 2 * _GOLDEN_ITER)
            pair = v > 0.0  # minimum of sigma*slope is negative
            if pair.any():
                r = np.concatenate([rows2[pair], rows2[pair]])
                kk = np.concatenate([sigma[pair], -sigma[pair]])
                aa = np.concatenate([lo[pair], th_min[pair]])
                bb = np.concatenate([th_min[pair], hi[pair]])
                Pr3 = _take(P, r)

                def obj3(th: NDArray[np.float64]) -> NDArray[np.float64]:
                    return kk * _evaluate(model, Pr3, np.tan(th))

                th_b, v_b = _golden_max(obj3, aa, bb, 2 * _GOLDEN_ITER)
                rows_l.append(r)
                th_l.append(th_b)
                x_l.append(kk * v_b)
                kind_l.append(kk)

    fold_theta: list[NDArray] = [np.empty(0) for _ in range(n_rows)]
    fold_x: list[NDArray] = [np.empty(0) for _ in range(n_rows)]
    valid = np.ones(n_rows, dtype=bool)
    if not rows_l:
        return fold_theta, fold_x, valid

    rows = np.concatenate(rows_l)
    th_best = np.concatenate(th_l)
    x_f = np.concatenate(x_l)
    kind = np.concatenate(kind_l)
    for i in np.unique(rows):
        m = rows == i
        order = np.argsort(th_best[m])
        th_i = th_best[m][order]
        x_i = x_f[m][order]
        k_i = kind[m][order]
        expected = np.where(np.arange(k_i.size) % 2 == 0, 1.0, -1.0)
        valid[i] = (k_i.size % 2 == 0) and bool(np.all(k_i == expected))
        valid[i] &= bool(np.all(np.diff(th_i) > 0.0))
        fold_theta[i] = th_i
        fold_x[i] = x_i
    return fold_theta, fold_x, valid


def _make_pieces(
    theta_row: NDArray[np.float64],
    x_row: NDArray[np.float64],
    fth: NDArray[np.float64],
    fx: NDArray[np.float64],
) -> list[_Piece]:
    """Split one row of the curve at its folds into monotone pieces."""
    if fth.size == 0:
        return [_Piece(theta_row, x_row, True, float(x_row[0]), float(x_row[-1]))]
    bounds = np.concatenate([[theta_row[0]], fth, [theta_row[-1]]])
    bx = np.concatenate([[x_row[0]], fx, [x_row[-1]]])
    k_in = np.searchsorted(theta_row, bounds, side="right")
    k_out = np.searchsorted(theta_row, bounds, side="left")
    pieces = []
    for j in range(bounds.size - 1):
        k0, k1 = int(k_in[j]), int(k_out[j + 1])
        th = np.concatenate([bounds[j : j + 1], theta_row[k0:k1], bounds[j + 1 : j + 2]])
        xs = np.concatenate([bx[j : j + 1], x_row[k0:k1], bx[j + 1 : j + 2]])
        increasing = j % 2 == 0
        # Enforce monotonicity against last-ulp noise next to a fold.
        xs = np.maximum.accumulate(xs) if increasing else np.minimum.accumulate(xs)
        pieces.append(
            _Piece(th, xs, increasing, float(min(xs[0], xs[-1])), float(max(xs[0], xs[-1])))
        )
    return pieces


def _build_curve(
    model: PowerResponseModel,
    P: dict[str, NDArray],
    x_lo: NDArray[np.float64] | None,
    x_hi: NDArray[np.float64] | None,
    n_grid: int,
) -> _Curve:
    """Sample, validate and split the response curve of every power."""
    if n_grid < 17:
        raise ValueError(f"n_grid must be >= 17, got {n_grid}")
    t_lo, t_hi = _initial_extent(model, P, x_lo, x_hi)
    Pc = _col(P)
    n_rows = t_lo.size
    n_pts = n_grid
    for attempt in range(_MAX_BUILD_ATTEMPTS):
        th0 = -np.arctan(t_lo)
        th1 = np.arctan(t_hi)
        theta = th0[:, None] + (th1 - th0)[:, None] * np.linspace(0.0, 1.0, n_pts)
        st = _evaluate(model, Pc, np.tan(theta), full="grid")
        xg, rho = st["x_g"], np.broadcast_to(st["rho"], theta.shape)
        if model._loss_dependent:
            theta, redo = _redistribute(theta, st, n_pts)
            if redo.any():
                rr = np.flatnonzero(redo)
                sub = _evaluate(model, _col(_take(P, rr)), np.tan(theta[rr]), full="grid")
                xg = xg.copy()
                rho = rho.copy()
                xg[rr] = sub["x_g"]
                rho[rr] = sub["rho"]
        if np.any(rho <= 0.0):
            raise RuntimeError(
                "response-curve monotonicity violated (rho <= 0): the energy peak "
                "is not unique for this model"
            )
        ok_lo = (xg[:, 1] > xg[:, 0]) & (xg[:, 2] > xg[:, 1])
        ok_hi = (xg[:, -1] > xg[:, -2]) & (xg[:, -2] > xg[:, -3])
        if x_lo is not None:
            ok_lo &= xg[:, 0] <= x_lo
            ok_hi &= xg[:, -1] >= x_hi
        fth, fx, valid = _detect_folds(model, P, theta, xg)
        if ok_lo.all() and ok_hi.all() and valid.all():
            break
        t_lo = np.where(~ok_lo | ~valid, 4.0 * t_lo, t_lo)
        t_hi = np.where(~ok_hi | ~valid, 4.0 * t_hi, t_hi)
        if attempt >= 2 and not valid.all():
            n_pts = 2 * n_pts - 1
    else:
        raise RuntimeError(
            "could not bracket the response curve (coverage or fold structure "
            f"failed after {_MAX_BUILD_ATTEMPTS} attempts)"
        )
    pieces = [_make_pieces(theta[i], xg[i], fth[i], fx[i]) for i in range(n_rows)]
    return _Curve(P, theta, xg, fth, fx, pieces)


# ---------------------------------------------------------------------------
# Branch continuation
# ---------------------------------------------------------------------------


def _interp_theta(pc: _Piece, x: float) -> float:
    if pc.increasing:
        return float(np.interp(x, pc.x, pc.theta))
    return float(np.interp(x, pc.x[::-1], pc.theta[::-1]))


def _fast_ok_factory(
    model: PowerResponseModel, P_row: dict[str, NDArray]
) -> Callable[[list[float]], NDArray[np.bool_]]:
    """Fast-field stability at curve points given by θ̃ (for one power)."""

    def fast_ok(thetas: list[float]) -> NDArray[np.bool_]:
        th = np.asarray(thetas, dtype=np.float64)
        st = _evaluate(model, P_row, np.tan(th), full=True)
        return _fast_margin(model, st, st["x"]) > 0.0

    return fast_ok


def _continuation(
    pieces: list[_Piece],
    x_start: float,
    x_end: float,
    forward: bool,
    n_pk: float,
    fast_ok: Callable[[list[float]], NDArray[np.bool_]],
) -> tuple[list[int], list[float]]:
    """Active stable pieces along one sweep and the x_g of the jumps."""
    cands = [
        (n_pk * np.cos(th) ** 2, j, th)
        for j in range(0, len(pieces), 2)
        if pieces[j].x_min <= x_start <= pieces[j].x_max
        for th in [_interp_theta(pieces[j], x_start)]
    ]
    if not cands:
        raise RuntimeError("no stable root at the start of the sweep")
    cands.sort()  # lowest n̄ first
    if len(cands) > 1:
        ok = fast_ok([c[2] for c in cands])
        cands = [c for c, o in zip(cands, ok, strict=True) if o] or cands
    j = cands[0][1]
    path, jumps = [j], []
    for _ in range(len(pieces)):
        if forward:
            if j == len(pieces) - 1 or pieces[j].x[-1] >= x_end:
                break
            X, th_f, adjacent = pieces[j].x[-1], pieces[j].theta[-1], (j, j + 1)
        else:
            if j == 0 or pieces[j].x[0] <= x_end:
                break
            X, th_f, adjacent = pieces[j].x[0], pieces[j].theta[0], (j - 1, j)
        n_f = n_pk * np.cos(th_f) ** 2
        roots = []
        for p, pc in enumerate(pieces):
            if p in adjacent or not (pc.x_min < X < pc.x_max):
                continue
            th = _interp_theta(pc, X)
            roots.append((n_pk * np.cos(th) ** 2, p, th))
        k = sum(1 for r in roots if r[0] < n_f)
        # Relaxation direction: up if the parity of roots below is even.
        ahead = (
            sorted(r for r in roots if r[0] > n_f)
            if k % 2 == 0
            else sorted((r for r in roots if r[0] < n_f), reverse=True)
        )
        ahead = [r for r in ahead if r[1] % 2 == 0]  # stable pieces only
        if not ahead:
            raise RuntimeError("branch continuation failed to find a stable root past a fold")
        target = ahead[0]
        if len(ahead) > 1:
            ok = fast_ok([r[2] for r in ahead])
            target = next((r for r, o in zip(ahead, ok, strict=True) if o), ahead[0])
        j = target[1]
        path.append(j)
        jumps.append(float(X))
    return path, jumps


def _segments(x: NDArray[np.float64], jumps: list[float], forward: bool) -> NDArray[np.intp]:
    """Index into the continuation path for each data point."""
    J = np.asarray(jumps, dtype=np.float64)
    if forward:
        return np.searchsorted(J, x, side="left")
    return np.searchsorted(-J, -x, side="left")


def _bracket(
    pc: _Piece, x: NDArray[np.float64]
) -> tuple[NDArray, NDArray, NDArray, NDArray, NDArray]:
    """Grid cell of a monotone piece containing each x.

    Returns (θ_lo, θ_hi, r_lo, r_hi, θ_guess) with residuals oriented
    r_lo ≤ 0 ≤ r_hi and an inverse-quadratic-interpolation first guess.
    """
    xs = pc.x if pc.increasing else -pc.x
    xv = x if pc.increasing else -x
    th = pc.theta
    m = xs.size
    c = np.clip(np.searchsorted(xs, xv, side="right") - 1, 0, m - 2)
    a, b = th[c], th[c + 1]
    x0, x1 = xs[c], xs[c + 1]
    r_lo, r_hi = x0 - xv, x1 - xv
    with np.errstate(divide="ignore", invalid="ignore"):
        guess = a - r_lo * (b - a) / (x1 - x0)
        if m >= 3:
            e = np.where(c >= 1, c - 1, c + 2)
            x2, t2 = xs[e], th[e]
            quad = (
                a * (xv - x1) * (xv - x2) / ((x0 - x1) * (x0 - x2))
                + b * (xv - x0) * (xv - x2) / ((x1 - x0) * (x1 - x2))
                + t2 * (xv - x0) * (xv - x1) / ((x2 - x0) * (x2 - x1))
            )
            guess = np.where((quad > a) & (quad < b), quad, guess)
    return a, b, r_lo, r_hi, guess


def _prepare(
    f: ArrayLike, model: PowerResponseModel, P_g_W: ArrayLike
) -> tuple[NDArray, NDArray, bool]:
    P_g = np.asarray(P_g_W, dtype=np.float64)
    scalar = P_g.ndim == 0
    P_g = np.atleast_1d(P_g)
    if P_g.ndim != 1 or P_g.size == 0:
        raise ValueError("P_g_W must be a scalar or a non-empty 1-D array")
    if not np.all(np.isfinite(P_g) & (P_g > 0.0)):
        raise ValueError("P_g_W must be finite and > 0")
    f = np.atleast_1d(np.asarray(f, dtype=np.float64))
    x_g = (f - model.f_r0) / model.f_r0
    if x_g.ndim == 1:
        x_g = np.broadcast_to(x_g, (P_g.size, x_g.size)).copy()
    elif x_g.ndim != 2 or x_g.shape[0] != P_g.size:
        raise ValueError("f must be 1-D or have shape (len(P_g_W), N_f)")
    if not np.all(np.isfinite(x_g)):
        raise ValueError("f must be finite")
    return x_g, P_g, scalar


def _count_roots(pieces: list[_Piece], x: NDArray[np.float64]) -> NDArray[np.int64]:
    if len(pieces) == 1:
        return np.ones(x.shape, dtype=np.int64)
    count = np.zeros(x.shape, dtype=np.int64)
    for pc in pieces:
        count += (x >= pc.x_min) & (x <= pc.x_max)
    return count


def _flat_residual(
    model: PowerResponseModel,
    P: dict[str, NDArray],
    rows: NDArray[np.intp],
    target: NDArray[np.float64],
    sign: NDArray[np.float64] | None = None,
) -> Residual:
    """Residual sign·(x_g(t) − target) over flattened points of given rows."""
    Pf = _take(P, rows)

    def resid(
        t: NDArray[np.float64], idx: NDArray[np.intp] | None
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        if idx is None:
            xg, ns = _evaluate(model, Pf, t, noise=True)
            r = xg - target
            return (r if sign is None else sign * r), ns
        xg, ns = _evaluate(model, _take(Pf, idx), t, noise=True)
        r = xg - target[idx]
        return (r if sign is None else sign[idx] * r), ns

    return resid


# ---------------------------------------------------------------------------
# Public solvers
# ---------------------------------------------------------------------------


def solve_self_consistent(
    f: ArrayLike,
    model: PowerResponseModel,
    P_g_W: ArrayLike,
    forward_sweep: bool = True,
    *,
    n_grid: int = 2049,
) -> SelfConsistentSolution:
    """Self-consistent resonator state along a frequency sweep.

    Parameters
    ----------
    f : array_like
        Drive frequencies [Hz], shape (N_f,) shared by all powers or
        (N_P, N_f).  Any order: branches are selected from the x_g values
        and ``forward_sweep``, not from the array order.
    model : PowerResponseModel
        Loss and detuning mechanisms.
    P_g_W : float or array_like
        Incident power at the device [W] (scalar or shape (N_P,)).
    forward_sweep : bool, optional
        True (default): frequency swept upward; False: downward.  Matters
        only in bistable windows.
    n_grid : int, optional
        Number of θ̃ samples of the response curve per power (default 2049).
        Sets the fold-detection resolution only; roots are converged to
        machine precision regardless.

    Returns
    -------
    solution : SelfConsistentSolution

    Notes
    -----
    See the module docstring for the algorithm.  The chosen root at every
    point is on a piece stable under dn̄/dt ∝ F(n̄) − n̄ and continuous along
    the sweep except at folds, where the jump is to the root the relaxation
    reaches.  Check ``fast_unstable`` for combined KI + heating: such points
    have no stable steady state on the swept branch.
    """
    x_g, P_g, scalar = _prepare(f, model, P_g_W)
    P = _peak_params(model, P_g)
    curve = _build_curve(model, P, x_g.min(axis=1), x_g.max(axis=1), n_grid)

    shape = x_g.shape
    th_lo = np.empty(shape)
    th_hi = np.empty(shape)
    r_lo = np.empty(shape)
    r_hi = np.empty(shape)
    guess = np.empty(shape)
    n_roots = np.empty(shape, dtype=np.int64)
    jumps_all = []
    for i, pieces in enumerate(curve.pieces):
        xr = x_g[i]
        x_start, x_end = (xr.min(), xr.max()) if forward_sweep else (xr.max(), xr.min())
        if len(pieces) == 1:
            path, jumps = [0], []
        else:
            fast_ok = _fast_ok_factory(model, _take(P, np.array([i])))
            path, jumps = _continuation(
                pieces, x_start, x_end, forward_sweep, float(P["n_pk"][i]), fast_ok
            )
        if len(path) == 1:
            out5 = _bracket(pieces[path[0]], xr)
            th_lo[i], th_hi[i], r_lo[i], r_hi[i], guess[i] = out5
        else:
            seg = _segments(xr, jumps, forward_sweep)
            for s, j in enumerate(path):
                m = seg == s
                if m.any():
                    out5 = _bracket(pieces[j], xr[m])
                    th_lo[i, m], th_hi[i, m], r_lo[i, m], r_hi[i, m], guess[i, m] = out5
        n_roots[i] = _count_roots(pieces, xr)
        jumps_all.append(np.asarray(jumps, dtype=np.float64))

    rows = np.repeat(np.arange(shape[0]), shape[1])
    resid = _flat_residual(model, P, rows, x_g.ravel())
    t = _illinois(resid, np.tan(th_lo), np.tan(th_hi), r_lo, r_hi, x0=np.tan(guess))
    st = _evaluate(model, _col(P), t, full=True)
    inv_qi = st["inv_other"] + st["inv_tls"] + st["inv_qp"]
    x = x_g + st["dx"]
    margin = _fast_margin(model, st, x)

    def out(a: NDArray) -> NDArray:
        return a[0] if scalar else a

    folds = tuple(curve.fold_x)
    return SelfConsistentSolution(
        x_g=out(x_g),
        n_bar=out(st["n"]),
        nu=out(st["nu"]),
        inv_Qi_other=out(st["inv_other"]),
        inv_Qi_tls=out(st["inv_tls"]),
        inv_Qi_qp=out(st["inv_qp"]),
        Q_i=out(1.0 / inv_qi),
        Q_t=out(1.0 / st["L"]),
        x=out(x),
        delta_x=out(st["dx"]),
        fast_margin=out(margin),
        fast_unstable=out(margin <= 0.0),
        n_roots=out(n_roots),
        n_peak=P["n_pk"][0] if scalar else P["n_pk"],
        fold_x_g=folds[0] if scalar else folds,
        jump_x_g=jumps_all[0] if scalar else tuple(jumps_all),
        forward_sweep=bool(forward_sweep),
        f_r0=float(model.f_r0),
        P_g_W=P_g,
    )


def s21_self_consistent(
    f: ArrayLike,
    model: PowerResponseModel,
    P_g_W: ArrayLike,
    forward_sweep: bool = True,
    **kwargs: int,
) -> tuple[NDArray[np.complex128], SelfConsistentSolution]:
    """Normalised S₂₁ (no baseline) of the self-consistent state.

    Parameters
    ----------
    f : array_like
        Drive frequencies [Hz] (see :func:`solve_self_consistent`).
    model : PowerResponseModel
        Loss and detuning mechanisms (``model.x_a`` enters S₂₁ here).
    P_g_W : float or array_like
        Incident power at the device [W].
    forward_sweep : bool, optional
        Sweep direction (default True: increasing frequency).
    **kwargs
        Passed to :func:`solve_self_consistent` (``n_grid``).

    Returns
    -------
    s21 : ndarray, complex128
        :func:`mkidtools.models.s21.resonance_from_detuning` evaluated
        per point with the self-consistent x and Q_i; shape as the
        solution arrays.
    solution : SelfConsistentSolution
    """
    sol = solve_self_consistent(f, model, P_g_W, forward_sweep, **kwargs)
    s21 = resonance_from_detuning(sol.x, sol.Q_i, model.Q_c, x_a=model.x_a)
    return s21, sol


def enumerate_roots(
    f: ArrayLike,
    model: PowerResponseModel,
    P_g_W: ArrayLike,
    *,
    n_grid: int = 2049,
) -> RootEnumeration:
    """All steady states at every drive point, with stability flags.

    Parameters
    ----------
    f : array_like
        Drive frequencies [Hz], shape (N_f,) or (N_P, N_f).
    model : PowerResponseModel
        Loss and detuning mechanisms.
    P_g_W : float or array_like
        Incident power at the device [W].
    n_grid : int, optional
        Response-curve samples per power.

    Returns
    -------
    roots : RootEnumeration
        Roots sorted by n̄, each converged to machine precision on its
        monotone piece of the response curve.
    """
    x_g, P_g, scalar = _prepare(f, model, P_g_W)
    P = _peak_params(model, P_g)
    curve = _build_curve(model, P, x_g.min(axis=1), x_g.max(axis=1), n_grid)
    K = max(len(p) for p in curve.pieces)
    shape = x_g.shape + (K,)
    th_lo = np.zeros(shape)
    th_hi = np.full(shape, 0.5)
    r_lo = np.full(shape, -1.0)
    r_hi = np.full(shape, 1.0)
    guess = np.full(shape, 0.25)
    sign = np.ones(shape)
    have = np.zeros(shape, dtype=bool)
    slow = np.zeros(shape, dtype=bool)
    for i, pieces in enumerate(curve.pieces):
        xr = x_g[i]
        for j, pc in enumerate(pieces):
            m = (xr >= pc.x_min) & (xr <= pc.x_max)
            if not m.any():
                continue
            a, b, fa, fb, gs = _bracket(pc, xr[m])
            th_lo[i, m, j], th_hi[i, m, j], r_lo[i, m, j], r_hi[i, m, j] = a, b, fa, fb
            guess[i, m, j] = gs
            sign[i, m, j] = 1.0 if pc.increasing else -1.0
            have[i, m, j] = True
            slow[i, m, j] = pc.increasing
    # Solve only the slots that hold a root (padding has no bracket).
    sel = np.flatnonzero(have.ravel())
    rows = np.repeat(np.arange(shape[0]), shape[1] * shape[2])[sel]
    target = np.broadcast_to(x_g[:, :, None], shape).ravel()[sel]
    resid = _flat_residual(model, P, rows, target, sign.ravel()[sel])
    t = np.tan(guess)
    t.ravel()[sel] = _illinois(
        resid,
        np.tan(th_lo).ravel()[sel],
        np.tan(th_hi).ravel()[sel],
        r_lo.ravel()[sel],
        r_hi.ravel()[sel],
        x0=t.ravel()[sel],
    )
    st = _evaluate(model, {k: v[:, None, None] for k, v in P.items()}, t, full=True)
    x = x_g[:, :, None] + st["dx"]
    fast = _fast_margin(model, st, x) <= 0.0
    n = np.where(have, st["n"], np.nan)
    x = np.where(have, x, np.nan)
    Q_i = np.where(have, 1.0 / (st["inv_other"] + st["inv_tls"] + st["inv_qp"]), np.nan)
    order = np.argsort(np.where(have, n, np.inf), axis=-1)

    def srt(a: NDArray) -> NDArray:
        return np.take_along_axis(a, order, -1)

    n, x, Q_i = srt(n), srt(x), srt(Q_i)
    slow, fast, have = srt(slow & have), srt(fast & have), srt(have)

    def out(a: NDArray) -> NDArray:
        return a[0] if scalar else a

    return RootEnumeration(
        x_g=out(x_g),
        n_bar=out(n),
        x=out(x),
        Q_i=out(Q_i),
        slow_stable=out(slow),
        fast_unstable=out(fast),
        stable=out(slow & ~fast),
        n_roots=out(have.sum(axis=-1)),
    )


def has_folds(model: PowerResponseModel, P_g_W: ArrayLike, *, n_grid: int = 2049) -> NDArray:
    """Whether the response curve at each power has folds (is bistable somewhere).

    Parameters
    ----------
    model : PowerResponseModel
        Loss and detuning mechanisms.
    P_g_W : float or array_like
        Incident power at the device [W].
    n_grid : int, optional
        Response-curve samples per power.

    Returns
    -------
    folded : ndarray of bool
        One flag per power.

    Notes
    -----
    Fold pairs narrower than one grid cell are found by minimising the
    slope dx_g/dθ̃ inside cells where it nearly vanishes, so the onset is
    resolved to the finite-difference accuracy of that slope (~1e-10
    relative), not to the grid spacing.
    """
    P_g = np.atleast_1d(np.asarray(P_g_W, dtype=np.float64))
    P = _peak_params(model, P_g)
    curve = _build_curve(model, P, None, None, n_grid)
    return np.array([fx.size > 0 for fx in curve.fold_x])


def bifurcation_onset_power(
    model: PowerResponseModel,
    P_lo_W: float,
    P_hi_W: float,
    rtol: float = 1e-6,
    *,
    n_grid: int = 2049,
) -> float:
    """Lowest incident power at which the response curve develops folds.

    Parameters
    ----------
    model : PowerResponseModel
        Loss and detuning mechanisms.
    P_lo_W, P_hi_W : float
        Bracket [W]: no folds at P_lo_W, folds at P_hi_W.
    rtol : float, optional
        Relative tolerance on the returned power (default 1e-6).
    n_grid : int, optional
        Response-curve samples per power.

    Returns
    -------
    P_c : float
        Onset power [W] (geometric midpoint of the final bracket).

    Raises
    ------
    ValueError
        If the bracket does not straddle the onset.

    Notes
    -----
    Bisection in ln P on :func:`has_folds`.  The onset is the cusp of the
    bistability map in the (P_g, x_g) plane; KI only it is
    a = A_SAT = 4√3/9.  A fast (frozen-ν) field instability on a
    single-valued curve is not a fold and does not count.
    """
    lo, hi = float(P_lo_W), float(P_hi_W)
    if not (0.0 < lo < hi):
        raise ValueError("need 0 < P_lo_W < P_hi_W")
    if has_folds(model, lo, n_grid=n_grid)[0]:
        raise ValueError("response curve already has folds at P_lo_W")
    if not has_folds(model, hi, n_grid=n_grid)[0]:
        raise ValueError("response curve has no folds at P_hi_W")
    while hi / lo - 1.0 > rtol:
        mid = np.sqrt(lo * hi)
        if has_folds(model, mid, n_grid=n_grid)[0]:
            hi = mid
        else:
            lo = mid
    return float(np.sqrt(lo * hi))
