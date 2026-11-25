"""Small-signal Mattis–Bardeen response per quasiparticle.

Conventions (thin film, local limit, α = kinetic inductance fraction):

    x_qp          = n_qp / (2 N_0 Δ_0),
    δ(1/Q)        = α S_1 x_qp,
    δf_r / f_r    = −(α/2) S_2 x_qp,
    β             = S_2 / S_1,

with N_0 the single-spin density of states at the Fermi level
[J⁻¹ m⁻³].  Equivalently S_1 = σ_1/(σ_2 x_qp) and S_2 = −δσ_2/(σ_2 x_qp),
where σ_2 is the zero-temperature value and δσ_2 the (negative) change
caused by the quasiparticles.

Three evaluations of (S_1, S_2) are provided:

- :func:`gao_response_coefficients` — Gao et al. (2008) thermal
  expressions, valid for k_BT, ħω ≪ Δ.
- :func:`gao_response_coefficients_low_T` — their ħω ≫ k_BT limit.
- :func:`boltzmann_response_coefficients` — exact Mattis–Bardeen integrals
  (no ħω ≪ Δ approximation) for a dilute Boltzmann-shaped distribution
  f(E) = C e^{−E/k_BT}.  Use this for Hf and other low-gap films, where
  ħω/Δ ≈ 0.3 makes the Gao forms inaccurate at the 10 % level.

:func:`numeric_thermal_response_coefficients` finite-differences the full
Dynes/Mattis–Bardeen conductivity in :mod:`mkidtools.models.conductivity`
and exists to validate the other three.

References
----------
- Mattis & Bardeen, Phys. Rev. 111, 412 (1958).
- Gao et al., J. Low Temp. Phys. 151, 557 (2008) (equivalence of thermal
  and non-thermal quasiparticle response; S_1, S_2).
- J. Gao, PhD thesis, California Institute of Technology (2008), Ch. 2.
- Zmuidzinas, Annu. Rev. Condens. Matter Phys. 3, 169 (2012).
- Goldie & Withington, Supercond. Sci. Technol. 26, 015004 (2013)
  (non-equilibrium Mattis–Bardeen with a general f(E)).
"""

from __future__ import annotations

import functools
import math

import numpy as np
import scipy.integrate
import scipy.special
from numpy.typing import ArrayLike, NDArray

from mkidtools.models.conductivity import complex_conductivity_from_physical
from mkidtools.models.gap import BCS_RATIO, bcs_gap
from mkidtools.models.tls import H_PLANCK, K_B

# Internal quadrature settings for the substituted (smooth) integrands.
_EPSREL = 1e-12
_LIMIT = 400
# Upper limit of the Gaussian variable v (ε = τ v²): e^{−v²} < 1e-43 beyond.
_V_MAX = 10.0
_HALF_PI = 0.5 * math.pi

_METHODS = ("boltzmann", "gao", "gao_low_T")


# ---------------------------------------------------------------------------
# Thermal quasiparticle density
# ---------------------------------------------------------------------------


def thermal_qp_density_reduced(T: ArrayLike, Delta0: float) -> float | NDArray[np.float64]:
    """Reduced thermal quasiparticle density x_qp = n_qp/(2N_0Δ_0), low-T form.

    Parameters
    ----------
    T : array_like
        Temperature [K].  T = 0 returns 0.
    Delta0 : float
        Superconducting gap Δ_0 [J].

    Returns
    -------
    x_qp : float or ndarray
        x_qp = √(2π k_BT/Δ_0) · exp(−Δ_0/k_BT) (dimensionless).

    Notes
    -----
    Leading term of (2/Δ_0)∫ρ(E) f_FD(E) dE for k_BT ≪ Δ_0, with the Fermi
    function replaced by its Boltzmann tail and Δ(T) by Δ_0.  The
    Boltzmann-tail integral is exactly 2K_1(Δ_0/k_BT), which exceeds this
    form by a factor 1 + 3k_BT/(8Δ_0) + O((k_BT/Δ_0)²).
    """
    t = K_B * np.asarray(T, dtype=np.float64) / Delta0
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        x = np.sqrt(2.0 * np.pi * t) * np.exp(-1.0 / t)
    x = np.where(t > 0.0, x, 0.0)
    return float(x) if x.ndim == 0 else x


def thermal_qp_density(T: ArrayLike, Delta0: float, N0: float) -> float | NDArray[np.float64]:
    """Thermal quasiparticle number density, low-T form.

    Parameters
    ----------
    T : array_like
        Temperature [K].
    Delta0 : float
        Superconducting gap Δ_0 [J].
    N0 : float
        Single-spin density of states at the Fermi level [J⁻¹ m⁻³].

    Returns
    -------
    n_qp : float or ndarray
        n_qp = 2N_0Δ_0 · x_qp = 2N_0 √(2π k_BT Δ_0) exp(−Δ_0/k_BT) [m⁻³].

    Notes
    -----
    See :func:`thermal_qp_density_reduced`.
    """
    x = np.asarray(thermal_qp_density_reduced(T, Delta0), dtype=np.float64)
    n = 2.0 * N0 * Delta0 * x
    return float(n) if n.ndim == 0 else n


# ---------------------------------------------------------------------------
# Gao et al. (2008) closed forms
# ---------------------------------------------------------------------------


def gao_response_coefficients(
    T: ArrayLike, Delta0: float, f_probe: ArrayLike
) -> tuple[float | NDArray[np.float64], float | NDArray[np.float64]]:
    """Gao et al. (2008) thermal response coefficients S_1, S_2.

    Parameters
    ----------
    T : array_like
        Temperature (or effective qp temperature) [K], > 0.
    Delta0 : float
        Superconducting gap Δ_0 [J].
    f_probe : array_like
        Probe frequency [Hz].

    Returns
    -------
    S1, S2 : float or ndarray
        S_1 = (2/π) √(2Δ_0/(πk_BT)) sinh ξ K_0(ξ),
        S_2 = 1 + √(2Δ_0/(πk_BT)) e^{−ξ} I_0(ξ),   ξ = hf/(2k_BT).

    Notes
    -----
    Valid for k_BT ≪ Δ_0 and hf ≪ Δ_0.  The "1" in S_2 is the gap
    suppression δΔ/Δ = −x_qp; the second term is the occupation (blocking)
    of states near the gap edge.  Evaluated with exponentially scaled Bessel
    functions, sinh ξ K_0(ξ) = ½(1 − e^{−2ξ}) k0e(ξ) and e^{−ξ}I_0(ξ) =
    i0e(ξ), so ξ up to ~1e3 (and beyond) is stable.
    """
    T = np.asarray(T, dtype=np.float64)
    if np.any(T <= 0.0):
        raise ValueError("T must be > 0")
    kT = K_B * T
    xi = H_PLANCK * np.asarray(f_probe, dtype=np.float64) / (2.0 * kT)
    amp = np.sqrt(2.0 * Delta0 / (np.pi * kT))
    S1 = (2.0 / np.pi) * amp * 0.5 * (-np.expm1(-2.0 * xi)) * scipy.special.k0e(xi)
    S2 = 1.0 + amp * scipy.special.i0e(xi)
    if np.ndim(S1) == 0:
        return float(S1), float(S2)
    return S1, S2


def gao_response_coefficients_low_T(
    Delta0: float, f_probe: ArrayLike
) -> tuple[float | NDArray[np.float64], float | NDArray[np.float64]]:
    """Low-temperature (hf ≫ k_BT) limit of the Gao coefficients.

    Parameters
    ----------
    Delta0 : float
        Superconducting gap Δ_0 [J].
    f_probe : array_like
        Probe frequency [Hz].

    Returns
    -------
    S1, S2 : float or ndarray
        S_1 = (2/π)√(Δ_0/(2hf)),  S_2 = 1 + (1/π)√(2Δ_0/hf).

    Notes
    -----
    From sinh ξ K_0(ξ) → ½√(π/(2ξ)) and e^{−ξ}I_0(ξ) → 1/√(2πξ) as
    ξ = hf/(2k_BT) → ∞; the temperature drops out.  Here hf = ħω.
    """
    hf = H_PLANCK * np.asarray(f_probe, dtype=np.float64)
    S1 = (2.0 / np.pi) * np.sqrt(Delta0 / (2.0 * hf))
    S2 = 1.0 + (1.0 / np.pi) * np.sqrt(2.0 * Delta0 / hf)
    if np.ndim(S1) == 0:
        return float(S1), float(S2)
    return S1, S2


# ---------------------------------------------------------------------------
# Exact Mattis-Bardeen integrals for a Boltzmann-shaped distribution
# ---------------------------------------------------------------------------
#
# Reduced units: Δ = 1, τ = k_BT/Δ, w = ħω/Δ, and energies measured from the
# gap edge, ε = E/Δ − 1 (σ₁, x_qp, δΔ) or ε = (E + ħω)/Δ − 1 (δσ₂).  The
# distribution is written f = C·exp(−ε/τ) with C = e^{−Δ/k_BT}; every
# quantity is linear in C, so C cancels in S₁ and S₂ and is never formed.


def _h1(eps: float, w: float) -> float:
    """σ₁ coherence kernel with the 1/√ε edge singularity removed.

    g_1(E) dE = h_1(ε) ε^{−1/2} dε with E = Δ(1 + ε).
    """
    e1 = 1.0 + eps
    num = e1 * (e1 + w) + 1.0  # E² + Δ² + ħωE with E(E + ħω) factored
    return num / (math.sqrt(eps + 2.0) * math.sqrt((eps + w) * (eps + w + 2.0)))


def _h2(eps: float, w: float) -> float:
    """σ₂ coherence kernel with both edge singularities removed.

    g_2(E) dE = h_2(ε) [ε(w − ε)]^{−1/2} dε with E + ħω = Δ(1 + ε),
    ε ∈ [0, w].
    """
    e = 1.0 - w + eps  # E/Δ
    num = e * (1.0 + eps) + 1.0
    return num / (math.sqrt(eps + 2.0) * math.sqrt(2.0 - w + eps))


def _dh2_dw(s: float, w: float) -> float:
    """∂/∂w of h_2(w·s, w) at fixed s = sin²θ (for dσ₂⁽⁰⁾/dΔ)."""
    eps = w * s
    a2 = eps + 2.0
    b2 = 2.0 - w + eps
    num = (1.0 - w + eps) * (1.0 + eps) + 1.0
    dnum = (s - 1.0) * (1.0 + eps) + (1.0 - w + eps) * s
    h = num / math.sqrt(a2 * b2)
    return dnum / math.sqrt(a2 * b2) - h * (0.5 * s / a2 + 0.5 * (s - 1.0) / b2)


def _quad(
    func, a: float, b: float, points: list[float] | None = None, epsabs: float = 0.0
) -> float:
    """quad with the module's tight tolerances (relative unless epsabs > 0)."""
    pts = [p for p in (points or []) if a < p < b]
    val, _ = scipy.integrate.quad(
        func, a, b, points=pts or None, epsabs=epsabs, epsrel=_EPSREL, limit=_LIMIT
    )
    return float(val)


@functools.lru_cache(maxsize=1024)
def _sigma2_zero_T(w: float) -> tuple[float, float]:
    """T = 0 reactive conductivity and its logarithmic gap derivative.

    Returns
    -------
    phi : float
        Φ(w) = σ₂⁽⁰⁾/σ_N = (1/w)∫_{1−w}^{1} g_2 de = (2/w)∫_0^{π/2} h_2(w sin²θ) dθ.
    dphi_dlnDelta : float
        Δ ∂Φ/∂Δ at fixed ħω = −w Φ'(w).  ≈ Φ ≈ π/w for w ≪ 1.
    """
    J = _quad(lambda th: _h2(w * math.sin(th) ** 2, w), 0.0, _HALF_PI)
    # J' is O(w) and nearly cancels for w ≪ 1: control it absolutely, on the
    # scale of J ≈ π/2 that it is subtracted from.
    Jp = _quad(lambda th: _dh2_dw(math.sin(th) ** 2, w), 0.0, _HALF_PI, epsabs=1e-14)
    phi = 2.0 * J / w
    return phi, phi - 2.0 * Jp


def _sigma1_reduced(tau: float, w: float) -> float:
    """σ₁/σ_N per unit C for f = C e^{−ε/τ}.

    σ₁/σ_N = (2/w)(1 − e^{−w/τ}) ∫_0^∞ e^{−ε/τ} h_1(ε) ε^{−1/2} dε, and with
    ε = τv² the integral is 2√τ ∫_0^∞ e^{−v²} h_1(τv²) dv (smooth).
    """
    v_feature = math.sqrt(w / tau)  # h_1 varies on ε ~ w
    integral = _quad(
        lambda v: math.exp(-v * v) * _h1(tau * v * v, w), 0.0, _V_MAX, points=[v_feature]
    )
    return (2.0 / w) * (-math.expm1(-w / tau)) * 2.0 * math.sqrt(tau) * integral


def _dsigma2_occ_reduced(tau: float, w: float) -> float:
    """Occupation part of δσ₂/σ_N per unit C for f = C e^{−ε/τ}.

    δσ₂/σ_N = −(2/w) ∫_0^w e^{−ε/τ} h_2(ε) [ε(w − ε)]^{−1/2} dε, and with
    ε = w sin²θ this is −(4/w) ∫_0^{π/2} e^{−w sin²θ/τ} h_2(w sin²θ) dθ.
    """
    width = math.sqrt(tau / w)  # Gaussian width in θ near θ = 0
    integral = _quad(
        lambda th: math.exp(-w * math.sin(th) ** 2 / tau) * _h2(w * math.sin(th) ** 2, w),
        0.0,
        _HALF_PI,
        points=[width, 3.0 * width, 8.0 * width],
    )
    return -(4.0 / w) * integral


def _boltzmann_moments(tau: float, w: float) -> dict[str, float]:
    """All Boltzmann-distribution MB quantities per unit C (reduced units).

    Returns a dict with keys ``sigma1`` (σ₁/σ_N), ``dsigma2_occ``,
    ``dsigma2_gap`` (δσ₂/σ_N parts), ``ddelta`` (δΔ/Δ), ``x_qp``,
    ``phi`` (σ₂⁽⁰⁾/σ_N) and ``dphi_dlnDelta``.  All but ``phi`` and
    ``dphi_dlnDelta`` are per unit C = e^{−Δ/k_BT}.
    """
    phi, dphi = _sigma2_zero_T(w)
    y = 1.0 / tau
    ddelta = -2.0 * float(scipy.special.k0e(y))  # δΔ/Δ = −2∫f/√(E²−Δ²) dE
    x_qp = 2.0 * float(scipy.special.k1e(y))  # (2/Δ)∫ρ f dE
    occ = _dsigma2_occ_reduced(tau, w)
    return {
        "sigma1": _sigma1_reduced(tau, w),
        "dsigma2_occ": occ,
        "dsigma2_gap": dphi * ddelta,
        "ddelta": ddelta,
        "x_qp": x_qp,
        "phi": phi,
        "dphi_dlnDelta": dphi,
    }


def _boltzmann_scalar(tau: float, w: float) -> tuple[float, float]:
    """(S1, S2) for scalar reduced τ, w."""
    if not tau > 0.0:
        raise ValueError(f"k_BT/Δ must be > 0, got {tau}")
    if not 0.0 < w < 2.0:
        raise ValueError(f"hf/Δ must lie in (0, 2), got {w}")
    m = _boltzmann_moments(tau, w)
    norm = m["phi"] * m["x_qp"]
    S1 = m["sigma1"] / norm
    S2 = -(m["dsigma2_occ"] + m["dsigma2_gap"]) / norm
    return S1, S2


def boltzmann_response_coefficients(
    T: ArrayLike, Delta: float, f_probe: ArrayLike
) -> tuple[float | NDArray[np.float64], float | NDArray[np.float64]]:
    """Exact Mattis–Bardeen S_1, S_2 for a dilute Boltzmann-shaped distribution.

    Parameters
    ----------
    T : array_like
        Distribution temperature [K], > 0: the bath temperature for a
        chemical-potential (μ*) distribution, or the effective temperature
        T* of a hot thermal distribution.
    Delta : float
        Superconducting gap Δ [J].
    f_probe : array_like
        Probe frequency [Hz], with hf < 2Δ.

    Returns
    -------
    S1, S2 : float or ndarray
        Response coefficients, broadcast over T and f_probe.

    Raises
    ------
    ValueError
        If T ≤ 0 or hf/Δ ∉ (0, 2).

    Notes
    -----
    f(E) = C e^{−E/k_BT} with C arbitrary (C cancels), valid whenever
    f ≪ 1 so that Pauli blocking is linear in f.  For ħω < 2Δ:

    σ_1/σ_N = (2/ħω) ∫_Δ^∞ [f(E) − f(E+ħω)] g_1(E) dE,
        g_1 = (E² + Δ² + ħωE)/(√(E²−Δ²) √((E+ħω)²−Δ²));

    δσ_2/σ_N (occupation) = −(2/ħω) ∫_{Δ−ħω}^{Δ} f(E+ħω) g_2(E) dE,
        g_2 = (E² + Δ² + ħωE)/(√(Δ²−E²) √((E+ħω)²−Δ²));

    gap suppression (linearised BCS gap equation)
    δΔ = −2Δ ∫_Δ^∞ f(E)/√(E²−Δ²) dE, contributing (∂σ_2⁽⁰⁾/∂Δ) δΔ, where
    σ_2⁽⁰⁾/σ_N = (1/ħω)∫_{Δ−ħω}^{Δ} g_2 dE is the T = 0 value;

    x_qp = (2/Δ) ∫_Δ^∞ ρ(E) f(E) dE, ρ = E/√(E²−Δ²);

    S_1 = σ_1/(σ_2⁽⁰⁾ x_qp), S_2 = −(δσ_2,occ + δσ_2,gap)/(σ_2⁽⁰⁾ x_qp).

    Numerics: the factor e^{−Δ/k_BT} is removed analytically by writing
    f = e^{−(E−Δ)/k_BT} (or e^{−(E+ħω−Δ)/k_BT}), so Δ/k_BT ≳ 100 is fine.
    The inverse-square-root edge singularities are removed by substitution
    (E = Δ(1 + τv²) for σ_1; E + ħω = Δ(1 + w sin²θ) for σ_2, which removes
    both edges), leaving smooth integrands.  x_qp = 2 e^{Δ/kT} K_1(Δ/kT) and
    δΔ/Δ = −2 e^{Δ/kT} K_0(Δ/kT) are closed forms, and ∂σ_2⁽⁰⁾/∂Δ is
    differentiated analytically under the integral.  Measured relative
    error ≤ 5e-16 against 30-digit mpmath quadrature of the unsubstituted
    integrals over k_BT/Δ ∈ [1e-3, 1], ħω/Δ ∈ [1e-3, 1.9] (see tests).
    For ħω, k_BT ≪ Δ this reduces to :func:`gao_response_coefficients`;
    the leading corrections are O(ħω/Δ) and O(k_BT/Δ) (at ħω/Δ ≈ 0.33, e.g. a
    ~4 GHz resonator on a hafnium film, S_1 is 8 % above and S_2 4 % below Gao,
    β 11 % lower).
    """
    T_arr, f_arr = np.broadcast_arrays(
        np.asarray(T, dtype=np.float64), np.asarray(f_probe, dtype=np.float64)
    )
    tau = K_B * T_arr / Delta
    w = H_PLANCK * f_arr / Delta
    S1 = np.empty(tau.shape)
    S2 = np.empty(tau.shape)
    for idx in np.ndindex(tau.shape):
        S1[idx], S2[idx] = _boltzmann_scalar(float(tau[idx]), float(w[idx]))
    if S1.ndim == 0:
        return float(S1), float(S2)
    return S1, S2


# ---------------------------------------------------------------------------
# Generalised Mattis-Bardeen response for a tabulated dilute distribution
# ---------------------------------------------------------------------------
#
# f(E) is known only at nodes.  It is interpolated as piecewise-linear in
# log f (piecewise exponential in E), which is exact for any Boltzmann-shaped
# f, and extrapolated linearly in log f below the first node (down to the gap
# edge) and above the last node (only if f is still decaying there).  The
# edge singularities are removed by the same substitutions as the Boltzmann
# integrals above (ε = s², and ε = w sin²θ for σ₂), and every smooth piece
# between breakpoints is integrated by Gauss-Legendre.

_DIST_TAIL_EFOLDS = 60.0  # extrapolated tail is integrated until f drops by e^-60
_DIST_TAIL_PIECES = 30
_LOGF_FLOOR = -700.0  # log of the smallest occupation kept (f = 0 maps here)


def _loglinear_logf(
    x_nodes: NDArray[np.float64], logf_nodes: NDArray[np.float64], x: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Piecewise-linear log f at x, linearly extrapolated at both ends.

    Beyond the last node the extrapolation is used only if log f is still
    decreasing there; otherwise f is taken as zero (log f = −inf).
    """
    n = x_nodes.size
    idx = np.clip(np.searchsorted(x_nodes, x, side="right"), 1, n - 1)
    x0 = x_nodes[idx - 1]
    l0 = logf_nodes[idx - 1]
    slope = (logf_nodes[idx] - l0) / (x_nodes[idx] - x0)
    out = l0 + slope * (x - x0)
    if logf_nodes[-1] >= logf_nodes[-2]:
        out = np.where(x > x_nodes[-1], -np.inf, out)
    return out


def _gauss_legendre_pieces(
    breaks: NDArray[np.float64], n_gl: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Gauss-Legendre nodes/weights on every interval between sorted breakpoints."""
    breaks = np.unique(breaks)
    xg, wg = np.polynomial.legendre.leggauss(n_gl)
    a, b = breaks[:-1], breaks[1:]
    half = 0.5 * (b - a)
    nodes = (0.5 * (a + b))[:, None] + half[:, None] * xg[None, :]
    weights = half[:, None] * wg[None, :]
    return nodes.ravel(), weights.ravel()


def distribution_response_coefficients(
    E: ArrayLike, f: ArrayLike, Delta: float, f_probe: float, n_gl: int = 16
) -> dict[str, float]:
    """Mattis–Bardeen response of an arbitrary tabulated dilute distribution f(E).

    Parameters
    ----------
    E : array_like
        Strictly increasing quasiparticle energies [J] at which f is known,
        all ≥ Delta (at least two nodes).  For a kinetic-equation solution
        these are the energy-bin centres.
    f : array_like
        Occupation f(E) at the nodes (dimensionless, ≥ 0, ≪ 1).  Zeros are
        treated as a floor of e^{−700}.
    Delta : float
        Superconducting gap Δ [J] used in the density of states and the
        coherence factors.
    f_probe : float
        Probe frequency [Hz], with 0 < hf < 2Δ.
    n_gl : int, optional
        Gauss–Legendre points per smooth piece (default 16).

    Returns
    -------
    response : dict of str to float
        ``S1``, ``S2`` : response coefficients, S_1 = σ_1/(σ_2⁽⁰⁾ x_qp) and
        S_2 = −δσ_2/(σ_2⁽⁰⁾ x_qp);
        ``beta`` : S_2/S_1;
        ``sigma1`` : σ_1/σ_N;
        ``dsigma2`` : δσ_2/σ_N = ``dsigma2_occ`` + ``dsigma2_gap`` (< 0);
        ``dsigma2_occ`` : occupation (Pauli-blocking) part of δσ_2/σ_N;
        ``dsigma2_gap`` : gap-suppression part (∂σ_2⁽⁰⁾/∂Δ) δΔ / σ_N;
        ``delta_gap_shift`` : δΔ/Δ from the linearised gap equation;
        ``x_qp`` : (2/Δ)∫ρ f dE;
        ``sigma2_0`` : σ_2⁽⁰⁾/σ_N, the T = 0 reactive conductivity.

    Raises
    ------
    ValueError
        If fewer than two nodes are given, E is not increasing, a node lies
        below the gap, f is negative, or hf/Δ ∉ (0, 2).

    Notes
    -----
    The Mattis–Bardeen integrals of
    :func:`boltzmann_response_coefficients` with a general f (Goldie &
    Withington 2013, Sec. 4.1, who use Mattis & Bardeen Eqs. (3.9)–(3.10)
    with the non-equilibrium f), linear in f (dilute limit, Pauli blocking
    1 − 2f → 1 in the Cooper-pair term):

    σ_1/σ_N = (2/ħω) ∫_Δ^∞ [f(E) − f(E+ħω)] g_1(E) dE,

    δσ_2,occ/σ_N = −(2/ħω) ∫_{Δ−ħω}^{Δ} f(E+ħω) g_2(E) dE,

    δΔ/Δ = −2 ∫_Δ^∞ f(E)/√(E²−Δ²) dE, δσ_2,gap = (∂σ_2⁽⁰⁾/∂Δ) δΔ,

    x_qp = (2/Δ) ∫_Δ^∞ ρ(E) f(E) dE,

    with g_1, g_2, σ_2⁽⁰⁾ as in :func:`boltzmann_response_coefficients`.
    σ_1 may include negative (stimulated-emission) contributions where the
    distribution is locally inverted, f(E+ħω) > f(E).

    Interpolation: log f is piecewise linear between nodes, so f is exact
    for any Boltzmann-shaped distribution (and reproduces
    :func:`boltzmann_response_coefficients` to ~1e-12, see tests).  Below
    the first node, log f is extrapolated linearly from the first two nodes
    down to E = Δ — the occupation right at the gap edge, where the
    1/√(E−Δ) density of states weights it most, is therefore inferred from
    the local slope rather than held constant.  Above the last node the
    exponential tail is continued only while f decays.  With ε = E/Δ − 1 the
    substitutions ε = s² (σ_1, x_qp, δΔ) and ε = w sin²θ (σ_2, w = ħω/Δ)
    make every integrand smooth between breakpoints (the nodes and the
    nodes shifted by ħω), which are integrated with n_gl-point
    Gauss–Legendre rules.
    """
    E = np.asarray(E, dtype=np.float64).ravel()
    f = np.asarray(f, dtype=np.float64).ravel()
    if E.size < 2 or E.size != f.size:
        raise ValueError("E and f must have the same length ≥ 2")
    if np.any(np.diff(E) <= 0.0):
        raise ValueError("E must be strictly increasing")
    if E[0] < Delta:
        raise ValueError("all energy nodes must lie at or above the gap")
    if np.any(f < 0.0) or not np.all(np.isfinite(f)):
        raise ValueError("f must be finite and non-negative")
    w = H_PLANCK * float(f_probe) / Delta
    if not 0.0 < w < 2.0:
        raise ValueError(f"hf/Δ must lie in (0, 2), got {w}")

    eps_n = E / Delta - 1.0
    with np.errstate(divide="ignore"):
        logf_n = np.maximum(np.log(f), _LOGF_FLOOR)

    # Extent of the (possibly extrapolated) tail.
    tail_slope = (logf_n[-1] - logf_n[-2]) / (eps_n[-1] - eps_n[-2])
    if tail_slope < 0.0:
        eps_end = eps_n[-1] + _DIST_TAIL_EFOLDS / (-tail_slope)
        tail = np.linspace(eps_n[-1], eps_end, _DIST_TAIL_PIECES + 1)
    else:
        eps_end = eps_n[-1]
        tail = np.array([eps_end])

    def F(eps: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.exp(_loglinear_logf(eps_n, logf_n, eps))

    # --- s-integrals: ε = s², dε/√ε = 2 ds -------------------------------
    eps_breaks = np.concatenate(([0.0], eps_n[eps_n > 0.0], tail))
    s_nodes, s_wts = _gauss_legendre_pieces(np.sqrt(eps_breaks), n_gl)
    eps_s = s_nodes * s_nodes
    Fs = F(eps_s)
    root2 = np.sqrt(eps_s + 2.0)
    x_qp = 2.0 * np.sum(s_wts * Fs * 2.0 * (1.0 + eps_s) / root2)
    ddelta = -2.0 * np.sum(s_wts * Fs * 2.0 / root2)

    # σ₁ needs the breakpoints of f(ε + w) as well.
    shifted = eps_breaks - w
    s1_breaks = np.sqrt(np.concatenate((eps_breaks, shifted[shifted > 0.0])))
    s1_nodes, s1_wts = _gauss_legendre_pieces(s1_breaks, n_gl)
    e1 = s1_nodes * s1_nodes
    h1 = ((1.0 + e1) * (1.0 + e1 + w) + 1.0) / (
        np.sqrt(e1 + 2.0) * np.sqrt((e1 + w) * (e1 + w + 2.0))
    )
    sigma1 = (2.0 / w) * np.sum(s1_wts * (F(e1) - F(e1 + w)) * 2.0 * h1)

    # --- σ₂ occupation: ε = w sin²θ on [0, w] -----------------------------
    inside = eps_n[(eps_n > 0.0) & (eps_n < w)]
    th_breaks = np.concatenate(([0.0], np.arcsin(np.sqrt(inside / w)), [_HALF_PI]))
    th_nodes, th_wts = _gauss_legendre_pieces(th_breaks, n_gl)
    e2 = w * np.sin(th_nodes) ** 2
    h2 = ((1.0 - w + e2) * (1.0 + e2) + 1.0) / (np.sqrt(e2 + 2.0) * np.sqrt(2.0 - w + e2))
    dsigma2_occ = -(4.0 / w) * np.sum(th_wts * F(e2) * h2)

    phi, dphi = _sigma2_zero_T(float(w))
    dsigma2_gap = dphi * ddelta
    dsigma2 = dsigma2_occ + dsigma2_gap
    norm = phi * x_qp
    S1 = sigma1 / norm
    S2 = -dsigma2 / norm
    return {
        "S1": float(S1),
        "S2": float(S2),
        "beta": float(S2 / S1),
        "sigma1": float(sigma1),
        "dsigma2": float(dsigma2),
        "dsigma2_occ": float(dsigma2_occ),
        "dsigma2_gap": float(dsigma2_gap),
        "delta_gap_shift": float(ddelta),
        "x_qp": float(x_qp),
        "sigma2_0": float(phi),
    }


# ---------------------------------------------------------------------------
# Numerical validation against the full conductivity
# ---------------------------------------------------------------------------


def _thermal_x_qp_exact(T: float, T_c: float, bcs_ratio: float) -> float:
    """Exact thermal x_qp = (2/Δ_0)∫_Δ^∞ ρ(E) f_FD(E) dE with Δ = Δ(T).

    Uses E = Δ(1 + τ_Δ v²), τ_Δ = k_BT/Δ(T), and factors e^{−Δ/k_BT} out of
    the Fermi function: f_FD = e^{−1/τ_Δ} e^{−v²}/(1 + e^{−1/τ_Δ − v²}).
    """
    Delta0 = bcs_ratio * K_B * T_c
    d = float(bcs_gap(T, T_c, bcs_ratio))
    if d <= 0.0:
        raise ValueError(f"T = {T} K is at or above the gap closing temperature")
    tau = K_B * T / d
    y = 1.0 / tau

    def integrand(v: float) -> float:
        v2 = v * v
        eps = tau * v2
        return math.exp(-v2) / (1.0 + math.exp(-y - v2)) * (1.0 + eps) / math.sqrt(eps + 2.0)

    integral = _quad(integrand, 0.0, _V_MAX, points=[1.0])
    return (2.0 * d / Delta0) * math.exp(-y) * 2.0 * math.sqrt(tau) * integral


def numeric_thermal_response_coefficients(
    T: float,
    T_c: float,
    f_probe: float,
    bcs_ratio: float = BCS_RATIO,
    gamma_ratio: float = 1e-8,
    rel_step: float = 1e-3,
    epsabs: float = 1e-16,
    epsrel: float = 1e-10,
) -> tuple[float, float]:
    """Thermal-equilibrium S_1, S_2 by finite differences of the full σ(T).

    Validation only: six conductivity evaluations per call.

    Parameters
    ----------
    T : float
        Bath temperature [K].
    T_c : float
        Critical temperature [K].
    f_probe : float
        Probe frequency [Hz].
    bcs_ratio : float, optional
        Δ_0/(k_B T_c).
    gamma_ratio : float, optional
        Dynes Γ/Δ_0 (default 1e-8, the conductivity floor ≈ clean BCS).
    rel_step : float, optional
        Relative temperature step of the central difference.
    epsabs, epsrel : float, optional
        quad tolerances passed to
        :func:`~mkidtools.models.conductivity.complex_conductivity_from_physical`.

    Returns
    -------
    S1, S2 : float
        S_1 = (dσ_1/dT)/(σ_2 dx_qp/dT), S_2 = −(dσ_2/dT)/(σ_2 dx_qp/dT),
        with σ_2 evaluated at T.

    Notes
    -----
    Thermal equilibrium, so the derivative includes the gap suppression
    through Δ(T) from :func:`~mkidtools.models.gap.bcs_gap` and the
    change of distribution *shape* with T.  x_qp(T) is the exact thermal
    density (2/Δ_0)∫ρ f_FD dE at Δ = Δ(T), not the low-T formula.  Because
    the distribution shape changes with T, this differential thermal
    response differs from :func:`boltzmann_response_coefficients` at the
    same T by O(k_BT/Δ) (S_1 lower by 3.5 %, 5.2 %, 8.0 % at T/T_c = 0.12,
    0.15, 0.20 for hf/Δ = 0.1); it agrees with the T-derivative of the
    Boltzmann integrals to quadrature accuracy.

    Measured against the Boltzmann T-derivative at hf/Δ = 0.1: S_1 and S_2
    agree to ≤ 4e-5 at T/T_c = 0.12–0.15 and ≤ 3e-4 at 0.20.  That relies on
    the panelled quadrature in :mod:`mkidtools.models.conductivity`: with a
    single default ``quad`` call per integral, σ_2 quadrature noise (relative
    ~1e-10, uncorrelated between T ± δT, against a signal δσ_2/σ_2 ~ x_qp)
    limits S_2 to 1.5 % at T/T_c = 0.12, and quad warns at these tolerances.
    """
    Tp, Tm = T * (1.0 + rel_step), T * (1.0 - rel_step)

    def sigma(temp: float) -> tuple[float, float]:
        return complex_conductivity_from_physical(
            temp, T_c, bcs_ratio, gamma_ratio, f_probe, epsabs=epsabs, epsrel=epsrel
        )

    s1p, s2p = sigma(Tp)
    s1m, s2m = sigma(Tm)
    _, s20 = sigma(T)
    dx = _thermal_x_qp_exact(Tp, T_c, bcs_ratio) - _thermal_x_qp_exact(Tm, T_c, bcs_ratio)
    # The common 1/(2 T rel_step) of the central differences cancels.
    S1 = (s1p - s1m) / (s20 * dx)
    S2 = -(s2p - s2m) / (s20 * dx)
    return float(S1), float(S2)


# ---------------------------------------------------------------------------
# β = S2/S1
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=4096)
def _qp_response_ratio_cached(T_eff: float, Delta0: float, f_probe: float, method: str) -> float:
    if method == "boltzmann":
        S1, S2 = boltzmann_response_coefficients(T_eff, Delta0, f_probe)
    elif method == "gao":
        S1, S2 = gao_response_coefficients(T_eff, Delta0, f_probe)
    else:
        S1, S2 = gao_response_coefficients_low_T(Delta0, f_probe)
    return float(S2) / float(S1)


def qp_response_ratio(
    T_eff: float, Delta0: float, f_probe: float, method: str = "boltzmann"
) -> float:
    """Frequency-to-dissipation response ratio β = S_2/S_1.

    Parameters
    ----------
    T_eff : float
        Distribution temperature [K] (bath temperature for a μ*
        distribution, T* for a hot thermal one).  Ignored for
        ``method="gao_low_T"``.
    Delta0 : float
        Superconducting gap [J].
    f_probe : float
        Probe frequency [Hz].
    method : {"boltzmann", "gao", "gao_low_T"}, optional
        Which coefficients to use (see module docstring).  Default
        ``"boltzmann"`` (exact Mattis–Bardeen).

    Returns
    -------
    beta : float
        β = S_2/S_1, so −δf_r/f_r = (β/2) δ(1/Q_qp).

    Notes
    -----
    Scalar and memoised (``qp_response_ratio.cache_clear()`` releases the
    cache): a readout-heating fit asks for the same β at every frequency
    point of every sweep.
    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}")
    return _qp_response_ratio_cached(float(T_eff), float(Delta0), float(f_probe), method)


qp_response_ratio.cache_clear = _qp_response_ratio_cached.cache_clear  # type: ignore[attr-defined]
qp_response_ratio.cache_info = _qp_response_ratio_cached.cache_info  # type: ignore[attr-defined]
