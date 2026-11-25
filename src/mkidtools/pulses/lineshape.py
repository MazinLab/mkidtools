"""Parametric line shapes for a single photon line: unbinned maximum-likelihood fits.

Both models describe u = E / E_line (dimensionless, ≈ 1 at the line) inside a fit window
[a, b], each component normalised on the window:

* **EMG model** (:func:`emg_pdf`, :func:`fit_emg`): a truncated
  Gaussian core, a left-sided exponentially modified Gaussian tail with the same μ and σ (the
  low-energy tail of incomplete energy collection) and a linear background,
  θ = (μ, ln σ, ln λ, f_tail, f_bg, slope).
* **Two-Gaussian model** (:func:`two_gaussian_pdf`, :func:`fit_two_gaussian`): a main
  Gaussian, a low-side Gaussian (a shoulder population below the line) and a linear
  background,
  θ = (μ₁, ln σ₁, μ₂, ln σ₂, f₂, f_bg, slope).

The background is 1 + slope (u − pivot) with pivot 1 (the line).  R = 1 / FWHM of the fitted
density when u is in units of the line energy.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import optimize, special

from mkidtools.pulses.resolution import FWHM_PER_SIGMA

__all__ = [
    "EMG_WINDOW",
    "LineShapeFit",
    "curve_fwhm",
    "emg_fwhm",
    "emg_pdf",
    "fit_emg",
    "fit_two_gaussian",
    "two_gaussian_pdf",
]

#: Default fit window of the EMG model in u = E / E_line.
EMG_WINDOW: tuple[float, float] = (0.85, 1.15)
_PIVOT = 1.0
_trapezoid = getattr(np, "trapezoid", None) or np.trapz  # numpy < 2 has only trapz


@dataclass
class LineShapeFit:
    """Result of an unbinned line-shape fit.

    Attributes
    ----------
    theta : ndarray
        Best-fit parameter vector (model order, log-σ parametrisation).
    params : dict
        Named parameters with σ and λ exponentiated.
    nll : float
        Negative log-likelihood at the optimum.
    converged : bool
        A finite likelihood inside the allowed region (``fit_two_gaussian``); for
        ``fit_emg`` also the Nelder–Mead success flag of the best start.
    n : int
        Number of events in the window.
    fwhm : float
        FWHM of the fitted total density on the window (u units; R = 1/fwhm).
    stderr : ndarray or None
        Standard errors of ``theta`` from the inverse numerical Hessian of the NLL (None
        unless requested or if the Hessian is not positive definite).
    extra : dict
        Model-specific extras (e.g. ``fwhm_main`` of the two-Gaussian model).
    """

    theta: NDArray[np.float64]
    params: dict
    nll: float
    converged: bool
    n: int
    fwhm: float
    stderr: NDArray[np.float64] | None = None
    extra: dict = field(default_factory=dict)

    @property
    def R(self) -> float:
        """Resolving power 1 / FWHM (u in units of the line energy)."""
        return float(1.0 / self.fwhm)


def curve_fwhm(x: ArrayLike, y: ArrayLike) -> tuple[float, float, float]:
    """FWHM of a sampled curve: nearest half-maximum crossings around its maximum.

    Parameters
    ----------
    x, y : array_like
        Abscissa (ascending) and curve values.

    Returns
    -------
    fwhm, x_left, x_right : float
        Linearly interpolated crossings; NaN if the half maximum is not crossed on both sides.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    j = int(np.argmax(y))
    half = 0.5 * y[j]
    left = np.flatnonzero(y[:j] < half)
    right = np.flatnonzero(y[j:] < half)
    if not (left.size and right.size):
        return np.nan, np.nan, np.nan
    il = left[-1]
    ir = j + right[0]
    xl = x[il] + (half - y[il]) / (y[il + 1] - y[il]) * (x[il + 1] - x[il])
    xr = x[ir - 1] + (y[ir - 1] - half) / (y[ir - 1] - y[ir]) * (x[ir] - x[ir - 1])
    return float(xr - xl), float(xl), float(xr)


def _linear_bg_pdf(x, slope, a, b):
    return (1 + slope * (x - _PIVOT)) / (
        (b - a) + 0.5 * slope * ((b - _PIVOT) ** 2 - (a - _PIVOT) ** 2)
    )


def _num_hessian(fun, x0: NDArray, rel_step: float = 1e-4) -> NDArray:
    """Central-difference Hessian of a scalar function."""
    x0 = np.asarray(x0, dtype=np.float64)
    n = x0.size
    h = rel_step * np.maximum(np.abs(x0), 1e-2)
    H = np.empty((n, n))
    f0 = fun(x0)
    for i in range(n):
        ei = np.zeros(n)
        ei[i] = h[i]
        H[i, i] = (fun(x0 + ei) - 2 * f0 + fun(x0 - ei)) / h[i] ** 2
        for j in range(i + 1, n):
            ej = np.zeros(n)
            ej[j] = h[j]
            H[i, j] = H[j, i] = (
                fun(x0 + ei + ej) - fun(x0 + ei - ej) - fun(x0 - ei + ej) + fun(x0 - ei - ej)
            ) / (4 * h[i] * h[j])
    return H


def _stderr(fun, theta) -> NDArray | None:
    H = _num_hessian(fun, theta)
    try:
        cov = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return None
    d = np.diag(cov)
    if not np.all(np.isfinite(d) & (d > 0)):
        return None
    return np.sqrt(d)


# --------------------------------------------------------------------------- EMG model
def _tn_norm(mu, s, a, b):
    return special.ndtr((b - mu) / s) - special.ndtr((a - mu) / s)


def _emg_left_pdf(x, mu, s, lam):
    """pdf of X = μ − Exp(λ) + N(0, s²), in the overflow-safe erfcx form."""
    z = (x - mu + lam * s * s) / (np.sqrt(2) * s)
    return (
        0.5
        * lam
        * np.exp(lam * (x - mu) + 0.5 * lam * lam * s * s + np.log(special.erfcx(z)) - z * z)
    )


def _emg_window_mass(mu, s, lam, a, b, n=4001):
    g = np.linspace(a, b, n)
    return _trapezoid(_emg_left_pdf(g, mu, s, lam), g)


def emg_pdf(x: ArrayLike, theta: ArrayLike, a: float, b: float) -> NDArray[np.float64]:
    """Gaussian core + left-sided EMG tail + linear background, normalised on [a, b].

    Parameters
    ----------
    x : array_like
        u = E / E_line (dimensionless).
    theta : array_like
        (μ, ln σ, ln λ, f_tail, f_bg, slope): common centre and width of core and tail, the
        tail's exponential rate λ [1/u], the tail and background fractions and the background
        slope (background ∝ 1 + slope (u − 1)).
    a, b : float
        Window [u].

    Returns
    -------
    ndarray
        Probability density on the window [1/u].

    Notes
    -----
    Core: N(μ, σ²) truncated to [a, b].  Tail: X = μ − Exp(λ) + N(0, σ²) (a low-energy tail),
    normalised on the window by a 4001-point trapezoid.  pdf = (1 − f_t − f_b) core + f_t tail
    + f_b background.
    """
    x = np.asarray(x, dtype=np.float64)
    mu, ls, llam, f_t, f_b, slope = np.asarray(theta, dtype=np.float64)
    s, lam = np.exp(ls), np.exp(llam)
    g_core = np.exp(-0.5 * ((x - mu) / s) ** 2) / (s * np.sqrt(2 * np.pi)) / _tn_norm(mu, s, a, b)
    g_tail = _emg_left_pdf(x, mu, s, lam) / _emg_window_mass(mu, s, lam, a, b)
    bg = _linear_bg_pdf(x, slope, a, b)
    return (1 - f_t - f_b) * g_core + f_t * g_tail + f_b * bg


def emg_fwhm(
    theta: ArrayLike,
    a: float = EMG_WINDOW[0],
    b: float = EMG_WINDOW[1],
    *,
    include_background: bool = True,
    n_grid: int = 6001,
) -> float:
    """FWHM of the fitted EMG density, numerically on a grid over the window.

    Parameters
    ----------
    theta : array_like
        EMG parameters (see :func:`emg_pdf`).
    a, b : float, optional
        Window [u].  Default (0.85, 1.15).
    include_background : bool, optional
        True (as :func:`fit_emg` reports it): FWHM of the total density.  False: of the
        signal part (core + tail, f_bg set to 0).
    n_grid : int, optional
        Grid points.  Default 6001.

    Returns
    -------
    float
        FWHM [u].
    """
    th = np.array(theta, dtype=np.float64)
    if not include_background:
        th[4] = 0.0
    g = np.linspace(a, b, n_grid)
    return curve_fwhm(g, emg_pdf(g, th, a, b))[0]


def fit_emg(
    u: ArrayLike,
    a: float = EMG_WINDOW[0],
    b: float = EMG_WINDOW[1],
    start: ArrayLike | None = None,
    *,
    compute_stderr: bool = False,
) -> LineShapeFit:
    """Unbinned truncated ML fit of the EMG line model, multi-start Nelder–Mead.

    Parameters
    ----------
    u : array_like
        u = E / E_line of the events; those outside [a, b] are dropped.
    a, b : float, optional
        Window [u].  Default (0.85, 1.15).
    start : array_like, optional
        Single start θ₀.  Default: six starts, μ = 1, σ = 0.02, λ ∈ {15, 30, 60},
        f_tail ∈ {0.2, 0.4}, f_bg = 0.1, slope = 0.
    compute_stderr : bool, optional
        Also compute standard errors from the numerical Hessian of the NLL.  Default False.

    Returns
    -------
    LineShapeFit
        ``params``: mu, sigma, lam, f_tail, f_bg, slope; ``fwhm`` of the total density.

    Notes
    -----
    The NLL is 10¹² outside f_tail, f_bg ≥ 0, f_tail + f_bg ≤ 0.99 and a positive background
    on the window.  Each start runs Nelder–Mead (maxiter 6000, xatol = fatol = 1e-7); the
    lowest NLL wins.
    """
    u = np.asarray(u, dtype=np.float64)
    x = u[(u >= a) & (u <= b)]
    ends = np.array([a, b]) - _PIVOT

    def nll(th):
        if th[3] < 0 or th[4] < 0 or th[3] + th[4] > 0.99:
            return 1e12
        if np.any(1 + th[5] * ends <= 0):
            return 1e12
        p = emg_pdf(x, th, a, b)
        if np.any(~np.isfinite(p)) or np.any(p <= 0):
            return 1e12
        return -np.sum(np.log(p))

    if start is None:
        starts = [
            np.array([1.0, np.log(0.02), np.log(l0), f0, 0.1, 0.0])
            for l0 in (15.0, 30.0, 60.0)
            for f0 in (0.2, 0.4)
        ]
    else:
        starts = [np.asarray(start, dtype=np.float64)]
    best = None
    for th0 in starts:
        r = optimize.minimize(
            nll, th0, method="Nelder-Mead", options={"maxiter": 6000, "xatol": 1e-7, "fatol": 1e-7}
        )
        if best is None or r.fun < best.fun:
            best = r
    th = np.asarray(best.x, dtype=np.float64)
    g = np.linspace(a, b, 6001)
    fw = curve_fwhm(g, emg_pdf(g, th, a, b))[0]
    params = {
        "mu": float(th[0]),
        "sigma": float(np.exp(th[1])),
        "lam": float(np.exp(th[2])),
        "f_tail": float(th[3]),
        "f_bg": float(th[4]),
        "slope": float(th[5]),
    }
    return LineShapeFit(
        theta=th,
        params=params,
        nll=float(best.fun),
        converged=bool(best.success and np.isfinite(best.fun) and best.fun < 1e11),
        n=int(x.size),
        fwhm=float(fw),
        stderr=_stderr(nll, th) if compute_stderr else None,
        extra={"window": (float(a), float(b))},
    )


# --------------------------------------------------------------------------- two Gaussians
def _trunc_norm_logpdf(x, mu, s, a, b):
    z = special.ndtr((b - mu) / s) - special.ndtr((a - mu) / s)
    return -0.5 * ((x - mu) / s) ** 2 - np.log(s * np.sqrt(2 * np.pi) * np.maximum(z, 1e-300))


def _two_gauss_logpdf(x, th, a, b):
    mu1, ls1, mu2, ls2, f2, fb, slope = th
    s1, s2 = np.exp(ls1), np.exp(ls2)
    lb = np.log(np.maximum(1 + slope * (x - _PIVOT), 1e-12)) - np.log(
        (b - a) + 0.5 * slope * ((b - _PIVOT) ** 2 - (a - _PIVOT) ** 2)
    )
    comps = np.stack(
        [
            np.log(max(1 - f2 - fb, 1e-12)) + _trunc_norm_logpdf(x, mu1, s1, a, b),
            np.log(max(f2, 1e-12)) + _trunc_norm_logpdf(x, mu2, s2, a, b),
            np.log(max(fb, 1e-12)) + lb,
        ]
    )
    return special.logsumexp(comps, axis=0)


def two_gaussian_pdf(x: ArrayLike, theta: ArrayLike, a: float, b: float) -> NDArray[np.float64]:
    """Main Gaussian + low-side Gaussian + linear background, normalised on [a, b].

    Parameters
    ----------
    x : array_like
        u = E / E_line.
    theta : array_like
        (μ₁, ln σ₁, μ₂, ln σ₂, f₂, f_bg, slope).
    a, b : float
        Window [u].

    Returns
    -------
    ndarray
        Probability density [1/u].  Each Gaussian is truncated to the window; fractions are
        floored at 1e-12 in log space, as in the fit.
    """
    x = np.asarray(x, dtype=np.float64)
    return np.exp(_two_gauss_logpdf(x, np.asarray(theta, dtype=np.float64), a, b))


def fit_two_gaussian(
    x: ArrayLike,
    window: tuple[float, float],
    start: ArrayLike | None = None,
    *,
    compute_stderr: bool = False,
) -> LineShapeFit:
    """Main Gaussian + low-side Gaussian + linear background, unbinned ML on the window.

    Parameters
    ----------
    x : array_like
        u = E / E_line of the events; those outside ``window`` are dropped.
    window : (float, float)
        Fit range [u].
    start : array_like, optional
        Start (μ₁, ln σ₁, μ₂, ln σ₂, f₂, f_bg, slope).  Default
        (1, ln 0.03, 0.93, ln 0.03, 0.25, 0.15, 0).
    compute_stderr : bool, optional
        Also compute standard errors from the numerical Hessian of the NLL.  Default False.

    Returns
    -------
    LineShapeFit
        ``params``: mu1, sigma1, mu2, sigma2, f2, fb, slope; ``fwhm`` = FWHM of the total
        density (grid-point resolution, no interpolation, unlike :func:`curve_fwhm`);
        ``extra['fwhm_main']`` = 2.355 σ₁.

    Notes
    -----
    L-BFGS-B within the bounds
    μ₁ ∈ [0.95, 1.05], σ₁ ∈ [0.005, 0.1], μ₂ ∈ [0.86, 0.985], σ₂ ∈ [0.005, 0.08],
    f₂, f_bg ∈ [0, 0.8], slope ∈ [−5, 5]; the NLL is 10¹² for f₂ + f_bg ≥ 0.98, μ₂ ≥ μ₁ − 0.01
    or a non-positive background.  If L-BFGS-B reports failure, Nelder–Mead is restarted from
    its end point and the better one kept.  The bounds assume u in units of the line energy.
    """
    a, b = window
    x = np.asarray(x, dtype=np.float64)
    x = x[(x >= a) & (x <= b)]
    th0 = (
        np.array([1.0, np.log(0.03), 0.93, np.log(0.03), 0.25, 0.15, 0.0])
        if start is None
        else np.asarray(start, dtype=np.float64)
    )
    bounds = [
        (0.95, 1.05),
        (np.log(0.005), np.log(0.1)),
        (0.86, 0.985),
        (np.log(0.005), np.log(0.08)),
        (0.0, 0.8),
        (0.0, 0.8),
        (-5.0, 5.0),
    ]
    ends = np.array([a, b]) - _PIVOT

    def nll(th):
        if th[4] + th[5] >= 0.98 or th[2] >= th[0] - 0.01:
            return 1e12
        if np.any(1 + th[6] * ends <= 0):
            return 1e12
        return -np.sum(_two_gauss_logpdf(x, th, a, b))

    r = optimize.minimize(nll, th0, method="L-BFGS-B", bounds=bounds)
    if not r.success:
        r2 = optimize.minimize(
            nll, r.x, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-6}
        )
        r = r2 if r2.fun < r.fun else r
    th = np.asarray(r.x, dtype=np.float64)
    g = np.linspace(a, b, 6001)
    pdf = np.exp(_two_gauss_logpdf(g, th, a, b))
    j = int(np.argmax(pdf))
    half = 0.5 * pdf[j]
    left = np.flatnonzero(pdf[:j] < half)
    right = np.flatnonzero(pdf[j:] < half)
    fw_tot = (g[j + right[0]] - g[left[-1]]) if (left.size and right.size) else np.nan
    ok = bool(np.isfinite(r.fun) and r.fun < 1e11)
    params = {
        "mu1": float(th[0]),
        "sigma1": float(np.exp(th[1])),
        "mu2": float(th[2]),
        "sigma2": float(np.exp(th[3])),
        "f2": float(th[4]),
        "fb": float(th[5]),
        "slope": float(th[6]),
    }
    return LineShapeFit(
        theta=th,
        params=params,
        nll=float(r.fun),
        converged=ok,
        n=int(x.size),
        fwhm=float(fw_tot),
        stderr=_stderr(nll, th) if compute_stderr else None,
        extra={"fwhm_main": float(FWHM_PER_SIGMA * np.exp(th[1])), "window": (float(a), float(b))},
    )
