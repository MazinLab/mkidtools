"""Energy calibration through line medians and the energy-blind resolving-power chain.

Everything here works on per-event filter responses of single-line runs (one photon energy
per run, several runs at different energies); nothing depends on the record length, the
dataset or the device.  The functions build an *energy-blind* resolving-power chain: the known
energy of a line is used only to bound the sample whose width is measured, and in the
leave-one-wavelength-out step a line's own median never sets the calibration slope through
which its width is converted to energy.

Definitions
-----------
* **R = E / FWHM** of a kernel density estimate of calibrated energies
  (:func:`kde_fwhm_fast`: the mkidcalculator kernel, Gaussian with
  σ_k = n^(−1/5) σ_MAD, evaluated by linear binning; it agrees with
  :func:`mkidtools.pulses.resolution.kde_fwhm` to < 0.2 % and is ~100× faster).
* **Calibration** E(r) through the line medians plus (0, 0) (:func:`make_calibration`):
  ``spline`` (mkidcalculator quadratic not-a-knot spline), ``linear`` / ``quad``
  (relative-weight least squares through the origin) and ``loglog`` (ln r as a monotone
  polynomial in ln E, the default of the energy-blind chain).
* **Local-slope R** (:func:`local_slope_R`): E_line / FWHM(cal(r)).  **Secant R**
  (:func:`secant_R`): median(r) / FWHM(r), calibration-free.
* **Windowed R** (:func:`windowed_local_R`, :func:`windowed_secant_R`): the same, with the
  FWHM read on the events whose calibrated energy lies in ``window`` × E_line
  (default [0.53, 1.67]); the known line energy is used only to bound the sample whose
  width is measured.
* **Windowed medians** (:func:`windowed_medians`): calibration medians over each line's
  events inside the window, iterated with the all-lines curve until they settle; this removes
  the pull of a fixed low-energy background population on the medians.
* **Leave-one-wavelength-out (LOWO)** calibration (:func:`lowo_fit`): line i is calibrated
  with the curve through the other lines' medians, so its own median never sets its slope.
* **L\\*** (:func:`select_filter_length`): the shortest filter length whose line-averaged R is
  within 1 % of the maximum over the ladder.

The per-line R of the chain (:func:`lowo_resolving_power`) is the composition: L* from one
half of the triggers, e.g. the even ones (:func:`ladder_local_R` + :func:`select_filter_length`),
then on the other half at L* the windowed medians, the LOWO curve of each line and its
windowed local-slope R.  Choosing L* on separate events keeps that choice from favouring the
events whose R is reported.

References
----------
.. [1] N. Zobrist, mkidcalculator, https://github.com/zobristnicholas/mkidcalculator
       (GPL-3.0); the ``spline`` calibration follows ``Loop.compute_energy_calibration``
       and :func:`kde_fwhm_fast` uses the kernel of ``Pulse._compute_fwhm`` (see
       :mod:`mkidtools.pulses.resolution` for the line references).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import ndimage

from mkidtools.pulses.resolution import FWHM_PER_SIGMA, energy_calibration

__all__ = [
    "CAL_KINDS",
    "ENERGY_WINDOW",
    "MAD_TO_SIGMA",
    "Calibration",
    "bootstrap_R",
    "bootstrap_indices",
    "kde_fwhm_fast",
    "ladder_local_R",
    "local_slope_R",
    "lowo_fit",
    "lowo_resolving_power",
    "make_calibration",
    "noise_limited_R",
    "secant_R",
    "select_filter_length",
    "windowed_energies",
    "windowed_local_R",
    "windowed_medians",
    "windowed_secant_R",
]

#: σ / MAD of a Gaussian, 1 / Φ⁻¹(0.75).
MAD_TO_SIGMA: float = 1.482602218505602
#: Calibration kinds of :func:`make_calibration`.
CAL_KINDS: tuple[str, ...] = ("spline", "linear", "quad", "loglog")
#: Calibrated-energy window, in units of the line energy, in which FWHMs and windowed medians
#: are measured ([0.53, 1.67] × E_line by default).
ENERGY_WINDOW: tuple[float, float] = (0.53, 1.67)


# --------------------------------------------------------------------------- KDE
def kde_fwhm_fast(values: ArrayLike, n_per_sigma: int = 16, return_curve: bool = False) -> dict:
    """mkidcalculator KDE peak and FWHM by linear binning and a Gaussian smoother.

    Parameters
    ----------
    values : array_like
        Calibrated energies [eV] (or responses; any unit).  Non-finite values are dropped.
    n_per_sigma : int, optional
        Grid points per kernel σ.  Default 16.
    return_curve : bool, optional
        Also return the density curve (``x``, ``pdf``) and the half-maximum crossings
        (``x_left``, ``x_right``) for plotting.

    Returns
    -------
    dict
        ``fwhm``, ``peak`` (value units), ``kernel_sigma``, ``sd`` (sample std, ddof=1); with
        ``return_curve`` also ``x``, ``pdf`` (density per value unit), ``pdf_max``,
        ``x_left``, ``x_right``.  ``fwhm`` is NaN for fewer than 3 values, a zero MAD or a
        density whose half maximum is not crossed on both sides.

    Notes
    -----
    The kernel is mkidcalculator's: Gaussian with σ_k = n^(−1/5) σ_MAD (Scott's factor with the
    MAD scale, times the sample std).  The sample is binned by linear interpolation on a grid of
    spacing d = σ_k / n_per_sigma and smoothed with sqrt(σ_k² − d²/6) (the binning variance
    removed); the peak is refined by a parabola and the half-maximum crossings nearest to it
    on each side are interpolated linearly.  mkidcalculator's rule takes the two half-maximum
    roots closest to the peak; both agree for a unimodal main peak.
    """
    e = np.asarray(values, dtype=np.float64).ravel()
    e = e[np.isfinite(e)]
    n = e.size
    nan = {"fwhm": np.nan, "peak": np.nan, "kernel_sigma": np.nan, "sd": np.nan}
    if n < 3:
        return nan
    sd = e.std(ddof=1)
    mad = np.median(np.abs(e - np.median(e))) * MAD_TO_SIGMA
    sk = n ** (-0.2) * mad
    if not (np.isfinite(sk) and sk > 0):
        return {**nan, "kernel_sigma": float(sk)}
    d = sk / n_per_sigma
    pad = int(np.ceil(5 * sk / d)) + 2
    lo, hi = float(e.min()), float(e.max())
    m = int(np.ceil((hi - lo) / d)) + 2 + 2 * pad
    pos = (e - lo) / d + pad
    i0 = np.floor(pos).astype(np.int64)
    w1 = pos - i0
    hist = np.bincount(i0, weights=1.0 - w1, minlength=m) + np.bincount(
        i0 + 1, weights=w1, minlength=m
    )
    hist = hist[:m]
    s_bins = np.sqrt(max(sk * sk - d * d / 6.0, 1e-12 * sk * sk)) / d
    pdf = ndimage.gaussian_filter1d(hist, s_bins, mode="constant", truncate=5.0) / (n * d)
    j = int(np.argmax(pdf))
    pmax = float(pdf[j])
    if 0 < j < m - 1:
        y0, y1, y2 = pdf[j - 1], pdf[j], pdf[j + 1]
        den = y0 - 2 * y1 + y2
        off = 0.5 * (y0 - y2) / den if den < 0 else 0.0
        pmax = float(y1 - 0.25 * (y0 - y2) * off)
        jj = j + off
    else:
        jj = float(j)
    half = 0.5 * pmax
    left = np.flatnonzero(pdf[:j] < half)
    right = np.flatnonzero(pdf[j:] < half)
    out = {"fwhm": np.nan, "peak": lo + (jj - pad) * d, "kernel_sigma": float(sk), "sd": float(sd)}
    xl = xr = np.nan
    if left.size and right.size:
        il = left[-1]
        ir = j + right[0]
        xl = il + (half - pdf[il]) / (pdf[il + 1] - pdf[il])
        xr = (ir - 1) + (pdf[ir - 1] - half) / (pdf[ir - 1] - pdf[ir])
        out["fwhm"] = float((xr - xl) * d)
    out["peak"] = float(out["peak"])
    if return_curve:
        out.update(
            {
                "x": lo + (np.arange(m) - pad) * d,
                "pdf": pdf,
                "pdf_max": pmax,
                "x_left": float(lo + (xl - pad) * d),
                "x_right": float(lo + (xr - pad) * d),
            }
        )
    return out


# --------------------------------------------------------------------------- calibration
@dataclass
class Calibration:
    """Response → energy calibration E(r) with its derivative.

    Attributes
    ----------
    kind : str
        ``"spline"`` (mkidcalculator), ``"linear"`` or ``"quad"`` (through the origin) or
        ``"loglog"`` (ln r polynomial in ln E).
    f, df : callable
        E(r) [eV] and dE/dr [eV per response unit] (vectorised).
    params : dict
        Fit coefficients: ``k`` (linear); ``a``, ``b`` (quad); ``deg`` and ``coef`` (loglog,
        highest power first, ``numpy.polyval`` order, ln r = poly(ln E)); empty for the spline.
    """

    kind: str
    f: Callable[[NDArray], NDArray]
    df: Callable[[NDArray], NDArray]
    params: dict = field(default_factory=dict)

    def __call__(self, r: ArrayLike) -> NDArray:
        """E(r) [eV] at response(s) ``r``."""
        return self.f(np.asarray(r, dtype=np.float64))

    def slope(self, r: ArrayLike) -> NDArray:
        """dE/dr [eV per response unit] at response(s) ``r``."""
        return self.df(np.asarray(r, dtype=np.float64))


def make_calibration(kind: str, r_med: ArrayLike, energies: ArrayLike) -> Calibration:
    """Calibration of the given kind through the line medians (and (0, 0)).

    Parameters
    ----------
    kind : {"spline", "linear", "quad", "loglog"}
        ``spline``: mkidcalculator quadratic not-a-knot spline through (0, 0) and the points
        (:func:`~mkidtools.pulses.resolution.energy_calibration`).  ``linear`` and
        ``quad``: E = k r and E = a r + b r², least squares with equal *relative* weights
        (the medians' statistical errors and run-to-run gain drift both scale with r).
        ``loglog``: ln r as a polynomial in ln E of degree ≤ min(2, n − 2) (≥ 1) that is
        monotone (d ln r / d ln E > 0.05) over [0.9 E_min, 1.1 E_max], lowered until it is;
        degree 1 (a power law through the origin) for three lines.  It is inverted on a
        geometric grid of 10 000 energies in [0.3 E_min, 2.5 E_max] restricted to the
        monotone stretch around the lines, and continued beyond the grid ends by the end-point
        power law E ∝ r^(1/p).
    r_med : array_like
        Median response of each line (response units), any order.
    energies : array_like
        Line energies [eV], same order.

    Returns
    -------
    Calibration

    Raises
    ------
    ValueError
        For an unknown ``kind``.
    """
    r = np.asarray(r_med, dtype=np.float64)
    E = np.asarray(energies, dtype=np.float64)
    o = np.argsort(r)
    r, E = r[o], E[o]
    if kind == "spline":
        sp = energy_calibration(list(r), list(E))
        return Calibration("spline", sp, sp.derivative())
    if kind == "linear":
        k = float(np.sum(r / E) / np.sum((r / E) ** 2))
        return Calibration(
            "linear", lambda x, k=k: k * x, lambda x, k=k: np.full_like(x, k), {"k": k}
        )
    if kind == "quad":
        A = np.stack([r / E, r**2 / E], axis=1)
        a, b = np.linalg.lstsq(A, np.ones_like(E), rcond=None)[0]
        return Calibration(
            "quad",
            lambda x, a=a, b=b: a * x + b * x**2,
            lambda x, a=a, b=b: a + 2 * b * x,
            {"a": float(a), "b": float(b)},
        )
    if kind == "loglog":
        probe = np.log(np.linspace(0.9 * E.min(), 1.1 * E.max(), 200))
        deg = int(min(2, max(1, r.size - 2)))
        while True:
            c = np.polyfit(np.log(E), np.log(r), deg)
            dc = np.polyder(c)
            if deg == 1 or np.all(np.polyval(dc, probe) > 0.05):
                break
            deg -= 1
        Eg = np.geomspace(0.3 * E.min(), 2.5 * E.max(), 10000)
        rg = np.exp(np.polyval(c, np.log(Eg)))
        mono = np.diff(rg) > 0
        lo = int(np.searchsorted(Eg, 0.9 * E.min()))
        hi = int(np.searchsorted(Eg, 1.1 * E.max()))
        while lo > 0 and mono[lo - 1]:
            lo -= 1
        while hi < mono.size and mono[hi]:
            hi += 1
        Eg, rg = Eg[lo : hi + 1], rg[lo : hi + 1]
        p_lo = max(float(np.polyval(dc, np.log(Eg[0]))), 0.05)
        p_hi = max(float(np.polyval(dc, np.log(Eg[-1]))), 0.05)

        def f(x, Eg=Eg, rg=rg, p_lo=p_lo, p_hi=p_hi):
            x = np.asarray(x, dtype=np.float64)
            e = np.interp(x, rg, Eg)
            e = np.where(x < rg[0], Eg[0] * (np.maximum(x, 1e-12) / rg[0]) ** (1.0 / p_lo), e)
            return np.where(x > rg[-1], Eg[-1] * (x / rg[-1]) ** (1.0 / p_hi), e)

        def dfun(x, dc=dc, f=f):
            x = np.asarray(x, dtype=np.float64)
            e = f(x)
            p = np.maximum(np.polyval(dc, np.log(e)), 0.05)
            return e / (p * x)

        return Calibration("loglog", f, dfun, {"deg": deg, "coef": [float(v) for v in c]})
    raise ValueError(f"unknown calibration kind {kind!r}; expected one of {CAL_KINDS}")


# --------------------------------------------------------------------------- R
def secant_R(r: ArrayLike) -> dict:
    """Calibration-free R = median(r) / FWHM_KDE(r) of one line's responses.

    Parameters
    ----------
    r : array_like
        Filter responses of one line (response units).  Non-finite values are dropped.

    Returns
    -------
    dict
        ``R``, ``median``, ``fwhm`` (response units), ``peak``, ``n``.

    Notes
    -----
    The secant slope E/r through the origin replaces dE/dr; equal to the local-slope R for a
    response linear in E.
    """
    r = np.asarray(r, dtype=np.float64)
    r = r[np.isfinite(r)]
    k = kde_fwhm_fast(r)
    med = float(np.median(r))
    return {"R": med / k["fwhm"], "median": med, "fwhm": k["fwhm"], "peak": k["peak"], "n": r.size}


def local_slope_R(r: ArrayLike, cal: Calibration, e_nom: float) -> dict:
    """R = E_line / FWHM_KDE(cal(r)): the response width through the calibration's local slope.

    Parameters
    ----------
    r : array_like
        Filter responses of one line.  Non-finite values are dropped.
    cal : Calibration
    e_nom : float
        Line energy [eV].

    Returns
    -------
    dict
        ``R``, ``fwhm`` [eV], ``peak`` [eV], ``E_of_median`` [eV], ``slope`` dE/dr at the
        median response, ``n``.
    """
    r = np.asarray(r, dtype=np.float64)
    r = r[np.isfinite(r)]
    en = np.asarray(cal(r), dtype=np.float64)
    k = kde_fwhm_fast(en)
    med = float(np.median(r))
    return {
        "R": float(e_nom / k["fwhm"]),
        "fwhm": k["fwhm"],
        "peak": k["peak"],
        "E_of_median": float(cal(med)),
        "slope": float(cal.slope(med)),
        "n": int(r.size),
    }


def windowed_energies(
    cal: Calibration,
    r: ArrayLike,
    e_nom: float,
    window: tuple[float, float] = ENERGY_WINDOW,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Calibrated energies and responses of the events inside ``window`` × E_line.

    Parameters
    ----------
    cal : Calibration
    r : array_like
        Responses of one line.
    e_nom : float
        Line energy [eV].
    window : (float, float), optional
        Window in units of ``e_nom``.  Default :data:`ENERGY_WINDOW` (0.53, 1.67).

    Returns
    -------
    energies : ndarray
        cal(r) [eV] of the in-window events.
    responses : ndarray
        Their responses.
    """
    r = np.asarray(r, dtype=np.float64)
    en = np.asarray(cal(r), dtype=np.float64)
    ok = np.isfinite(en) & (en >= window[0] * e_nom) & (en <= window[1] * e_nom)
    return en[ok], r[ok]


def windowed_local_R(
    r: ArrayLike,
    cal: Calibration,
    e_nom: float,
    window: tuple[float, float] = ENERGY_WINDOW,
) -> float:
    """Local-slope R = E_line / FWHM_KDE of the calibrated energies inside the window.

    This is the R that :func:`lowo_resolving_power` reports per line (with the held-out
    calibration).

    Parameters
    ----------
    r : array_like
        Responses of one line.
    cal : Calibration
    e_nom : float
        Line energy [eV].
    window : (float, float), optional
        Calibrated-energy window in units of ``e_nom``.  Default (0.53, 1.67).

    Returns
    -------
    float
        R (NaN if the FWHM is undefined).
    """
    en, _ = windowed_energies(cal, r, e_nom, window)
    return float(e_nom / kde_fwhm_fast(en)["fwhm"])


def windowed_secant_R(
    r: ArrayLike,
    cal: Calibration,
    e_nom: float,
    window: tuple[float, float] = ENERGY_WINDOW,
) -> float:
    """Secant R = median(r) / FWHM_KDE(r) of the responses inside the calibrated window.

    ``cal`` only selects the events; the width is measured on the responses themselves.

    Parameters
    ----------
    r : array_like
        Responses of one line.
    cal : Calibration
        Calibration used to define the window.
    e_nom : float
        Line energy [eV].
    window : (float, float), optional
        Calibrated-energy window in units of ``e_nom``.  Default (0.53, 1.67).

    Returns
    -------
    float
        R (NaN if the FWHM is undefined).
    """
    _, rw = windowed_energies(cal, r, e_nom, window)
    return float(np.median(rw) / kde_fwhm_fast(rw)["fwhm"])


def bootstrap_indices(n: int, n_boot: int, rng: np.random.Generator) -> list[NDArray]:
    """Resample index sets, shared by every filter / length / calibration of a line (paired).

    Parameters
    ----------
    n : int
        Number of events.
    n_boot : int
        Number of replicates.
    rng : numpy.random.Generator

    Returns
    -------
    list of ndarray
        ``n_boot`` arrays of ``n`` indices drawn with replacement.
    """
    return [rng.integers(0, n, n) for _ in range(n_boot)]


def bootstrap_R(
    r: ArrayLike,
    cal: Calibration | None,
    e_nom: float | None,
    idxs: int | Sequence[NDArray],
) -> NDArray[np.float64]:
    """Bootstrap replicates of R for given resample index sets (calibration held fixed).

    Parameters
    ----------
    r : array_like
        Responses of one line.
    cal : Calibration or None
        None: secant R (median/FWHM of the responses).
    e_nom : float or None
        Line energy [eV] (ignored for the secant R).
    idxs : int or sequence of ndarray
        Resample index sets (:func:`bootstrap_indices`, for paired comparisons), or a number of
        replicates (unpaired, seed 0).

    Returns
    -------
    ndarray
        R of each replicate.

    Notes
    -----
    :func:`mkidtools.pulses.resolution.bootstrap_resolving_power` is the same bootstrap
    with the exact (slow) mkidcalculator KDE, on calibrated energies and with its own seed;
    this version accepts shared index sets so that ratios of R between filters are paired.
    """
    r = np.asarray(r, dtype=np.float64)
    if isinstance(idxs, int | np.integer):
        idxs = bootstrap_indices(r.size, int(idxs), np.random.default_rng(0))
    vals = np.empty(len(idxs))
    for b, ix in enumerate(idxs):
        rb = r[ix]
        if cal is None:
            vals[b] = np.median(rb) / kde_fwhm_fast(rb)["fwhm"]
        else:
            vals[b] = e_nom / kde_fwhm_fast(cal(rb))["fwhm"]
    return vals


def noise_limited_R(sigma_r: float, cal: Calibration | None, r_line: float, e_nom: float) -> float:
    """Noise-limited R = E / (2.355 σ_r dE/dr) with the slope at the line's median response.

    Parameters
    ----------
    sigma_r : float
        Filter noise σ (response units), sqrt of ``FilterBank.variance``.
    cal : Calibration or None
        None: the secant slope E / r_line (calibration-free, R = r_line / (2.355 σ_r)).
    r_line : float
        Median response of the line.
    e_nom : float
        Line energy [eV].

    Returns
    -------
    float
        R.

    Notes
    -----
    :func:`mkidtools.pulses.resolution.noise_limited_resolving_power` evaluates the
    slope of a spline calibration at the response where it returns ``e_nom`` (an inversion);
    here the slope is taken at the measured median of any :class:`Calibration`.  The two
    agree when the calibration passes through the line's median, as an
    all-lines spline does by construction.
    """
    slope = e_nom / r_line if cal is None else float(cal.slope(r_line))
    return float(e_nom / (FWHM_PER_SIGMA * sigma_r * slope))


# --------------------------------------------------------------------------- energy-blind chain
def windowed_medians(
    responses_by_line: Sequence[ArrayLike],
    energies: ArrayLike,
    window: tuple[float, float] = ENERGY_WINDOW,
    tol: float = 5e-4,
    max_iter: int = 10,
    kind: str = "loglog",
) -> tuple[NDArray[np.float64], list[NDArray[np.bool_]], dict]:
    """Calibration medians over each line's events inside the window × E_line, iterated.

    Parameters
    ----------
    responses_by_line : sequence of array_like
        Responses of each line (same order as ``energies``).
    energies : array_like
        Line energies [eV].
    window : (float, float), optional
        Calibrated-energy window in units of each line's energy.  Default (0.53, 1.67).
    tol : float, optional
        Stop when no median moves by more than ``tol`` (relative) in an iteration.
        Default 5e-4 (0.05 %).
    max_iter : int, optional
        Iteration cap.  Default 10.
    kind : str, optional
        Calibration kind of the all-lines curve (:func:`make_calibration`).  Default
        ``"loglog"``.

    Returns
    -------
    med : ndarray
        Windowed medians (response units).
    masks : list of ndarray of bool
        Each line's in-window events (window of the last iteration's all-lines curve).
    conv : dict
        ``iterations``, ``max_rel_change_per_iter``, ``converged``,
        ``median_shift_vs_all_events_pct`` (each median against the all-event median [%]),
        ``frac_in_window``.

    Notes
    -----
    Iteration n windows every line with the all-lines curve through the medians of
    iteration n − 1; iteration 0 uses the medians over all events.
    """
    evs = [np.asarray(x, dtype=np.float64) for x in responses_by_line]
    Evec = np.asarray(energies, dtype=np.float64)
    if len(evs) != Evec.size:
        raise ValueError(f"{len(evs)} response arrays for {Evec.size} energies")
    med0 = np.array([np.median(x) for x in evs])
    med, changes, masks = med0, [], []
    for _ in range(max_iter):
        cal = make_calibration(kind, med, Evec)
        masks = []
        new = np.empty_like(med)
        for i, x in enumerate(evs):
            en = np.asarray(cal(x), dtype=np.float64)
            ok = np.isfinite(en) & (en >= window[0] * Evec[i]) & (en <= window[1] * Evec[i])
            masks.append(ok)
            new[i] = np.median(x[ok])
        changes.append(float(np.max(np.abs(new / med - 1))))
        med = new
        if changes[-1] <= tol:
            break
    conv = {
        "iterations": len(changes),
        "max_rel_change_per_iter": changes,
        "converged": bool(changes[-1] <= tol) if changes else False,
        "median_shift_vs_all_events_pct": (100 * (med / med0 - 1)).tolist(),
        "frac_in_window": [float(m.mean()) for m in masks],
    }
    return med, masks, conv


def lowo_fit(medians: ArrayLike, energies: ArrayLike, i: int, kind: str = "loglog") -> Calibration:
    """Leave-one-wavelength-out calibration for line ``i``: the curve through the other lines.

    Parameters
    ----------
    medians : array_like
        Median (or windowed-median) response of every line.
    energies : array_like
        Line energies [eV], same order.
    i : int
        Index of the held-out line.
    kind : str, optional
        Calibration kind.  Default ``"loglog"`` (with ≥ 4 lines the held-out curve may be
        quadratic in ln E; with 3 lines it is a power law through the other two).

    Returns
    -------
    Calibration
        For loglog, ``params["coef"]`` holds the coefficients of the ln r polynomial in
        ln E.
    """
    med = np.asarray(medians, dtype=np.float64)
    Evec = np.asarray(energies, dtype=np.float64)
    keep = np.arange(Evec.size) != i
    return make_calibration(kind, med[keep], Evec[keep])


def select_filter_length(lengths: Sequence[int], R_by_length: ArrayLike, tol: float = 0.01) -> int:
    """L*: the shortest filter length within ``tol`` of the plateau of line-averaged R.

    Parameters
    ----------
    lengths : sequence of int
        Filter-length ladder [samples].
    R_by_length : array_like, shape (n_lengths,) or (n_lengths, n_lines)
        R at each length (per line: averaged over the lines, axis 1).
    tol : float, optional
        Relative tolerance below the maximum.  Default 0.01 (1 %).

    Returns
    -------
    int
        L* [samples].

    Notes
    -----
    mean_R = R.mean(axis=1); L* = the shortest length with mean_R ≥ (1 − tol) max(mean_R)
    (for an ascending ladder, the first such entry).  Lengths with a non-finite mean R are
    never selected.
    """
    L = np.asarray(lengths, dtype=np.int64)
    R = np.asarray(R_by_length, dtype=np.float64)
    mean = R.mean(axis=1) if R.ndim == 2 else R
    if mean.shape != L.shape:
        raise ValueError(f"R_by_length has {mean.size} lengths, ladder has {L.size}")
    if not np.isfinite(mean).any():
        raise ValueError("no finite line-averaged R on the ladder")
    ok = mean >= (1.0 - tol) * np.nanmax(mean)
    return int(L[ok].min())


def ladder_local_R(
    responses: Sequence[Sequence[ArrayLike]],
    energies: ArrayLike,
    *,
    window: tuple[float, float] = ENERGY_WINDOW,
    use_windowed_medians: bool = True,
    kind: str = "loglog",
    tol: float = 5e-4,
    max_iter: int = 10,
) -> NDArray[np.float64]:
    """Windowed local-slope R of every line at every ladder length (all-lines calibration).

    The quantity from which L* is chosen (the first step of the energy-blind chain).
    Evaluate it on one half of the triggers (e.g. the even ones) and measure R on the other
    half with :func:`lowo_resolving_power`.

    Parameters
    ----------
    responses : sequence of sequence of array_like
        ``responses[l][i]``: responses of line i filtered at ladder length l.
    energies : array_like
        Line energies [eV].
    window : (float, float), optional
        Calibrated-energy window in units of the line energy.  Default (0.53, 1.67).
    use_windowed_medians : bool, optional
        Calibrate through :func:`windowed_medians`; False: plain medians over all events.
        Default True.
    kind : str, optional
        Calibration kind.  Default ``"loglog"``.
    tol, max_iter : optional
        Passed to :func:`windowed_medians`.

    Returns
    -------
    ndarray, shape (n_lengths, n_lines)
        R; pass to :func:`select_filter_length`.
    """
    Evec = np.asarray(energies, dtype=np.float64)
    out = np.zeros((len(responses), Evec.size))
    for li, evs in enumerate(responses):
        evs = [np.asarray(x, dtype=np.float64) for x in evs]
        if use_windowed_medians:
            med = windowed_medians(evs, Evec, window, tol, max_iter, kind)[0]
        else:
            med = np.array([np.median(x) for x in evs])
        cal = make_calibration(kind, med, Evec)
        out[li] = [windowed_local_R(x, cal, Evec[i], window) for i, x in enumerate(evs)]
    return out


def lowo_resolving_power(
    responses_by_line: Sequence[ArrayLike],
    energies: ArrayLike,
    *,
    window: tuple[float, float] = ENERGY_WINDOW,
    use_windowed_medians: bool = True,
    kind: str = "loglog",
    sigma_r: float | None = None,
    n_boot: int = 0,
    n_rep: int = 0,
    gain_scatter: float | None = None,
    seed: int = 0,
    tol: float = 5e-4,
    max_iter: int = 10,
) -> dict:
    """Per-line energy-blind R: leave-one-wavelength-out calibration, windowed FWHM.

    The second step of the energy-blind chain, for one filter.  Pass the evaluation events,
    e.g. the odd triggers of the clean, energy-blind sample (:mod:`~mkidtools.pulses.selection`)
    filtered at L*.

    Parameters
    ----------
    responses_by_line : sequence of array_like
        Responses of each line at one filter length.
    energies : array_like
        Line energies [eV] (≥ 3 lines for a LOWO loglog curve).
    window : (float, float), optional
        Calibrated-energy window in units of the line energy.  Default (0.53, 1.67).
    use_windowed_medians : bool, optional
        Medians over the windowed events (:func:`windowed_medians`) or over all events.
        Default True.
    kind : str, optional
        Calibration kind.  Default ``"loglog"``.
    sigma_r : float, optional
        Filter noise σ (response units); adds ``R_noise`` (noise-limited R with the held-out
        slope at the median).
    n_boot : int, optional
        Event-bootstrap replicates per line (calibration held fixed).  Default 0 (no
        ``R_stat``).
    n_rep : int, optional
        Calibration-slope replicates: every held-out curve refitted to medians perturbed by
        exp(δ), δ ~ N(0, s_gain²) + N(0, s_stat²), the responses of the held-out line scaled
        by the same exp(δ_i).  Default 0 (no ``R_slope``).
    gain_scatter : float, optional
        Relative run-to-run gain scatter s_gain.  Default: the rms of the all-lines curve's
        ln r residuals, sqrt(Σ res² / max(n − 3, 1)) (a single filter's per-line errors
        need only this variance, not a covariance between filters).
    seed : int, optional
        Seed of the bootstrap and slope replicates.
    tol, max_iter : optional
        Passed to :func:`windowed_medians`.

    Returns
    -------
    dict
        Arrays over the lines (input order): ``R_lowo``, ``R_all_lines_cal``, ``R_secant``
        (all-lines window), ``p_lowo`` (d ln r / d ln E of the held-out curve at the line,
        loglog only), ``median``, ``median_all_events``, ``lowo_resid_ln`` (ln median minus
        the held-out curve), ``n``; ``R_noise`` with ``sigma_r``; ``R_stat`` with ``n_boot``;
        ``R_slope`` and ``gain_scatter`` with ``n_rep``; ``windowed_medians`` (convergence
        record) when used; ``calibrations`` (the held-out :class:`Calibration` of each line).

    Notes
    -----
    Bootstrap and slope replicates use a single RNG stream per call (from ``seed``), so the
    errors are reproducible call by call; an analysis that draws one stream across several
    filters gets the same error distribution but different random numbers.
    """
    evs = [np.asarray(x, dtype=np.float64) for x in responses_by_line]
    Evec = np.asarray(energies, dtype=np.float64)
    nl = Evec.size
    if len(evs) != nl:
        raise ValueError(f"{len(evs)} response arrays for {nl} energies")
    med_all = np.array([np.median(x) for x in evs])
    out: dict = {"median_all_events": med_all, "n": np.array([x.size for x in evs])}
    if use_windowed_medians:
        med, in_win, conv = windowed_medians(evs, Evec, window, tol, max_iter, kind)
        out["windowed_medians"] = conv
    else:
        med, in_win = med_all.copy(), [np.ones(x.size, dtype=bool) for x in evs]
    cal_a = make_calibration(kind, med, Evec)
    R_all = np.array([windowed_local_R(x, cal_a, Evec[i], window) for i, x in enumerate(evs)])
    R_sec = np.array([windowed_secant_R(x, cal_a, Evec[i], window) for i, x in enumerate(evs)])
    cals = [lowo_fit(med, Evec, i, kind) for i in range(nl)]
    R_lo = np.array([windowed_local_R(x, cals[i], Evec[i], window) for i, x in enumerate(evs)])
    p_lo = np.full(nl, np.nan)
    res_lo = np.full(nl, np.nan)
    if kind == "loglog":
        for i in range(nl):
            coef = np.asarray(cals[i].params["coef"])
            p_lo[i] = np.polyval(np.polyder(coef), np.log(Evec[i]))
            res_lo[i] = np.log(med[i]) - np.polyval(coef, np.log(Evec[i]))
    out.update(
        {
            "R_lowo": R_lo,
            "R_all_lines_cal": R_all,
            "R_secant": R_sec,
            "p_lowo": p_lo,
            "median": med,
            "lowo_resid_ln": res_lo,
            "calibrations": cals,
        }
    )
    if sigma_r is not None:
        out["R_noise"] = np.array(
            [noise_limited_R(float(sigma_r), cals[i], med[i], Evec[i]) for i in range(nl)]
        )
    rng = np.random.default_rng(seed)
    if n_boot > 0:
        Rb = np.zeros((n_boot, nl))
        for b in range(n_boot):
            for i, x in enumerate(evs):
                Rb[b, i] = windowed_local_R(
                    x[rng.integers(0, x.size, x.size)], cals[i], Evec[i], window
                )
        out["R_stat"] = Rb.std(axis=0, ddof=1)
    if n_rep > 0:
        if gain_scatter is None:
            if kind != "loglog":
                raise ValueError("gain_scatter must be given for a non-loglog calibration")
            coef_a = np.asarray(cal_a.params["coef"])
            resid = np.log(med) - np.polyval(coef_a, np.log(Evec))
            gain_scatter = float(np.sqrt(np.sum(resid**2) / max(nl - 3, 1)))
        stat_rel = np.array(
            [
                1.2533 * np.median(np.abs(x[m] - med[i])) * MAD_TO_SIGMA / np.sqrt(m.sum()) / med[i]
                for i, (x, m) in enumerate(zip(evs, in_win, strict=True))
            ]
        )
        Rr = np.full((n_rep, nl), np.nan)
        for b in range(n_rep):
            delta = rng.normal(size=nl) * gain_scatter + rng.normal(size=nl) * stat_rel
            mp = med * np.exp(delta)
            for i, x in enumerate(evs):
                try:
                    cal = lowo_fit(mp, Evec, i, kind)
                except Exception:  # noqa: BLE001  (skip a failed refit)
                    continue
                Rr[b, i] = windowed_local_R(x * np.exp(delta[i]), cal, Evec[i], window)
        out["R_slope"] = np.nanstd(Rr, axis=0, ddof=1)
        out["gain_scatter"] = float(gain_scatter)
    return out
