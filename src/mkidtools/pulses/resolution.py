"""Energy calibration and resolving power (mkidcalculator port plus error estimates).

**Calibration** (``Loop.compute_energy_calibration``, ``io/loop.py`` L1017–1051,
https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/io/loop.py#L1017-L1051,
and ``Loop._calibration_points``, ``io/loop.py`` L2304–2342,
https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/io/loop.py#L2304-L2342):
the calibration points are the median filter response
of the masked pulses of each single-wavelength file plus the fixed point (0, 0); they are
sorted by response (``numpy.unique``) and interpolated by
``scipy.interpolate.make_interp_spline(k=2, bc_type='not-a-knot')`` (a quadratic through four
points for three wavelengths).

**KDE resolving power** (``Pulse.compute_spectrum`` with ``adaptive=False`` and
``_compute_fwhm``, ``io/pulse.py`` L1233–1339,
https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/io/pulse.py#L1233-L1339):
energies E_i = cal(r_i); Scott's factor with a
MAD scale, b = n^(−1/5) σ_MAD/σ (σ_MAD = median|E − median E|/Φ⁻¹(0.75), σ = std(ddof=1));
``gaussian_kde(E, bw_method=b)`` on ``linspace(min E, max E, int(100 (max − min)/b))``;
a cubic ``InterpolatedUnivariateSpline`` of the pdf; the peak is the largest pdf value over
the roots of its derivative (``quadratic_spline_roots``); the FWHM is the distance between
the two roots of pdf − pdf_max/2 closest to the peak.  R = E_nominal/FWHM.

Added here: a bootstrap error on R (resampling the events, calibration held fixed), a
Gaussian-core fit R, and the noise-limited R from the filter variance (σ_E = σ_r |dE/dr| at
the line, where σ_r is the filtered-response noise and dE/dr the calibration slope).

References
----------
.. [1] N. Zobrist, mkidcalculator, https://github.com/zobristnicholas/mkidcalculator
       (GPL-3.0); this module follows ``Loop.compute_energy_calibration``,
       ``Pulse.compute_spectrum``, ``Pulse._compute_fwhm`` and
       ``io.utils.quadratic_spline_roots``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy import special, stats
from scipy.interpolate import BSpline, InterpolatedUnivariateSpline, make_interp_spline
from scipy.optimize import brentq, minimize

__all__ = [
    "energy_calibration",
    "quadratic_spline_roots",
    "kde_fwhm",
    "resolving_power",
    "bootstrap_resolving_power",
    "gaussian_resolving_power",
    "noise_limited_resolving_power",
    "invert_calibration",
    "line_resolutions",
    "FWHM_PER_SIGMA",
]

FWHM_PER_SIGMA: float = 2.0 * np.sqrt(2.0 * np.log(2.0))


def energy_calibration(
    median_responses: Sequence[float],
    energies: Sequence[float],
    *,
    fix_zero: bool = True,
    k: int = 2,
    bc_type: str = "not-a-knot",
) -> BSpline:
    """Response → energy calibration spline (mkidcalculator rule).

    Parameters
    ----------
    median_responses : sequence of float
        Median masked filter response of each single-line file (response units).
    energies : sequence of float
        Their photon energies [eV].
    fix_zero : bool, optional
        Add the point (0, 0).  Default True.
    k : int, optional
        Spline degree.  Default 2.
    bc_type : str, optional
        Boundary condition of ``make_interp_spline``.  Default ``'not-a-knot'``.

    Returns
    -------
    scipy.interpolate.BSpline
        E(r) [eV].
    """
    r = list(median_responses)
    e = list(energies)
    if fix_zero:
        r, e = [0] + r, [0] + e
    r_arr, e_arr = np.array(r), np.array(e)
    r_arr, idx = np.unique(r_arr, return_index=True)
    e_arr = e_arr[idx]
    if r_arr.size < 2:
        raise ValueError("need at least two distinct calibration points")
    return make_interp_spline(r_arr, e_arr, k=k, bc_type=bc_type)


def quadratic_spline_roots(spline) -> NDArray[np.float64]:
    """Roots of a quadratic spline, real parts.

    mkidcalculator ``quadratic_spline_roots`` (``io/utils.py`` L216–225,
    https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/io/utils.py#L216-L225).

    Parameters
    ----------
    spline : scipy.interpolate spline
        Quadratic spline with ``get_knots()`` and ``__call__`` (e.g. the derivative of a
        cubic ``InterpolatedUnivariateSpline``).

    Returns
    -------
    ndarray of float64
        Real parts of the roots found in each knot interval (abscissa units of the spline).
    """
    roots = []
    knots = spline.get_knots()
    for a, b in zip(knots[:-1], knots[1:], strict=False):
        u, v, w = spline(a), spline((a + b) / 2), spline(b)
        t = np.roots([u + w - 2 * v, w - u, 2 * v])
        t = t[np.isreal(t) & (np.abs(t) <= 1)]
        roots.extend((t * (b - a) / 2 + (b + a) / 2).real)
    return np.array(roots, dtype=np.float64)


def kde_fwhm(
    values: NDArray[np.float64],
    bandwidth: float | None = None,
    min_grid: int = 0,
    max_grid: int | None = None,
) -> dict:
    """KDE peak and FWHM of a single-line sample (mkidcalculator ``_compute_fwhm``).

    Parameters
    ----------
    values : ndarray
        Calibrated energies [eV] (or responses; the rule is unit-free except for the
        number of grid points).
    bandwidth : float, optional
        ``gaussian_kde`` ``bw_method`` factor.  Default: Scott's factor with the MAD scale.
    min_grid : int, optional
        Lower bound on the number of grid points.  The stock rule
        int(100 (max − min)/factor) mixes units (the factor is dimensionless), so it gives too
        few points for narrow samples in response units.  Default 0 (stock behaviour).
    max_grid : int, optional
        Upper bound on the number of grid points (the stock rule gives tens of thousands for
        responses in ppm).  Default None (stock behaviour).

    Returns
    -------
    dict
        ``fwhm``, ``peak``, ``factor`` (bw_method), ``kernel_sigma`` (factor·std),
        ``n_grid``, ``x``, ``pdf``.
    """
    e = np.asarray(values, dtype=np.float64)
    sigma = e.std(ddof=1)
    sigma_mad = np.median(np.abs(e - np.median(e))) / stats.norm.ppf(0.75)
    factor = e.size ** (-1 / 5) * sigma_mad / sigma if bandwidth is None else float(bandwidth)
    lo, hi = e.min(), e.max()
    n_grid = max(int(100 * (hi - lo) / factor), int(min_grid))
    if max_grid is not None:
        n_grid = min(n_grid, int(max_grid))
    x = np.linspace(lo, hi, n_grid)
    kde = stats.gaussian_kde(e, bw_method=factor)
    pdf_data = kde(x)
    pdf = InterpolatedUnivariateSpline(x, pdf_data, k=3, ext=1)
    pdf_max = 0.0
    peak_location = 0.0
    for root in quadratic_spline_roots(pdf.derivative()):
        val = float(pdf(root))
        if val > pdf_max:
            pdf_max = val
            peak_location = float(root)
    peak = peak_location if (pdf_max != 0 and peak_location != 0) else np.nan
    shifted = InterpolatedUnivariateSpline(x, pdf_data - pdf_max / 2, k=3, ext=1)
    roots = shifted.roots()
    if roots.size >= 2 and pdf_max != 0 and peak_location != 0:
        idx = np.argsort(np.abs(roots - peak_location))
        r2 = roots[idx[:2]]
        fwhm = float(r2.max() - r2.min())
    else:
        fwhm = np.nan
    return {
        "fwhm": fwhm,
        "peak": peak,
        "factor": float(factor),
        "kernel_sigma": float(factor * sigma),
        "n_grid": int(x.size),
        "x": x,
        "pdf": pdf_data,
    }


def resolving_power(energies: NDArray[np.float64], nominal_energy: float) -> dict:
    """mkidcalculator resolving power R = E_nominal/FWHM of calibrated energies.

    Parameters
    ----------
    energies : ndarray
        Calibrated energies of the masked events [eV].
    nominal_energy : float
        Line energy [eV] (hc/λ).

    Returns
    -------
    dict
        ``R``, ``R_peak`` (= peak/FWHM), ``fwhm``, ``peak``, ``factor``,
        ``kernel_sigma``, ``n_grid``, ``n``.
    """
    k = kde_fwhm(energies)
    return {
        "R": nominal_energy / k["fwhm"],
        "R_peak": k["peak"] / k["fwhm"],
        "fwhm": k["fwhm"],
        "peak": k["peak"],
        "factor": k["factor"],
        "kernel_sigma": k["kernel_sigma"],
        "n_grid": k["n_grid"],
        "n": int(len(energies)),
    }


def bootstrap_resolving_power(
    energies: NDArray[np.float64],
    nominal_energy: float,
    n_boot: int = 200,
    seed: int = 0,
) -> dict:
    """Bootstrap spread of the KDE resolving power (events resampled, calibration fixed).

    Parameters
    ----------
    energies : ndarray
        Calibrated energies [eV].
    nominal_energy : float
        Line energy [eV].
    n_boot : int, optional
        Replicates.  Default 200.
    seed : int, optional
        RNG seed.

    Returns
    -------
    dict
        ``R`` (on the full sample), ``R_boot_mean``, ``R_boot_std``, ``R_boot_p16``,
        ``R_boot_p84``, ``n_boot``.
    """
    e = np.asarray(energies, dtype=np.float64)
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        vals[b] = nominal_energy / kde_fwhm(e[rng.integers(0, e.size, e.size)])["fwhm"]
    r0 = nominal_energy / kde_fwhm(e)["fwhm"]
    return {
        "R": float(r0),
        "R_boot_mean": float(np.nanmean(vals)),
        "R_boot_std": float(np.nanstd(vals, ddof=1)),
        "R_boot_p16": float(np.nanpercentile(vals, 16)),
        "R_boot_p84": float(np.nanpercentile(vals, 84)),
        "n_boot": int(n_boot),
    }


def gaussian_resolving_power(
    values: NDArray[np.float64],
    nominal_energy: float | None = None,
    window_sigma: float = 2.0,
    n_iter: int = 5,
) -> dict:
    """Resolving power from an unbinned truncated-Gaussian fit to the line core.

    Parameters
    ----------
    values : ndarray
        Energies [eV] (or responses).
    nominal_energy : float, optional
        Line energy; None → the fitted mean (calibration-free R = μ/FWHM).
    window_sigma : float, optional
        Half-width of the fit window in units of the current σ.  Default 2.
    n_iter : int, optional
        Window iterations (start: median ± window·σ_MAD).  Default 5.

    Returns
    -------
    dict
        ``R``, ``mu``, ``sigma``, ``fwhm`` (= 2√(2 ln 2) σ), ``n_in_window``, ``window``.

    Notes
    -----
    Maximises the likelihood of a Gaussian truncated to the window [μ_w − kσ_w, μ_w + kσ_w]
    for the events inside it; the window is re-centred on the fit and the fit repeated.
    The low-energy absorption tail of MKID lines only enters through the window edge.
    """
    x = np.asarray(values, dtype=np.float64)
    mu = float(np.median(x))
    sig = float(np.median(np.abs(x - mu)) / stats.norm.ppf(0.75))
    n_in = 0
    lo = hi = mu
    for _ in range(n_iter):
        lo, hi = mu - window_sigma * sig, mu + window_sigma * sig
        sel = x[(x >= lo) & (x <= hi)]
        n_in = sel.size
        if n_in < 10:
            break

        # sufficient statistics: the truncated-Gaussian NLL needs only n, Σx, Σx²
        n_s, s1, s2 = float(n_in), float(sel.sum()), float((sel * sel).sum())

        def nll(p, n_s=n_s, s1=s1, s2=s2, lo=lo, hi=hi):
            m, ls = p
            sd = np.exp(ls)
            z = special.ndtr((hi - m) / sd) - special.ndtr((lo - m) / sd)
            if not z > 0:
                return 1e300
            q = (s2 - 2.0 * m * s1 + n_s * m * m) / (2.0 * sd * sd)
            return n_s * (ls + np.log(z)) + q

        res = minimize(
            nll,
            [mu, np.log(sig)],
            method="Nelder-Mead",
            options={"xatol": 1e-10 * max(abs(mu), 1e-12), "fatol": 1e-9, "maxiter": 4000},
        )
        mu, sig = float(res.x[0]), float(np.exp(res.x[1]))
    fwhm = FWHM_PER_SIGMA * sig
    e_ref = mu if nominal_energy is None else float(nominal_energy)
    return {
        "R": e_ref / fwhm,
        "mu": mu,
        "sigma": sig,
        "fwhm": fwhm,
        "n_in_window": int(n_in),
        "window": [float(lo), float(hi)],
    }


def invert_calibration(calibration: BSpline, energy: float, r_max: float) -> float:
    """Response r with calibration(r) = energy, searched on [0, r_max].

    Parameters
    ----------
    calibration : scipy.interpolate.BSpline
        Energy calibration E(r) [eV].
    energy : float
        Target energy [eV].
    r_max : float
        Upper end of the search bracket (response units); calibration(0) − energy and
        calibration(r_max) − energy must differ in sign.

    Returns
    -------
    float
        Response r (response units), by ``scipy.optimize.brentq``.
    """
    return float(brentq(lambda r: float(calibration(r)) - energy, 0.0, r_max))


def noise_limited_resolving_power(
    response_variance: float,
    calibration: BSpline | None,
    energy: float,
    response_at_line: float | None = None,
) -> dict:
    """Noise-limited (theoretical) resolving power of a filter.

    Parameters
    ----------
    response_variance : float
        Filter response variance σ_r² (``FilterBank.variance``).
    calibration : BSpline or None
        Energy calibration E(r).  None → linear through zero with slope E/r_line
        (calibration-free, single file).
    energy : float
        Line energy [eV].
    response_at_line : float, optional
        Response of the line (median).  Required when ``calibration`` is None; otherwise
        the calibration is inverted at ``energy``.

    Returns
    -------
    dict
        ``R``, ``sigma_E``, ``sigma_r``, ``dE_dr``, ``r_line``.
    """
    sigma_r = float(np.sqrt(response_variance))
    if calibration is None:
        if response_at_line is None:
            raise ValueError("response_at_line is required without a calibration")
        r_line = float(response_at_line)
        dedr = energy / r_line
    else:
        r_max = float(np.max(calibration.t))
        while float(calibration(r_max)) < energy and r_max < 1e6:
            r_max *= 1.5
        r_line = invert_calibration(calibration, energy, r_max)
        dedr = float(calibration.derivative()(r_line))
    sigma_e = sigma_r * abs(dedr)
    return {
        "R": float(energy / (FWHM_PER_SIGMA * sigma_e)),
        "sigma_E": float(sigma_e),
        "sigma_r": sigma_r,
        "dE_dr": float(dedr),
        "r_line": r_line,
    }


def line_resolutions(
    responses: Sequence[NDArray[np.float64]],
    energies: Sequence[float],
    variances: Sequence[float] | None = None,
    *,
    n_boot: int = 0,
    seed: int = 0,
    fix_zero: bool = True,
) -> dict:
    """Calibrate several single-line response samples together and compute R per line.

    Parameters
    ----------
    responses : sequence of ndarray
        Masked filter responses of each line (one file per photon energy).
    energies : sequence of float
        Line energies [eV].
    variances : sequence of float, optional
        Filter response variance of each line's filter (for the noise-limited R).
    n_boot : int, optional
        Bootstrap replicates for the KDE-R error (0: none).
    seed : int, optional
        Bootstrap seed.
    fix_zero : bool, optional
        Include (0, 0) in the calibration.  Default True.

    Returns
    -------
    dict
        ``calibration`` (BSpline), ``points`` [(r, E)], and ``lines``: one dict per line
        with ``energy``, ``median_response``, ``R`` (mkidcalculator KDE), ``fwhm``,
        ``peak``, ``R_gauss``, ``R_noise`` (if variances), ``R_boot_std`` (if n_boot).
    """
    meds = [float(np.median(r)) for r in responses]
    cal = energy_calibration(meds, energies, fix_zero=fix_zero)
    lines = []
    for i, (r, e) in enumerate(zip(responses, energies, strict=True)):
        en = cal(np.asarray(r, dtype=np.float64))
        rp = resolving_power(en, e)
        g = gaussian_resolving_power(en, e)
        d = {
            "energy": float(e),
            "median_response": meds[i],
            "n": int(len(r)),
            "R": rp["R"],
            "R_peak": rp["R_peak"],
            "fwhm": rp["fwhm"],
            "peak": rp["peak"],
            "R_gauss": g["R"],
            "sigma_gauss": g["sigma"],
        }
        if variances is not None:
            d["R_noise"] = noise_limited_resolving_power(variances[i], cal, e)["R"]
        if n_boot > 0:
            b = bootstrap_resolving_power(en, e, n_boot=n_boot, seed=seed + i)
            d["R_boot_std"] = b["R_boot_std"]
        lines.append(d)
    pts = sorted(
        zip(
            [0.0] + meds if fix_zero else meds,
            [0.0] + list(energies) if fix_zero else list(energies),
            strict=True,
        )
    )
    return {"calibration": cal, "points": pts, "lines": lines}
