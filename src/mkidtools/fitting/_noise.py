"""Noise estimation helpers for S21 fitting."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

#: Normal-consistency factor of the median absolute deviation, 1/Φ⁻¹(3/4).
MAD_TO_SIGMA: float = 1.482602218505602
#: var(Δ²x) / σ² for white noise: Δ²x_i = x_{i+1} − 2x_i + x_{i−1}, 1 + 4 + 1.
SECOND_DIFFERENCE_VARIANCE_FACTOR: float = 6.0


def _estimate_sigma(z: NDArray[np.complex128], window: int = 10) -> float:
    """Per-component white-noise σ of one sweep (unbiased; used by ``fit_s21``).

    Parameters
    ----------
    z : ndarray, complex, shape (N,)
        Sweep in frequency order.
    window : int, optional
        Deprecated and ignored.  Accepted so that existing calls keep working;
        it is the window length of the earlier window-minimum estimator
        :func:`_estimate_sigma_min_window`.

    Returns
    -------
    sigma : float
        Scalar noise estimate per real component (same for real and
        imaginary parts): :func:`estimate_sigma` with ``"second_difference"``,
        i.e. :func:`estimate_sigma_second_difference` on the outer quarters
        of the band (the whole sweep when it has fewer than 12 points; the
        standard deviation of the real part below 6 points).

    Notes
    -----
    The earlier window-minimum estimator is deprecated and kept, for
    comparison only, as :func:`_estimate_sigma_min_window`
    (``estimate_sigma(z, "min_window")``).  It is a low-tail order statistic
    of ~N ten-point standard deviations: on unit complex white noise
    (N = 2001) it returns 0.491 ± 0.035 (20 draws), against 1.000 ± 0.019 for
    the second-difference estimator, and its bias varies with the line shape
    inside the windows, so it changes from power to power across a power
    sweep.  Consequences of weighting with the window-minimum σ instead:

    - single-sweep χ² and reduced χ² from
      :func:`~mkidtools.fitting.s21_fit.fit_s21` are inflated: ≈ 4× on
      white noise (1/0.49²), and by a line-shape-dependent factor on real
      sweeps;
    - best-fit values are unaffected (σ is a constant weight per sweep);
    - lmfit uncertainties are unaffected (``scale_covar`` rescales the
      covariance by the reduced χ², which cancels a constant σ);
    - the AIC-based linear-vs-Swenson choice in ``fit_s21`` is unaffected
      (a constant σ rescaling shifts both AICs by the same amount).

    Joint power-sweep fits weighted by the window-minimum σ mis-weight the
    powers against each other (the bias differs between powers).
    """
    return estimate_sigma(z, "second_difference")


def _estimate_sigma_min_window(z: NDArray[np.complex128], window: int = 10) -> float:
    """Earlier window-minimum estimator (deprecated; kept for comparison).

    Uses the minimum-noise sliding window to set a single scalar sigma,
    avoiding the resonance region.  **Biased low** (≈ 0.49σ on white noise;
    see :func:`_estimate_sigma`).  Kept only so that results weighted with it
    can be reproduced and compared (``estimate_sigma(z, "min_window")``).

    A related estimator, with separate σ_I and σ_Q taken from the quietest
    *detrended* 10-point window, is mkidcalculator's
    ``models.utils._compute_sigma`` (``models/utils.py`` L28–43,
    https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/utils.py#L28-L43).

    Parameters
    ----------
    z : ndarray, complex, shape (N,)
    window : int

    Returns
    -------
    sigma : float
        Scalar noise estimate (same for real and imaginary parts).
    """
    N = len(z)
    if 2 * window > N:
        return float(np.std(z.real)) + 1e-30

    stds = np.empty(N - window)
    for i in range(N - window):
        chunk = z[i : i + window]
        stds[i] = np.std(chunk.real, ddof=1) + np.std(chunk.imag, ddof=1)
    return float(np.min(stds) / 2.0) + 1e-30  # per-component


def estimate_sigma_second_difference(
    s21: ArrayLike,
    edge_fraction: float = 0.25,
    *,
    robust: bool = False,
    return_components: bool = False,
) -> float | tuple[float, float]:
    """Per-quadrature white-noise σ from second differences off resonance.

    Parameters
    ----------
    s21 : array_like, complex, shape (N,)
        Sweep in frequency order (raw or calibrated; σ is in its units).
    edge_fraction : float, optional
        Fraction of the band used on *each* side (default 0.25: the outer
        quarters), which keeps the resonance out of the estimate.  Must lie
        in (0, 0.5].
    robust : bool, optional
        Use the median absolute deviation (×1.4826, normal-consistent)
        instead of the RMS of the second differences (default False).  The
        MAD ignores isolated glitches at ~0.7× the statistical efficiency.
    return_components : bool, optional
        Return (σ_re, σ_im) instead of their quadrature mean.

    Returns
    -------
    sigma : float or (float, float)
        σ per real component: √((σ_re² + σ_im²)/2) (default), or the pair.

    Raises
    ------
    ValueError
        If ``edge_fraction`` is outside (0, 0.5] or fewer than 3 points
        fall in each edge.

    Notes
    -----
    For white noise x_i with variance σ², the second difference
    Δ²x_i = x_{i+1} − 2x_i + x_{i−1} has variance (1 + 4 + 1)σ² = 6σ²
    (verified numerically: 6.003 on 2×10⁶ samples), so σ² = var(Δ²x)/6.
    A smooth signal contributes only its second derivative times the step²,
    which off resonance (baseline gain slope, cable delay) is negligible;
    the two edges are differenced separately so the gap between them does
    not enter.  Adjacent second differences are correlated, which lowers
    the precision (≈1.6 % for 4000 points per quadrature) but not the
    expectation.  The differences are centred on their mean (median for
    ``robust``), which removes a constant third-derivative trend.
    """
    z = np.asarray(s21, dtype=np.complex128)
    if not (0.0 < edge_fraction <= 0.5):
        raise ValueError(f"edge_fraction must lie in (0, 0.5], got {edge_fraction}")
    n_edge = int(np.floor(edge_fraction * z.size))
    if n_edge < 3:
        raise ValueError(f"need >= 3 points per edge, got {n_edge} (N = {z.size})")
    parts = [z[:n_edge], z[z.size - n_edge :]]
    d2 = np.concatenate([p[2:] - 2.0 * p[1:-1] + p[:-2] for p in parts])

    def scale(x: NDArray[np.float64]) -> float:
        if robust:
            return MAD_TO_SIGMA * float(np.median(np.abs(x - np.median(x))))
        return float(np.sqrt(np.mean((x - x.mean()) ** 2)))

    k = np.sqrt(SECOND_DIFFERENCE_VARIANCE_FACTOR)
    s_re = scale(d2.real) / k
    s_im = scale(d2.imag) / k
    if return_components:
        return s_re, s_im
    return float(np.sqrt(0.5 * (s_re**2 + s_im**2)))


#: Noise estimators accepted by the joint power-sweep fitter.
NOISE_METHODS: tuple[str, ...] = ("second_difference", "second_difference_robust", "min_window")


def estimate_sigma(s21: ArrayLike, method: str = "second_difference") -> float:
    """Scalar per-component noise σ of one sweep by a named method.

    Parameters
    ----------
    s21 : array_like, complex, shape (N,)
        Sweep in frequency order.
    method : {"second_difference", "second_difference_robust", "min_window"} or callable
        ``"second_difference"`` (default): :func:`estimate_sigma_second_difference`
        on the outer quarters; ``"second_difference_robust"``: the same with
        the MAD; ``"min_window"``: the earlier window-minimum estimator
        :func:`_estimate_sigma_min_window` (deprecated, kept for comparison;
        biased low, see :func:`_estimate_sigma`).  A callable is applied to
        ``s21``.

    Returns
    -------
    sigma : float
        Noise per real component.

    Raises
    ------
    ValueError
        For an unknown method name.
    """
    z = np.asarray(s21, dtype=np.complex128)
    if callable(method):
        return float(method(z))
    if method == "min_window":
        return float(_estimate_sigma_min_window(z))
    if method not in NOISE_METHODS:
        raise ValueError(f"noise must be one of {NOISE_METHODS} or a callable, got {method!r}")
    robust = method == "second_difference_robust"
    if z.size < 6:  # too short for any second difference per edge
        return float(np.std(z.real)) + 1e-30
    frac = 0.25 if z.size >= 12 else 0.5  # short sweeps: use every point
    return float(estimate_sigma_second_difference(z, frac, robust=robust)) + 1e-30
