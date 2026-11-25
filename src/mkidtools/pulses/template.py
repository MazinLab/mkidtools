"""Template helpers: baseline removal, trigger-offset alignment, windows and pulse timing.

mkidcalculator builds its template in two passes (``Pulse.make_template``,
``io/pulse.py`` L556–592,
https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/io/pulse.py#L556-L592):

1. sum the masked, baseline-removed traces (baseline = median of the first 20 % of each
   trace, ``_remove_baseline``), remove the baseline of the sum, normalise the phase
   minimum to −1, trim the window [s/2, −s/2] (s = ``shrink``): the *rough* template;
2. filter the masked phase traces with the rough phase filter; for each trace find the
   filtered maximum k_i on [2, N − 2) and refine it with a least-squares parabola through
   the five samples k_i − 2 … k_i + 2 (vertex offset φ_i); with m = median of the
   unrestricted argmax over traces, shift every trace by δ_i = m − k_i − φ_i with the
   band-limited (rfft phase-ramp) shift x(t) → x(t − δ_i) (``_offset_correction``,
   ``io/pulse.py`` L1385–1418,
   https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/io/pulse.py#L1385-L1418);
   sum, remove the baseline, normalise, trim.

Because the shift is linear, Σ_i shift_δi(x_i) = irfft(e^{−2πiνm} Σ_i X_i e^{2πiν(k_i+φ_i)}),
so the engine accumulates the aligned sum in the frequency domain during the same pass that
measures k_i and φ_i, without storing traces.

References
----------
.. [1] N. Zobrist, mkidcalculator, https://github.com/zobristnicholas/mkidcalculator
       (GPL-3.0); this module follows ``Pulse.make_template``, ``Pulse._remove_baseline``
       and ``Pulse._offset_correction``.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "remove_baseline",
    "quad5_vertex",
    "alignment_peaks",
    "window_start",
    "efold_time",
    "edge_crossing",
]


def remove_baseline(traces: NDArray[np.float64]) -> NDArray[np.float64]:
    """Subtract the median of the first ⌊N/5⌋ samples along the last axis (copy).

    Parameters
    ----------
    traces : ndarray, shape (..., N)

    Returns
    -------
    ndarray
        ``traces − median(traces[..., :N//5])`` (mkidcalculator ``_remove_baseline``).
    """
    ind = int(np.floor(traces.shape[-1] / 5))
    return traces - np.median(traces[..., :ind], axis=-1, keepdims=True)


def quad5_vertex(y: NDArray[np.float64]) -> NDArray[np.float64]:
    """Vertex offset of the least-squares parabola through 5 equispaced samples.

    Parameters
    ----------
    y : ndarray, shape (..., 5)
        Samples at offsets −2 … 2.

    Returns
    -------
    ndarray
        −b/(2a) of y ≈ a x² + b x + c, i.e. ``numpy.polyfit([-2,...,2], y, 2)``'s vertex:
        a = (Σx²y − 2Σy)/14, b = Σxy/10.
    """
    x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    sy = y.sum(axis=-1)
    sxy = (y * x).sum(axis=-1)
    sx2y = (y * x * x).sum(axis=-1)
    a = (sx2y - 2.0 * sy) / 14.0
    b = sxy / 10.0
    with np.errstate(divide="ignore", invalid="ignore"):
        return -b / (2.0 * a)


def alignment_peaks(filtered: NDArray[np.float64]) -> dict[str, NDArray]:
    """mkidcalculator trigger-offset quantities of rough-filtered phase traces.

    Parameters
    ----------
    filtered : ndarray, shape (n, N)
        Phase traces filtered with the rough phase filter (mkidcalculator output indexing:
        positive peak).

    Returns
    -------
    dict
        ``argmax_full`` (n,) argmax over all samples (feeds the median m), ``peak_ind``
        (n,) argmax over [2, N − 2), ``frac`` (n,) 5-point parabolic vertex offset.
    """
    y = np.asarray(filtered, dtype=np.float64)
    n, N = y.shape
    full = np.argmax(y, axis=1)
    pk = np.argmax(y[:, 2:-2], axis=1) + 2
    idx = pk[:, None] + np.arange(-2, 3)[None, :]
    frac = quad5_vertex(y[np.arange(n)[:, None], idx])
    return {"argmax_full": full, "peak_ind": pk, "frac": frac}


def window_start(n_samples: int, length: int, pre_fraction: float = 0.5) -> int:
    """First sample of a template window of ``length`` around the record centre.

    Parameters
    ----------
    n_samples : int
        Record length N.
    length : int
        Window length L ≤ N.
    pre_fraction : float, optional
        Fraction of the window before the record centre N//2.  0.5 reproduces
        mkidcalculator's ``template[:, s//2 : -s//2]`` (s = N − L) for even N and L.

    Returns
    -------
    int
        N//2 − round(pre_fraction·L), validated to keep the window inside the record.
    """
    s = n_samples // 2 - int(round(pre_fraction * length))
    if s < 0 or s + length > n_samples:
        raise ValueError(f"window of length {length} does not fit a record of {n_samples}")
    return s


def efold_time(t: NDArray[np.float64], polarity: int, dt: float, smooth: int = 3) -> float:
    """1/e decay time of a template channel after its pulse extreme [s].

    Parameters
    ----------
    t : ndarray
        Template channel (baseline ≈ 0).
    polarity : int
        −1 for a negative-going pulse, +1 for positive.
    dt : float
        Sample spacing [s].
    smooth : int, optional
        Boxcar length applied before the search (odd).  Default 3.

    Returns
    -------
    float
        Time from the extreme to the first (linearly interpolated) crossing of
        extreme/e.  NaN if it never decays that far.
    """
    y = polarity * np.asarray(t, dtype=np.float64)
    if smooth > 1:
        y = np.convolve(y, np.ones(smooth) / smooth, mode="same")
    k = int(np.argmax(y))
    lvl = y[k] / np.e
    after = np.flatnonzero(y[k:] < lvl)
    if after.size == 0:
        return float("nan")
    j = k + int(after[0])
    y0, y1 = y[j - 1], y[j]
    frac = (y0 - lvl) / (y0 - y1) if y0 != y1 else 0.0
    return float((j - 1 + frac - k) * dt)


def edge_crossing(t: NDArray[np.float64], polarity: int, level: float) -> float:
    """Sub-sample index of the rising-edge crossing of ``level`` × extreme.

    Parameters
    ----------
    t : ndarray
        Pulse (baseline ≈ 0).
    polarity : int
        Pulse sign.
    level : float
        Fraction of the extreme (e.g. 0.1, 0.5).

    Returns
    -------
    float
        Index (linear interpolation) of the last sample before the extreme that is below
        ``level`` of it, i.e. the onset (level 0.1) or half-rise (0.5) point.
    """
    y = polarity * np.asarray(t, dtype=np.float64)
    k = int(np.argmax(y))
    thr = level * y[k]
    j = k
    while j > 0 and y[j] > thr:
        j -= 1
    y0, y1 = y[j], y[j + 1]
    return float(j + (thr - y0) / (y1 - y0)) if y1 != y0 else float(j)
