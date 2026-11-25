"""Per-trace mask metrics (vectorised mkidcalculator ``characterize_traces``) and the
source-on changepoint that separates the dark-count prologue of a pulse run.

mkidcalculator computes its metrics trace by trace in Python loops
(``Pulse.characterize_traces``, ``io/pulse.py`` L1079–1151,
https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/io/pulse.py#L1079-L1151);
here they are vectorised over a block of traces and split
into the part that needs only the trace (:func:`peak_metrics`) and the part that needs two
file-global quantities, the most common peak index and the global peak offset
(:func:`global_peak_offset`, :func:`prepulse_postpulse_metrics`).  The streaming engine
computes the first part in one pass and the second in the next.

Definitions (p = phase trace, negative-going; k = peak index; o = global peak offset):

- ``peak_index`` k = argmin p;  ``peak_height`` = p[k];
- per-trace offset o_i = k − (last strict local maximum of p[:k]) (0 if none); the global
  o = min(max_i o_i, mode(k)//2 − 1);
- ``prepulse_rms`` = population rms of p[:k − o] (+inf if k < 2o);
- ``prepulse_mean`` = mean(p[:k − o]) − median over all traces of p[:, :mode(k) − 2o]
  (+inf if k < 2o);
- ``postpulse_min_slope`` = min(diff(p[k + o:])) · f_s · 10⁶ (−inf if k + 2o > T − 1).
  f_s is in Hz, so this is min(diff)·8×10¹¹ at 0.8 MHz: these mkidcalculator ("stock")
  units are kept so that its thresholds (e.g. −3×10¹¹) mean the same thing;
- ``integral`` = Σ (p − median(p)) per trace.

Each ``mask_*`` method of mkidcalculator (``Pulse.mask_peak_index`` …
``Pulse.mask_integral``, ``io/pulse.py`` L1153–1231,
https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/io/pulse.py#L1153-L1231)
rejects a trace whose metric is strictly outside [min, max]; :func:`apply_masks` does the same
and ANDs them.

The default windows of :class:`MaskSettings` are starting values, not universal constants;
see its docstring and :meth:`MaskSettings.for_record`.

References
----------
.. [1] N. Zobrist, mkidcalculator, https://github.com/zobristnicholas/mkidcalculator
       (GPL-3.0); this module follows ``Pulse.characterize_traces`` and the
       ``Pulse.mask_*`` methods.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "MaskSettings",
    "RelativeMaskRule",
    "check_peak_index_window",
    "photopeak_mode",
    "peak_metrics",
    "global_peak_offset",
    "prepulse_postpulse_metrics",
    "apply_masks",
    "otsu_threshold",
    "source_on_changepoint",
    "StreamingMedian",
]


@dataclass(frozen=True)
class MaskSettings:
    """Mask windows (mkidcalculator semantics: keep min ≤ metric ≤ max).

    The defaults are starting values that suit a typical analog-readout record: 4000 samples
    with the trigger near the record centre (sample 2000) and photon pulses whose phase depth
    is of order 1 rad (here between 0.8 and 2.5 rad).  They should be checked on each dataset,
    e.g. against histograms of the metrics.  :meth:`for_record` places the peak-index window
    for other record lengths, and :class:`RelativeMaskRule` rescales the height, slope and rms
    windows to another photopeak depth and noise level.  A field set to None disables that
    mask.

    Attributes
    ----------
    peak_height : tuple of float or None
        (min, max) of the phase minimum [rad].  Default (−2.5, −0.8).
    postpulse_min_slope : float or None
        Minimum of ``postpulse_min_slope`` (stock units, see module docstring).  Default
        −3×10¹¹.
    prepulse_rms : float or None
        Maximum pre-pulse rms [rad].  Default 0.08.
    peak_index : tuple of int or None
        (min, max) sample index of the phase minimum.  Default (1800, 2200), i.e. ±200
        samples around the trigger of a 4000-sample record; see :meth:`for_record`.
    prepulse_mean : tuple of float or None
        Optional (min, max) window on ``prepulse_mean``.  None.
    integral : tuple of float or None
        Optional (min, max) window on ``integral``.  None.
    """

    peak_height: tuple[float, float] | None = (-2.5, -0.8)
    postpulse_min_slope: float | None = -3e11
    prepulse_rms: float | None = 0.08
    peak_index: tuple[int, int] | None = (1800, 2200)
    prepulse_mean: tuple[float, float] | None = None
    integral: tuple[float, float] | None = None

    def to_dict(self) -> dict:
        """JSON-serialisable dict."""
        return asdict(self)

    @classmethod
    def for_record(
        cls,
        n_samples: int,
        window: tuple[int, int] = (-20, 60),
        *,
        loose: bool = False,
        **overrides,
    ) -> MaskSettings:
        """Mask windows with the peak-index window placed around the trigger of a record.

        The default ``peak_index`` (1800, 2200) assumes 4000-sample records triggered at
        sample 2000; on records of another length it can reject every event.  This
        constructor centres the window on the trigger, taken to be sample ``n_samples // 2``
        (the convention of the analog readout and of :func:`reduce_pulse_file`).

        Parameters
        ----------
        n_samples : int
            Record length [samples].
        window : tuple of int, optional
            (start, stop) of the phase-minimum index window relative to the trigger
            [samples].  Default (−20, 60) (−25 µs … +75 µs at 0.8 MS/s): a narrow window
            that admits pulses peaking from just before the trigger to a few tens of samples
            after it.
        loose : bool, optional
            If True, switch off every other window (peak height, post-pulse slope, pre-pulse
            rms) and keep only the peak-index window, e.g. for a first look at a dataset whose
            pulse depths are not yet known.  Default False (the stock windows are kept).
        **overrides
            Any other :class:`MaskSettings` field, applied last (also overrides
            ``peak_index``).

        Returns
        -------
        MaskSettings
            ``peak_index = (n_samples//2 + window[0], n_samples//2 + window[1])``.

        Examples
        --------
        >>> MaskSettings.for_record(2000).peak_index
        (980, 1060)
        >>> MaskSettings.for_record(4000, (-200, 200)).peak_index  # the stock window
        (1800, 2200)
        """
        n_samples = int(n_samples)
        if n_samples < 1:
            raise ValueError(f"n_samples must be positive, got {n_samples}")
        lo, hi = int(window[0]), int(window[1])
        if lo > hi:
            raise ValueError(f"window start {lo} exceeds its stop {hi}")
        c = n_samples // 2
        kw: dict = {"peak_index": (c + lo, c + hi)}
        if loose:
            kw.update(peak_height=None, postpulse_min_slope=None, prepulse_rms=None)
        kw.update(overrides)
        return cls(**kw)


@dataclass(frozen=True)
class RelativeMaskRule:
    """Default masks rescaled to another file's photopeak depth and phase noise.

    The reference values μ_ref = −1.50 rad (photopeak phase depth) and σ_ref = 0.0462 rad
    (noise-record phase rms) describe a file for which the stock :class:`MaskSettings`
    windows are appropriate.  A resonator whose photopeaks are several times deeper, and
    whose phase noise is larger, would lose most of its photons to fixed windows.  For a file
    with photopeak depth μ (mode of the post-prologue phase minima) and phase-noise rms σ,
    with r = μ/μ_ref and q = σ/σ_ref:

    - peak height window × r (both ends);
    - pre-pulse rms maximum × q;
    - post-pulse minimum slope × max(r, q) (a pile-up step scales with the pulses, the
      noise floor of the metric with σ);
    - peak-index window and the optional windows unchanged.

    At the reference depth and noise the rule returns the stock windows.  Like the stock
    windows, the reference values are starting values and should be checked on each dataset.

    Attributes
    ----------
    reference : MaskSettings
        Stock windows (default ``MaskSettings()``).
    mu_ref : float
        Photopeak phase depth of the reference file [rad] (negative).
    sigma_ref : float
        Noise-record phase rms of the reference file [rad].
    """

    reference: MaskSettings = MaskSettings()
    mu_ref: float = -1.50
    sigma_ref: float = 0.0462

    def scaled(self, mu: float, sigma: float) -> MaskSettings:
        """Windows for a file with photopeak depth ``mu`` [rad] and phase-noise rms ``sigma``."""
        ref = self.reference
        r = float(mu) / self.mu_ref
        q = float(sigma) / self.sigma_ref
        if not (r > 0 and q > 0):
            raise ValueError(f"invalid scale factors r={r}, q={q}")
        ph = None if ref.peak_height is None else (ref.peak_height[0] * r, ref.peak_height[1] * r)
        rms = None if ref.prepulse_rms is None else ref.prepulse_rms * q
        slope = None if ref.postpulse_min_slope is None else ref.postpulse_min_slope * max(r, q)
        return MaskSettings(
            peak_height=ph,
            postpulse_min_slope=slope,
            prepulse_rms=rms,
            peak_index=ref.peak_index,
            prepulse_mean=ref.prepulse_mean,
            integral=ref.integral,
        )

    def to_dict(self) -> dict:
        """JSON-serialisable dict."""
        return {
            "reference": self.reference.to_dict(),
            "mu_ref": self.mu_ref,
            "sigma_ref": self.sigma_ref,
        }


def check_peak_index_window(masks: MaskSettings, n_samples: int, name: str = "masks") -> None:
    """Raise if a peak-index window cannot pass a pulse triggered at ``n_samples // 2``.

    Parameters
    ----------
    masks : MaskSettings
        Windows to check (``peak_index`` None passes).
    n_samples : int
        Record length [samples]; the trigger is at sample ``n_samples // 2``.
    name : str, optional
        Name used in the error message.

    Raises
    ------
    ValueError
        If ``masks.peak_index`` lies entirely outside [0, n_samples) or does not contain the
        trigger sample n_samples // 2.  Either way the peak-index mask would reject (almost)
        every photon pulse, e.g. the stock window (1800, 2200) on 2000-sample records.
    """
    w = masks.peak_index
    if w is None:
        return
    lo, hi = int(w[0]), int(w[1])
    T = int(n_samples)
    c = T // 2
    hint = (
        f"use MaskSettings.for_record({T}, window=(start, stop)) to place the window around "
        f"the trigger at sample {c}"
    )
    if hi < 0 or lo > T - 1:
        raise ValueError(
            f"{name}.peak_index={tuple(w)} lies outside the record [0, {T}): every event "
            f"would be rejected; {hint}"
        )
    if not lo <= c <= hi:
        raise ValueError(
            f"{name}.peak_index={tuple(w)} does not contain the trigger sample {c} of "
            f"{T}-sample records: photon pulses would be rejected; {hint}"
        )


def photopeak_mode(peak_height: NDArray[np.float64], max_samples: int = 20000) -> float:
    """Most probable phase minimum of a run (the photopeak depth) [rad].

    Parameters
    ----------
    peak_height : ndarray
        Phase minima of the post-prologue triggers.
    max_samples : int, optional
        Evenly thinned to at most this many values for the density estimate.

    Returns
    -------
    float
        Argmax of a Gaussian KDE (Scott bandwidth) on [0.5, 99.5] percentiles.
    """
    from scipy.stats import gaussian_kde

    x = np.asarray(peak_height, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size > max_samples:
        x = x[:: int(np.ceil(x.size / max_samples))]
    lo, hi = np.percentile(x, [0.5, 99.5])
    grid = np.linspace(lo, hi, 4000)
    return float(grid[np.argmax(gaussian_kde(x)(grid))])


def peak_metrics(p: NDArray[np.float64]) -> dict[str, NDArray]:
    """Trace-local metrics of a block of phase traces.

    Parameters
    ----------
    p : ndarray, shape (n, T)
        Phase traces (negative-going pulses), float64.

    Returns
    -------
    dict
        ``peak_index`` (int64), ``peak_height``, ``peak_offset_i`` (int64, the per-trace
        offset o_i), ``integral``, ``trace_min`` and ``trace_max`` (float64), each shape
        (n,).

    Notes
    -----
    o_i reproduces ``scipy.signal.argrelmax(p[i, :k])`` (strict comparison,
    ``mode='clip'``): the candidate maxima are 1 ≤ j ≤ k − 2.
    """
    p = np.asarray(p, dtype=np.float64)
    n, T = p.shape
    k = np.argmin(p, axis=1)
    height = p[np.arange(n), k]
    m = (p[:, 1:-1] > p[:, :-2]) & (p[:, 1:-1] > p[:, 2:])  # position j = col + 1
    j = np.arange(1, T - 1)
    m &= j[None, :] <= (k[:, None] - 2)
    has = m.any(axis=1)
    last_j = (T - 2) - np.argmax(m[:, ::-1], axis=1)
    offset = np.where(has, k - last_j, 0).astype(np.int64)
    integral = (p - np.median(p, axis=-1, keepdims=True)).sum(axis=-1)
    return {
        "peak_index": k.astype(np.int64),
        "peak_height": height,
        "peak_offset_i": offset,
        "integral": integral,
        "trace_min": height.copy(),
        "trace_max": p.max(axis=1),
    }


def global_peak_offset(
    peak_offset_i: NDArray[np.integer], peak_index: NDArray[np.integer]
) -> tuple[int, int]:
    """File-global peak offset and most common peak index (mkidcalculator rule).

    Parameters
    ----------
    peak_offset_i : ndarray of int
        Per-trace offsets o_i of all traces of the file.
    peak_index : ndarray of int
        Peak indices of all traces.

    Returns
    -------
    mode : int
        Most common peak index (smallest one on ties, as ``scipy.stats.mode``).
    offset : int
        min(max_i o_i, mode//2 − 1).
    """
    k = np.asarray(peak_index, dtype=np.int64)
    mode = int(np.argmax(np.bincount(k - k.min())) + k.min())
    offset = int(min(np.max(peak_offset_i), mode // 2 - 1))
    return mode, offset


def prepulse_postpulse_metrics(
    p: NDArray[np.float64],
    peak_index: NDArray[np.integer],
    offset: int,
    sample_rate: float,
) -> dict[str, NDArray[np.float64]]:
    """Pre-pulse rms / mean and post-pulse minimum slope, given the global offset.

    Parameters
    ----------
    p : ndarray, shape (n, T)
        Phase traces.
    peak_index : ndarray of int, shape (n,)
        Their peak indices.
    offset : int
        Global peak offset o (:func:`global_peak_offset`).
    sample_rate : float
        Sampling rate [Hz] (enters the stock slope units).

    Returns
    -------
    dict
        ``prepulse_rms``, ``prepulse_mean_raw`` (mean of p[:k − o], before subtracting the
        file-global pre-pulse median), ``postpulse_min_slope``; float64, shape (n,).
    """
    p = np.asarray(p, dtype=np.float64)
    n, T = p.shape
    k = np.asarray(peak_index, dtype=np.int64)
    o = int(offset)
    j = np.arange(T)
    stop = k - o
    pre_ok = ~(k < 2 * o)
    w = j[None, :] < stop[:, None]
    cnt = np.where(pre_ok, stop, 1).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(w, p, 0.0).sum(axis=1) / np.where(stop > 0, cnt, np.nan)
        dev = np.where(w, p - mean[:, None], 0.0)
        rms = np.sqrt((dev * dev).sum(axis=1) / np.where(stop > 0, cnt, np.nan))
    rms = np.where(pre_ok, rms, np.inf)
    mean = np.where(pre_ok, mean, np.inf)
    d = np.diff(p, axis=1)
    start = k + o
    md = np.where(j[None, : T - 1] >= start[:, None], d, np.inf).min(axis=1)
    slope = md * sample_rate * 1e6
    post_bad = (k + 2 * o > T - 1) | (start > T - 2)
    slope = np.where(post_bad, -np.inf, slope)
    return {"prepulse_rms": rms, "prepulse_mean_raw": mean, "postpulse_min_slope": slope}


def apply_masks(metrics: dict[str, NDArray], settings: MaskSettings) -> dict[str, NDArray]:
    """Individual and combined masks (True = keep), mkidcalculator semantics.

    Parameters
    ----------
    metrics : dict
        Must hold the metrics named in ``settings`` that are not None.
    settings : MaskSettings

    Returns
    -------
    dict of bool arrays
        One entry per active mask plus ``final`` (their AND).
    """
    n = len(next(iter(metrics.values())))
    out: dict[str, NDArray] = {}
    if settings.peak_height is not None:
        lo, hi = settings.peak_height
        v = metrics["peak_height"]
        out["peak_height"] = ~((v < lo) | (v > hi))
    if settings.postpulse_min_slope is not None:
        v = metrics["postpulse_min_slope"]
        out["postpulse_min_slope"] = ~(v < settings.postpulse_min_slope)
    if settings.prepulse_rms is not None:
        out["prepulse_rms"] = ~(metrics["prepulse_rms"] > settings.prepulse_rms)
    if settings.peak_index is not None:
        lo, hi = settings.peak_index
        v = metrics["peak_index"]
        out["peak_index"] = ~((v < lo) | (v > hi))
    if settings.prepulse_mean is not None:
        lo, hi = settings.prepulse_mean
        v = metrics["prepulse_mean"]
        out["prepulse_mean"] = ~((v < lo) | (v > hi))
    if settings.integral is not None:
        lo, hi = settings.integral
        v = metrics["integral"]
        out["integral"] = ~((v < lo) | (v > hi))
    final = np.ones(n, dtype=bool)
    for v in out.values():
        final &= v
    out["final"] = final
    return out


def otsu_threshold(x: NDArray[np.float64], bins: int = 256, clip: float = 0.5) -> float:
    """Otsu's two-class threshold of a 1-D sample.

    Parameters
    ----------
    x : ndarray
        Sample (finite values used).
    bins : int, optional
        Histogram bins.  Default 256.
    clip : float, optional
        Percentile clipped from each end before histogramming.  Default 0.5.

    Returns
    -------
    threshold : float
        Bin edge maximising the between-class variance.
    """
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    lo, hi = np.percentile(x, [clip, 100 - clip])
    h, e = np.histogram(x, bins=bins, range=(lo, hi))
    c = 0.5 * (e[1:] + e[:-1])
    w0 = np.cumsum(h)
    w1 = w0[-1] - w0
    m0 = np.cumsum(h * c)
    mt = m0[-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        mu0 = m0 / w0
        mu1 = (mt - m0) / w1
        between = w0 * w1 * (mu0 - mu1) ** 2
    between[~np.isfinite(between)] = -1
    return float(e[np.argmax(between) + 1])


def source_on_changepoint(
    peak_height: NDArray[np.float64],
    *,
    threshold: float | None = None,
    search_max: int | None = None,
    min_lr: float = 50.0,
) -> dict:
    """Locate the source-on changepoint of a pulse run from pulse height vs index.

    The first few hundred triggers of every run are IR background counts recorded before
    the optical source was switched on.  With s_i = [peak_height_i < threshold] (a
    "photon-like" trigger; the threshold separates the photopeak from the smaller dark
    counts, Otsu by default), the changepoint k̂ is the maximum-likelihood single change
    in the Bernoulli rate of s, restricted to an increase and to k ≤ ``search_max``.

    Parameters
    ----------
    peak_height : ndarray
        Phase minimum of every trace, in trigger order [rad].
    threshold : float, optional
        Height threshold [rad] (negative-going pulses).  None → :func:`otsu_threshold`.
    search_max : int, optional
        Largest changepoint considered.  Default: half the run.
    min_lr : float, optional
        Minimum likelihood-ratio statistic 2ΔlnL for a changepoint; below it no dark
        prologue is flagged (k̂ = 0).  Default 50.

    Returns
    -------
    dict
        ``index`` (first source-on trigger; triggers [0, index) are dark), ``lr``,
        ``rate_dark``, ``rate_on`` (photon-like fractions before / after),
        ``threshold``, ``search_max``.
    """
    ph = np.asarray(peak_height, dtype=np.float64)
    n = ph.size
    thr = otsu_threshold(ph) if threshold is None else float(threshold)
    s = (ph < thr).astype(np.float64)
    K = n // 2 if search_max is None else int(min(search_max, n - 1))
    c = np.cumsum(s)
    tot = c[-1]

    def ll(cnt, m):
        with np.errstate(divide="ignore", invalid="ignore"):
            p = cnt / m
            a = np.where(cnt > 0, cnt * np.log(p), 0.0)
            b = np.where(m - cnt > 0, (m - cnt) * np.log1p(-p), 0.0)
        return a + b

    k = np.arange(1, K + 1)
    c1 = c[k - 1]
    n1 = k.astype(np.float64)
    c2 = tot - c1
    n2 = n - n1
    L = ll(c1, n1) + ll(c2, n2)
    up = (c1 / n1) < (c2 / n2)
    L = np.where(up, L, -np.inf)
    L0 = float(ll(np.array(tot), np.array(float(n))))
    if not np.any(np.isfinite(L)):
        return {
            "index": 0,
            "lr": 0.0,
            "rate_dark": float("nan"),
            "rate_on": float(tot / n),
            "threshold": thr,
            "search_max": K,
        }
    i = int(np.argmax(L))
    lr = 2.0 * (float(L[i]) - L0)
    idx = int(k[i]) if lr >= min_lr else 0
    return {
        "index": idx,
        "lr": lr,
        "rate_dark": float(c1[i] / n1[i]),
        "rate_on": float(c2[i] / n2[i]),
        "threshold": thr,
        "search_max": K,
        "candidate_index": int(k[i]),
    }


class StreamingMedian:
    """Exact median of a stream of values in two passes (histogram, then refinement).

    Pass A: :meth:`add_histogram` blocks over a fixed range.  :meth:`plan` picks value
    bounds that contain the middle order statistic(s).  Pass B: :meth:`add_refine` the same
    stream again; it counts values below the bounds and keeps those inside them.
    :meth:`result` returns exactly what ``numpy.median`` of the concatenated stream returns
    (mean of the two middle values for an even count).

    Parameters
    ----------
    lo, hi : float
        Histogram range (values outside are counted in under/overflow).
    bins : int, optional
        Histogram bins.  Default 2**16.
    """

    def __init__(self, lo: float, hi: float, bins: int = 1 << 16) -> None:
        if not hi > lo:
            hi = lo + 1.0
        self.edges = np.linspace(lo, hi, bins + 1)
        self.hist = np.zeros(bins + 2, dtype=np.int64)  # [under, bins..., over]
        self.n = 0
        self._bounds: tuple[float, float] | None = None
        self._below = 0
        self._kept: list[NDArray[np.float64]] = []

    def add_histogram(self, v: NDArray[np.float64]) -> None:
        """Pass A: histogram a block."""
        v = np.asarray(v, dtype=np.float64).ravel()
        self.n += v.size
        idx = np.searchsorted(self.edges, v, side="right")  # 0: under; bins+1: over/at hi
        self.hist += np.bincount(idx, minlength=self.hist.size)[: self.hist.size]

    def plan(self) -> tuple[float, float]:
        """Choose refinement bounds [lo, hi) holding the middle order statistic(s)."""
        if self.n == 0:
            raise ValueError("no data")
        ranks = (self.n // 2 - 1, self.n // 2) if self.n % 2 == 0 else (self.n // 2,)
        cum = np.cumsum(self.hist)
        b = [int(np.searchsorted(cum, r, side="right")) for r in ranks]
        e = np.concatenate(([-np.inf], self.edges, [np.inf]))
        lo, hi = e[min(b)], e[max(b) + 1]
        self._bounds = (float(lo), float(hi))
        self._below = 0
        self._kept = []
        return self._bounds

    def add_refine(self, v: NDArray[np.float64]) -> None:
        """Pass B: refine with the same stream."""
        if self._bounds is None:
            raise RuntimeError("call plan() first")
        lo, hi = self._bounds
        v = np.asarray(v, dtype=np.float64).ravel()
        self._below += int(np.count_nonzero(v < lo))
        sel = v[(v >= lo) & (v < hi)]
        if sel.size:
            self._kept.append(sel.copy())

    def result(self) -> float:
        """Exact median of the stream."""
        kept = np.sort(np.concatenate(self._kept)) if self._kept else np.empty(0)
        ranks = (self.n // 2 - 1, self.n // 2) if self.n % 2 == 0 else (self.n // 2,)
        vals = []
        for r in ranks:
            i = r - self._below
            if not 0 <= i < kept.size:
                raise RuntimeError("refinement bounds missed the median (stream changed?)")
            vals.append(kept[i])
        return float(np.mean(vals))
