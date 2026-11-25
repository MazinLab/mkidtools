"""Noise spectra and optimal filters (mkidcalculator-equivalent, FFT-circular application).

Noise spectra
-------------
:class:`PSDAccumulator` averages one-sided Welch spectra over noise rows exactly as
mkidcalculator ``Noise.compute_psd`` (``io/noise.py`` L344–424,
https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/io/noise.py#L344-L424):
``scipy.signal.welch`` / ``csd`` with a Hann window, 50 % overlap, constant detrend, density
scaling, one segment length ``nperseg`` = filter length L, applied to each record row and
averaged.  The cross spectrum of channels (c₀, c₁) is ``csd(x=c₁, y=c₀)`` = ⟨C₀C₁*⟩,
mkidcalculator's ``pd_psd = csd(d, p)``, so the noise matrix is

    J(f) = [[S₀₀, S₀₁], [S₀₁*, S₁₁]],     S₀₁ = ⟨C₀ C₁*⟩.

Optimal filters
---------------
:func:`make_filter_bank` reproduces ``Pulse.make_filters`` (``io/pulse.py`` L594–652,
https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/io/pulse.py#L594-L652).
For a template t (2, L) with rfft T_k:

- 2-D filter: t is normalised by |e₀ + e₁| (e_c the pulse extreme of channel c, the minimum
  for mkidcalculator's negative-going channels); per bin k ≥ 1 the filter solves
  J_kᵀ F_k = T_k* (so that Σ_c F_c X_c = T^† J⁻¹ X), F_0 = 0;
- 1-D filter of channel c: t_c/|e_c|, F_k = T_k*/S_cc(k), F_0 = 0;
- variance of the amplitude estimate: σ² = f_s L / (4 Re Σ_k F_k·T_k) (one-sided sum,
  mkidcalculator's ``_optimal_filter_var``);
- normalisation: the time-domain filter f = irfft(F) is divided by the maximum of the
  wrap-padded filtered template, so a pulse A·t has response A and σ² is the response
  variance.

Application.  mkidcalculator filters a trace x (length N) with ``fftconvolve`` of the
wrap-padded trace (``Pulse.apply_filter`` and ``_pad_data``, ``io/pulse.py`` L972–1019 and
L1444–1450,
https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/io/pulse.py#L972-L1019,
https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/io/pulse.py#L1444-L1450:
pad_front = L − L//2 − 1, pad_back = L//2, mode 'valid'), which is exactly the circular
convolution of x with f (zero-padded to N) advanced by pad_back:

    y[n] = (x ⊛ f)[(n + pad_back) mod N].

Here it is evaluated with length-N FFTs, so one rfft per trace and channel serves every
filter and every filter length.  The response is max_n y[n] (the stock rule: no search
window) and the arrival time is its argmax refined by a 3-point parabola.

References
----------
.. [1] N. Zobrist, mkidcalculator, https://github.com/zobristnicholas/mkidcalculator
       (GPL-3.0); this module follows ``Noise.compute_psd`` and ``Pulse.make_filters``,
       and reproduces the filter application of ``Pulse.apply_filter`` with FFTs.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "PSDAccumulator",
    "welch_spectrum",
    "FilterBank",
    "make_filter_bank",
    "pulse_extreme",
    "circular_responses",
    "parabolic_vertex",
]


def _hann(L: int) -> NDArray[np.float64]:
    """Periodic Hann window (``scipy.signal.get_window('hann', L)``)."""
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(L) / L)


def _welch_fft(x: NDArray[np.float64], L: int) -> NDArray[np.complex128]:
    """rfft of the Hann-windowed, mean-removed, 50 %-overlapping segments of x (scipy layout).

    Segments start at 0, L − L//2, …; their number is (len(x) − L//2)//(L − L//2), as
    ``scipy.signal.csd`` with the default ``noverlap = L//2`` and no padding.
    """
    x = np.asarray(x, dtype=np.float64)
    step = L - L // 2
    nseg = (x.size - L // 2) // step
    seg = np.lib.stride_tricks.sliding_window_view(x, L)[::step][:nseg]
    seg = seg - seg.mean(axis=1, keepdims=True)
    return np.fft.rfft(seg * _hann(L), axis=1)


def welch_spectrum(
    x: NDArray[np.float64], y: NDArray[np.float64] | None, L: int, fs: float
) -> tuple[NDArray[np.float64], NDArray]:
    """One-sided density spectrum ⟨X Y*⟩ (y None: auto spectrum of x).

    Parameters
    ----------
    x, y : ndarray
        Real timestreams of equal length (y = None for the auto spectrum).
    L : int
        Segment length.
    fs : float
        Sampling rate [Hz].

    Returns
    -------
    f : ndarray
        Frequencies [Hz].
    S : ndarray
        ``scipy.signal.welch(x)`` (y None) or ``scipy.signal.csd(y, x)`` with Hann window,
        50 % overlap, constant detrend and density scaling.
    """
    X = _welch_fft(x, L)
    scale = 1.0 / (fs * float(np.sum(_hann(L) ** 2)))
    if y is None:
        s = (X.real**2 + X.imag**2).mean(axis=0) * scale
    else:
        s = (X * np.conj(_welch_fft(y, L))).mean(axis=0) * scale
    s[1 : -1 if L % 2 == 0 else None] *= 2
    return np.fft.rfftfreq(L, 1.0 / fs), s


class PSDAccumulator:
    """Row-averaged Welch auto/cross spectra for several channel pairs and segment lengths.

    Parameters
    ----------
    pairs : sequence of (str, str)
        Channel pairs; (c, c) gives the auto spectrum, (c₀, c₁) the cross ⟨C₀C₁*⟩.
    lengths : sequence of int
        Segment lengths ``nperseg`` (one result per length).
    fs : float
        Sampling rate [Hz].
    """

    def __init__(self, pairs: Sequence[tuple[str, str]], lengths: Sequence[int], fs: float):
        self.pairs = [tuple(p) for p in dict.fromkeys(tuple(p) for p in pairs)]
        self.lengths = sorted({int(L) for L in lengths})
        self.fs = float(fs)
        self._sum: dict[int, dict[tuple[str, str], NDArray]] = {L: {} for L in self.lengths}
        self._freq: dict[int, NDArray] = {}
        self.n_rows = 0

    def _kw(self, L: int) -> dict:
        return {
            "nperseg": L,
            "fs": self.fs,
            "return_onesided": True,
            "detrend": "constant",
            "scaling": "density",
        }

    def add(self, row: dict[str, NDArray[np.float64]]) -> None:
        """Add one noise row (dict channel → 1-D float64 timestream)."""
        chans = sorted({c for pair in self.pairs for c in pair})
        for L in self.lengths:
            spec = {c: _welch_fft(row[c], L) for c in chans}
            acc = self._sum[L]
            scale = 1.0 / (self.fs * float(np.sum(_hann(L) ** 2)))
            for c0, c1 in self.pairs:
                if c0 == c1:
                    s = (spec[c0].real ** 2 + spec[c0].imag ** 2).mean(axis=0) * scale
                else:
                    s = (np.conj(spec[c1]) * spec[c0]).mean(axis=0) * scale
                s[1 : -1 if L % 2 == 0 else None] *= 2
                acc[(c0, c1)] = acc[(c0, c1)] + s if (c0, c1) in acc else s.copy()
            self._freq[L] = np.fft.rfftfreq(L, 1.0 / self.fs)
        self.n_rows += 1

    def result(self, L: int) -> dict:
        """Mean spectra at segment length L: {'f': freqs, (c0, c1): spectrum}."""
        if self.n_rows == 0:
            raise ValueError("no rows added")
        out = {"f": self._freq[L]}
        for k, v in self._sum[L].items():
            out[k] = v / self.n_rows
        return out

    def matrix(self, L: int, channels: tuple[str, str]) -> NDArray[np.complex128]:
        """Noise matrix J (2, 2, nf) for a channel pair at segment length L."""
        r = self.result(L)
        c0, c1 = channels
        s01 = r[(c0, c1)]
        return np.array([[r[(c0, c0)], s01], [np.conj(s01), r[(c1, c1)]]], dtype=complex)


def pulse_extreme(t: NDArray[np.float64], polarity: int) -> float:
    """Pulse extreme of a template channel: min for polarity −1, max for +1.

    Parameters
    ----------
    t : ndarray
        Template channel (same units as the channel, e.g. rad).
    polarity : int
        Pulse sign: −1 for a negative-going pulse, +1 for a positive-going one.

    Returns
    -------
    float
        ``t.min()`` for negative polarity, else ``t.max()`` (units of ``t``).
    """
    return float(t.min() if polarity < 0 else t.max())


def _circ_max(t: NDArray[np.float64], f: NDArray[np.float64]) -> float:
    """max of the wrap-padded 'valid' convolution of t with f (same length): circular."""
    L = t.shape[-1]
    y = np.fft.irfft(np.fft.rfft(t, axis=-1) * np.fft.rfft(f, axis=-1), L, axis=-1)
    if y.ndim == 2:
        y = y.sum(axis=0)
    return float(y.max())


@dataclass
class FilterBank:
    """Optimal filters for one channel pair and one template length.

    Attributes
    ----------
    channels : tuple of str
        (c₀, c₁), e.g. ("phase", "dissipation").
    length : int
        Template / filter length L [samples].
    template : ndarray, shape (2, L)
        The template the filters were built from (as given: phase depth 1 for set (a)).
    filters : dict
        ``c₀`` (L,), ``c₁`` (L,) and ``"2d"`` (2, L): unit-response time-domain filters.
    variance : dict
        Response variance σ² of each filter (same keys), from the noise PSD.
    norm : dict
        Template normalisations used (``"2d"``, ``c₀``, ``c₁``).
    fs : float
        Sampling rate [Hz].
    """

    channels: tuple[str, str]
    length: int
    template: NDArray[np.float64]
    filters: dict[str, NDArray[np.float64]]
    variance: dict[str, float]
    norm: dict[str, float]
    fs: float
    _spec_cache: dict = field(default_factory=dict, repr=False)

    @property
    def pad_back(self) -> int:
        """mkidcalculator wrap-padding advance L//2."""
        return self.length // 2

    def spectra(self, n_samples: int) -> dict[str, NDArray[np.complex128]]:
        """rfft of each filter zero-padded to the trace length (cached)."""
        if n_samples not in self._spec_cache:
            s = {}
            for k, f in self.filters.items():
                s[k] = np.fft.rfft(f, n=n_samples, axis=-1)
            self._spec_cache[n_samples] = s
        return self._spec_cache[n_samples]


def make_filter_bank(
    template: NDArray[np.float64],
    psd_matrix: NDArray[np.complex128],
    fs: float,
    channels: tuple[str, str],
    polarity: tuple[int, int] = (-1, -1),
) -> FilterBank:
    """1-D and 2-D optimal filters from a (2, L) template and the 2×2 noise matrix.

    Parameters
    ----------
    template : ndarray, shape (2, L)
        Pulse template (any normalisation).
    psd_matrix : ndarray, shape (2, 2, L//2 + 1)
        One-sided noise matrix J at segment length L (:meth:`PSDAccumulator.matrix`).
    fs : float
        Sampling rate [Hz].
    channels : tuple of str
        Channel names (c₀, c₁).
    polarity : tuple of int, optional
        Pulse sign in each channel; sets which extreme normalises the template.  Default
        (−1, −1) (mkidcalculator phase and dissipation).

    Returns
    -------
    FilterBank

    Notes
    -----
    Equal to mkidcalculator ``Pulse.make_filters`` for polarity (−1, −1).  The per-bin
    ``lstsq(J.T, conj(T))`` is solved in closed form: with b = T*,
    F₀ = (S₁₁b₀ − S₀₁*b₁)/det and F₁ = (S₀₀b₁ − S₀₁b₀)/det, det = S₀₀S₁₁ − |S₀₁|².
    """
    t = np.asarray(template, dtype=np.float64)
    if t.ndim != 2 or t.shape[0] != 2:
        raise ValueError("template must have shape (2, L)")
    L = t.shape[1]
    J = np.asarray(psd_matrix)
    nf = L // 2 + 1
    if J.shape != (2, 2, nf):
        raise ValueError(f"psd_matrix must have shape (2, 2, {nf}), got {J.shape}")
    c0, c1 = channels
    e0, e1 = pulse_extreme(t[0], polarity[0]), pulse_extreme(t[1], polarity[1])
    filters: dict[str, NDArray] = {}
    variance: dict[str, float] = {}
    norm: dict[str, float] = {}

    # --- 2-D filter
    n2 = abs(e0 + e1)
    t2 = t / n2
    tf = np.fft.rfft(t2, axis=-1)
    b0, b1 = np.conj(tf[0]), np.conj(tf[1])
    s00, s01, s10, s11 = J[0, 0], J[0, 1], J[1, 0], J[1, 1]
    # solve M F = b with M = J^T = [[s00, s10], [s01, s11]]
    det = s00 * s11 - s10 * s01
    ff = np.zeros((2, nf), dtype=complex)
    with np.errstate(divide="ignore", invalid="ignore"):
        ff[0, 1:] = ((s11 * b0 - s10 * b1) / det)[1:]
        ff[1, 1:] = ((-s01 * b0 + s00 * b1) / det)[1:]
    f2 = np.fft.irfft(ff, L, axis=-1)
    variance["2d"] = float(fs * L / (4 * np.sum(ff * tf).real))
    f2 = f2 / _circ_max(t2, f2)
    filters["2d"] = f2
    norm["2d"] = n2

    # --- 1-D filters
    for ci, name, e, s in ((0, c0, e0, s00), (1, c1, e1, s11)):
        tc = t[ci] / abs(e)
        tcf = np.fft.rfft(tc)
        fc = np.conj(tcf) / s.real
        fc[0] = 0
        fct = np.fft.irfft(fc, L)
        variance[name] = float(fs * L / (4 * (fc @ tcf).real))
        filters[name] = fct / _circ_max(tc, fct)
        norm[name] = abs(e)
    return FilterBank(
        channels=(c0, c1),
        length=L,
        template=t.copy(),
        filters=filters,
        variance=variance,
        norm=norm,
        fs=float(fs),
    )


def parabolic_vertex(y_m1: NDArray, y_0: NDArray, y_p1: NDArray) -> NDArray[np.float64]:
    """Sub-sample offset of the vertex of the parabola through three equispaced points.

    Parameters
    ----------
    y_m1, y_0, y_p1 : ndarray
        Values at offsets −1, 0 and +1 [samples] (broadcast together).

    Returns
    -------
    ndarray
        Vertex offset from the middle point [samples], clipped to [−½, ½]; 0 where the
        points are not concave (no maximum).
    """
    den = y_m1 - 2 * y_0 + y_p1
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(den < 0, 0.5 * (y_m1 - y_p1) / den, 0.0)
    return np.clip(frac, -0.5, 0.5)


def circular_responses(
    spectra: dict[str, NDArray[np.complex128]],
    bank: FilterBank,
    n_samples: int,
    which: Sequence[str] | None = None,
    return_filtered: bool = False,
) -> dict[str, dict[str, NDArray]]:
    """Filter traces (given by their rfft) with a bank; responses and arrival times.

    Parameters
    ----------
    spectra : dict
        Channel → rfft of the traces, shape (n, N//2 + 1) (N = ``n_samples``).
    bank : FilterBank
    n_samples : int
        Trace length N.
    which : sequence of str, optional
        Filters to apply (keys of ``bank.filters``).  Default: all.
    return_filtered : bool, optional
        Also return the filtered traces in mkidcalculator's output indexing.

    Returns
    -------
    dict
        Filter key → {``response`` (n,), ``argmax`` (n,) int (mkidcalculator index of
        the maximum of the filtered trace), ``arrival`` (n,) float (argmax + parabolic
        vertex offset, circular neighbours) and optionally ``filtered`` (n, N)}.
    """
    N = int(n_samples)
    fs = bank.spectra(N)
    c0, c1 = bank.channels
    keys = list(bank.filters) if which is None else list(which)
    out: dict[str, dict[str, NDArray]] = {}
    for key in keys:
        if key == "2d":
            prod = spectra[c0] * fs["2d"][0] + spectra[c1] * fs["2d"][1]
        else:
            prod = spectra[key] * fs[key]
        y = np.fft.irfft(prod, N, axis=-1)
        n = y.shape[0]
        j = np.argmax(y, axis=1)
        rows = np.arange(n)
        resp = y[rows, j]
        frac = parabolic_vertex(y[rows, (j - 1) % N], resp, y[rows, (j + 1) % N])
        arg = (j - bank.pad_back) % N
        d = {"response": resp, "argmax": arg, "arrival": arg + frac}
        if return_filtered:
            d["filtered"] = np.roll(y, -bank.pad_back, axis=1)
        out[key] = d
    return out
