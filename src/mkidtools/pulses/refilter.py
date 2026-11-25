"""Apply frozen optimal filters to every record of a run (the "refilter" pass).

:func:`~mkidtools.pulses.reduce.reduce_pulse_file` builds a template and filters from
each run itself.  An energy-blind analysis instead fixes one filter chain (template, noise
spectra, filter lengths) from calibration data, possibly pooled over several runs, and applies
that *frozen* chain unchanged to every run, including new ones (e.g. a fluorescence spectrum).
This module provides that chain:

- :func:`shared_noise_psd` — the 2×2 channel noise matrices at every filter length, pooled over
  the noise captures of one or several runs (Welch segments of length L = filter length, as
  :class:`~mkidtools.pulses.filters.PSDAccumulator`);
- :func:`build_shared_filter_bank` — a filter-length ladder from one long (full-record)
  template, pooled over runs if given several: for each L the template window of length L
  around the record centre and the noise matrix at L give the filters
  (:func:`~mkidtools.pulses.filters.make_filter_bank`);
- :func:`apply_filter_bank` — streams the raw records of a run, calibrates them with that run's
  loop, maps them to the filter channels and applies every frozen bank circularly over the
  whole record, with several readouts (:mod:`~mkidtools.pulses.readout`), the mask metrics
  of :mod:`~mkidtools.pulses.metrics` and the pre-trigger means of the engine.

No template is ever built from the run being filtered.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from mkidtools.pulses.coordinates import AnalyticCoordinates, CoordinateTransform
from mkidtools.pulses.filters import FilterBank, PSDAccumulator, make_filter_bank
from mkidtools.pulses.loop import LoopParams
from mkidtools.pulses.metrics import (
    global_peak_offset,
    peak_metrics,
    prepulse_postpulse_metrics,
)
from mkidtools.pulses.readout import (
    READOUTS,
    filtered_spectrum,
    readouts,
    reference_offset,
    template_lag,
)
from mkidtools.pulses.sources import PulseSource
from mkidtools.pulses.template import window_start

__all__ = [
    "shared_noise_psd",
    "build_shared_filter_bank",
    "apply_filter_bank",
    "bank_label",
]


def bank_label(bank: FilterBank) -> str:
    """Default label of a bank: ``<c0>_<c1>_L<length>``."""
    c0, c1 = bank.channels
    return f"{c0}_{c1}_L{bank.length}"


def _listify(x, n: int, name: str) -> list:
    """Broadcast a per-run argument to a list of length n."""
    if isinstance(x, (list, tuple)):
        if len(x) != n:
            raise ValueError(f"{name}: got {len(x)} entries for {n} runs")
        return list(x)
    return [x] * n


def _noise_runs(noise) -> list:
    """Split the noise argument into runs (a source, or an iterable of raw rows, per run)."""
    if hasattr(noise, "noise_rows"):
        return [noise]
    if isinstance(noise, np.ndarray):
        return [np.atleast_2d(noise)]
    items = list(noise)
    if items and all(hasattr(r, "noise_rows") or np.ndim(r) == 2 for r in items):
        return [r if hasattr(r, "noise_rows") else np.asarray(r) for r in items]
    return [items]


def shared_noise_psd(
    noise_sources_or_rows: PulseSource | NDArray | Sequence,
    coords: CoordinateTransform | Sequence[CoordinateTransform],
    loop: LoopParams | Sequence[LoopParams],
    lengths: Sequence[int],
    fs: float,
    *,
    channels: Sequence[str] | None = None,
    f_tone: float | Sequence[float] | None = None,
    pairs: Sequence[tuple[str, str]] | None = None,
) -> PSDAccumulator:
    """Noise auto/cross spectra of the filter channels at every length, pooled over runs.

    Parameters
    ----------
    noise_sources_or_rows : PulseSource, ndarray or sequence
        One run: a :class:`PulseSource` (its ``noise_rows()``), a 2-D complex array of raw
        noise rows, or a sequence of 1-D raw rows.  Several runs: a sequence of sources or 2-D
        arrays.  Rows are raw mixer I + iQ.
    coords : CoordinateTransform or sequence
        Coordinates of each run *at its noise tone* (e.g. ``AnalyticCoordinates(loop,
        src.f_bias_noise)``; an exact transform built with that run's ζ_op).  One for all runs
        or one per run.
    loop : LoopParams or sequence
        Loop calibration of each run (one for all runs or one per run).
    lengths : sequence of int
        Welch segment lengths = filter lengths L [samples].
    fs : float
        Sampling rate [Hz]; every run must have it.
    channels : sequence of str, optional
        Channels to keep (default: the first run's ``coords.channels``).
    f_tone : float or sequence, optional
        Noise tone [Hz] for the calibration.  Default ``source.f_bias_noise``; required for
        raw-array runs.
    pairs : sequence of (str, str), optional
        Channel pairs to accumulate.  Default: every auto spectrum and every cross pair of
        ``channels`` (in that order).

    Returns
    -------
    PSDAccumulator
        Pooled one-sided spectra [channel units²/Hz], every noise row of every run weighted
        equally; ``.matrix(L, (c0, c1))`` is the 2×2 noise matrix J for
        :func:`build_shared_filter_bank`.
    """
    runs = _noise_runs(noise_sources_or_rows)
    n = len(runs)
    cl = _listify(coords, n, "coords")
    ll = _listify(loop, n, "loop")
    fl = _listify(f_tone, n, "f_tone")
    chans = list(channels) if channels is not None else list(cl[0].channels)
    if pairs is None:
        pairs = [(c, c) for c in chans] + [
            (chans[a], chans[b]) for a in range(len(chans)) for b in range(a + 1, len(chans))
        ]
    acc = PSDAccumulator(pairs, lengths, fs)
    for run, co, lp, ft in zip(runs, cl, ll, fl, strict=True):
        if hasattr(run, "noise_rows"):
            if float(run.sample_rate) != float(fs):
                raise ValueError("a noise source's sample rate differs from fs")
            rows: Iterable = run.noise_rows()
            ft = float(run.f_bias_noise) if ft is None else float(ft)
        else:
            if ft is None:
                raise ValueError("f_tone is required for raw-array noise runs")
            rows = run
        for r in rows:
            s21 = lp.calibrate(np.asarray(r, dtype=np.complex128), float(ft))
            c = co(s21)
            acc.add({k: c[k] for k in chans})
    return acc


def _pool_templates(templates, channels: tuple[str, str], weights) -> NDArray[np.float64]:
    """(2, N) template from an array, a channel mapping, or a weighted mean of several."""

    def one(t) -> NDArray[np.float64]:
        if isinstance(t, Mapping):
            return np.array([t[channels[0]], t[channels[1]]], dtype=np.float64)
        a = np.asarray(t, dtype=np.float64)
        if a.ndim != 2 or a.shape[0] != 2:
            raise ValueError("a template must have shape (2, n_samples)")
        return a

    if isinstance(templates, Mapping) or (
        isinstance(templates, np.ndarray) and templates.ndim == 2
    ):
        return one(templates)
    ts = [one(t) for t in templates]
    w = np.ones(len(ts)) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.shape != (len(ts),):
        raise ValueError("weights must have one entry per template")
    return np.tensordot(w / w.sum(), np.array(ts), axes=1)


def _polarity_of(t: NDArray[np.float64]) -> int:
    """Sign of the largest |excursion| of a template channel (+1 or −1)."""
    return 1 if t[int(np.argmax(np.abs(t)))] >= 0 else -1


def build_shared_filter_bank(
    templates: NDArray | Mapping[str, NDArray] | Sequence,
    psd_matrix: PSDAccumulator | Mapping[int, NDArray[np.complex128]],
    fs: float,
    channels: tuple[str, str],
    lengths: Sequence[int],
    *,
    polarity: tuple[int, int] | None = None,
    pre_fraction: float = 0.5,
    weights: Sequence[float] | None = None,
) -> dict[int, FilterBank]:
    """Filter-length ladder from one full-record template and pooled noise matrices.

    Parameters
    ----------
    templates : ndarray (2, N), mapping or sequence
        Full-record template of the two channels (array in ``channels`` order, or a mapping
        channel → (N,)), aligned like the engine's (pulse near the record centre N//2), e.g.
        ``avg_pp_mean`` or ``template_full_<set>`` of a reduction.  A sequence of templates
        (several runs or lines) is pooled by their ``weights``-weighted mean.
    psd_matrix : PSDAccumulator or mapping
        :func:`shared_noise_psd` result, or {L: noise matrix (2, 2, L//2 + 1)}.
    fs : float
        Sampling rate [Hz].
    channels : tuple of str
        (c₀, c₁) of the bank (e.g. ("phase", "dissipation")).
    lengths : sequence of int
        Filter lengths L [samples], each ≤ N.
    polarity : tuple of int, optional
        Pulse sign per channel.  Default: the sign of each pooled channel's largest excursion.
    pre_fraction : float, optional
        Fraction of each window before the record centre.  Default 0.5 (as mkidcalculator).
    weights : sequence of float, optional
        Weights of pooled templates (e.g. event counts).  Default equal.

    Returns
    -------
    dict
        L → :class:`FilterBank` (1-D filters of both channels and the 2-D filter).

    Notes
    -----
    The template window of length L starts at
    :func:`~mkidtools.pulses.template.window_start` (N, L, pre_fraction) and the noise
    matrix is the Welch estimate with ``nperseg = L``, so the filter's frequency grid equals
    the noise model's.  Responses are in units of the template normalised to a unit extreme
    (1-D) or a unit sum of the two extremes (2-D).
    """
    t = _pool_templates(templates, tuple(channels), weights)
    N = t.shape[1]
    pol = polarity if polarity is not None else (_polarity_of(t[0]), _polarity_of(t[1]))
    out: dict[int, FilterBank] = {}
    for L in sorted({int(v) for v in lengths}):
        w0 = window_start(N, L, pre_fraction)
        if isinstance(psd_matrix, PSDAccumulator):
            J = psd_matrix.matrix(L, tuple(channels))
        else:
            J = np.asarray(psd_matrix[L])
        out[L] = make_filter_bank(t[:, w0 : w0 + L], J, fs, tuple(channels), tuple(pol))
    return out


def _bank_dict(bank_or_banks, lengths) -> dict[str, FilterBank]:
    """Normalise the bank argument to {label: FilterBank}, restricted to ``lengths``."""
    if isinstance(bank_or_banks, FilterBank):
        d = {bank_label(bank_or_banks): bank_or_banks}
    elif isinstance(bank_or_banks, Mapping):
        d = {(k if isinstance(k, str) else bank_label(b)): b for k, b in bank_or_banks.items()}
    else:
        d = {}
        for b in bank_or_banks:
            d[bank_label(b)] = b
    if lengths is not None:
        keep = {int(v) for v in lengths}
        d = {k: b for k, b in d.items() if b.length in keep}
    if not d:
        raise ValueError("no filter banks selected")
    return d


def apply_filter_bank(
    source: PulseSource,
    coords: CoordinateTransform | Sequence[CoordinateTransform],
    loop: LoopParams,
    bank_or_banks: FilterBank | Sequence[FilterBank] | Mapping,
    *,
    lengths: Sequence[int] | None = None,
    readout: Sequence[str] = ("max", "cmax"),
    keys: Sequence[str] | None = None,
    chunk: int = 500,
    start: int = 0,
    stop: int | None = None,
    pretrigger_guard: int = 20,
    metrics: bool = True,
    peak_offset: int | None = None,
    full_templates: Mapping | None = None,
    reference: tuple[str, str] | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, NDArray]:
    """Apply frozen filter banks to every record of a run; per-event responses and metrics.

    Parameters
    ----------
    source : PulseSource
        The run (``iter_chunks`` is used; ``f_bias`` is the pulse tone).
    coords : CoordinateTransform or sequence
        Transform(s) of calibrated S₂₁ at the pulse tone that produce the banks' channels, built
        for this run (its loop and, for exact coordinates, its ζ_op).  Several transforms are
        merged (e.g. analytic + exact).
    loop : LoopParams
        This run's loop calibration (:meth:`LoopParams.calibrate`).
    bank_or_banks : FilterBank, sequence or mapping
        Frozen banks (e.g. :func:`build_shared_filter_bank` of a length ladder).  A mapping
        gives the labels (non-string keys get :func:`bank_label`); otherwise labels are
        ``<c0>_<c1>_L<L>``.
    lengths : sequence of int, optional
        Apply only the banks of these lengths.
    readout : sequence of str
        Readouts (:data:`~mkidtools.pulses.readout.READOUTS`): ``max`` (largest sample),
        ``vertex`` (parabolic), ``cmax`` (band-limited maximum), ``fixed`` and ``aligned``
        (these two need ``full_templates``; ``aligned`` also ``reference``).
    keys : sequence of str, optional
        Filter keys to apply per bank (default all: c₀, c₁, "2d").
    chunk, start, stop : int
        Records per block and the record range [start, stop).
    pretrigger_guard : int
        ``pretrig_*`` average samples [0, n_samples//2 − guard), exactly as the engine.
    metrics : bool
        Compute the mkidcalculator mask metrics on the analytic phase (``phase`` of ``coords``
        if present, else :class:`AnalyticCoordinates` at the pulse tone).
    peak_offset : int, optional
        File-global peak offset o of :func:`global_peak_offset` (e.g. a reduction's
        ``meta['peak_offset']``).  None: determined from this run's records by an extra
        streaming pass (peak metrics only) before the main pass.
    full_templates : mapping, optional
        Full-record templates for the ``fixed``/``aligned`` lags (:func:`template_lag`):
        channel → (N,) for all banks, or bank label → {channel → (N,)}.
    reference : (label, key), optional
        Reference filter whose arrival gives the ``aligned`` offset δ_e.
    progress : callable, optional
        Called with short status strings.

    Returns
    -------
    dict of ndarray
        Per event (record ``record_index``):

        - ``resp_<label>_<key>_<readout>``: response [template units];
        - ``arrival_<label>_<key>``: argmax + parabolic vertex [samples, record index, as
          :func:`circular_responses`]; with ``cmax`` also ``arrival_cmax_<label>_<key>``
          (record index of the band-limited maximum);
        - ``pretrig_I``, ``pretrig_Q`` (raw mixer means) and ``pretrig_<ch>`` (every channel of
          ``coords``) over [0, n_samples//2 − pretrigger_guard);
        - with ``metrics``: ``peak_index``, ``peak_height``, ``peak_offset_i``, ``integral``,
          ``prepulse_rms``, ``prepulse_mean_raw`` (before the file-global median),
          ``postpulse_min_slope`` (stock units, see :mod:`~mkidtools.pulses.metrics`);
        - with ``aligned``: ``delta_ref`` [samples].

        Scalars (0-d): ``sigma_<label>_<key>`` (noise σ of the response from the bank's noise
        model), ``template_lag_<label>_<key>`` (fixed/aligned), ``peak_offset``,
        ``pretrigger_stop``.

    Notes
    -----
    Each block: raw → ``loop.calibrate(raw, source.f_bias)`` → ``coords`` → one rfft per
    channel → every filter by frequency-domain products → readouts.  With ``readout`` ⊇
    {"max"} and the banks of a reduction, ``resp_*_max`` and ``arrival_*`` equal the engine's
    ``resp_<set>_<key>`` and ``arrival_<set>_<key>`` (same operations).
    """
    say = progress or (lambda msg: None)
    bad = set(readout) - set(READOUTS)
    if bad:
        raise ValueError(f"unknown readouts {sorted(bad)}")
    banks = _bank_dict(bank_or_banks, lengths)
    tlist = list(coords) if isinstance(coords, (list, tuple)) else [coords]
    T = int(source.n_samples)
    fs = float(source.sample_rate)
    f_bias = float(source.f_bias)
    start = max(int(start), 0)
    stop = source.n_pulses if stop is None else min(int(stop), source.n_pulses)
    n = stop - start
    if n <= 0:
        raise ValueError("empty record range")
    pre_stop = T // 2 - int(pretrigger_guard)
    if not 0 < pre_stop <= T:
        raise ValueError(f"pretrigger_guard {pretrigger_guard} leaves no pre-trigger samples")
    co_channels = [c for t in tlist for c in t.channels]
    phase_from = None
    if metrics and "phase" not in co_channels:
        phase_from = AnalyticCoordinates(loop, f_bias)

    def transform(s21: NDArray[np.complex128]) -> dict[str, NDArray[np.float64]]:
        out: dict[str, NDArray[np.float64]] = {}
        for t in tlist:
            out.update(t(s21))
        return out

    keys_by = {lab: list(b.filters) if keys is None else list(keys) for lab, b in banks.items()}
    need = sorted({c for b in banks.values() for c in b.channels})
    missing = [c for c in need if c not in co_channels]
    if missing:
        raise ValueError(f"coords do not produce the filter channels {missing}")

    # template lags and the reference filter (fixed / aligned)
    lags: dict[tuple[str, str], float] = {}
    if {"fixed", "aligned"} & set(readout):
        if full_templates is None:
            raise ValueError("the fixed/aligned readouts need full_templates")
        for lab, b in banks.items():
            tf = full_templates.get(lab, full_templates)
            for key in keys_by[lab]:
                lags[(lab, key)] = template_lag(b, key, tf)
    if "aligned" in readout and (reference is None or reference not in lags):
        raise ValueError("the aligned readout needs reference=(label, key) of an applied filter")

    out: dict[str, NDArray] = {"record_index": np.arange(start, stop, dtype=np.int64)}

    # ---- optional pre-pass: file-global peak offset
    po = peak_offset
    if metrics and po is None:
        k_all = np.empty(n, dtype=np.int64)
        o_all = np.empty(n, dtype=np.int64)
        for i0, raw in source.iter_chunks(chunk, start, stop):
            s21 = loop.calibrate(raw, f_bias)
            p = phase_from(s21)["phase"] if phase_from is not None else transform(s21)["phase"]
            m = peak_metrics(p)
            sl = slice(i0 - start, i0 - start + raw.shape[0])
            k_all[sl] = m["peak_index"]
            o_all[sl] = m["peak_offset_i"]
        _, po = global_peak_offset(o_all, k_all)
        say(f"peak offset {po}")

    # ---- allocate
    if metrics:
        for k in ("peak_height", "integral", "prepulse_rms", "prepulse_mean_raw"):
            out[k] = np.empty(n)
        out["postpulse_min_slope"] = np.empty(n)
        out["peak_index"] = np.empty(n, dtype=np.int64)
        out["peak_offset_i"] = np.empty(n, dtype=np.int64)
    for c in ("I", "Q", *co_channels):
        out[f"pretrig_{c}"] = np.empty(n)
    ro_list = list(readout)
    for lab, b in banks.items():
        for key in keys_by[lab]:
            for ro in ro_list:
                out[f"resp_{lab}_{key}_{ro}"] = np.full(n, np.nan)
            out[f"arrival_{lab}_{key}"] = np.full(n, np.nan)
            if "cmax" in ro_list:
                out[f"arrival_cmax_{lab}_{key}"] = np.full(n, np.nan)
            out[f"sigma_{lab}_{key}"] = np.array(np.sqrt(b.variance[key]))
            if (lab, key) in lags:
                out[f"template_lag_{lab}_{key}"] = np.array(lags[(lab, key)])
    if "aligned" in ro_list:
        out["delta_ref"] = np.full(n, np.nan)

    # ---- main pass
    for i0, raw in source.iter_chunks(chunk, start, stop):
        m_ = raw.shape[0]
        sl = slice(i0 - start, i0 - start + m_)
        out["pretrig_I"][sl] = raw.real[:, :pre_stop].mean(axis=1)
        out["pretrig_Q"][sl] = raw.imag[:, :pre_stop].mean(axis=1)
        s21 = loop.calibrate(raw, f_bias)
        del raw
        co = transform(s21)
        for c in co_channels:
            out[f"pretrig_{c}"][sl] = co[c][:, :pre_stop].mean(axis=1)
        if metrics:
            p = phase_from(s21)["phase"] if phase_from is not None else co["phase"]
            pm = peak_metrics(p)
            for k in ("peak_index", "peak_height", "peak_offset_i", "integral"):
                out[k][sl] = pm[k]
            mm = prepulse_postpulse_metrics(p, pm["peak_index"], po, fs)
            for k, v in mm.items():
                out[k][sl] = v
            del p
        del s21
        spec = {c: np.fft.rfft(co[c], axis=1) for c in need}
        del co
        delta = None
        if "aligned" in ro_list:
            rl, rk = reference
            Pr = filtered_spectrum(spec, banks[rl], rk, T)
            delta = reference_offset(Pr, lags[(rl, rk)], T)
            out["delta_ref"][sl] = delta
        for lab, b in banks.items():
            for key in keys_by[lab]:
                P = filtered_spectrum(spec, b, key, T)
                r = readouts(P, T, ro_list, tau0=lags.get((lab, key)), delta=delta)
                for ro in ro_list:
                    out[f"resp_{lab}_{key}_{ro}"][sl] = r[ro]
                out[f"arrival_{lab}_{key}"][sl] = (r["argmax"] - b.pad_back) % T + r["frac"]
                if "cmax" in ro_list:
                    out[f"arrival_cmax_{lab}_{key}"][sl] = (r["argmax"] - b.pad_back) % T + (
                        r["cmax_pos"] - r["argmax"]
                    )
        del spec
        say(f"records {i0}-{i0 + m_} done")
    if metrics:
        out["peak_offset"] = np.array(int(po))
    out["pretrigger_stop"] = np.array(int(pre_stop))
    return out
