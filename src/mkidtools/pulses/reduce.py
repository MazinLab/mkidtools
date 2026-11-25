"""Streaming, low-memory reduction of one pulse run.

:func:`reduce_pulse_file` turns one pulse run (tens of thousands of records of a few
thousand samples) into small products (per-pulse scalars, masks, templates, filters,
noise spectra, averages) while holding at most one block of records in memory.  The
records are re-read and re-calibrated in each pass; calibration and the coordinate
transforms are per sample and cheap, so this costs less than caching coordinates.

Passes (N records, block size ``chunk``):

0. **Noise** (row by row): ζ_op = mean of ζ = 1 − S₂₁; coordinates; Welch spectra at the
   rough length, every scan length and the production length.
1. **Trace metrics** (set a): peak index/height, per-trace peak offset, integral, extremes.
   Then the file-global mode and peak offset, and the source-on changepoint.
2. **Pre/post-pulse metrics** (set a, set b static): pre-pulse rms and mean, post-pulse
   minimum slope, per-trace baselines, histogram for the global pre-pulse median; masks;
   rough-template sum of the template selection.
3. **Alignment and template** (template selection): rough phase filter → trigger offsets;
   aligned template sums of every filter channel in the frequency domain.
4. **Filters** (no data pass): production and scan filter banks.
5. **Responses** (all records): every production filter of every set; scan responses
   for the base selection (mask ∧ not prologue); exact pre-pulse median.
6. **Averages** (photopeak and prologue selections): S₂₁ shifted to a common arrival time,
   all coordinates incl. dynamic, full-resolution and log-binned means with covariances.

The mkidcalculator-equivalent configuration is ``ReductionSettings.mkc()``: rough and
production length 1000 (``shrink=3000``) centred on the record, template from all masked
traces (prologue ones included), responses = maximum of the filtered record.  The default
``ReductionSettings()`` differs in keeping the dark-count prologue out of the template and
in choosing the production filter length from the pulse decay (``filter_length="auto"``).

References
----------
.. [1] N. Zobrist, mkidcalculator, https://github.com/zobristnicholas/mkidcalculator
       (GPL-3.0); passes 1–5 follow ``Pulse.characterize_traces``, the ``Pulse.mask_*``
       methods, ``Pulse.make_template``, ``Noise.compute_psd``, ``Pulse.make_filters`` and
       ``Pulse.compute_responses`` (see the modules :mod:`~mkidtools.pulses.metrics`,
       :mod:`~mkidtools.pulses.template` and :mod:`~mkidtools.pulses.filters` for the line
       references).
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
import hashlib
import json
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from mkidtools.pulses.averages import (
    AverageAccumulator,
    log_bin_coverage,
    log_bin_edges,
    log_bin_matrix,
)
from mkidtools.pulses.coordinates import (
    AnalyticCoordinates,
    CoordinateTransform,
    ExactCoordinates,
)
from mkidtools.pulses.filters import (
    FilterBank,
    PSDAccumulator,
    circular_responses,
    make_filter_bank,
    pulse_extreme,
)
from mkidtools.pulses.loop import LoopParams
from mkidtools.pulses.metrics import (
    MaskSettings,
    RelativeMaskRule,
    StreamingMedian,
    apply_masks,
    check_peak_index_window,
    global_peak_offset,
    peak_metrics,
    photopeak_mode,
    prepulse_postpulse_metrics,
    source_on_changepoint,
)
from mkidtools.pulses.resolution import (
    FWHM_PER_SIGMA,
    gaussian_resolving_power,
    kde_fwhm,
)
from mkidtools.pulses.sources import PulseSource
from mkidtools.pulses.template import (
    alignment_peaks,
    edge_crossing,
    efold_time,
    remove_baseline,
    window_start,
)

__all__ = [
    "ReductionSettings",
    "ReductionProducts",
    "reduce_pulse_file",
    "save_products",
    "load_products",
]

#: Description of the arrays in :class:`ReductionProducts` (stored in ``meta['array_doc']``).
ARRAY_DOC: dict[str, str] = {
    "(all per-trigger arrays)": "trigger k is record meta['range'][0] + k",
    "record_index": "absolute record (trigger) number in the file of each per-trigger entry",
    "pretrig_I, pretrig_Q": (
        "mean raw mixer I and Q over the pre-trigger window meta['pretrigger_window_samples']"
    ),
    "pretrig_<ch>": "mean of channel <ch> (sets a and b) over the same pre-trigger window",
    "peak_index, peak_height": "argmin / min of the set-(a) phase trace [samples, rad]",
    "peak_offset_i": "per-trace offset to the last local maximum before the peak [samples]",
    "integral, prepulse_rms, prepulse_mean, postpulse_min_slope": (
        "mkidcalculator characterize_traces metrics (stock units)"
    ),
    "mask_<name>, mask_final": "mkidcalculator masks (True = keep) and their AND",
    "is_prologue": (
        "trigger before the source-on changepoint (prologue: IR background counts, possibly "
        "mixed with early source light)"
    ),
    "sel_template, sel_photopeak, sel_prologue": (
        "template selection (masks & not prologue, or settings.template_rows); photopeak "
        "(mask, not prologue, response window; the template rows when given); prologue class "
        "(quality masks, response above the noise; MIXED, not a clean dark sample)"
    ),
    "baseline_<ch>": "per-trace median of the first 20 % of the record (drift monitor)",
    "resp_<set>_<filter>": "optimal-filter response (amplitude in units of the unit template)",
    "arrival_<set>_<filter>": (
        "arrival time [samples, record index]: argmax of the filtered record + parabolic vertex"
    ),
    "scan_lengths, scan_filters, scan_rows, scan_resp, scan_arrival_cs, scan_arrival_ref": (
        "filter-length ladder: lengths, '<set>_<filter>' names, trigger rows "
        "(mask & not prologue, or all with scan_selection='all'), responses "
        "[length, filter, row] (float32) and arrival times "
        "as int16 hundredths of a sample relative to scan_arrival_ref = n_samples//2 "
        "(-32768: out of range)"
    ),
    "template_full_<set>, template_<set>": (
        "aligned template (2, n_samples), and its production-length window"
    ),
    "filter_<set>_<filter>": "unit-response time-domain filters at the production length",
    "psd_<set>_00/11/01, psd_f": "noise matrix at the production length (one-sided, per Hz)",
    "noise_psd_<ch>, noise_csd_<c0>__<c1>, noise_psd_f": (
        "noise auto/cross spectra of every channel at noise_psd_length"
    ),
    "avg_channels, avg_log_edges": "channels and log-bin edges [s after onset] of the averages",
    "avg_<pp|prologue>_mean / _sem": "aligned, baseline-subtracted mean trace and its s.e.m.",
    "avg_<pp|prologue>_log_mean / _log_cov / _log_boot": (
        "log-binned means (channel, bin), covariance of the means (flattened channel-major) "
        "and Poisson-bootstrap replicate means"
    ),
}

#: Channels whose per-trace baseline (median of the first 20 %) is stored per pulse.
BASELINE_CHANNELS = ("phase", "Y", "dn")


@dataclass(frozen=True)
class ReductionSettings:
    """Settings of :func:`reduce_pulse_file`.

    Attributes
    ----------
    chunk : int
        Records per block (memory ∝ chunk × n_samples).  Default 500.
    start, stop : int, optional
        Record range [start, stop).  Default: all.
    masks : MaskSettings
        Mask windows.  Default ``MaskSettings()``: peak height −2.5 … −0.8 rad, post-pulse
        minimum slope ≥ −3×10¹¹ (stock units), pre-pulse rms ≤ 0.08 rad, peak index
        1800 … 2200.  These are starting values for 4000-sample records triggered near the
        centre with pulse phase depths of order 1 rad; check them on each dataset and use
        :meth:`MaskSettings.for_record` for other record lengths.
    mask_rule : RelativeMaskRule, optional
        If given, the masks actually applied are ``mask_rule.scaled(μ, σ)`` with μ the
        file's photopeak depth (mode of the post-prologue phase minima) and σ its
        noise-record phase rms; the stock ``masks`` are still evaluated and stored as
        ``mask_final_fixed``.  Default None (``masks`` applied as given).
    rough_length : int
        Rough-template / alignment filter length.  Default 1000 (mkidcalculator's template
        length N − shrink with ``shrink=3000`` on 4000-sample records).
    filter_length : int or "auto"
        Production filter length.  "auto": the smallest scan length whose post-centre part,
        (1 − pre_fraction)·L, covers the pulse decay: the longer of ``n_tau`` phase 1/e times
        and the time for the phase template to fall to ``tail_fraction`` of its peak.
    n_tau : float
        1/e decay times covered by an "auto" filter.  Default 5.
    tail_fraction : float
        Template level (fraction of the peak) an "auto" filter must reach.  Default 0.02:
        MKID pulses are often not single exponentials (e.g. a 1/e time of ~40 µs with ~6 %
        of the peak left at 200 µs), so the 1/e criterion alone can cut off the tail.
    pre_fraction : float
        Fraction of a filter window before the record centre.  0.5 = mkidcalculator.
    scan_lengths : tuple of int
        Filter lengths of the length scan (R and noise-limited R vs length).  Any lengths
        L ≤ n_samples are allowed (e.g. a ladder to 2000 samples on 4000-sample records).
        Each filter is built from the template window of length L around the record centre
        and the noise matrix estimated with Welch segments of the same length L
        (``nperseg = L``: the frequency resolution of the noise model equals that of the
        filter), then applied *circularly over the whole record* with length-N FFTs; the
        response is the maximum of the filtered record.  At a pulse at the record centre
        the filter spans about [N/2 − L/2, N/2 + L/2], so it wraps around the record end
        only when L approaches N (tested with L = N/2 in
        ``tests/integration/test_pulses_engine.py``).
    scan_filters : tuple of (set, key)
        Filters evaluated in the scan, e.g. ("a", "phase"), ("a", "2d"), ("b", "2d").
    filter_channels : dict
        Set name → (c₀, c₁) channel pair of its 1-D/2-D filters.
    x_ki_op : float, optional
        KI detuning at the operating point for set (b).  None → provisional Swenson value.
    dynamic : bool
        Compute ring-down-corrected channels in the averages.  Default True.
    prologue_detection : bool
        Flag the prologue (triggers before the source-on changepoint).  Default True.
    prologue_index : int, optional
        Force the prologue length (triggers [0, index) are the prologue) instead of
        detecting it, e.g. when two photopeaks fool the detector.  Default None.
    prologue_min_lr : float
        Minimum likelihood-ratio statistic of the changepoint.  Default 50.
    exclude_prologue_from_template : bool
        Keep prologue traces out of the template.  Default True (False = mkidcalculator).
    template_rows : tuple of int, optional
        Absolute record indices (trigger numbers in the file) from which the rough and the
        aligned templates are built, instead of the masked (non-prologue) records; indices
        outside [start, stop) are ignored.  Neither the masks nor the prologue flag are
        applied to them.  The photopeak selection of the averages is then these records
        (minus misaligned ones) rather than the Gaussian-core window, so ``avg_pp_*`` are
        the averages of the template population.  This is the hook for an iterated
        template: rough template → filter → select one line → rebuild from its records.
        Default None (masks).
    scan_selection : {"mask", "all"}
        Records that get the filter-length ladder: ``"mask"`` = final mask and not
        prologue (default); ``"all"`` = every record in [start, stop), for
        selections made downstream (segments, pile-up, line choice).
    pretrigger_guard : int
        The per-record pre-trigger means (``pretrig_*``) average samples
        [0, n_samples//2 − pretrigger_guard).  Default 20 (25 µs at 0.8 MS/s).
    scan_kde : bool
        Add the KDE FWHM and ``R_kde_lin`` of every ladder row to ``meta['scan']``.  Default
        True.  The KDE costs ~O(n·grid) per row (minutes for 5×10⁴ records and a long
        ladder) and is meaningless on a multi-line spectrum; with False the rows keep the
        median, Gaussian-core and noise-limited entries.
    photopeak_filter : tuple of (set, key)
        Filter whose response selects the photopeak for the averages.  ("a", "phase").
    photopeak_window : float
        Half-width of the photopeak window in Gaussian-core σ of that response.  Default 2.
    max_align_shift : float
        Largest |arrival − template arrival| [samples] admitted to the photopeak and prologue
        selections (the averages shift traces circularly; typically nearly all triggers are
        within a sample or two of the template).  Default 10.
    prologue_snr : float
        Prologue-class threshold on that response in units of its noise σ.  Default 5.
    n_log_bins : int
        Log time bins of the averages.  Default 25.
    log_bin_range : tuple of float
        First and last bin edge after the onset [s].  Default (2 µs, 2.5 ms).
    avg_baseline : tuple of float
        Baseline window of the averages relative to the onset [s].  Default (−1.25 ms, −25 µs).
    n_boot : int
        Poisson-bootstrap replicates of the log-binned averages.  Default 200.
    seed : int
        Seed of the bootstrap weights (a fixed default, so that a reduction is
        reproducible).
    noise_psd_length : int
        Segment length of the stored auto spectra of every channel.  Default 1000.
    store_float64 : bool
        Keep per-pulse scalars in float64 (validation) instead of float32.
    keep_first : int
        Store the coordinates of the first ``keep_first`` records (validation).
    debug : bool
        Store intermediate products (rough template, alignment arrays, first filtered traces).
    """

    chunk: int = 500
    start: int = 0
    stop: int | None = None
    masks: MaskSettings = field(default_factory=MaskSettings)
    mask_rule: RelativeMaskRule | None = None
    rough_length: int = 1000
    filter_length: int | str = "auto"
    n_tau: float = 5.0
    tail_fraction: float = 0.02
    pre_fraction: float = 0.5
    scan_lengths: tuple[int, ...] = (64, 128, 192, 256, 384, 512, 768, 1000)
    scan_filters: tuple[tuple[str, str], ...] = (
        ("a", "phase"),
        ("a", "dissipation"),
        ("a", "2d"),
        ("b", "Xqp"),
        ("b", "Y"),
        ("b", "2d"),
    )
    filter_channels: dict[str, tuple[str, str]] = field(
        default_factory=lambda: {"a": ("phase", "dissipation"), "b": ("Xqp", "Y")}
    )
    x_ki_op: float | None = None
    dynamic: bool = True
    prologue_detection: bool = True
    prologue_index: int | None = None
    prologue_min_lr: float = 50.0
    exclude_prologue_from_template: bool = True
    template_rows: tuple[int, ...] | None = None
    scan_selection: str = "mask"
    pretrigger_guard: int = 20
    scan_kde: bool = True
    photopeak_filter: tuple[str, str] = ("a", "phase")
    photopeak_window: float = 2.0
    max_align_shift: float = 10.0
    prologue_snr: float = 5.0
    n_log_bins: int = 25
    log_bin_range: tuple[float, float] = (2e-6, 2.5e-3)
    avg_baseline: tuple[float, float] = (-1.25e-3, -25e-6)
    n_boot: int = 200
    seed: int = 20261003
    noise_psd_length: int = 1000
    store_float64: bool = False
    keep_first: int = 0
    debug: bool = False

    def __post_init__(self) -> None:
        if self.template_rows is not None:
            rows = np.unique(np.asarray(self.template_rows, dtype=np.int64).ravel())
            object.__setattr__(self, "template_rows", tuple(int(r) for r in rows))
        if self.scan_selection not in ("mask", "all"):
            raise ValueError(f"scan_selection must be 'mask' or 'all', not {self.scan_selection!r}")

    @classmethod
    def mkc(cls, **kw) -> ReductionSettings:
        """mkidcalculator-equivalent settings (``shrink=3000``, prologue traces in the template).

        Parameters
        ----------
        **kw
            Any other :class:`ReductionSettings` field (also overrides the four set here:
            ``filter_length = rough_length = 1000``, ``pre_fraction = 0.5``,
            ``exclude_prologue_from_template = False``).

        Returns
        -------
        ReductionSettings
        """
        base = {
            "filter_length": 1000,
            "rough_length": 1000,
            "pre_fraction": 0.5,
            "exclude_prologue_from_template": False,
        }
        base.update(kw)
        return cls(**base)

    def to_dict(self) -> dict:
        """JSON-serialisable dict."""
        d = asdict(self)
        d["masks"] = self.masks.to_dict()
        d["mask_rule"] = None if self.mask_rule is None else self.mask_rule.to_dict()
        if self.template_rows is not None:  # summarised; the rows are in sel_template
            r = np.asarray(self.template_rows, dtype=np.int64)
            d["template_rows"] = {
                "n": int(r.size),
                "first": int(r[0]) if r.size else None,
                "last": int(r[-1]) if r.size else None,
                "sha1_int64": hashlib.sha1(r.tobytes()).hexdigest(),
            }
        return d


@dataclass
class ReductionProducts:
    """Products of one reduction.

    Attributes
    ----------
    arrays : dict
        Name → ndarray (saved to the ``.npz``).
    meta : dict
        JSON-serialisable scalars, provenance, timings (saved to the sidecar).
    banks : dict
        In-memory filter banks (not saved; the filters are also in ``arrays``).
    """

    arrays: dict[str, NDArray]
    meta: dict
    banks: dict = field(default_factory=dict, repr=False)


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and not np.isfinite(o):
        return str(o)
    if isinstance(o, complex):
        return [o.real, o.imag]
    return o


def save_products(products: ReductionProducts, path: str | Path) -> tuple[Path, Path]:
    """Write ``<path>.npz`` (compressed arrays) and ``<path>.json`` (meta).

    Parameters
    ----------
    products : ReductionProducts
    path : str or Path
        Output stem (suffix ignored).

    Returns
    -------
    (npz_path, json_path)
    """
    p = Path(path)
    p = p.with_suffix("") if p.suffix in (".npz", ".json") else p
    p.parent.mkdir(parents=True, exist_ok=True)
    npz = p.with_suffix(".npz")
    js = p.with_suffix(".json")
    np.savez_compressed(npz, **products.arrays)
    js.write_text(json.dumps(_jsonable(products.meta), indent=1))
    return npz, js


def load_products(path: str | Path) -> ReductionProducts:
    """Read products written by :func:`save_products`."""
    p = Path(path)
    p = p.with_suffix("") if p.suffix in (".npz", ".json") else p
    with np.load(p.with_suffix(".npz")) as d:
        arrays = {k: d[k] for k in d.files}
    meta = json.loads(p.with_suffix(".json").read_text())
    return ReductionProducts(arrays=arrays, meta=meta)


def _centisamples(x: NDArray[np.float64]) -> NDArray[np.int16]:
    """Arrival offsets [samples] as int16 hundredths; NaN or |x| > 327.67 → −32768."""
    y = np.round(np.asarray(x, dtype=np.float64) * 100.0)
    bad = ~np.isfinite(y) | (np.abs(y) > 32767)
    return np.where(bad, -32768, y).astype(np.int16)


def _trim_malloc() -> None:
    """Hand cached free pages back to the OS without a garbage collection (per block)."""
    if sys.platform == "darwin":
        with contextlib.suppress(OSError, AttributeError):
            ctypes.CDLL("libSystem.dylib").malloc_zone_pressure_relief(None, 0)


def _release_memory() -> None:
    """Collect garbage and hand cached free pages back to the OS (macOS libmalloc).

    macOS keeps freed large blocks in a cache that still counts towards the resident set;
    releasing it between passes keeps RSS close to the live footprint.
    """
    gc.collect()
    if sys.platform == "darwin":
        with contextlib.suppress(OSError, AttributeError):
            ctypes.CDLL("libSystem.dylib").malloc_zone_pressure_relief(None, 0)


def _default_transform_b(
    loop: LoopParams,
    f_tone: float,
    sample_rate: float,
    zeta_op: complex,
    x_ki_op: float | None,
    dynamic: bool = True,
) -> ExactCoordinates:
    """Default set-(b) factory: :meth:`ExactCoordinates.from_loop`."""
    if x_ki_op is None:
        return ExactCoordinates.from_loop(loop, f_tone, sample_rate, zeta_op, None, dynamic=dynamic)
    return ExactCoordinates.from_loop(
        loop,
        f_tone,
        sample_rate,
        zeta_op,
        x_ki_op,
        dynamic=dynamic,
        x_ki_label="given (settings.x_ki_op or the provisional value of the static transform)",
    )


def _decay_time(t: NDArray[np.float64], polarity: int, fraction: float, dt: float) -> float:
    """Time from the extreme until the template stays below ``fraction`` of it [s]."""
    y = polarity * np.asarray(t, dtype=np.float64)
    k = int(np.argmax(y))
    above = np.flatnonzero(y[k:] >= fraction * y[k])
    return float(above[-1] * dt) if above.size else 0.0


def _phase_ramp(n_freq: int, n_samples: int, shifts: NDArray[np.float64]) -> NDArray:
    """exp(−2πi ν δ) on the rfft grid for per-trace shifts δ [samples] (x(t) → x(t − δ))."""
    f = np.fft.rfftfreq(n_samples)[:n_freq]
    return np.exp(-2j * np.pi * np.outer(shifts, f))


def reduce_pulse_file(
    source: PulseSource,
    loop: LoopParams,
    settings: ReductionSettings | None = None,
    *,
    energy_eV: float | None = None,
    extra_meta: dict | None = None,
    progress: Callable[[str], None] | None = None,
    transform_b: Callable[..., CoordinateTransform] | None = None,
) -> ReductionProducts:
    """Reduce one pulse run with bounded memory.

    Parameters
    ----------
    source : PulseSource
        Pulse records and the paired noise record.
    loop : LoopParams
        Loop-fit parameters of the paired sweep (calibration and coordinates).
    settings : ReductionSettings, optional
        Default ``ReductionSettings()``.
    energy_eV : float, optional
        Photon energy of the run (stored; used for the calibration-free R).
    extra_meta : dict, optional
        Merged into the metadata (e.g. the manifest row).
    progress : callable, optional
        Called with short status strings.
    transform_b : callable, optional
        Factory of the set-(b) coordinate transform, called as
        ``transform_b(loop, f_tone, sample_rate, zeta_op, x_ki_op, dynamic=bool)`` and
        returning a :class:`~mkidtools.pulses.coordinates.CoordinateTransform`.
        Default: :meth:`ExactCoordinates.from_loop` (Y, X, dn, Xqp and, with ``dynamic``,
        their ring-down-corrected versions).  This is the hook for alternative coordinates
        (e.g. a stored-energy coordinate whose resolving power is to be compared with the
        standard ones); ``settings.filter_channels['b']`` names the two channels its filters
        use.  Set (a) is fixed (mkidcalculator).

    Returns
    -------
    ReductionProducts
        See the module docstring; array names are documented in ``meta['array_doc']``.
    """
    s = settings or ReductionSettings()
    if s.masks.prepulse_mean is not None:
        raise ValueError(
            "a prepulse_mean mask is not supported (its median is only "
            "known after the template pass)"
        )
    _say = progress or (lambda msg: None)

    def say(msg: str) -> None:
        _release_memory()
        _say(msg)

    t_start = time.perf_counter()
    timing: dict[str, float] = {}

    T = int(source.n_samples)
    check_peak_index_window(s.masks, T, "settings.masks")
    if s.mask_rule is not None:
        check_peak_index_window(s.mask_rule.reference, T, "settings.mask_rule.reference")
    fs = float(source.sample_rate)
    dt = 1.0 / fs
    start = max(int(s.start), 0)
    stop = source.n_pulses if s.stop is None else min(int(s.stop), source.n_pulses)
    N = stop - start
    if N < 10:
        raise ValueError("fewer than 10 records selected")
    f_bias = float(source.f_bias)
    fdt = np.float64 if s.store_float64 else np.float32
    nf = T // 2 + 1

    ta = AnalyticCoordinates(loop, f_bias)
    ta_noise = AnalyticCoordinates(loop, source.f_bias_noise)
    sets = dict(s.filter_channels)
    if "a" not in sets or "b" not in sets:
        raise ValueError("filter_channels must define sets 'a' and 'b'")
    for k, key in (*s.scan_filters, s.photopeak_filter):
        if k not in sets or key not in (*sets[k], "2d"):
            raise ValueError(f"filter {k}/{key} is not one of set {k}'s filters {sets.get(k)}")

    # ------------------------------------------------------------------ pass 0: noise
    t0 = time.perf_counter()
    zsum = 0j
    zn = 0
    for row in source.noise_rows():
        s21 = loop.calibrate(row, source.f_bias_noise)
        zsum += complex(np.sum(1.0 - s21))
        zn += s21.size
    zeta_op = zsum / zn
    make_b = transform_b or _default_transform_b
    tb = make_b(loop, f_bias, fs, zeta_op, s.x_ki_op, dynamic=False)
    x_ki_used = getattr(tb, "x_ki_op", s.x_ki_op)
    tb_dyn = make_b(loop, f_bias, fs, zeta_op, x_ki_used, dynamic=s.dynamic)
    tb_noise = make_b(loop, source.f_bias_noise, fs, zeta_op, x_ki_used, dynamic=s.dynamic)
    for t_ in (tb_dyn, tb_noise):  # keep the provenance label of x_KI,op
        if hasattr(tb, "x_ki_label") and hasattr(t_, "x_ki_label"):
            t_.x_ki_label = tb.x_ki_label
    base_channels = [c for c in BASELINE_CHANNELS if c in ta.channels or c in tb.channels]
    all_channels = list(ta.channels) + list(tb_dyn.channels)
    lengths = {s.rough_length, *s.scan_lengths}
    if isinstance(s.filter_length, int):
        lengths.add(int(s.filter_length))
    pairs = []
    for c0, c1 in sets.values():
        pairs += [(c0, c0), (c1, c1), (c0, c1)]
    psd_f = PSDAccumulator(pairs, sorted(lengths), fs)
    auto_pairs = [(c, c) for c in all_channels] + [
        ("phase", "dissipation"),
        ("X", "Y"),
        ("Xqp", "Y"),
        ("X_dyn", "Y_dyn"),
    ]
    auto_pairs = [p for p in auto_pairs if p[0] in all_channels and p[1] in all_channels]
    psd_all = PSDAccumulator(auto_pairs, [s.noise_psd_length], fs)
    noise_m1 = {c: 0.0 for c in all_channels}
    noise_m2 = {c: 0.0 for c in all_channels}
    noise_n = 0
    noise_first: dict[str, NDArray] = {}
    for r, row in enumerate(source.noise_rows()):
        s21 = loop.calibrate(row, source.f_bias_noise)
        co = {**ta_noise(s21), **tb_noise(s21)}
        psd_f.add(co)
        psd_all.add(co)
        for c in all_channels:
            noise_m1[c] += float(co[c].sum())
            noise_m2[c] += float((co[c] ** 2).sum())
        noise_n += s21.size
        if r == 0 and s.debug:
            noise_first = {c: co[c][:20000].copy() for c in ta.channels}
        del co, s21
        _trim_malloc()
    noise_mean = {c: noise_m1[c] / noise_n for c in all_channels}
    noise_var = {c: noise_m2[c] / noise_n - noise_mean[c] ** 2 for c in all_channels}
    timing["pass0_noise"] = time.perf_counter() - t0
    say("noise done")

    # ------------------------------------------------------------------ pass 1
    t0 = time.perf_counter()
    peak_index = np.empty(N, dtype=np.int64)
    peak_height = np.empty(N)
    peak_offset_i = np.empty(N, dtype=np.int64)
    integral = np.empty(N)
    tmin = np.empty(N)
    tmax = np.empty(N)
    pre_end = int(window_start(T, s.rough_length, s.pre_fraction))
    zpre = 0j
    keep = {}
    if s.keep_first > 0:
        keep = {
            c: np.empty((min(s.keep_first, N), T))
            for c in ("phase", "dissipation", "Y", "X", "dn", "Xqp")
        }
    for i0, raw in source.iter_chunks(s.chunk, start, stop):
        j0 = i0 - start
        s21 = loop.calibrate(raw, f_bias)
        a = ta(s21)
        m = peak_metrics(a["phase"])
        sl = slice(j0, j0 + raw.shape[0])
        peak_index[sl] = m["peak_index"]
        peak_height[sl] = m["peak_height"]
        peak_offset_i[sl] = m["peak_offset_i"]
        integral[sl] = m["integral"]
        tmin[sl] = m["trace_min"]
        tmax[sl] = m["trace_max"]
        zpre += complex(np.sum(1.0 - s21[:, :pre_end]))
        if keep and j0 < s.keep_first:
            k1 = min(s.keep_first, j0 + raw.shape[0]) - j0
            b = tb(s21[:k1])
            for c in keep:
                keep[c][j0 : j0 + k1] = a[c][:k1] if c in a else b[c]
        del s21, a, raw
        _trim_malloc()
    mode, po = global_peak_offset(peak_offset_i, peak_index)
    zeta_pre = zpre / (N * pre_end)
    if s.prologue_index is not None:
        cp = {
            "index": int(s.prologue_index),
            "lr": float("nan"),
            "threshold": float("nan"),
            "forced": True,
        }
    elif s.prologue_detection:
        cp = source_on_changepoint(peak_height, min_lr=s.prologue_min_lr)
    else:
        cp = {"index": 0, "lr": 0.0, "threshold": float("nan")}
    is_prologue = np.arange(N) < int(cp["index"])
    mu_pp = photopeak_mode(peak_height[~is_prologue] if (~is_prologue).sum() > 50 else peak_height)
    sigma_ph = float(np.sqrt(noise_var["phase"]))
    masks_eff = s.mask_rule.scaled(mu_pp, sigma_ph) if s.mask_rule is not None else s.masks
    med = StreamingMedian(float(tmin.min()), float(tmax.max()))
    med_stop = mode - 2 * po
    timing["pass1_metrics"] = time.perf_counter() - t0
    say(f"pass 1 done: mode={mode} offset={po} prologue={cp['index']}")

    explicit = None
    if s.template_rows is not None:
        rec = np.asarray(s.template_rows, dtype=np.int64)
        rec = rec[(rec >= start) & (rec < stop)] - start
        if rec.size == 0:
            raise ValueError("no template_rows inside the record range [start, stop)")
        explicit = np.zeros(N, dtype=bool)
        explicit[rec] = True

    # ------------------------------------------------------------------ pass 2
    t0 = time.perf_counter()
    prepulse_rms = np.empty(N)
    prepulse_mean_raw = np.empty(N)
    slope = np.empty(N)
    baselines = {c: np.empty(N) for c in base_channels}
    pre_stop = T // 2 - int(s.pretrigger_guard)
    if not 0 < pre_stop <= T:
        raise ValueError(f"pretrigger_guard {s.pretrigger_guard} leaves no pre-trigger samples")
    pre_channels = ["I", "Q", *ta.channels, *tb.channels]
    pretrig = {c: np.empty(N) for c in pre_channels}
    masks_all: dict[str, NDArray] = {}
    mask_fixed = np.zeros(N, dtype=bool)
    rough_sum = np.zeros((2, T))
    n_rough = 0
    nb5 = int(np.floor(T / 5))
    for i0, raw in source.iter_chunks(s.chunk, start, stop):
        j0 = i0 - start
        n = raw.shape[0]
        sl = slice(j0, j0 + n)
        s21 = loop.calibrate(raw, f_bias)
        a = ta(s21)
        b = tb(s21)
        p = a["phase"]
        mm = prepulse_postpulse_metrics(p, peak_index[sl], po, fs)
        prepulse_rms[sl] = mm["prepulse_rms"]
        prepulse_mean_raw[sl] = mm["prepulse_mean_raw"]
        slope[sl] = mm["postpulse_min_slope"]
        if med_stop > 0:
            med.add_histogram(p[:, :med_stop])
        for c in base_channels:
            src = a[c] if c in a else b[c]
            baselines[c][sl] = np.median(src[:, :nb5], axis=1)
        pretrig["I"][sl] = raw.real[:, :pre_stop].mean(axis=1)
        pretrig["Q"][sl] = raw.imag[:, :pre_stop].mean(axis=1)
        for c in pre_channels[2:]:
            pretrig[c][sl] = (a[c] if c in a else b[c])[:, :pre_stop].mean(axis=1)
        mvals = {
            "peak_height": peak_height[sl],
            "postpulse_min_slope": mm["postpulse_min_slope"],
            "prepulse_rms": mm["prepulse_rms"],
            "peak_index": peak_index[sl],
            "integral": integral[sl],
        }
        mk = apply_masks(mvals, masks_eff)
        for k, v in mk.items():
            masks_all.setdefault(k, np.zeros(N, dtype=bool))[sl] = v
        if s.mask_rule is not None:
            mask_fixed[sl] = apply_masks(mvals, s.masks)["final"]
        if explicit is not None:
            sel = explicit[sl]
        else:
            sel = mk["final"] & (~is_prologue[sl] if s.exclude_prologue_from_template else True)
        if np.any(sel):
            tr = remove_baseline(np.array([p[sel], a["dissipation"][sel]]))
            rough_sum += tr.sum(axis=1)
            n_rough += int(sel.sum())
        del s21, a, b, p, raw
        _trim_malloc()
    if n_rough == 0:
        raise RuntimeError("no traces pass the masks: cannot build a template")
    if explicit is not None:
        tsel = explicit
    else:
        tsel = masks_all["final"] & (~is_prologue if s.exclude_prologue_from_template else True)
    rough_full = remove_baseline(rough_sum)
    rough_full = rough_full / np.abs(np.min(rough_full[0]))
    ws = window_start(T, s.rough_length, s.pre_fraction)
    rough = rough_full[:, ws : ws + s.rough_length]
    bank_rough = make_filter_bank(
        rough,
        psd_f.matrix(s.rough_length, sets["a"]),
        fs,
        sets["a"],
        (ta.polarity[sets["a"][0]], ta.polarity[sets["a"][1]]),
    )
    med.plan()
    timing["pass2_masks"] = time.perf_counter() - t0
    say(f"pass 2 done: template selection {n_rough}")

    # ------------------------------------------------------------------ pass 3
    t0 = time.perf_counter()
    tch = {"a": sets["a"], "b": sets["b"]}
    acc = {(k, c): np.zeros(nf, dtype=complex) for k, cs in tch.items() for c in cs}
    al_full = np.full(N, -1, dtype=np.int64)
    al_peak = np.full(N, -1, dtype=np.int64)
    al_frac = np.full(N, np.nan)
    ref = T // 2
    rspec = bank_rough.spectra(T)
    for i0, raw in source.iter_chunks(s.chunk, start, stop):
        j0 = i0 - start
        n = raw.shape[0]
        rows = np.flatnonzero(tsel[j0 : j0 + n])
        if rows.size == 0:
            continue
        s21 = loop.calibrate(raw[rows], f_bias)
        co = {**ta(s21), **tb(s21)}
        pa = remove_baseline(co[sets["a"][0]])
        Pf = np.fft.rfft(pa, axis=1)
        y = np.roll(np.fft.irfft(Pf * rspec[sets["a"][0]], T, axis=1), -bank_rough.pad_back, axis=1)
        al = alignment_peaks(y)
        al_full[j0 + rows] = al["argmax_full"]
        al_peak[j0 + rows] = al["peak_ind"]
        al_frac[j0 + rows] = al["frac"]
        ramp = np.conj(_phase_ramp(nf, T, al["peak_ind"] + al["frac"] - ref))
        for (k, c), v in acc.items():
            X = (
                Pf
                if (k == "a" and c == sets["a"][0])
                else np.fft.rfft(remove_baseline(co[c]), axis=1)
            )
            v += (X * ramp).sum(axis=0)
        del s21, co, pa, Pf, y, raw
        _trim_malloc()
    middle = float(np.median(al_full[tsel]))
    back = _phase_ramp(nf, T, np.array([middle - ref]))[0]
    templates_full = {}
    template_scale = {}
    for k, (c0, c1) in tch.items():
        tt = np.array([np.fft.irfft(acc[(k, c0)] * back, T), np.fft.irfft(acc[(k, c1)] * back, T)])
        tt = remove_baseline(tt)
        pol = ta.polarity if k == "a" else tb.polarity
        scale = abs(pulse_extreme(tt[0], pol[c0])) if k != "a" else abs(np.min(tt[0]))
        template_scale[k] = scale / n_rough
        templates_full[k] = tt / scale
    tau_phase = efold_time(templates_full["a"][0], ta.polarity[sets["a"][0]], dt)
    tau_diss = efold_time(templates_full["a"][1], ta.polarity[sets["a"][1]], dt)
    t_tail = _decay_time(templates_full["a"][0], ta.polarity[sets["a"][0]], s.tail_fraction, dt)
    timing["pass3_template"] = time.perf_counter() - t0
    say(f"pass 3 done: tau_phase={tau_phase * 1e6:.1f} us")

    # ------------------------------------------------------------------ filters
    t0 = time.perf_counter()
    if s.filter_length == "auto":
        t_post = max(s.n_tau * tau_phase, t_tail)
        need = t_post / dt / (1.0 - s.pre_fraction)
        cands = sorted(L for L in s.scan_lengths if need <= L)
        L_prod = int(cands[0]) if cands else int(max(s.scan_lengths))
        length_rule = (
            f"auto: smallest scan length with (1 - pre_fraction) L >= max(n_tau "
            f"tau_phase, t(tail_fraction)) = max({s.n_tau} x {tau_phase * 1e6:.2f}, "
            f"{t_tail * 1e6:.1f}) us"
        )
    else:
        L_prod = int(s.filter_length)
        length_rule = "fixed"

    def bank_for(k: str, L: int) -> FilterBank:
        c0, c1 = sets[k]
        pol = ta.polarity if k == "a" else tb.polarity
        w0 = window_start(T, L, s.pre_fraction)
        return make_filter_bank(
            templates_full[k][:, w0 : w0 + L],
            psd_f.matrix(L, sets[k]),
            fs,
            (c0, c1),
            (pol[c0], pol[c1]),
        )

    banks = {k: bank_for(k, L_prod) for k in sets}
    scan_banks = {
        L: {k: bank_for(k, L) for k in {f[0] for f in s.scan_filters}} for L in s.scan_lengths
    }
    timing["filters"] = time.perf_counter() - t0

    # ------------------------------------------------------------------ pass 5
    t0 = time.perf_counter()
    base_sel = masks_all["final"] & ~is_prologue
    scan_sel = base_sel if s.scan_selection == "mask" else np.ones(N, dtype=bool)
    resp = {}
    for k in sets:
        for key in banks[k].filters:
            resp[(k, key)] = np.full(N, np.nan)
            resp[(k, key, "arrival")] = np.full(N, np.nan)
            resp[(k, key, "argmax")] = np.full(N, -1, dtype=np.int64)
    scan_rows = np.flatnonzero(scan_sel)
    scan_pos = np.full(N, -1, dtype=np.int64)
    scan_pos[scan_rows] = np.arange(scan_rows.size)
    scan_resp = np.full((len(s.scan_lengths), len(s.scan_filters), scan_rows.size), np.nan)
    scan_arr = np.full_like(scan_resp, np.nan)
    first_filtered: dict[str, NDArray] = {}
    for i0, raw in source.iter_chunks(s.chunk, start, stop):
        j0 = i0 - start
        n = raw.shape[0]
        sl = slice(j0, j0 + n)
        s21 = loop.calibrate(raw, f_bias)
        co = {**ta(s21), **tb(s21)}
        if med_stop > 0:
            med.add_refine(co["phase"][:, :med_stop])
        need_ch = {c for cs in sets.values() for c in cs}
        spec = {c: np.fft.rfft(co[c], axis=1) for c in need_ch}
        del co, s21, raw
        for k in sets:
            r = circular_responses(spec, banks[k], T, return_filtered=(s.debug and j0 == 0))
            for key, d in r.items():
                resp[(k, key)][sl] = d["response"]
                resp[(k, key, "arrival")][sl] = d["arrival"]
                resp[(k, key, "argmax")][sl] = d["argmax"]
                if s.debug and j0 == 0:
                    first_filtered[f"{k}_{key}"] = d["filtered"][:30].copy()
        rows = np.flatnonzero(scan_sel[sl])
        if rows.size:
            sub = {c: v[rows] for c, v in spec.items()}
            pos = scan_pos[j0 + rows]
            for li, L in enumerate(s.scan_lengths):
                for fi, (k, key) in enumerate(s.scan_filters):
                    r = circular_responses(sub, scan_banks[L][k], T, which=[key])
                    scan_resp[li, fi, pos] = r[key]["response"]
                    scan_arr[li, fi, pos] = r[key]["arrival"]
        del spec
        _trim_malloc()
    prepulse_median = med.result() if med_stop > 0 else float("nan")
    prepulse_mean = np.where(
        np.isfinite(prepulse_mean_raw), prepulse_mean_raw - prepulse_median, prepulse_mean_raw
    )
    timing["pass5_responses"] = time.perf_counter() - t0
    say("pass 5 done")

    # ------------------------------------------------------------------ selections, scan
    t0 = time.perf_counter()
    pk_set, pk_key = s.photopeak_filter
    r_pp = resp[(pk_set, pk_key)]
    pp_base = tsel if explicit is not None else base_sel
    core = gaussian_resolving_power(r_pp[pp_base]) if pp_base.sum() >= 20 else None
    if core is not None:
        mu, sig = core["mu"], core["sigma"]
        photopeak = base_sel & (np.abs(r_pp - mu) <= s.photopeak_window * sig)
    else:
        mu = sig = float("nan")
        photopeak = np.zeros(N, dtype=bool)
    if explicit is not None:  # the averages describe the template population
        photopeak = tsel.copy()
    quality = np.ones(N, dtype=bool)
    for k, v in masks_all.items():
        if k not in ("final", "peak_height"):
            quality &= v
    sig_noise = float(np.sqrt(banks[pk_set].variance[pk_key]))
    prologue_sel = is_prologue & quality & (r_pp > s.prologue_snr * sig_noise)
    # alignment target: arrival of the production filter on the full template
    t_full = templates_full[pk_set]
    tspec = {c: np.fft.rfft(t_full[i])[None, :] for i, c in enumerate(sets[pk_set])}
    a_T = float(circular_responses(tspec, banks[pk_set], T, which=[pk_key])[pk_key]["arrival"][0])
    arr = resp[(pk_set, pk_key, "arrival")]
    aligned = np.abs(arr - a_T) <= s.max_align_shift
    n_misaligned = {
        "photopeak": int((photopeak & ~aligned).sum()),
        "prologue": int((prologue_sel & ~aligned).sum()),
    }
    photopeak &= aligned
    prologue_sel &= aligned

    scan_rows_l = []
    for li, L in enumerate(s.scan_lengths):
        for fi, (k, key) in enumerate(s.scan_filters):
            v = scan_resp[li, fi]
            row = {"L": int(L), "set": k, "filter": key, "n": int(v.size)}
            var = scan_banks[L][k].variance[key]
            row["sigma_noise"] = float(np.sqrt(var))
            if v.size >= 20:
                med_r = float(np.median(v))
                g = gaussian_resolving_power(v)
                row.update(
                    {
                        "median": med_r,
                        "R_gauss_lin": g["mu"] / g["fwhm"],
                        "sigma_gauss": g["sigma"],
                        "R_noise_lin": g["mu"] / (FWHM_PER_SIGMA * np.sqrt(var)),
                    }
                )
                if not s.scan_kde:
                    scan_rows_l.append(row)
                    continue
                try:
                    kd = kde_fwhm(v, min_grid=512, max_grid=4096)
                    row.update(
                        {
                            "fwhm_kde": kd["fwhm"],
                            "peak_kde": kd["peak"],
                            "R_kde_lin": med_r / kd["fwhm"],
                        }
                    )
                except (ValueError, np.linalg.LinAlgError) as exc:  # degenerate samples
                    row["kde_error"] = str(exc)
            scan_rows_l.append(row)
    timing["selection_scan"] = time.perf_counter() - t0
    say("scan done")

    # ------------------------------------------------------------------ pass 6: averages
    t0 = time.perf_counter()
    pol0 = ta.polarity[sets["a"][0]]
    onset = edge_crossing(templates_full["a"][0], pol0, 0.1)
    half = edge_crossing(templates_full["a"][0], pol0, 0.5)
    edges = log_bin_edges(s.log_bin_range[0], s.log_bin_range[1], s.n_log_bins)
    Bm = log_bin_matrix(T, dt, onset, edges)
    coverage = log_bin_coverage(T, dt, onset, edges)
    bl0 = int(max(0, np.floor(onset + s.avg_baseline[0] / dt)))
    bl1 = int(min(T, np.ceil(onset + s.avg_baseline[1] / dt)))
    rng = np.random.default_rng(s.seed)
    W = rng.poisson(1.0, size=(N, s.n_boot)).astype(np.uint8) if s.n_boot > 0 else None
    avg_ch = all_channels
    acc_pp = AverageAccumulator(avg_ch, T, Bm, W)
    acc_pr = AverageAccumulator(avg_ch, T, Bm, W)
    nu = np.fft.fftfreq(T)
    want = photopeak | prologue_sel
    for i0, raw in source.iter_chunks(s.chunk, start, stop):
        j0 = i0 - start
        n = raw.shape[0]
        rows = np.flatnonzero(want[j0 : j0 + n])
        if rows.size == 0:
            continue
        s21 = loop.calibrate(raw[rows], f_bias)
        shift = a_T - arr[j0 + rows]
        Z = np.fft.fft(s21, axis=1)
        del s21
        ramp = np.multiply.outer(shift, -2j * np.pi * nu)
        np.exp(ramp, out=ramp)
        Z *= ramp
        del ramp
        s21 = np.fft.ifft(Z, axis=1)
        del Z
        co = {**ta(s21), **tb_dyn(s21)}
        del s21, raw
        for c in avg_ch:
            co[c] = co[c] - co[c][:, bl0:bl1].mean(axis=1, keepdims=True)
        gi = j0 + rows
        for acc_, mask_ in ((acc_pp, photopeak), (acc_pr, prologue_sel)):
            r2 = np.flatnonzero(mask_[gi])
            if r2.size:
                acc_.add({c: co[c][r2] for c in avg_ch}, gi[r2])
        del co
        _trim_malloc()
    avg_pp = acc_pp.result()
    avg_pr = acc_pr.result()
    timing["pass6_averages"] = time.perf_counter() - t0
    say("pass 6 done")

    def timing_of(mean: NDArray, ch: str) -> dict:
        if not np.all(np.isfinite(mean)):
            return {}
        pol = (ta.polarity | tb_dyn.polarity)[ch]
        try:
            return {
                "t10_samples": edge_crossing(mean, pol, 0.1),
                "t50_samples": edge_crossing(mean, pol, 0.5),
                "t_peak_samples": float(np.argmax(pol * mean)),
                "efold_s": efold_time(mean, pol, dt),
            }
        except (IndexError, ValueError):
            return {}

    # ------------------------------------------------------------------ assemble
    arrays: dict[str, NDArray] = {}
    arrays["record_index"] = np.arange(start, stop, dtype=np.int32)
    arrays["peak_index"] = peak_index.astype(np.int16)
    arrays["peak_height"] = peak_height.astype(fdt)
    arrays["peak_offset_i"] = peak_offset_i.astype(np.int16)
    arrays["integral"] = integral.astype(fdt)
    arrays["prepulse_rms"] = prepulse_rms.astype(fdt)
    arrays["prepulse_mean"] = prepulse_mean.astype(fdt)
    arrays["postpulse_min_slope"] = slope.astype(fdt)
    for k, v in masks_all.items():
        arrays[f"mask_{k}"] = v
    if s.mask_rule is not None:
        arrays["mask_final_fixed"] = mask_fixed
    arrays["is_prologue"] = is_prologue
    arrays["sel_template"] = tsel
    arrays["sel_photopeak"] = photopeak
    arrays["sel_prologue"] = prologue_sel
    for c in base_channels:
        arrays[f"baseline_{c}"] = baselines[c].astype(np.float32)
    for c in pre_channels:
        arrays[f"pretrig_{c}"] = pretrig[c].astype(fdt)
    for k in sets:
        for key in banks[k].filters:
            arrays[f"resp_{k}_{key}"] = resp[(k, key)].astype(fdt)
            arrays[f"arrival_{k}_{key}"] = resp[(k, key, "arrival")].astype(
                np.float64 if s.store_float64 else np.float32
            )
            if s.store_float64:
                arrays[f"argmax_{k}_{key}"] = resp[(k, key, "argmax")].astype(np.int32)
    arrays["scan_lengths"] = np.array(s.scan_lengths, dtype=np.int32)
    arrays["scan_rows"] = scan_rows.astype(np.int32)
    arrays["scan_filters"] = np.array([f"{k}_{key}" for k, key in s.scan_filters])
    arrays["scan_resp"] = scan_resp.astype(np.float64 if s.store_float64 else np.float32)
    arrays["scan_arrival_ref"] = np.int32(T // 2)
    arrays["scan_arrival_cs"] = _centisamples(scan_arr - T // 2)
    for k in sets:
        arrays[f"template_full_{k}"] = templates_full[k].astype(np.float64)
        b = banks[k]
        w0 = window_start(T, L_prod, s.pre_fraction)
        arrays[f"template_{k}"] = templates_full[k][:, w0 : w0 + L_prod]
        for key, f in b.filters.items():
            arrays[f"filter_{k}_{key}"] = f
        J = psd_f.matrix(L_prod, sets[k])
        arrays[f"psd_{k}_00"] = J[0, 0].real
        arrays[f"psd_{k}_11"] = J[1, 1].real
        arrays[f"psd_{k}_01"] = J[0, 1]
    arrays["psd_f"] = psd_f.result(L_prod)["f"]
    na = psd_all.result(s.noise_psd_length)
    arrays["noise_psd_f"] = na["f"]
    for (c0, c1), v in ((kk, vv) for kk, vv in na.items() if kk != "f"):
        arrays[f"noise_psd_{c0}" if c0 == c1 else f"noise_csd_{c0}__{c1}"] = v
    arrays["avg_channels"] = np.array(avg_ch)
    arrays["avg_log_edges"] = edges
    for tag, av in (("pp", avg_pp), ("prologue", avg_pr)):
        arrays[f"avg_{tag}_mean"] = av["mean"].astype(np.float32)
        arrays[f"avg_{tag}_sem"] = av["sem"].astype(np.float32)
        arrays[f"avg_{tag}_log_mean"] = av["log_mean"]
        arrays[f"avg_{tag}_log_cov"] = av["log_cov"].astype(np.float32)
        if "log_boot" in av:
            arrays[f"avg_{tag}_log_boot"] = av["log_boot"].astype(np.float32)
    if s.debug:
        arrays["dbg_rough_template"] = rough
        arrays["dbg_rough_filter_phase"] = bank_rough.filters[sets["a"][0]]
        arrays["dbg_align_argmax_full"] = al_full
        arrays["dbg_align_peak_ind"] = al_peak
        arrays["dbg_align_frac"] = al_frac
        r1000 = psd_f.result(s.rough_length)
        arrays["dbg_psd_rough_f"] = r1000["f"]
        for key2, v in r1000.items():
            if key2 != "f":
                arrays[f"dbg_psd_rough_{key2[0]}__{key2[1]}"] = v
        for k2, v in first_filtered.items():
            arrays[f"dbg_filtered30_{k2}"] = v
        for c, v in noise_first.items():
            arrays[f"dbg_noise_first20000_{c}"] = v
    for c, v in keep.items():
        arrays[f"first_{c}"] = v

    meta = {
        "engine": "mkidtools.pulses.reduce_pulse_file",
        "array_doc": ARRAY_DOC,
        "settings": s.to_dict(),
        "source": source.describe(),
        "loop_params": loop.to_dict(),
        "energy_eV": energy_eV,
        "n_records": N,
        "range": [start, stop],
        "coordinates": {"a": ta.describe(), "b": tb_dyn.describe()},
        "x_ki_op": x_ki_used,
        "x_ki_op_label": getattr(tb, "x_ki_label", ""),
        "zeta_op_noise": [zeta_op.real, zeta_op.imag],
        "zeta_op_pretrigger": [zeta_pre.real, zeta_pre.imag],
        "zeta_op_rel_diff": abs(zeta_pre - zeta_op) / abs(zeta_op),
        "noise_mean": noise_mean,
        "noise_var": noise_var,
        "peak_index_mode": mode,
        "peak_offset": po,
        "prepulse_median": prepulse_median,
        "changepoint": cp,
        "n_prologue": int(is_prologue.sum()),
        "mask_pass_fraction": {k: float(v.mean()) for k, v in masks_all.items()},
        "masks_effective": masks_eff.to_dict(),
        "photopeak_mode_rad": mu_pp,
        "sigma_noise_phase_rad": sigma_ph,
        "mask_final_fixed_fraction": float(mask_fixed.mean()) if s.mask_rule is not None else None,
        "n_mask_final": int(masks_all["final"].sum()),
        "n_template": n_rough,
        "template_selection": "explicit template_rows" if explicit is not None else "masks",
        "scan_selection": s.scan_selection,
        "pretrigger_window_samples": [0, pre_stop],
        "align_middle_index": middle,
        "template_scale": template_scale,
        "tau_phase_efold_s": tau_phase,
        "tau_dissipation_efold_s": tau_diss,
        "t_tail_fraction_s": t_tail,
        "filter_length": L_prod,
        "filter_length_rule": length_rule,
        "filter_variance": {k: b.variance for k, b in banks.items()},
        "filter_norm": {k: b.norm for k, b in banks.items()},
        "photopeak": {
            "filter": list(s.photopeak_filter),
            "mu": mu,
            "sigma": sig,
            "window": s.photopeak_window,
            "n": int(photopeak.sum()),
            "core_fit": core,
        },
        "prologue_sample": {
            "n": int(prologue_sel.sum()),
            "snr": s.prologue_snr,
            "sigma_noise": sig_noise,
        },
        "n_excluded_misaligned": n_misaligned,
        "scan": scan_rows_l,
        "averages": {
            "align_arrival_template": a_T,
            "onset_t10_samples": onset,
            "half_rise_t50_samples": half,
            "baseline_window_samples": [bl0, bl1],
            "log_bin_coverage": coverage.tolist(),
            "max_abs_shift_samples": float(np.nanmax(np.abs(a_T - arr[photopeak | prologue_sel])))
            if np.any(photopeak | prologue_sel)
            else None,
            "n_photopeak": avg_pp["n"],
            "n_prologue": avg_pr["n"],
            "log_bin_centres_s": np.sqrt(edges[1:] * edges[:-1]).tolist(),
            "timing_photopeak": {
                c: timing_of(avg_pp["mean"][i], c)
                for i, c in enumerate(avg_ch)
                if c in ("phase", "dissipation", "Y", "Xqp", "Y_dyn", "Xqp_dyn", "X", "X_dyn")
            },
        },
        "timing_s": timing,
    }
    if extra_meta:
        meta["extra"] = extra_meta
    timing["total"] = time.perf_counter() - t_start
    return ReductionProducts(
        arrays=arrays, meta=meta, banks={"prod": banks, "scan": scan_banks, "rough": bank_rough}
    )


def with_range(settings: ReductionSettings, start: int, stop: int | None) -> ReductionSettings:
    """Copy of ``settings`` restricted to records [start, stop).

    Parameters
    ----------
    settings : ReductionSettings
        Settings to copy.
    start : int
        First record.
    stop : int or None
        One past the last record (None: to the end of the run).

    Returns
    -------
    ReductionSettings
        ``dataclasses.replace(settings, start=start, stop=stop)``.
    """
    return replace(settings, start=start, stop=stop)
