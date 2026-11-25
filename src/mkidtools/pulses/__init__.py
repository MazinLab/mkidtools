"""Streaming pulse-reduction engine for MKID photon-pulse data (analog IQ readout).

Typical use::

    from mkidtools.pulses import (AnalogPulseSource, LoopParams, ReductionSettings,
                                  reduce_pulse_file, save_products)

    src = AnalogPulseSource(row.pulse_path, row.noise_path)
    loop = LoopParams.from_package(fit_s21(...).params)
    prod = reduce_pulse_file(src, loop, ReductionSettings(), energy_eV=row.energy_eV)
    save_products(prod, out_dir / row.stamp)

Relation to mkidcalculator
--------------------------
The pipeline follows the pulse analysis of N. Zobrist's mkidcalculator
(https://github.com/zobristnicholas/mkidcalculator, GPL-3.0): the analytic phase and
dissipation (``S21.phase_and_dissipation(form='analytic')``), the trace metrics and masks
(``Pulse.characterize_traces``, ``Pulse.mask_*``), the two-pass template
(``Pulse.make_template``), the noise spectra and optimal filters (``Noise.compute_psd``,
``Pulse.make_filters``) and the energy calibration and KDE resolving power
(``Loop.compute_energy_calibration``, ``Pulse._compute_fwhm``).
:meth:`ReductionSettings.mkc` reproduces mkidcalculator's choices.  The package deliberately
differs in these respects:

- records are streamed in blocks and never all held in memory; the metrics are vectorised and
  the aligned template is accumulated in the frequency domain;
- filters are applied with length-N FFTs over the whole record (equivalent to
  mkidcalculator's wrap-padded convolution), and arrival times are refined between samples;
- by default the dark-count prologue before the source-on changepoint is kept out of the
  template, and the production filter length is chosen from the pulse decay instead of being
  fixed by ``shrink``;
- the mask windows can be placed for any record length and rescaled to each run's pulse
  depth and noise (:meth:`MaskSettings.for_record`,
  :class:`~mkidtools.pulses.metrics.RelativeMaskRule`);
- further coordinates (exact resonator state, loop-centred Θ₁/D₁), sub-sample readouts,
  re-filtering with frozen filters, a pre-trigger operating-point correction and an
  energy-blind calibration chain are added.

Each module that follows mkidcalculator names the functions it follows, with pinned links to
their source lines, in its ``References`` section.

The modules, in the order a reduction uses them:

- :mod:`~mkidtools.pulses.loop` — loop-fit parameters, calibration, Swenson x at the tone;
- :mod:`~mkidtools.pulses.coordinates` — pluggable coordinate transforms (set a:
  mkidcalculator analytic phase/dissipation; set b: exact state Y, X, dn, Xqp, static and
  ring-down corrected);
- :mod:`~mkidtools.pulses.metrics` — vectorised mkidcalculator mask metrics, masks,
  the source-on (dark-count) changepoint, exact streaming median;
- :mod:`~mkidtools.pulses.filters` — Welch noise matrices, 1-D/2-D optimal filters,
  FFT-circular application;
- :mod:`~mkidtools.pulses.template` — alignment and template helpers;
- :mod:`~mkidtools.pulses.averages` — streaming full-resolution / log-binned averages
  with sample and Poisson-bootstrap covariances;
- :mod:`~mkidtools.pulses.resolution` — mkidcalculator energy calibration and KDE R,
  bootstrap and Gaussian R, noise-limited R;
- :mod:`~mkidtools.pulses.reduce` — :func:`reduce_pulse_file`;
- :mod:`~mkidtools.pulses.refilter` — apply *frozen* (shared) filter banks to any run,
  shared noise matrices and filter ladders;
- :mod:`~mkidtools.pulses.readout` — sub-sample readouts of the filter output (cmax,
  aligned);
- :mod:`~mkidtools.pulses.prepulse` — pre-trigger operating-point features and a
  regression of ln r on them (cross-validated or frozen);
- :mod:`~mkidtools.pulses.calibration` — energy-blind calibration (loglog, windowed
  medians, leave-one-wavelength-out), fast KDE, local/secant R, filter-length rule;
- :mod:`~mkidtools.pulses.selection` — pile-up (arrival-consistency) and energy-blind
  masks;
- :mod:`~mkidtools.pulses.lineshape` — Gaussian + EMG-tail and two-Gaussian line fits;
- :mod:`~mkidtools.pulses.driver` — process-pool driver over manifest rows.
"""

from mkidtools.pulses.averages import AverageAccumulator, log_bin_edges, log_bin_matrix
from mkidtools.pulses.calibration import Calibration, make_calibration
from mkidtools.pulses.coordinates import (
    AnalyticCoordinates,
    CoordinateTransform,
    ExactCoordinates,
    GeometricCoordinates,
    zeta_reference,
)
from mkidtools.pulses.filters import (
    FilterBank,
    PSDAccumulator,
    circular_responses,
    make_filter_bank,
)
from mkidtools.pulses.loop import LoopParams, swenson_y_increasing
from mkidtools.pulses.metrics import (
    MaskSettings,
    StreamingMedian,
    apply_masks,
    global_peak_offset,
    peak_metrics,
    prepulse_postpulse_metrics,
    source_on_changepoint,
)
from mkidtools.pulses.prepulse import (
    PREPULSE_MODELS,
    FrozenPrepulseModel,
    crossval_correct,
    fit_all_lines,
    prepulse_features,
)
from mkidtools.pulses.reduce import (
    ReductionProducts,
    ReductionSettings,
    load_products,
    reduce_pulse_file,
    save_products,
)
from mkidtools.pulses.refilter import (
    apply_filter_bank,
    build_shared_filter_bank,
    shared_noise_psd,
)
from mkidtools.pulses.resolution import (
    bootstrap_resolving_power,
    energy_calibration,
    gaussian_resolving_power,
    kde_fwhm,
    noise_limited_resolving_power,
    resolving_power,
)
from mkidtools.pulses.selection import clean_mask, energy_blind_masks
from mkidtools.pulses.sources import AnalogPulseSource, ArrayPulseSource, PulseSource

__all__ = [
    "AnalogPulseSource",
    "ArrayPulseSource",
    "PulseSource",
    "LoopParams",
    "swenson_y_increasing",
    "CoordinateTransform",
    "AnalyticCoordinates",
    "ExactCoordinates",
    "GeometricCoordinates",
    "Calibration",
    "make_calibration",
    "PREPULSE_MODELS",
    "FrozenPrepulseModel",
    "crossval_correct",
    "fit_all_lines",
    "prepulse_features",
    "apply_filter_bank",
    "build_shared_filter_bank",
    "shared_noise_psd",
    "clean_mask",
    "energy_blind_masks",
    "zeta_reference",
    "MaskSettings",
    "StreamingMedian",
    "apply_masks",
    "global_peak_offset",
    "peak_metrics",
    "prepulse_postpulse_metrics",
    "source_on_changepoint",
    "FilterBank",
    "PSDAccumulator",
    "circular_responses",
    "make_filter_bank",
    "AverageAccumulator",
    "log_bin_edges",
    "log_bin_matrix",
    "ReductionProducts",
    "ReductionSettings",
    "reduce_pulse_file",
    "save_products",
    "load_products",
    "energy_calibration",
    "kde_fwhm",
    "resolving_power",
    "bootstrap_resolving_power",
    "gaussian_resolving_power",
    "noise_limited_resolving_power",
]
