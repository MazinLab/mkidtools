"""Automatic identification and extraction of resonator dips from feedline sweeps.

A feedline sweep covers a wide frequency range and may contain several resonator dips
superimposed on a slowly varying background (cable ripple, amplifier roll-off, etc.).
This module provides tools to locate those dips and extract windowed sub-sweeps suitable
for single-resonator S21 fitting.

Two detectors are provided:

- :func:`find_resonators` works on the **amplitude**, subtracting a rolling
  background envelope from ``|S21|`` and finding dips.  It sees any resonator
  deep enough to stand above its estimated background, including low-Q ones,
  but the background estimate is a liability when the feedline has structure on
  a scale comparable to the resonator spacing.
- :func:`find_resonators_phase` works on the **local slope of the unwrapped
  phase**, which is large only near a resonance.  It needs no background
  estimate or delay calibration and cannot be fooled by ``|S21|`` ripple, but
  misses resonators whose phase never turns sharply — chiefly those sampled
  with too few points per linewidth.

They fail in different ways, so on unfamiliar data it is worth running both and
comparing.

Algorithm overview (:func:`find_resonators`)
--------------------------------------------
1. Convert |S21| to dB and estimate a smooth background envelope using a rolling
   high-percentile filter.
2. Subtract the background to obtain a depth-above-background trace.
3. Find peaks in the depth trace with ``scipy.signal.find_peaks``.
4. Estimate the FWHM of each peak (in Hz) and compute an effective Q = f / FWHM.
5. Reject candidates outside the Q range [``min_q``, ``max_q``] and below
   ``min_depth_db``.
6. Optionally reject candidates spaced closer than ``min_separation_hz``.
7. For each surviving resonator, window the sweep to ±``window_n_fwhm`` × FWHM,
   clipped to the midpoint between adjacent resonators (handles dense arrays).

Algorithm overview (:func:`find_resonators_phase`)
--------------------------------------------------
1. Difference the unwrapped phase, giving the phase step per frequency point.
2. Find peaks of both signs whose prominence exceeds a threshold, by default a
   multiple of the sweep's own robust phase noise.
3. Convert each peak's half-prominence width to a coarse Q estimate and reject
   candidates outside [``min_q``, ``max_q``].
4. Suppress re-detections: the same peak found in both signs, and the flanking
   side lobes intrinsic to a resonance's phase-slope profile.
5. Optionally reject candidates spaced closer than ``min_separation_hz``, which
   could not be fitted individually.
6. Window each survivor as in step 7 above.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass

import numpy as np
import scipy.ndimage
import scipy.signal
from numpy.typing import ArrayLike, NDArray

from mkidtools.data import MultiPowerSweep, SweepData


class PhaseSlopeThresholdTooLow(ValueError):
    """Raised when a phase-slope detection threshold sits inside the noise.

    So many peaks clear the threshold that the result cannot be a list of
    resonators, so :func:`find_resonators_phase` stops rather than spending
    minutes windowing noise.

    Attributes
    ----------
    threshold : float
        The prominence threshold that was used [rad/point].
    n_raw_candidates : int
        Number of raw peaks that cleared it.
    max_candidates : int
        The limit that was exceeded.
    """

    def __init__(self, threshold: float, n_raw_candidates: int, max_candidates: int):
        self.threshold = threshold
        self.n_raw_candidates = n_raw_candidates
        self.max_candidates = max_candidates
        super().__init__(
            f"{n_raw_candidates} peaks exceed a prominence of {threshold:.4g} "
            f"rad/point (limit {max_candidates}), so this threshold is inside the "
            f"noise. Raise it, use prominence='auto', or call "
            f"phase_slope_prominence_scan() to locate the usable plateau."
        )


@dataclass
class ResonatorCandidate:
    """A resonator candidate identified in a feedline sweep.

    Attributes
    ----------
    freq_hz : float
        Estimated resonant frequency [Hz].
    fwhm_hz : float
        Estimated full-width at half-maximum of the dip [Hz].
    q_estimate : float
        Effective Q = freq_hz / fwhm_hz.
    depth_db : float
        Dip depth relative to the background envelope [dB].
    sweep : SweepData
        Frequency-windowed sub-sweep centred on this resonator.
    phase_slope_rad_per_point : float, optional
        Signed per-sample unwrapped-phase step at resonance [rad], measured as
        a prominence relative to the local phase-slope baseline.  The magnitude
        scales as ``(2 df / f_r) Q_i^2 / (Q_i + Q_c)``.  The sign is the
        direction the phase turns, which for a well-sampled sweep is a property
        of the recording convention and hence common to every resonator in the
        trace.  Do **not** use it as a rejection criterion: on an undersampled
        sweep the signs are genuinely mixed, because the sampling grid may land
        on a flanking side lobe rather than the central peak (observed on a
        measured feedline sweep with 1-4 points per linewidth, where the mix was
        stable across readout power and every candidate matched a real
        amplitude dip).  Only set by :func:`find_resonators_phase`; ``None``
        for amplitude-based detection.
    """

    freq_hz: float
    fwhm_hz: float
    q_estimate: float
    depth_db: float
    sweep: SweepData
    phase_slope_rad_per_point: float | None = None


def find_resonators(
    sweep: SweepData,
    min_q: float = 1000.0,
    max_q: float = 1.0e7,
    min_depth_db: float = 1.0,
    min_separation_hz: float | None = None,
    window_n_fwhm: float = 5.0,
    min_window_points: int = 15,
    background_window_hz: float = 200.0e6,
    background_percentile: float = 90.0,
) -> list[ResonatorCandidate]:
    """Identify resonator dips in a (potentially wide-band) feedline sweep.

    Parameters
    ----------
    sweep : SweepData
        Input sweep. May be a wide-band feedline scan or a single-resonator scan.
    min_q : float, optional
        Minimum effective Q = f / FWHM for a candidate to be kept.
        Increase to reject broader ripples. Default: 1000.
    max_q : float, optional
        Maximum effective Q. Candidates above this are likely noise spikes rather
        than real resonators. Default: 1e7.
    min_depth_db : float, optional
        Minimum dip depth relative to the background envelope [dB].
        Increase to suppress shallow noise features. Default: 1.0.
    min_separation_hz : float, optional
        Minimum spacing between neighbouring candidates [Hz].  Where two or
        more surviving candidates are closer than this, *all* members of that
        cluster are rejected: blended resonances cannot be fitted individually,
        so neither one's parameters would be trustworthy.  Applied after the
        shoulder-artefact suppression below and before windowing.  Default
        ``None`` (no separation requirement).
    window_n_fwhm : float, optional
        Half-width of the extracted sub-sweep window, expressed as a multiple of
        the estimated FWHM. For densely packed resonators the window is
        automatically clipped to the midpoint between neighbours.
        Default: 5.0.
    min_window_points : int, optional
        Minimum number of frequency points that must fall within the extracted
        window for a candidate to be kept. Candidates with fewer points than
        this are too poorly sampled to fit and are likely artefacts on the
        shoulder of a nearby deeper resonator.  Decrease if you have
        high-Q resonators in a sparsely sampled sweep.  Default: 15.
    background_window_hz : float, optional
        Width of the rolling window used to estimate the smooth background
        envelope [Hz]. Should be much larger than the spacing between resonators
        but smaller than the scale on which the amplifier/cable response varies.
        Default: 200 MHz.  A window wider than the swept band is clamped to the
        band, which makes the background a single flat percentile of the whole
        sweep — the correct limit, and the reason the default is safe on a
        narrow-band sweep.  Reduce it if the sweep is narrow *and* the feedline
        response varies noticeably across it.
    background_percentile : float, optional
        Percentile used within each rolling window when estimating the background.
        A high value (e.g. 90) approximates the upper envelope, suppressing
        resonator dips. Default: 90.

    Returns
    -------
    list[ResonatorCandidate]
        Identified resonators sorted by frequency in ascending order.
        Returns an empty list if no candidates pass all filters.
    """
    freqs = sweep.freqs
    s21_db = 20.0 * np.log10(np.abs(sweep.s21) + 1e-300)

    df = _median_spacing(freqs)  # Hz per sample
    bg_samples = max(3, int(round(background_window_hz / df)))

    background_db = _rolling_percentile(s21_db, bg_samples, background_percentile)
    depth_db = background_db - s21_db  # positive at dip centres

    # --- peak finding -------------------------------------------------------
    # Minimum width in samples corresponding to min_q:
    #   FWHM = f / Q  →  samples = FWHM / df = f / (Q * df)
    # Use the centre frequency as a representative scale.
    f_centre = float(np.median(freqs))
    min_width_samples = max(1, f_centre / (max_q * df))
    max_width_samples = f_centre / (min_q * df)

    peaks, properties = scipy.signal.find_peaks(
        depth_db,
        height=min_depth_db,
        width=[min_width_samples, max_width_samples],
        rel_height=0.5,  # measure width at half the peak height (≈ FWHM)
    )

    if len(peaks) == 0:
        return []

    # --- convert peak properties to physical units --------------------------
    candidates: list[ResonatorCandidate] = []
    for i, idx in enumerate(peaks):
        freq_hz = float(freqs[idx])
        # scipy returns widths in samples; convert to Hz
        fwhm_hz = float(properties["widths"][i]) * df
        q_est = freq_hz / fwhm_hz if fwhm_hz > 0 else np.inf
        depth = float(properties["peak_heights"][i])

        # Q filter (width filter above already constrains this, but floating-
        # point conversion can push edge cases outside the range)
        if not (min_q <= q_est <= max_q):
            continue

        candidates.append(
            ResonatorCandidate(
                freq_hz=freq_hz,
                fwhm_hz=fwhm_hz,
                q_estimate=q_est,
                depth_db=depth,
                sweep=sweep,  # placeholder; windowed below
            )
        )

    if not candidates:
        return []

    candidates.sort(key=lambda c: c.freq_hz)

    # --- suppress shoulder artefacts near deep resonators -------------------
    # A very deep resonator can create spurious peaks on its shoulders where
    # the background estimate is slightly pulled down.  Drop any candidate
    # whose centre falls within the FWHM of a deeper neighbour.
    survivors: list[ResonatorCandidate] = []
    for i, cand in enumerate(candidates):
        dominated = False
        for j, other in enumerate(candidates):
            if i == j:
                continue
            if other.depth_db > cand.depth_db and abs(cand.freq_hz - other.freq_hz) < other.fwhm_hz:
                dominated = True
                break
        if not dominated:
            survivors.append(cand)
    candidates = survivors

    # --- reject candidates too closely spaced to fit individually -----------
    if min_separation_hz is not None:
        candidates = _reject_blended(candidates, min_separation_hz)

    if not candidates:
        return []

    # --- window each candidate, clipped to neighbour midpoints --------------
    return _window_candidates(sweep, candidates, window_n_fwhm, min_window_points)


def find_resonators_phase(
    sweep: SweepData | MultiPowerSweep,
    power_vna_dbm: float | None = None,
    prominence: float | str = "auto",
    prominence_k_sigma: float = 15.0,
    direction: str = "both",
    min_q: float = 1000.0,
    max_q: float = 1.0e7,
    min_separation_hz: float | None = None,
    smooth_samples: int = 1,
    sidelobe_n_fwhm: float = 1.5,
    window_n_fwhm: float = 10.0,
    min_window_points: int = 15,
    max_candidates: int | None = 10_000,
) -> list[ResonatorCandidate]:
    """Identify resonators from the steepness of the unwrapped S21 phase.

    A resonator traces a circle in the complex plane as the probe frequency
    sweeps through it, so the *phase* of S21 advances rapidly near ``f_r`` and
    slowly elsewhere.  The narrower the resonance, the more phase is traversed
    per frequency point, so peaks in ``diff(unwrap(angle(S21)))`` pick out
    high-Q resonators.  Because only the *local* phase slope matters, a smooth
    feedline/cable-delay phase ramp is a constant offset in the differenced
    trace and is removed for free by prominence-based peak finding — no
    baseline or delay calibration is required, and standing-wave ripple in
    ``|S21|`` cannot produce a false positive.

    This is cheaper than :func:`find_resonators` (one ``diff`` and one
    ``find_peaks`` instead of a rolling percentile filter over the whole band)
    and is more robust on sweeps with strong feedline structure, at the cost of
    missing shallow or low-Q resonators whose phase never turns sharply.

    Parameters
    ----------
    sweep : SweepData or MultiPowerSweep
        Input sweep, typically a wide-band feedline scan.  If a
        :class:`~mkidtools.data.MultiPowerSweep` is given, one power is
        selected via *power_vna_dbm*.
    power_vna_dbm : float, optional
        Which VNA power to run detection on, used only when *sweep* is a
        :class:`~mkidtools.data.MultiPowerSweep`.  Default ``None``
        selects an intermediate power (the median of the available powers),
        which is usually the best compromise: low powers are noisy and high
        powers drive the resonators nonlinear, both of which flatten the
        phase turn.
    prominence : float or 'auto', optional
        Minimum peak prominence of the per-sample phase step [rad], i.e. how
        far the phase step at resonance must rise above the surrounding
        phase-slope baseline.  Default ``'auto'`` sets it to
        *prominence_k_sigma* times the robust per-point phase noise measured
        from this sweep, which is strongly preferred over a fixed number: the
        phase noise scales as the inverse amplitude SNR, so the appropriate
        threshold moves by more than an order of magnitude across a power
        sweep.  A float sets the threshold directly in rad/point.

        Note the threshold is *per frequency point*, not per Hz, so a fixed
        value is also tied to the sweep step size.  For the ideal shunt
        resonator the per-point step at resonance is

        .. math:: \\Delta\\varphi \\approx \\frac{2\\,\\Delta f}{f_r}
                  \\frac{Q_i^2}{Q_i + Q_c}

        (accurate to a few percent given at least ~10 points per linewidth),
        which is the way to check whether a target resonator is detectable at
        all for a given sweep step.
    prominence_k_sigma : float, optional
        Threshold in units of the robust per-point phase noise, used only when
        ``prominence='auto'``.  Pure noise produces prominences up to ~6-8
        sigma over 1e5 samples, and the detected-count-versus-threshold curve
        typically plateaus from ~12 sigma to ~40 sigma, so the default of 15
        sits at the low end of that plateau (favouring completeness over
        purity).  Use :func:`phase_slope_prominence_scan` to locate the
        plateau on a particular sweep.  Default: 15.
    direction : {'both', 'positive', 'negative'}, optional
        Sign of the phase step to search for.  Which sign a resonance produces
        is a property of how the trace was recorded — the sign convention of
        the instrument's phase, whether the data are conjugated, the sweep
        direction — and not of the resonator, so it is generally not known in
        advance.  Default ``'both'`` searches each sign, which makes detection
        convention-independent; the duplicates this creates are removed by
        *sidelobe_n_fwhm*.  Restrict to one sign only if you know the
        convention and want the extra rejection.
    min_q, max_q : float, optional
        Keep only candidates whose width-derived Q estimate falls in this
        range.  See Notes on how loosely this Q should be interpreted.
        Defaults: 1000 and 1e7.
    min_separation_hz : float, optional
        Minimum spacing between neighbouring candidates [Hz].  Where two or
        more surviving candidates are closer than this, *all* members of that
        cluster are rejected: blended resonances cannot be fitted individually
        and neither one's parameters would be trustworthy.  Default ``None``
        (no separation requirement).  This is a physical fittability cut and is
        applied after, and independently of, the duplicate suppression
        controlled by *sidelobe_n_fwhm*.
    smooth_samples : int, optional
        Width of a moving average applied to the differenced phase before peak
        finding [samples].  Default 1 (no smoothing).  Use 3-5 on noisy sweeps
        where single-point phase noise triggers false peaks.  Smoothing lowers
        the noise and the peak height together; with ``prominence='auto'`` the
        threshold follows the reduced noise automatically.
    sidelobe_n_fwhm : float, optional
        Radius within which a weaker opposite-sign candidate is discarded as a
        side lobe of a stronger one, in units of the **broader** of the two
        candidates' widths (see Notes for why the broader one is the right
        scale).  Only relevant for ``direction='both'``.  Set to 0 to disable
        side-lobe suppression, which is a useful diagnostic when you suspect a
        real resonator is being absorbed.  Default: 1.5, chosen by scanning
        this parameter on synthetic sweeps of known content and on measured
        feedline sweeps; 1.0 already recovers synthetic truth, and values
        above ~2 begin to cascade (suppressing a peak frees the candidates it
        was itself suppressing, so the count can rise again).
    window_n_fwhm : float, optional
        Half-width of the extracted sub-sweep window as a multiple of the
        phase-peak width.  The phase-slope peak is roughly half the resonance
        linewidth (see Notes), so the default of 10 corresponds to about
        ±5 linewidths.  Windows are clipped to the midpoint between
        neighbouring candidates.  Default: 10.
    min_window_points : int, optional
        Minimum number of frequency points in the extracted window for a
        candidate to be kept.  Default: 15.
    max_candidates : int, optional
        Refuse to proceed if more than this many raw peaks clear the threshold,
        which means the threshold is inside the noise.  Default 10000; pass
        ``None`` to disable the guard (be prepared to wait).

    Returns
    -------
    list[ResonatorCandidate]
        Identified resonators sorted by frequency in ascending order, each
        carrying a windowed sub-sweep ready for
        :func:`~mkidtools.fitting.fit_s21`.  Returns an empty list if no
        candidate passes the filters.

    Raises
    ------
    PhaseSlopeThresholdTooLow
        If more than *max_candidates* peaks clear the threshold.  Use
        :func:`phase_slope_prominence_scan` to find a usable threshold.

    Notes
    -----
    Writing ``S21 = 1 - d / (1 + i u)`` for the ideal shunt resonator, with
    ``d = Q_l / Q_c`` and reduced detuning ``u = 2 Q_l (f - f_r) / f_r``, the
    phase slope is

    .. math:: \\frac{d\\theta}{du} = \\frac{d\\,(1 - d - u^2)}
              {(1 + u^2 - d)^2 + d^2 u^2}

    which peaks on resonance at ``d / (1 - d) = Q_i / Q_c`` — the origin of
    the per-point step quoted under *prominence*.  Note ``d < 1`` always, since
    ``d = Q_i / (Q_i + Q_c)``, so this slope is single-signed: all resonators in
    a trace turn the phase the same way, and the observed sign reflects the
    recording convention rather than any property of the individual resonator.
    Two consequences shape this implementation:

    - The slope **changes sign at** ``u = +/- sqrt(1 - d)``, so every resonator
      appears as a central peak flanked by two opposite-sign side lobes, which
      ``direction='both'`` would report as extra resonators.  The lobes are
      never stronger than 1/8 of the central peak (the ratio is 0.125 for weak
      coupling, falling to 0.008 at ``d = 0.99``), so they only appear at
      thresholds well below the central peak.  Their distance from the centre
      is at most ``u ~ 1.72``, i.e. within about one linewidth — but expressed
      in units of the *central peak's* width that distance runs from 1.8
      (weak coupling) to 17 (``d = 0.99``), because the central peak narrows
      sharply as the coupling strengthens.  The lobes themselves stay broad,
      so the **broader** of two candidates is the reliable measure of the
      linewidth and hence of the suppression radius; that is what
      *sidelobe_n_fwhm* scales.  The cost is that two genuine resonators
      within that radius are reported as one — but such a pair is unfittable
      anyway, which *min_separation_hz* exists to flag.
    - Undersampling **loses** resonators rather than merely broadening them.
      The phase excursion is a bump that returns to its baseline, so when
      fewer than ~5 points fall in a linewidth, adjacent samples straddle
      the bump and the observed per-point step falls well below the formula
      above (measured: 0.27x at 1.8 points per linewidth).  This, not
      shallowness, is the main reason the method misses resonators, and it is
      why it should not be trusted as an exhaustive census on a coarse sweep.

    ``q_estimate`` is derived from the half-prominence width of the
    phase-slope peak and is only a coarse proxy for the loaded Q, because that
    width depends on the coupling: in the weakly coupled limit the half-width
    is ``u = 0.48``, giving ``q_estimate ~ 2 Q_l``, but it falls to
    ``u = 0.0099`` at ``d = 0.99`` (strongly overcoupled, ``Q_c << Q_i``),
    where ``q_estimate ~ 100 Q_l``.  On an undersampled sweep it can be wrong
    by orders of magnitude in either direction, since the peak whose width is
    being measured is then barely resolved: on a measured feedline sweep with
    1-4 points per linewidth, resonators with a true Q of ~2.5e5 returned
    ``q_estimate`` near 2e3.  Such candidates get a window hundreds of times
    too wide, and it is the clipping to neighbouring candidates' midpoints that
    keeps the extracted window usable.  Treat ``q_estimate`` as an
    order-of-magnitude figure only, check ``min_window_points`` and the
    extracted span when the sweep is coarse, and take Q from an actual S21 fit.

    ``depth_db`` is measured within the extracted window as the drop from the
    90th-percentile of ``|S21|`` to its minimum, so it is a local dip depth
    rather than a depth relative to a global background envelope.

    ``unwrap`` is essential: without it the phase is confined to
    ``(-pi, pi]`` and the branch cut produces ~2*pi steps at arbitrary
    frequencies, which both mask real resonances and create false ones.  The
    corollary is that the sweep must sample the phase finely enough that the
    true step between adjacent points stays below ``pi``, including the
    cable-delay contribution ``2 * pi * tau * df``.

    Examples
    --------
    >>> multi = load_npz("4.500ghz_baseline_10.000000.npz")  # doctest: +SKIP
    >>> cands = find_resonators_phase(multi)  # doctest: +SKIP
    >>> [c.freq_hz / 1e9 for c in cands]  # doctest: +SKIP
    """
    sweep = _select_power(sweep, power_vna_dbm)
    if len(sweep.freqs) < 3:
        return []

    candidates = _detect_phase_peaks(
        sweep,
        prominence=prominence,
        prominence_k_sigma=prominence_k_sigma,
        direction=direction,
        min_q=min_q,
        max_q=max_q,
        min_separation_hz=min_separation_hz,
        smooth_samples=smooth_samples,
        sidelobe_n_fwhm=sidelobe_n_fwhm,
        max_candidates=max_candidates,
    )
    if not candidates:
        return []

    windowed = _window_candidates(sweep, candidates, window_n_fwhm, min_window_points)

    for cand in windowed:
        s21_db = 20.0 * np.log10(np.abs(cand.sweep.s21) + 1e-300)
        cand.depth_db = float(np.percentile(s21_db, 90.0) - s21_db.min())

    return windowed


@dataclass
class PhaseSlopeScan:
    """Detected-candidate count as a function of phase-slope threshold.

    Returned by :func:`phase_slope_prominence_scan`.  Printing the instance
    renders a table; the array attributes are ready for a ``semilogx`` plot.

    Attributes
    ----------
    sigma : float
        Robust per-point phase noise of the sweep [rad], the unit in which
        ``prominence='auto'`` thresholds are expressed.
    k_sigma : ndarray
        Thresholds tried, in units of *sigma*.
    prominence : ndarray
        The same thresholds in rad/point (``k_sigma * sigma``).
    n_candidates : ndarray
        Number of surviving candidates at each threshold.
    """

    sigma: float
    k_sigma: NDArray[np.float64]
    prominence: NDArray[np.float64]
    n_candidates: NDArray[np.int_]

    def __str__(self) -> str:
        rows = [
            f"robust per-point phase noise sigma = {self.sigma:.5g} rad",
            f"{'k = prom/sigma':>15} {'prominence':>12} {'n_candidates':>13}",
        ]
        rows += [
            f"{k:15.4g} {p:12.5f} {n:13d}"
            for k, p, n in zip(self.k_sigma, self.prominence, self.n_candidates, strict=True)
        ]
        return "\n".join(rows)


def phase_slope_prominence_scan(
    sweep: SweepData | MultiPowerSweep,
    power_vna_dbm: float | None = None,
    k_sigma: ArrayLike | None = None,
    **kwargs: object,
) -> PhaseSlopeScan:
    """Count :func:`find_resonators_phase` candidates versus detection threshold.

    Use this to choose *prominence* (or to sanity-check the ``'auto'``
    default) on a new sweep.  The count typically falls steeply while the
    threshold is still in the noise, then **plateaus** over a wide range of
    threshold where the real resonators are found and nothing else is, then
    falls again as genuine resonators are cut.  Pick a threshold in the middle
    of that plateau; if there is no plateau, the sweep is too noisy or too
    coarsely sampled for this method.

    Parameters
    ----------
    sweep : SweepData or MultiPowerSweep
        Input sweep, handled exactly as by :func:`find_resonators_phase`.
    power_vna_dbm : float, optional
        VNA power to use if *sweep* holds several.  Default ``None`` picks the
        median power.
    k_sigma : array_like, optional
        Thresholds to try, in units of the robust per-point phase noise.
        Default: ``[3, 5, 8, 12, 20, 40, 80, 160]``.
    **kwargs
        Passed through to the detection stage of
        :func:`find_resonators_phase` (``direction``, ``min_q``, ``max_q``,
        ``min_separation_hz``, ``smooth_samples``, ``sidelobe_n_fwhm``).
        Windowing arguments are not accepted: the scan counts candidates
        before windowing so the curve reflects detection alone.

    Returns
    -------
    PhaseSlopeScan

    Examples
    --------
    >>> print(phase_slope_prominence_scan(load_npz(path)))  # doctest: +SKIP
    """
    sweep = _select_power(sweep, power_vna_dbm)
    if k_sigma is None:
        k_sigma = [3.0, 5.0, 8.0, 12.0, 20.0, 40.0, 80.0, 160.0]
    k_arr = np.atleast_1d(np.asarray(k_sigma, dtype=np.float64))

    dphase = _differenced_phase(sweep, int(kwargs.get("smooth_samples", 1) or 1))
    sigma = _robust_sigma(dphase)

    counts = np.array(
        [_scan_count(sweep, float(k * sigma), kwargs) for k in k_arr],
        dtype=np.int_,
    )

    return PhaseSlopeScan(
        sigma=sigma,
        k_sigma=k_arr,
        prominence=k_arr * sigma,
        n_candidates=counts,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _select_power(sweep: SweepData | MultiPowerSweep, power_vna_dbm: float | None) -> SweepData:
    """Reduce a :class:`MultiPowerSweep` to one :class:`SweepData`.

    Parameters
    ----------
    sweep : SweepData or MultiPowerSweep
        Input sweep.  A :class:`SweepData` is returned unchanged.
    power_vna_dbm : float or None
        VNA power to select.  ``None`` selects the median available power.

    Returns
    -------
    SweepData
    """
    if isinstance(sweep, SweepData):
        if power_vna_dbm is not None and power_vna_dbm != sweep.power_vna_dbm:
            raise ValueError(
                f"power_vna_dbm={power_vna_dbm} requested but this SweepData is at "
                f"{sweep.power_vna_dbm} dBm."
            )
        return sweep

    powers = sweep.vna_powers
    if not powers:
        raise ValueError("MultiPowerSweep contains no power levels.")
    if power_vna_dbm is None:
        power_vna_dbm = powers[len(powers) // 2]
    return sweep.at_power(power_vna_dbm)


def _scan_count(sweep: SweepData, threshold: float, kwargs: dict[str, object]) -> int:
    """Candidate count at one threshold, tolerating thresholds inside the noise.

    A scan deliberately probes thresholds low enough to trip
    :class:`PhaseSlopeThresholdTooLow`; the raw peak count it carries is the
    diagnostic the scan wants there, so it is reported rather than raised.

    Parameters
    ----------
    sweep : SweepData
    threshold : float
        Prominence threshold [rad/point].
    kwargs : dict
        Extra keyword arguments for :func:`_detect_phase_peaks`.

    Returns
    -------
    int
    """
    try:
        return len(_detect_phase_peaks(sweep, prominence=threshold, **kwargs))  # type: ignore[arg-type]
    except PhaseSlopeThresholdTooLow as exc:
        return exc.n_raw_candidates


def _differenced_phase(sweep: SweepData, smooth_samples: int) -> NDArray[np.float64]:
    """Per-sample step of the unwrapped S21 phase [rad], optionally smoothed.

    A smooth feedline or cable-delay phase ramp appears here as a constant
    offset, which prominence-based peak finding ignores.

    Parameters
    ----------
    sweep : SweepData
    smooth_samples : int
        Moving-average width [samples]; values <= 1 apply no smoothing.

    Returns
    -------
    ndarray, shape (N-1,)
    """
    dphase = np.diff(np.unwrap(np.angle(sweep.s21)))
    if smooth_samples > 1:
        dphase = scipy.ndimage.uniform_filter1d(dphase, size=smooth_samples, mode="nearest")
    return dphase


def _robust_sigma(x: NDArray[np.float64]) -> float:
    """Median-absolute-deviation estimate of the standard deviation of *x*.

    Resonances occupy a negligible fraction of a wide-band sweep, so the MAD
    of the differenced phase measures the noise and not the signal.

    Parameters
    ----------
    x : ndarray

    Returns
    -------
    float
        ``1.4826 * MAD(x)``, or 0.0 for a degenerate (constant) input.
    """
    mad = float(np.median(np.abs(x - np.median(x))))
    return 1.4826 * mad


def _detect_phase_peaks(
    sweep: SweepData,
    prominence: float | str = "auto",
    prominence_k_sigma: float = 15.0,
    direction: str = "both",
    min_q: float = 1000.0,
    max_q: float = 1.0e7,
    min_separation_hz: float | None = None,
    smooth_samples: int = 1,
    sidelobe_n_fwhm: float = 1.5,
    max_candidates: int | None = 10_000,
) -> list[ResonatorCandidate]:
    """Locate phase-slope peaks and apply all rejection cuts, without windowing.

    Shared detection core of :func:`find_resonators_phase` and
    :func:`phase_slope_prominence_scan`.  See :func:`find_resonators_phase`
    for the meaning of each parameter.

    Returns
    -------
    list[ResonatorCandidate]
        Sorted by ascending frequency, with ``sweep`` set to the full input
        sweep and ``depth_db`` set to NaN; both are filled in by the caller.

    Raises
    ------
    PhaseSlopeThresholdTooLow
        If more than *max_candidates* raw peaks clear the threshold.
    """
    if direction not in ("both", "positive", "negative"):
        raise ValueError(f"direction must be 'both', 'positive' or 'negative', got {direction!r}")

    freqs = sweep.freqs
    df = _median_spacing(freqs)
    dphase = _differenced_phase(sweep, int(smooth_samples))

    if isinstance(prominence, str):
        if prominence != "auto":
            raise ValueError(f"prominence must be a float or 'auto', got {prominence!r}")
        sigma = _robust_sigma(dphase)
        if sigma <= 0.0:
            raise ValueError(
                "Cannot set prominence automatically: the differenced phase has "
                "zero robust scatter (constant or near-constant phase). Pass an "
                "explicit prominence in rad/point."
            )
        threshold = prominence_k_sigma * sigma
    else:
        threshold = float(prominence)
    if threshold <= 0.0:
        raise ValueError(f"prominence threshold must be positive, got {threshold}")

    # Peak centres sit between the two frequency points that were differenced.
    mid_freqs = 0.5 * (freqs[:-1] + freqs[1:])
    signs = {"both": (+1.0, -1.0), "positive": (+1.0,), "negative": (-1.0,)}[direction]

    candidates: list[ResonatorCandidate] = []
    for sign in signs:
        peaks, properties = scipy.signal.find_peaks(
            sign * dphase,
            prominence=threshold,
            width=0,
            rel_height=0.5,  # width at half the peak's prominence
        )
        for i, idx in enumerate(peaks):
            freq_hz = float(mid_freqs[idx])
            fwhm_hz = float(properties["widths"][i]) * df
            if fwhm_hz <= 0.0:
                continue
            q_est = freq_hz / fwhm_hz
            if not (min_q <= q_est <= max_q):
                continue
            candidates.append(
                ResonatorCandidate(
                    freq_hz=freq_hz,
                    fwhm_hz=fwhm_hz,
                    q_estimate=q_est,
                    depth_db=np.nan,  # filled in by the caller after windowing
                    sweep=sweep,  # placeholder; windowed by the caller
                    # Signed: the direction the phase turns distinguishes
                    # under- from over-coupled resonators.
                    phase_slope_rad_per_point=sign * float(properties["prominences"][i]),
                )
            )

    if not candidates:
        return []

    # A count this large means the threshold is inside the noise, where the
    # downstream stages would grind for minutes on garbage.  Fail fast instead,
    # carrying the raw count so callers can report it.
    if max_candidates is not None and len(candidates) > max_candidates:
        raise PhaseSlopeThresholdTooLow(threshold, len(candidates), max_candidates)

    candidates.sort(key=lambda c: c.freq_hz)
    candidates = _suppress_duplicates(candidates, sidelobe_n_fwhm)
    if min_separation_hz is not None:
        candidates = _reject_blended(candidates, min_separation_hz)
    return candidates


def _suppress_duplicates(
    candidates: list[ResonatorCandidate], sidelobe_n_fwhm: float
) -> list[ResonatorCandidate]:
    """Drop candidates that are re-detections of a stronger nearby candidate.

    Greedy non-maximum suppression, steepest candidate first.  An accepted
    candidate suppresses any later (shallower) candidate that lies within one
    width of it — the same peak found twice — or, if the later candidate has
    the *opposite* phase sign, within ``sidelobe_n_fwhm`` widths, the range
    where the flanking lobes of a resonance's phase-slope profile sit.  The
    width used is the broader of the two candidates', which is the one that
    tracks the resonance linewidth.  Suppressed candidates cannot themselves
    suppress anything, so a side lobe never masks a genuine neighbouring
    resonator.

    Parameters
    ----------
    candidates : list of ResonatorCandidate
        Sorted by ascending frequency, with signed
        ``phase_slope_rad_per_point``.
    sidelobe_n_fwhm : float
        Side-lobe suppression radius in units of the broader candidate's
        width.  Values <= 0 disable opposite-sign suppression.

    Returns
    -------
    list[ResonatorCandidate]
        Sorted by ascending frequency.
    """

    def slope(cand: ResonatorCandidate) -> float:
        return cand.phase_slope_rad_per_point or 0.0

    # Accepted candidates, kept sorted by frequency so that the scan below can
    # be limited to those close enough to matter.  These stay short in practice
    # even when the input list is long, because most input candidates in a
    # noise-flooded sweep are isolated and simply get accepted.
    kept_freqs: list[float] = []
    kept: list[ResonatorCandidate] = []
    # No accepted candidate can suppress beyond this distance.
    max_reach = max(1.0, sidelobe_n_fwhm) * max(c.fwhm_hz for c in candidates)

    order = sorted(range(len(candidates)), key=lambda i: -abs(slope(candidates[i])))
    for i in order:
        cand = candidates[i]
        lo = bisect.bisect_left(kept_freqs, cand.freq_hz - max_reach)
        hi = bisect.bisect_right(kept_freqs, cand.freq_hz + max_reach)
        suppressed = False
        for j in range(lo, hi):
            other = kept[j]
            same_sign = slope(other) * slope(cand) > 0.0
            # Scale by the *broader* of the two: a side lobe is a wide, shallow
            # feature sitting beside a narrow, steep central peak, and it is the
            # lobe's own width that measures the resonance linewidth.
            width = max(other.fwhm_hz, cand.fwhm_hz)
            reach = width * (1.0 if same_sign else sidelobe_n_fwhm)
            if reach > 0.0 and abs(cand.freq_hz - other.freq_hz) < reach:
                suppressed = True
                break
        if not suppressed:
            pos = bisect.bisect_left(kept_freqs, cand.freq_hz)
            kept_freqs.insert(pos, cand.freq_hz)
            kept.insert(pos, cand)
    return kept


def _reject_blended(
    candidates: list[ResonatorCandidate], min_separation_hz: float
) -> list[ResonatorCandidate]:
    """Reject every member of any group of candidates spaced below a threshold.

    Resonances closer than *min_separation_hz* overlap too strongly to be
    fitted individually, so no member of such a group is reported — as opposed
    to keeping the strongest, which would silently return a contaminated
    window.

    Parameters
    ----------
    candidates : list of ResonatorCandidate
        Sorted by ascending frequency.
    min_separation_hz : float
        Minimum allowed spacing between neighbouring candidates [Hz].

    Returns
    -------
    list[ResonatorCandidate]
        The isolated candidates, sorted by ascending frequency.
    """
    if min_separation_hz <= 0.0 or len(candidates) < 2:
        return candidates

    kept: list[ResonatorCandidate] = []
    group_start = 0
    for i in range(1, len(candidates) + 1):
        at_end = i == len(candidates)
        gap = np.inf if at_end else candidates[i].freq_hz - candidates[i - 1].freq_hz
        if gap >= min_separation_hz:
            if i - group_start == 1:  # group of one: isolated, keep it
                kept.append(candidates[group_start])
            group_start = i
    return kept


def _window_candidates(
    sweep: SweepData,
    candidates: list[ResonatorCandidate],
    window_n_fwhm: float,
    min_window_points: int,
) -> list[ResonatorCandidate]:
    """Attach a frequency-windowed sub-sweep to each candidate.

    Windows span ±``window_n_fwhm`` × FWHM, clipped to the midpoint between
    neighbouring candidates so that adjacent windows never overlap.

    Parameters
    ----------
    sweep : SweepData
        The full sweep to window.
    candidates : list of ResonatorCandidate
        Candidates sorted by ascending frequency.
    window_n_fwhm : float
        Window half-width in units of the candidate FWHM.
    min_window_points : int
        Candidates whose window holds fewer points than this are dropped.

    Returns
    -------
    list[ResonatorCandidate]
        New candidates carrying windowed sub-sweeps.
    """
    freqs = sweep.freqs
    result: list[ResonatorCandidate] = []
    for i, cand in enumerate(candidates):
        half_window = window_n_fwhm * cand.fwhm_hz

        f_lo = cand.freq_hz - half_window
        f_hi = cand.freq_hz + half_window

        # Clip to midpoint between neighbours to avoid overlap
        if i > 0:
            midpoint_left = 0.5 * (candidates[i - 1].freq_hz + cand.freq_hz)
            f_lo = max(f_lo, midpoint_left)
        if i < len(candidates) - 1:
            midpoint_right = 0.5 * (cand.freq_hz + candidates[i + 1].freq_hz)
            f_hi = min(f_hi, midpoint_right)

        mask = (freqs >= f_lo) & (freqs <= f_hi)
        if mask.sum() < min_window_points:
            continue

        windowed = SweepData(
            freqs=freqs[mask],
            s21=sweep.s21[mask],
            temperature=sweep.temperature,
            power_vna_dbm=sweep.power_vna_dbm,
            input_attenuation_dB=sweep.input_attenuation_dB,
            resonator_freq_nominal=cand.freq_hz,
            source_file=sweep.source_file,
        )
        result.append(
            ResonatorCandidate(
                freq_hz=cand.freq_hz,
                fwhm_hz=cand.fwhm_hz,
                q_estimate=cand.q_estimate,
                depth_db=cand.depth_db,
                sweep=windowed,
                phase_slope_rad_per_point=cand.phase_slope_rad_per_point,
            )
        )

    return result


def _median_spacing(freqs: NDArray[np.float64]) -> float:
    """Return the median frequency spacing between adjacent points [Hz]."""
    if len(freqs) < 2:
        raise ValueError("Need at least 2 frequency points to compute spacing.")
    return float(np.median(np.diff(freqs)))


def _rolling_percentile(
    x: NDArray[np.float64], window: int, percentile: float
) -> NDArray[np.float64]:
    """Compute a rolling percentile with reflect-mode edge handling.

    Parameters
    ----------
    x : ndarray, shape (N,)
    window : int
        Window size in samples (will be made odd for symmetry).  Windows at
        least as wide as ``x`` are handled as the flat limit described in Notes.
    percentile : float
        Percentile in [0, 100].

    Returns
    -------
    ndarray, shape (N,)

    Notes
    -----
    A rolling percentile costs O(N * window), so a window much wider than the
    data is not merely wasteful but effectively a hang: requesting a 200 MHz
    background window on a 25 MHz sweep sampled at 1.25 kHz asks for a
    160000-sample filter over 20001 points.  Once the window spans the whole
    array every output is the percentile of the entire array, so that case is
    computed once and broadcast — the same answer in O(N log N).
    """
    if window >= len(x):
        return np.full_like(x, np.percentile(x, percentile))
    if window % 2 == 0:
        window += 1
    return scipy.ndimage.percentile_filter(x, percentile, size=window, mode="reflect")
