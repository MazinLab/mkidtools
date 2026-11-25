"""Event selections of the energy-blind resolving-power chain: pile-up cut and masks.

* :func:`clean_mask` — the pile-up (arrival-consistency) cut: the filter maximum must lie
  within ``window`` samples of the template arrival for every filter and length considered,
  so that a pile-up pulse elsewhere in the record cannot own the full-record maximum.
* :func:`arrivals_from_centisamples` — decodes the int16 arrivals stored by
  :func:`~mkidtools.pulses.reduce.reduce_pulse_file` (``scan_arrival_cs``) into samples
  relative to the template arrival, the input of :func:`clean_mask`.
* :func:`energy_blind_masks` — mask windows that do not depend on the (unknown) photon energy
  of a run.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mkidtools.pulses.metrics import MaskSettings, RelativeMaskRule

__all__ = [
    "ARRIVAL_WINDOW",
    "ARRIVAL_CS_MISSING",
    "arrivals_from_centisamples",
    "clean_mask",
    "energy_blind_masks",
]

#: Default half-width of the pile-up cut [samples] (12.5 µs at 0.8 MS/s).
ARRIVAL_WINDOW: float = 10.0
#: int16 sentinel of an arrival further than 327.67 samples from the reference.
ARRIVAL_CS_MISSING: int = -32768


def arrivals_from_centisamples(cs: ArrayLike, ref_offset: ArrayLike = 0.0) -> NDArray[np.float64]:
    """Decode int16 hundredths of a sample into arrivals relative to the template arrival.

    Parameters
    ----------
    cs : array_like of int16
        Stored arrivals in hundredths of a sample relative to ``n_samples // 2`` (the
        engine's ``scan_arrival_cs``); −32768 marks an arrival out of the int16 range.
    ref_offset : array_like, optional
        Arrival of the template itself relative to ``n_samples // 2`` [samples]
        (e.g. ``meta['averages']['align_arrival_template'] - n_samples // 2``), broadcast
        against ``cs``.  Default 0.

    Returns
    -------
    ndarray of float64
        Arrival minus template arrival [samples]; NaN where the stored value was missing.
    """
    cs = np.asarray(cs)
    a = np.where(cs == ARRIVAL_CS_MISSING, np.nan, cs.astype(np.float64) / 100.0)
    return a - np.asarray(ref_offset, dtype=np.float64)


def clean_mask(
    arrivals: ArrayLike | Sequence[ArrayLike] | Mapping[Hashable, ArrayLike],
    window: float = ARRIVAL_WINDOW,
) -> NDArray[np.bool_]:
    """Pile-up cut: events whose filter maximum is within ``window`` of the template arrival.

    Parameters
    ----------
    arrivals : array_like, sequence or mapping of array_like
        Arrival times relative to the template arrival [samples], NaN where unknown.  Either
        one array of shape (..., n_events) — e.g. (n_lengths, n_events) for one filter, or the
        re-filter products' (n_variants, n_filters, n_lengths, n_events) — or a sequence /
        mapping of such arrays (e.g. filter name → (n_lengths, n_events)), all with the same
        last axis.  Select the filters and lengths to require before passing them.
    window : float, optional
        Half-width [samples].  Default :data:`ARRIVAL_WINDOW` (10).

    Returns
    -------
    ndarray of bool, shape (n_events,)
        True = clean: finite and ``|arrival| <= window`` for every leading index of every
        array.

    Notes
    -----
    The AND over several products (e.g. the same events filtered with different templates)
    is ``clean_mask(a1) & clean_mask(a2)`` or ``clean_mask([a1, a2])``.
    """
    if isinstance(arrivals, Mapping):
        arrs = list(arrivals.values())
    elif isinstance(arrivals, np.ndarray):
        arrs = [arrivals]
    elif isinstance(arrivals, Sequence) and len(arrivals) and np.ndim(arrivals[0]) >= 1:
        arrs = list(arrivals)
    else:
        arrs = [arrivals]
    ok = None
    for a in arrs:
        a = np.asarray(a, dtype=np.float64)
        if a.ndim == 0:
            raise ValueError("arrivals must have an event axis")
        m = np.isfinite(a) & (np.abs(a) <= window)
        m = m.reshape(-1, a.shape[-1]).all(axis=0)
        if ok is None:
            ok = m
        elif m.shape != ok.shape:
            raise ValueError("all arrival arrays must have the same number of events")
        else:
            ok &= m
    if ok is None:
        raise ValueError("no arrival arrays given")
    return ok


def energy_blind_masks(
    photopeak_mu: Mapping[Hashable, float] | Sequence[float],
    sigma_noise: Mapping[Hashable, float] | Sequence[float],
    template: Hashable,
    rule: RelativeMaskRule | None = None,
    *,
    peak_index: tuple[int, int] | None | str = "reference",
) -> dict[Hashable, MaskSettings]:
    """Mask windows of one resonator's runs that do not depend on each run's photon energy.

    Parameters
    ----------
    photopeak_mu : mapping or sequence of float
        Photopeak phase depth of each run [rad] (negative; e.g. the engine's
        ``photopeak_mode_rad``), keyed by run (a sequence is keyed by position).
    sigma_noise : mapping or sequence of float
        Noise-record phase rms of each run [rad] (``sigma_noise_phase_rad``), same keys.
    template : hashable
        Key of the template (calibration) line.
    rule : RelativeMaskRule, optional
        Stock windows and their reference depth and noise.  Default ``RelativeMaskRule()``
        (the :class:`MaskSettings` defaults with μ_ref = −1.50 rad, σ_ref = 0.0462 rad:
        starting values for 4000-sample records with pulse phase depths of order 1 rad, to be
        checked on each dataset).
    peak_index : tuple of int, None or "reference", optional
        Peak-index window [samples].  Default ``"reference"``: ``rule.reference.peak_index``
        (by default (1800, 2200), for 4000-sample records).  For other record lengths
        pass e.g. ``MaskSettings.for_record(n_samples, window).peak_index``, or build the rule
        with such a reference.

    Returns
    -------
    dict
        Run key → :class:`MaskSettings`.

    Notes
    -----
    With r = μ/μ_ref (each run's photopeak depth) and q = σ/σ_ref (each run's noise):

    - peak height: one window for every run, the union of the per-line relative windows,
      (h_lo · max r, h_hi · min r);
    - post-pulse minimum slope: stock × max(r_template, q_run) (scaled to the template line,
      not to the run's own line);
    - pre-pulse rms maximum: stock × q_run;
    - peak index and the optional windows: unchanged.

    Call it once per resonator, with μ and σ of its runs taken from the engine products
    (``photopeak_mode_rad``, ``sigma_noise_phase_rad``).  A field that is None in the
    reference stays None.
    """
    rule = RelativeMaskRule() if rule is None else rule
    ref = rule.reference

    def as_map(x):
        return dict(x) if isinstance(x, Mapping) else dict(enumerate(x))

    mu, sig = as_map(photopeak_mu), as_map(sigma_noise)
    if set(mu) != set(sig):
        raise ValueError("photopeak_mu and sigma_noise must have the same runs")
    if template not in mu:
        raise KeyError(f"template line {template!r} not among the runs")
    rr = {k: float(v) / rule.mu_ref for k, v in mu.items()}
    if not all(v > 0 for v in rr.values()):
        raise ValueError("photopeak depths must have the sign of mu_ref")
    r_tpl = rr[template]
    if ref.peak_height is None:
        ph = None
    else:
        ph = (ref.peak_height[0] * max(rr.values()), ref.peak_height[1] * min(rr.values()))
    pi = ref.peak_index if isinstance(peak_index, str) and peak_index == "reference" else peak_index
    out = {}
    for k in mu:
        q = float(sig[k]) / rule.sigma_ref
        if not q > 0:
            raise ValueError(f"invalid noise scale q={q} for run {k!r}")
        out[k] = MaskSettings(
            peak_height=ph,
            postpulse_min_slope=(
                None if ref.postpulse_min_slope is None else ref.postpulse_min_slope * max(r_tpl, q)
            ),
            prepulse_rms=None if ref.prepulse_rms is None else ref.prepulse_rms * q,
            peak_index=pi,
            prepulse_mean=ref.prepulse_mean,
            integral=ref.integral,
        )
    return out
