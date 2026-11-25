"""Unit tests for the phase-slope resonator finder."""

from __future__ import annotations

import numpy as np
import pytest

from mkidtools.data import MultiPowerSweep, SweepData
from mkidtools.resonator_id import (
    PhaseSlopeThresholdTooLow,
    find_resonators_phase,
    phase_slope_prominence_scan,
)


def make_resonator_s21(
    freqs: np.ndarray,
    f_r: float,
    q_i: float,
    q_c: float,
) -> np.ndarray:
    """Ideal shunt-resonator S21, ``1 - (Q_l/Q_c) / (1 + 2 i Q_l delta)``.

    Parameters
    ----------
    freqs : ndarray
        Probe frequencies [Hz].
    f_r : float
        Resonant frequency [Hz].
    q_i, q_c : float
        Internal and coupling quality factors.

    Returns
    -------
    ndarray
        Complex S21.
    """
    q_l = 1.0 / (1.0 / q_i + 1.0 / q_c)
    return 1.0 - (q_l / q_c) / (1.0 + 2j * q_l * (freqs - f_r) / f_r)


def make_sweep(
    resonators: list[tuple[float, float, float]],
    f_lo: float = 4.0e9,
    f_hi: float = 4.5e9,
    step: float = 2000.0,
    delay_s: float = 0.0,
    gain_ripple: float = 0.0,
    noise: float = 0.0,
    seed: int = 0,
) -> SweepData:
    """Synthetic feedline sweep containing several resonators.

    Parameters
    ----------
    resonators : list of (f_r, q_i, q_c)
        Resonators to superimpose (multiplicatively, as for a shared feedline).
    f_lo, f_hi, step : float
        Frequency grid [Hz].
    delay_s : float
        Cable delay [s], applied as ``exp(-2 pi i f tau)``.
    gain_ripple : float
        Amplitude of a sinusoidal standing-wave ripple in ``|S21|``
        (fractional), with a period of 20 MHz.
    noise : float
        Standard deviation of complex Gaussian noise added to S21.
    seed : int
        Seed for the noise generator.

    Returns
    -------
    SweepData
    """
    freqs = np.arange(f_lo, f_hi, step)
    s21 = np.ones_like(freqs, dtype=np.complex128)
    for f_r, q_i, q_c in resonators:
        s21 *= make_resonator_s21(freqs, f_r, q_i, q_c)
    if gain_ripple:
        s21 *= 1.0 + gain_ripple * np.sin(2.0 * np.pi * freqs / 20.0e6)
    if delay_s:
        s21 *= np.exp(-2j * np.pi * freqs * delay_s)
    if noise:
        rng = np.random.default_rng(seed)
        s21 = s21 + noise * (rng.standard_normal(len(freqs)) + 1j * rng.standard_normal(len(freqs)))
    return SweepData(freqs=freqs, s21=s21, temperature=0.03, power_vna_dbm=-60.0)


@pytest.mark.unit
def test_recovers_known_frequencies():
    truth = [4.1e9, 4.2537e9, 4.4e9]
    sweep = make_sweep([(f, 3e5, 3e5) for f in truth])

    found = find_resonators_phase(sweep)

    assert len(found) == len(truth)
    for cand, f_true in zip(found, truth, strict=True):
        # Within about one frequency step of the truth
        assert abs(cand.freq_hz - f_true) < 3.0e3


@pytest.mark.unit
def test_immune_to_delay_and_ripple():
    """A cable delay and |S21| ripple must not change what is detected.

    This is the property that motivates the method: both are removed for free
    by working on the local phase slope, with no baseline calibration.
    """
    truth = [4.1e9, 4.2537e9, 4.4e9]
    clean = find_resonators_phase(make_sweep([(f, 3e5, 3e5) for f in truth]))
    # 25 us is far longer than any real cable delay; it is chosen so that the
    # resulting phase ramp per point (2 pi tau df ~ 0.31 rad) is comparable to
    # the resonance steps themselves, making this a strong test that a constant
    # offset in the differenced phase is genuinely irrelevant.
    dirty_sweep = make_sweep(
        [(f, 3e5, 3e5) for f in truth],
        delay_s=25.0e-6,
        gain_ripple=0.3,  # 30% standing-wave modulation of |S21|
    )
    dphase = np.diff(np.unwrap(np.angle(dirty_sweep.s21)))
    assert abs(np.median(dphase)) > 0.25
    dirty = find_resonators_phase(dirty_sweep)

    assert [c.freq_hz for c in dirty] == pytest.approx([c.freq_hz for c in clean], abs=3.0e3)


@pytest.mark.unit
def test_slope_sign_is_common_to_all_resonators():
    """The on-resonance slope is Q_i/Q_c > 0 whatever the coupling.

    Since ``d = Q_l/Q_c = Q_i/(Q_i+Q_c) < 1`` always, ``dtheta/du = d/(1-d)``
    cannot change sign with coupling: under- and over-coupled resonators turn
    the phase the same way.  Each must still be found exactly once.
    """
    sweep = make_sweep([(4.15e9, 1e6, 2e5), (4.35e9, 2e5, 1e6)])

    found = find_resonators_phase(sweep, direction="both")

    assert len(found) == 2
    overcoupled, undercoupled = found  # sorted by frequency
    assert overcoupled.freq_hz == pytest.approx(4.15e9, abs=3.0e3)
    assert undercoupled.freq_hz == pytest.approx(4.35e9, abs=3.0e3)
    assert overcoupled.phase_slope_rad_per_point > 0.0
    assert undercoupled.phase_slope_rad_per_point > 0.0
    # ...and the step scales as Q_i/Q_c, so Q_i >> Q_c gives the steeper turn.
    assert abs(overcoupled.phase_slope_rad_per_point) > abs(undercoupled.phase_slope_rad_per_point)


@pytest.mark.unit
def test_detection_is_independent_of_phase_sign_convention():
    """Conjugating the trace must not change what is found.

    This is what ``direction='both'`` is for: the sign a resonance produces
    depends on the recording convention, which is not known in advance.
    """
    resonators = [(4.15e9, 1e6, 1e6), (4.35e9, 3e5, 3e5)]
    sweep = make_sweep(resonators)
    flipped = SweepData(
        freqs=sweep.freqs,
        s21=np.conj(sweep.s21),
        temperature=sweep.temperature,
        power_vna_dbm=sweep.power_vna_dbm,
    )

    found = find_resonators_phase(sweep)
    found_flipped = find_resonators_phase(flipped)

    assert [c.freq_hz for c in found_flipped] == pytest.approx(
        [c.freq_hz for c in found], abs=3.0e3
    )
    assert all(c.phase_slope_rad_per_point > 0 for c in found)
    assert all(c.phase_slope_rad_per_point < 0 for c in found_flipped)

    # Searching only the wrong sign does not find nothing — it finds the side
    # lobes, which appear symmetrically either side of each resonance and are
    # always shallower than any real central peak.
    wrong_sign = find_resonators_phase(flipped, direction="positive")
    assert len(wrong_sign) > 0
    assert max(abs(c.phase_slope_rad_per_point) for c in wrong_sign) < min(
        abs(c.phase_slope_rad_per_point) for c in found_flipped
    )


@pytest.mark.unit
def test_sidelobe_suppression_is_what_removes_the_duplicates():
    """Disabling side-lobe suppression must over-report; enabling it must not."""
    sweep = make_sweep([(4.15e9, 1e6, 1e6), (4.35e9, 1e6, 1e6)])

    suppressed = find_resonators_phase(sweep, sidelobe_n_fwhm=3.0)
    unsuppressed = find_resonators_phase(sweep, sidelobe_n_fwhm=0.0)

    assert len(suppressed) == 2
    assert len(unsuppressed) > 2


@pytest.mark.unit
def test_unwrap_is_required():
    """Without unwrapping, branch cuts swamp the real resonances.

    Guards the central implementation detail: the wrapped phase has ~2*pi steps
    wherever the delay ramp crosses the branch cut, which are far larger than
    any resonance feature.
    """
    sweep = make_sweep([(4.25e9, 3e5, 3e5)], delay_s=50.0e-9)

    unwrapped_step = np.abs(np.diff(np.unwrap(np.angle(sweep.s21)))).max()
    wrapped_step = np.abs(np.diff(np.angle(sweep.s21))).max()

    assert unwrapped_step < 1.0
    assert wrapped_step > 6.0  # ~2*pi branch-cut jumps dominate


@pytest.mark.unit
def test_per_point_step_matches_analytic_formula():
    """Peak phase step should follow (2 df / f_r) Q_i^2 / (Q_i + Q_c).

    Verified in the well-sampled regime; the docstring quotes this formula as
    the way to predict whether a resonator is detectable at a given step size.
    """
    f_r, q_i, q_c, step = 4.25e9, 1.0e6, 1.0e6, 500.0
    sweep = make_sweep([(f_r, q_i, q_c)], step=step)

    measured = np.abs(np.diff(np.unwrap(np.angle(sweep.s21)))).max()
    predicted = 2.0 * step / f_r * q_i**2 / (q_i + q_c)

    assert measured == pytest.approx(predicted, rel=0.05)


@pytest.mark.unit
def test_undersampling_loses_resonators():
    """Too few points per linewidth suppresses the step rather than saturating it.

    This is the method's dominant failure mode, so pin it down: the same
    resonator sampled coarsely gives a *smaller* per-point step than the
    well-sampled formula predicts.
    """
    f_r, q_i, q_c = 4.25e9, 2.0e6, 2.0e6
    coarse_step = 5000.0
    sweep = make_sweep([(f_r, q_i, q_c)], f_lo=4.24e9, f_hi=4.26e9, step=coarse_step)

    q_l = 1.0 / (1.0 / q_i + 1.0 / q_c)
    points_per_linewidth = (f_r / q_l) / coarse_step
    measured = np.abs(np.diff(np.unwrap(np.angle(sweep.s21)))).max()
    predicted = 2.0 * coarse_step / f_r * q_i**2 / (q_i + q_c)

    assert points_per_linewidth < 1.0
    assert measured < 0.5 * predicted


@pytest.mark.unit
def test_min_separation_rejects_all_members_of_a_blend():
    """A close pair is dropped entirely; an isolated resonator is kept."""
    sweep = make_sweep([(4.15e9, 3e5, 3e5), (4.1505e9, 3e5, 3e5), (4.4e9, 3e5, 3e5)])

    without_cut = find_resonators_phase(sweep)
    with_cut = find_resonators_phase(sweep, min_separation_hz=5.0e6)

    # Both members of the 500 kHz pair are detected without the cut
    assert [c.freq_hz for c in without_cut] == pytest.approx([4.15e9, 4.1505e9, 4.4e9], abs=3.0e3)
    # ...and the whole pair is rejected with it, leaving only the isolated one
    assert len(with_cut) == 1
    assert with_cut[0].freq_hz == pytest.approx(4.4e9, abs=3.0e3)


@pytest.mark.unit
def test_min_separation_keeps_pair_spaced_above_threshold():
    sweep = make_sweep([(4.15e9, 3e5, 3e5), (4.4e9, 3e5, 3e5)])

    found = find_resonators_phase(sweep, min_separation_hz=10.0e6)

    assert len(found) == 2


@pytest.mark.unit
def test_q_filters_reject_out_of_range_candidates():
    sweep = make_sweep([(4.25e9, 3e5, 3e5)])

    assert len(find_resonators_phase(sweep)) == 1
    assert find_resonators_phase(sweep, min_q=1.0e8) == []
    assert find_resonators_phase(sweep, max_q=10.0) == []


@pytest.mark.unit
def test_auto_prominence_tracks_the_noise_level():
    """The auto threshold must scale with the sweep's own phase noise."""
    resonators = [(4.15e9, 3e5, 3e5), (4.4e9, 3e5, 3e5)]
    quiet = make_sweep(resonators, noise=1e-4)
    loud = make_sweep(resonators, noise=1e-2)

    quiet_scan = phase_slope_prominence_scan(quiet, k_sigma=[15.0])
    loud_scan = phase_slope_prominence_scan(loud, k_sigma=[15.0])

    assert loud_scan.sigma > 10.0 * quiet_scan.sigma
    assert loud_scan.prominence[0] > 10.0 * quiet_scan.prominence[0]
    # Both should still find the two resonators at the auto threshold.
    assert len(find_resonators_phase(quiet)) == 2
    assert len(find_resonators_phase(loud)) == 2


@pytest.mark.unit
def test_fixed_prominence_tuned_for_one_noise_level_fails_at_another():
    """Motivates the 'auto' default: a fixed threshold is not portable."""
    resonators = [(4.15e9, 3e5, 3e5), (4.4e9, 3e5, 3e5)]
    quiet = make_sweep(resonators, noise=1e-4)
    loud = make_sweep(resonators, noise=1e-2)

    quiet_sigma = phase_slope_prominence_scan(quiet, k_sigma=[1.0]).sigma
    tuned_for_quiet = 15.0 * quiet_sigma

    # That threshold works on the sweep it was tuned on...
    assert len(find_resonators_phase(quiet, prominence=tuned_for_quiet)) == 2
    # ...and is buried in the noise of the louder one.
    with pytest.raises(PhaseSlopeThresholdTooLow):
        find_resonators_phase(loud, prominence=tuned_for_quiet)
    # 'auto' adapts and gets both either way.
    assert len(find_resonators_phase(loud, prominence="auto")) == 2


@pytest.mark.unit
def test_threshold_guard_reports_the_raw_count():
    sweep = make_sweep([(4.25e9, 3e5, 3e5)], noise=1e-2)
    sigma = phase_slope_prominence_scan(sweep, k_sigma=[1.0]).sigma

    with pytest.raises(PhaseSlopeThresholdTooLow) as excinfo:
        find_resonators_phase(sweep, prominence=0.1 * sigma, max_candidates=100)

    assert excinfo.value.n_raw_candidates > 100
    assert excinfo.value.max_candidates == 100
    assert "noise" in str(excinfo.value)


@pytest.mark.unit
def test_scan_reports_counts_below_the_guard_instead_of_raising():
    """A scan must survive thresholds low enough to trip the guard."""
    sweep = make_sweep([(4.25e9, 3e5, 3e5)], noise=1e-2)

    scan = phase_slope_prominence_scan(sweep, k_sigma=[0.1, 15.0])

    assert scan.n_candidates[0] > 1000  # deep in the noise, reported not raised
    assert scan.n_candidates[1] == 1


@pytest.mark.unit
def test_scan_shows_a_plateau():
    """Candidate count versus threshold should plateau at the true count."""
    resonators = [(4.1e9, 3e5, 3e5), (4.25e9, 3e5, 3e5), (4.4e9, 3e5, 3e5)]
    sweep = make_sweep(resonators, noise=1e-3)

    scan = phase_slope_prominence_scan(sweep, k_sigma=[12.0, 20.0, 40.0])

    assert scan.sigma > 0.0
    assert list(scan.n_candidates) == [3, 3, 3]
    assert scan.prominence == pytest.approx(scan.k_sigma * scan.sigma)
    assert "n_candidates" in str(scan)


@pytest.mark.unit
def test_multipower_sweep_selects_intermediate_power():
    """A MultiPowerSweep is accepted; None selects the median power."""
    freqs = np.arange(4.0e9, 4.5e9, 500.0)
    s21 = make_resonator_s21(freqs, 4.25e9, 3e5, 3e5)
    multi = MultiPowerSweep(
        freqs=freqs,
        s21_by_power={-70.0: s21, -60.0: s21, -50.0: s21},
        temperature=0.03,
    )

    found = find_resonators_phase(multi)
    assert len(found) == 1
    assert found[0].sweep.power_vna_dbm == -60.0

    explicit = find_resonators_phase(multi, power_vna_dbm=-50.0)
    assert explicit[0].sweep.power_vna_dbm == -50.0

    with pytest.raises(KeyError):
        find_resonators_phase(multi, power_vna_dbm=-99.0)


@pytest.mark.unit
def test_windowed_output_is_centred_and_usable():
    sweep = make_sweep([(4.15e9, 3e5, 3e5), (4.4e9, 3e5, 3e5)])

    found = find_resonators_phase(sweep)

    for cand in found:
        sub = cand.sweep
        assert sub.freqs[0] < cand.freq_hz < sub.freqs[-1]
        assert len(sub.freqs) >= 15
        assert sub.resonator_freq_nominal == cand.freq_hz
        assert sub.temperature == sweep.temperature
        # Windows must not overlap the other resonator
        for other in found:
            if other is not cand:
                assert not (sub.freqs[0] <= other.freq_hz <= sub.freqs[-1])
        assert cand.depth_db > 0.0


@pytest.mark.unit
def test_invalid_arguments_raise():
    sweep = make_sweep([(4.25e9, 3e5, 3e5)])

    with pytest.raises(ValueError, match="direction"):
        find_resonators_phase(sweep, direction="sideways")
    with pytest.raises(ValueError, match="prominence"):
        find_resonators_phase(sweep, prominence="automatic")
    with pytest.raises(ValueError, match="positive"):
        find_resonators_phase(sweep, prominence=-1.0)


@pytest.mark.unit
def test_short_sweep_returns_empty():
    sweep = SweepData(
        freqs=np.array([4.0e9, 4.1e9]),
        s21=np.array([1.0 + 0j, 1.0 + 0j]),
        temperature=0.03,
        power_vna_dbm=-60.0,
    )
    assert find_resonators_phase(sweep) == []
