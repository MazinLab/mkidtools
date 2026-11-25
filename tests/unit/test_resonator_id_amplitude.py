"""Unit tests for the amplitude-based resonator finder's separation cut.

The synthetic-sweep helpers are shared with the phase-slope finder's tests.
"""

from __future__ import annotations

import numpy as np
import pytest

from mkidtools.resonator_id import _rolling_percentile, find_resonators
from tests.unit.test_resonator_id_phase import make_sweep


@pytest.mark.unit
def test_min_separation_rejects_all_members_of_a_blend():
    """A close pair is dropped entirely; an isolated resonator survives."""
    sweep = make_sweep([(4.15e9, 3e5, 3e5), (4.1505e9, 3e5, 3e5), (4.4e9, 3e5, 3e5)])

    without_cut = find_resonators(sweep, background_window_hz=50.0e6)
    with_cut = find_resonators(sweep, background_window_hz=50.0e6, min_separation_hz=5.0e6)

    assert len(without_cut) == 3
    assert len(with_cut) == 1
    assert with_cut[0].freq_hz == pytest.approx(4.4e9, abs=3.0e3)


@pytest.mark.unit
def test_min_separation_keeps_pair_spaced_above_threshold():
    sweep = make_sweep([(4.15e9, 3e5, 3e5), (4.4e9, 3e5, 3e5)])

    found = find_resonators(sweep, background_window_hz=50.0e6, min_separation_hz=10.0e6)

    assert len(found) == 2


@pytest.mark.unit
@pytest.mark.parametrize("window", [2001, 2002, 4001, 100001])
def test_rolling_percentile_clamps_to_array_length(window):
    """A window at least as wide as the data is the flat global-percentile limit."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal(2001)

    got = _rolling_percentile(x, window, 90.0)

    assert got.shape == x.shape
    assert got == pytest.approx(np.percentile(x, 90.0))


@pytest.mark.unit
def test_rolling_percentile_still_rolls_below_the_clamp():
    """The clamp must not flatten a window narrower than the data."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal(2001)

    got = _rolling_percentile(x, 101, 90.0)

    assert got.std() > 0.0


@pytest.mark.unit
def test_default_background_window_survives_a_narrow_sweep():
    """The 200 MHz default must not hang on a sweep far narrower than that.

    Without the clamp this asks for a 160000-sample rolling percentile over a
    20001-point array, which runs for minutes.
    """
    sweep = make_sweep([(4.2e9, 3e5, 3e5)], f_lo=4.19e9, f_hi=4.21e9, step=1250.0)
    assert (sweep.freqs[-1] - sweep.freqs[0]) < 200.0e6  # narrower than the default

    found = find_resonators(sweep, min_depth_db=6.0)

    assert len(found) == 1
    assert found[0].freq_hz == pytest.approx(4.2e9, abs=3.0e3)
    # Identical to an explicitly band-limited window, since both are the
    # flat-background limit on a sweep this narrow.
    explicit = find_resonators(sweep, min_depth_db=6.0, background_window_hz=20.0e6)
    assert [c.freq_hz for c in found] == [c.freq_hz for c in explicit]


@pytest.mark.unit
def test_default_applies_no_separation_cut():
    """Omitting the argument must not change existing behaviour."""
    sweep = make_sweep([(4.15e9, 3e5, 3e5), (4.1505e9, 3e5, 3e5), (4.4e9, 3e5, 3e5)])

    default = find_resonators(sweep, background_window_hz=50.0e6)
    explicit_none = find_resonators(sweep, background_window_hz=50.0e6, min_separation_hz=None)

    assert [c.freq_hz for c in default] == [c.freq_hz for c in explicit_none]
    assert len(default) == 3
