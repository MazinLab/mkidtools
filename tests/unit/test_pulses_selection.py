"""Unit tests for mkidtools.pulses.selection (pile-up cut, energy-blind masks)."""

import numpy as np
import pytest

from mkidtools.pulses.metrics import MaskSettings, RelativeMaskRule
from mkidtools.pulses.selection import (
    ARRIVAL_CS_MISSING,
    arrivals_from_centisamples,
    clean_mask,
    energy_blind_masks,
)

# Reference values from an independent reference implementation of the same energy-blind mask
# rule, run once on four illustrative photon-line runs of one resonator (the photopeak depths and
# noise below; labels name the wavelength in nm; template line s820). The values are hard-coded so
# the test does not depend on that implementation: run -> (peak_height, postpulse_min_slope,
# prepulse_rms).
MU = {"s620": -1.6, "s700": -1.45, "s820": -1.25, "s1000": -1.05}
SIG = {"s620": 0.05, "s700": 0.044, "s820": 0.06, "s1000": 0.047}
EB = {
    "s620": ([-2.6666666666666665, -0.56], -324675324675.32477, 0.0865800865800866),
    "s700": ([-2.6666666666666665, -0.56], -285714285714.2857, 0.07619047619047618),
    "s820": ([-2.6666666666666665, -0.56], -389610389610.3896, 0.1038961038961039),
    "s1000": ([-2.6666666666666665, -0.56], -305194805194.80524, 0.0813852813852814),
}


@pytest.mark.unit
def test_arrivals_from_centisamples():
    cs = np.array([[0, 150, -250, ARRIVAL_CS_MISSING]], dtype=np.int16)
    a = arrivals_from_centisamples(cs, ref_offset=0.5)
    np.testing.assert_allclose(a[0, :3], [-0.5, 1.0, -3.0])
    assert np.isnan(a[0, 3])


@pytest.mark.unit
def test_clean_mask_window_and_shapes():
    a = np.array(
        [
            [0.0, 9.9, 10.0, 10.1, np.nan, -3.0],
            [1.0, -2.0, 0.0, 0.0, 0.0, -10.5],
        ]
    )
    expected = np.array([True, True, True, False, False, False])
    np.testing.assert_array_equal(clean_mask(a), expected)
    np.testing.assert_array_equal(clean_mask(a[0]), [True, True, True, False, False, True])
    np.testing.assert_array_equal(clean_mask(a, window=11.0), [True, True, True, True, False, True])
    # sequence / mapping / 4-D products give the AND over everything
    np.testing.assert_array_equal(clean_mask([a[0], a[1]]), expected)
    np.testing.assert_array_equal(clean_mask({"f1": a[:1], "f2": a[1:]}), expected)
    np.testing.assert_array_equal(clean_mask(a[None, None]), expected)
    with pytest.raises(ValueError):
        clean_mask([a, a[:, :3]])


@pytest.mark.unit
def test_energy_blind_masks_match_reference_values():
    """Masks match the values from an independent reference implementation."""
    out = energy_blind_masks(MU, SIG, "s820")
    assert set(out) == set(EB)
    for k, (ph, slope, rms) in EB.items():
        m = out[k]
        assert m.peak_height == pytest.approx(tuple(ph), rel=1e-15)
        assert m.postpulse_min_slope == pytest.approx(slope, rel=1e-15)
        assert m.prepulse_rms == pytest.approx(rms, rel=1e-15)
        assert m.peak_index == (1800, 2200)
        assert m.prepulse_mean is None and m.integral is None


@pytest.mark.unit
def test_energy_blind_masks_rules_and_record_length():
    rule = RelativeMaskRule()
    out = energy_blind_masks([-1.5, -3.0], [0.0462, 0.0462 * 2], 0)
    # union of the per-line relative windows: deepest line sets the low end, shallowest the high
    assert out[0].peak_height == pytest.approx((-2.5 * 2.0, -0.8 * 1.0))
    assert out[0].peak_height == out[1].peak_height
    # slope scaled to the template line (r = 1), not to each line: max(1, q)
    assert out[0].postpulse_min_slope == pytest.approx(-3e11)
    assert out[1].postpulse_min_slope == pytest.approx(-3e11 * 2.0)
    assert out[1].prepulse_rms == pytest.approx(0.08 * 2.0)
    # the template line on its own reproduces the relative rule's windows
    solo = energy_blind_masks([-1.5], [0.0462], 0)[0]
    assert solo == rule.scaled(-1.5, 0.0462)
    # other record lengths: explicit peak index, or a rule with a re-centred reference
    pi = MaskSettings.for_record(2000, (-200, 200)).peak_index
    assert energy_blind_masks([-1.5], [0.05], 0, peak_index=pi)[0].peak_index == (800, 1200)
    rule2 = RelativeMaskRule(reference=MaskSettings.for_record(2000, (-20, 60)))
    assert energy_blind_masks([-1.5], [0.05], 0, rule2)[0].peak_index == (980, 1060)
    assert energy_blind_masks([-1.5], [0.05], 0, peak_index=None)[0].peak_index is None
    with pytest.raises(KeyError):
        energy_blind_masks([-1.5], [0.05], 3)
    with pytest.raises(ValueError):
        energy_blind_masks([1.5], [0.05], 0)
