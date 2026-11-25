"""Unit tests for mkidtools.pulses.metrics (mkidcalculator mask metrics, changepoint)."""

import numpy as np
import pytest
from scipy import stats
from scipy.signal import argrelmax

from mkidtools.pulses.metrics import (
    MaskSettings,
    RelativeMaskRule,
    StreamingMedian,
    apply_masks,
    global_peak_offset,
    otsu_threshold,
    peak_metrics,
    photopeak_mode,
    prepulse_postpulse_metrics,
    source_on_changepoint,
)

FS = 0.8e6


def _traces(n=60, T=400, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    p = rng.normal(0, 0.05, (n, T)) - 0.02
    for i in range(n):
        k0 = rng.integers(150, 250)
        amp = rng.uniform(0.3, 1.5)
        x = np.clip(t - k0, 0, None)
        p[i] -= amp * (1 - np.exp(-x / 2.0)) * np.exp(-x / 30.0)
    # edge cases: a trace with its minimum at sample 1 and one near the end
    p[0, 1] = -5.0
    p[1, T - 2] = -5.0
    return p


def _reference(p, sample_rate):
    """Loop implementation of mkidcalculator characterize_traces (io/pulse.py:1079-1151)."""
    peak_index = np.argmin(p, axis=-1)
    peak_height = p[range(p.shape[0]), peak_index]
    peak_offset = np.empty(peak_index.shape)
    for i, pk in enumerate(peak_index):
        maxima = argrelmax(p[i, :pk])[0]
        start = maxima[-1] if maxima.size else pk
        peak_offset[i] = pk - start
    mode = stats.mode(peak_index, keepdims=True).mode.item()
    po = int(min(np.max(peak_offset), mode // 2 - 1))
    med = np.median(p[:, : mode - 2 * po])
    mean = np.empty(p.shape[0])
    rms = np.empty(p.shape[0])
    slope = np.empty(p.shape[0])
    for i, pk in enumerate(peak_index):
        if pk < 2 * po:
            mean[i] = rms[i] = np.inf
        else:
            pre = p[i, : pk - po]
            mean[i] = (pre - med).mean()
            rms[i] = np.sqrt(np.mean((pre - np.mean(pre)) ** 2))
        if pk + 2 * po > p.shape[1] - 1:
            slope[i] = -np.inf
        else:
            slope[i] = np.min(np.diff(p[i, pk + po :])) * sample_rate * 1e6
    integral = (p - np.median(p, axis=-1, keepdims=True)).sum(axis=-1)
    return dict(
        peak_index=peak_index,
        peak_height=peak_height,
        peak_offset=peak_offset,
        mode=mode,
        po=po,
        median=med,
        prepulse_mean=mean,
        prepulse_rms=rms,
        postpulse_min_slope=slope,
        integral=integral,
    )


@pytest.mark.unit
def test_metrics_match_mkidcalculator_loop():
    p = _traces()
    ref = _reference(p, FS)
    m = peak_metrics(p)
    assert np.array_equal(m["peak_index"], ref["peak_index"])
    assert np.array_equal(m["peak_height"], ref["peak_height"])
    assert np.array_equal(m["peak_offset_i"], ref["peak_offset"].astype(int))
    np.testing.assert_allclose(m["integral"], ref["integral"], rtol=1e-12, atol=1e-12)
    mode, po = global_peak_offset(m["peak_offset_i"], m["peak_index"])
    assert (mode, po) == (ref["mode"], ref["po"])
    pp = prepulse_postpulse_metrics(p, m["peak_index"], po, FS)
    np.testing.assert_allclose(pp["prepulse_rms"], ref["prepulse_rms"], rtol=1e-12)
    np.testing.assert_array_equal(pp["postpulse_min_slope"], ref["postpulse_min_slope"])
    med = StreamingMedian(p.min(), p.max(), bins=64)
    med.add_histogram(p[:, : mode - 2 * po])
    med.plan()
    med.add_refine(p[:, : mode - 2 * po])
    assert med.result() == ref["median"]
    pm = np.where(
        np.isfinite(pp["prepulse_mean_raw"]),
        pp["prepulse_mean_raw"] - med.result(),
        pp["prepulse_mean_raw"],
    )
    np.testing.assert_allclose(pm, ref["prepulse_mean"], rtol=1e-10, atol=1e-14)


@pytest.mark.unit
def test_peak_metrics_chunk_independent():
    p = _traces(n=50)
    full = peak_metrics(p)
    parts = [peak_metrics(p[i : i + 7]) for i in range(0, 50, 7)]
    for k in full:
        assert np.array_equal(full[k], np.concatenate([q[k] for q in parts]))


@pytest.mark.unit
@pytest.mark.parametrize("n", [1, 2, 7, 1000, 1001])
def test_streaming_median_exact(n):
    rng = np.random.default_rng(n)
    x = rng.normal(size=n)
    x[: n // 3] = np.round(x[: n // 3], 1)  # ties
    med = StreamingMedian(-1.0, 1.0, bins=16)  # values outside the range on purpose
    for blk in np.array_split(x, 5):
        med.add_histogram(blk)
    med.plan()
    for blk in np.array_split(x, 3):
        med.add_refine(blk)
    assert med.result() == np.median(x)


@pytest.mark.unit
def test_apply_masks_inclusive_bounds():
    m = {
        "peak_height": np.array([-2.5, -0.8, -0.79, -2.51]),
        "postpulse_min_slope": np.array([-3e11, -3.1e11, 0, 0]),
        "prepulse_rms": np.array([0.08, 0.081, 0.0, 0.0]),
        "peak_index": np.array([1800, 2200, 1799, 2000]),
        "integral": np.zeros(4),
    }
    out = apply_masks(m, MaskSettings())
    assert out["peak_height"].tolist() == [True, True, False, False]
    assert out["postpulse_min_slope"].tolist() == [True, False, True, True]
    assert out["prepulse_rms"].tolist() == [True, False, True, True]
    assert out["peak_index"].tolist() == [True, True, False, True]
    assert out["final"].tolist() == [True, False, False, False]


@pytest.mark.unit
def test_otsu_bimodal():
    rng = np.random.default_rng(1)
    x = np.concatenate([rng.normal(-0.45, 0.05, 3000), rng.normal(-1.5, 0.08, 7000)])
    thr = otsu_threshold(x)
    assert -1.2 < thr < -0.7


@pytest.mark.unit
def test_source_on_changepoint():
    rng = np.random.default_rng(2)
    n0, n = 500, 20000
    dark = np.where(rng.random(n0) < 0.2, rng.normal(-1.5, 0.08, n0), rng.normal(-0.45, 0.05, n0))
    on = np.where(
        rng.random(n - n0) < 0.92, rng.normal(-1.5, 0.08, n - n0), rng.normal(-0.45, 0.05, n - n0)
    )
    cp = source_on_changepoint(np.concatenate([dark, on]))
    assert abs(cp["index"] - n0) <= 15
    assert cp["rate_dark"] < 0.3 < 0.9 < cp["rate_on"]
    # no prologue: no changepoint flagged
    cp0 = source_on_changepoint(on)
    assert cp0["index"] == 0


@pytest.mark.unit
def test_relative_mask_rule_scaling():
    rule = RelativeMaskRule()
    same = rule.scaled(rule.mu_ref, rule.sigma_ref)
    assert same == MaskSettings()
    b = rule.scaled(2.0 * rule.mu_ref, 3.0 * rule.sigma_ref)
    assert b.peak_height == pytest.approx((-5.0, -1.6))
    assert b.prepulse_rms == pytest.approx(0.24)
    assert b.postpulse_min_slope == pytest.approx(-9e11)
    assert b.peak_index == (1800, 2200)
    with pytest.raises(ValueError):
        rule.scaled(1.0, 0.05)


@pytest.mark.unit
def test_photopeak_mode():
    rng = np.random.default_rng(3)
    x = np.concatenate(
        [rng.normal(-0.42, 0.05, 1500), rng.normal(-3.1, 0.12, 8000), rng.uniform(-6, -0.5, 500)]
    )
    assert photopeak_mode(x) == pytest.approx(-3.1, abs=0.03)


@pytest.mark.unit
def test_mask_settings_for_record():
    m = MaskSettings.for_record(2000)
    assert m.peak_index == (980, 1060)
    # other windows keep their stock values
    assert m.peak_height == MaskSettings().peak_height
    assert m.prepulse_rms == MaskSettings().prepulse_rms
    # the stock window is the 4000-sample record with (-200, 200)
    assert MaskSettings.for_record(4000, (-200, 200)) == MaskSettings()
    assert MaskSettings.for_record(2001).peak_index == (980, 1060)
    loose = MaskSettings.for_record(2000, loose=True)
    assert loose.peak_height is None and loose.prepulse_rms is None
    assert loose.postpulse_min_slope is None and loose.peak_index == (980, 1060)
    o = MaskSettings.for_record(2000, prepulse_rms=0.2, peak_height=(-3.0, -1.0))
    assert o.prepulse_rms == 0.2 and o.peak_height == (-3.0, -1.0)
    with pytest.raises(ValueError):
        MaskSettings.for_record(2000, (60, -20))
    with pytest.raises(ValueError):
        MaskSettings.for_record(0)


@pytest.mark.unit
def test_check_peak_index_window():
    from mkidtools.pulses.metrics import check_peak_index_window

    check_peak_index_window(MaskSettings(), 4000)
    check_peak_index_window(MaskSettings.for_record(2000), 2000)
    check_peak_index_window(MaskSettings(peak_index=None), 2000)
    with pytest.raises(ValueError, match="outside the record"):
        check_peak_index_window(MaskSettings(), 1000)
    with pytest.raises(ValueError, match="does not contain the trigger sample 1000"):
        check_peak_index_window(MaskSettings(), 2000)  # (1800, 2200) on 2000-sample records


class _StubSource:
    """Just enough of a PulseSource for the argument checks of reduce_pulse_file."""

    def __init__(self, n_samples, n_pulses=5):
        self.n_samples = n_samples
        self.n_pulses = n_pulses
        self.sample_rate = FS
        self.f_bias = 4e9


@pytest.mark.unit
def test_reduce_rejects_peak_index_outside_record():
    from mkidtools.pulses.reduce import ReductionSettings, reduce_pulse_file

    with pytest.raises(ValueError, match="settings.masks.peak_index"):
        reduce_pulse_file(_StubSource(2000), None, ReductionSettings())
    rule = RelativeMaskRule()
    settings = ReductionSettings(masks=MaskSettings.for_record(2000), mask_rule=rule)
    with pytest.raises(ValueError, match="mask_rule.reference.peak_index"):
        reduce_pulse_file(_StubSource(2000), None, settings)
    # a re-centred window passes the guard (and fails later on the stub's 5 records)
    rule2 = RelativeMaskRule(reference=MaskSettings.for_record(2000))
    for s in (
        ReductionSettings(masks=MaskSettings.for_record(2000)),
        ReductionSettings(masks=MaskSettings.for_record(2000), mask_rule=rule2),
        ReductionSettings(),
    ):
        T = 4000 if s.masks == MaskSettings() else 2000
        with pytest.raises(ValueError, match="fewer than 10 records"):
            reduce_pulse_file(_StubSource(T), None, s)
