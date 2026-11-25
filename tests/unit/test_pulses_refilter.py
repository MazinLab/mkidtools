"""Tests of mkidtools.pulses.refilter (frozen filter chain applied to a run)."""

import numpy as np
import pytest

from mkidtools.models.iq_inversion import s21_from_state
from mkidtools.pulses import (
    ArrayPulseSource,
    LoopParams,
    MaskSettings,
    PSDAccumulator,
    ReductionSettings,
    make_filter_bank,
    reduce_pulse_file,
)
from mkidtools.pulses.coordinates import AnalyticCoordinates, ExactCoordinates
from mkidtools.pulses.refilter import (
    apply_filter_bank,
    bank_label,
    build_shared_filter_bank,
    shared_noise_psd,
)
from mkidtools.pulses.synthetic import double_exponential, raw_from_s21
from mkidtools.pulses.template import window_start

FS = 0.8e6
F0 = 4.0e9
IDENT = LoopParams(f_r=F0, Q_i=1e5, Q_c=2e4, x_a=0, a=0, f_m=F0, g0=1, g1=0, g2=0, phi0=0, phi1=0)


class _ReIm:
    """Toy coordinates: 'a' = 'phase' = Re S21 − 1, 'b' = Im S21 (identity calibration)."""

    channels = ("a", "b", "phase")
    polarity = {"a": -1, "b": -1, "phase": -1}

    def __call__(self, s21):
        return {"a": s21.real - 1.0, "b": s21.imag, "phase": s21.real - 1.0}

    def describe(self):
        return {"kind": "test"}


def _toy_run(n=60, T=1000, seed=0, amp=None, shift=None, sigma=0.01):
    """Raw records 1 + a(t) + i b(t) with pulses at T//2 + shift (band-limited) and white noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(T) / FS
    s = double_exponential(t, (T // 2) / FS, 2e-6, 25e-6)
    tmpl = np.array([-s, -0.4 * s])
    X = np.fft.rfft(tmpl, axis=1)
    X[:, -1] = 0
    amp = rng.uniform(0.5, 1.5, n) if amp is None else amp
    shift = rng.uniform(-0.5, 0.5, n) if shift is None else shift
    k = np.fft.rfftfreq(T)
    ph = np.exp(-2j * np.pi * np.outer(shift, k))
    a = amp[:, None] * np.fft.irfft(X[0][None] * ph, T, axis=1)
    b = amp[:, None] * np.fft.irfft(X[1][None] * ph, T, axis=1)
    raw = 1 + a + 1j * b + sigma * (rng.normal(size=(n, T)) + 1j * rng.normal(size=(n, T)))
    noise = 1 + sigma * (rng.normal(size=(4, 20000)) + 1j * rng.normal(size=(4, 20000)))
    tf = np.fft.irfft(X, T, axis=1)
    return ArrayPulseSource(raw, noise, F0, FS), tf, amp, shift


@pytest.mark.unit
def test_shared_noise_psd_pools_runs():
    s1, *_ = _toy_run(seed=1)
    s2, *_ = _toy_run(seed=2, sigma=0.02)
    co = _ReIm()
    acc = shared_noise_psd([s1, s2], co, IDENT, [64, 128], FS, channels=("a", "b"))
    ref = PSDAccumulator([("a", "a"), ("b", "b"), ("a", "b")], [64, 128], FS)
    for src in (s1, s2):
        for r in src.noise_rows():
            ref.add(co(IDENT.calibrate(r, F0)))
    assert acc.n_rows == 8
    for L in (64, 128):
        np.testing.assert_allclose(acc.matrix(L, ("a", "b")), ref.matrix(L, ("a", "b")))
    # raw-array runs need the tone; a single 2-D array is one run
    acc2 = shared_noise_psd(s1.noise, co, IDENT, [64], FS, f_tone=F0, channels=("a", "b"))
    assert acc2.n_rows == 4
    with pytest.raises(ValueError):
        shared_noise_psd(s1.noise, co, IDENT, [64], FS)


@pytest.mark.unit
def test_build_shared_filter_bank_matches_make_filter_bank():
    src, tf, *_ = _toy_run()
    acc = shared_noise_psd(src, _ReIm(), IDENT, [64, 256], FS)
    T = tf.shape[1]
    banks = build_shared_filter_bank(tf, acc, FS, ("a", "b"), [256, 64])
    assert list(banks) == [64, 256]
    for L, b in banks.items():
        w0 = window_start(T, L, 0.5)
        ref = make_filter_bank(tf[:, w0 : w0 + L], acc.matrix(L, ("a", "b")), FS, ("a", "b"))
        for k in ("a", "b", "2d"):
            np.testing.assert_array_equal(b.filters[k], ref.filters[k])
        assert bank_label(b) == f"a_b_L{L}"
    # pooled templates: weighted mean
    pooled = build_shared_filter_bank(
        [tf, 3 * tf], {64: acc.matrix(64, ("a", "b"))}, FS, ("a", "b"), [64], weights=[3, 1]
    )[64]
    single = build_shared_filter_bank(
        {"a": 1.5 * tf[0], "b": 1.5 * tf[1]}, acc, FS, ("a", "b"), [64]
    )[64]
    np.testing.assert_allclose(pooled.template, single.template)


@pytest.mark.unit
def test_apply_filter_bank_readouts_and_metrics():
    src, tf, amp, shift = _toy_run(n=50, sigma=0.0005)
    co = _ReIm()
    acc = shared_noise_psd(src, co, IDENT, [64, 128], FS)
    banks = build_shared_filter_bank(tf, acc, FS, ("a", "b"), [64, 128])
    out = apply_filter_bank(
        src,
        co,
        IDENT,
        banks,
        readout=("max", "vertex", "cmax", "fixed", "aligned"),
        full_templates={"a": tf[0], "b": tf[1]},
        reference=("a_b_L128", "a"),
        chunk=17,
        metrics=True,
    )
    T = src.n_samples
    np.testing.assert_array_equal(out["record_index"], np.arange(50))
    for lab in ("a_b_L64", "a_b_L128"):
        for key in ("a", "2d"):
            cm = out[f"resp_{lab}_{key}_cmax"] / amp
            mx = out[f"resp_{lab}_{key}_max"] / amp
            al = out[f"resp_{lab}_{key}_aligned"] / amp
            assert np.std(cm) < 0.2 * np.std(mx)
            assert np.std(al) < 0.2 * np.std(mx)
            # cmax arrival tracks the injected shift
            d = out[f"arrival_cmax_{lab}_{key}"] - shift
            assert np.std(d) < 0.02
            assert np.all(np.abs(out[f"arrival_{lab}_{key}"] - T // 2 - shift) < 3)
    assert np.std(out["delta_ref"] - shift) < 0.05
    # pre-trigger means exactly as the engine: [0, T//2 − 20)
    np.testing.assert_allclose(out["pretrig_I"], src.pulses.real[:, : T // 2 - 20].mean(axis=1))
    np.testing.assert_allclose(out["pretrig_b"], src.pulses.imag[:, : T // 2 - 20].mean(axis=1))
    assert int(out["pretrigger_stop"]) == T // 2 - 20
    # metrics on the coords' 'phase' channel: peak near the centre
    assert np.all(np.abs(out["peak_index"] - T // 2) < 20)
    assert "prepulse_rms" in out and "postpulse_min_slope" in out
    # length selection and chunk independence
    o2 = apply_filter_bank(
        src, co, IDENT, banks, lengths=[64], readout=("cmax",), chunk=50, metrics=False
    )
    assert not any("L128" in k for k in o2)
    np.testing.assert_allclose(o2["resp_a_b_L64_2d_cmax"], out["resp_a_b_L64_2d_cmax"], rtol=1e-12)
    with pytest.raises(ValueError):
        apply_filter_bank(src, co, IDENT, banks, readout=("aligned",))


# --------------------------------------------------------------------------- engine consistency
MKC = {
    "f0": 4.0,
    "qi": 6e5,
    "qc": 2.5e4,
    "xa": -1.3e-5,
    "a_sqrt": 0.75,
    "gain0": 0.026,
    "gain1": 6.0,
    "gain2": -1500.0,
    "phase0": -1.4,
    "phase1": -2000.0,
    "phase2": 0.0,
    "gamma": -0.009,
    "delta": -0.0045,
    "alpha": 1.6,
    "beta": 3.4,
    "fm": 4.00005,
}
F = 3.999885e9


@pytest.mark.unit
def test_reproduces_reduce_pulse_file_responses():
    """With the engine's own banks, apply_filter_bank reproduces reduce_pulse_file."""
    loop = LoopParams.from_mkc(MKC)
    T, n = 1000, 120
    x_ki = loop.x_ki_op_swenson(F)
    inv_qi0 = 1 / loop.Q_i
    y_op = loop.x_bias(F)
    t = np.arange(T) / FS
    s = double_exponential(t, T // 2 / FS, 2e-6, 30e-6)
    rng = np.random.default_rng(7)
    amp = rng.uniform(0.9, 1.1, n)[:, None]
    s21 = s21_from_state(inv_qi0 + 2.5e-6 * amp * s, y_op + 1e-5 * amp * s, loop.Q_c, loop.asym)
    sig = 1.5e-4 / abs(loop.baseline(np.array([F]))[0])
    s21 = s21 + sig * (rng.normal(size=s21.shape) + 1j * rng.normal(size=s21.shape))
    s21n = complex(s21_from_state(inv_qi0, y_op, loop.Q_c, loop.asym)) + sig * (
        rng.normal(size=(3, 20000)) + 1j * rng.normal(size=(3, 20000))
    )
    src = ArrayPulseSource(raw_from_s21(s21, loop, F), raw_from_s21(s21n, loop, F), F, FS)
    depth = -AnalyticCoordinates(loop, F)(s21[:1])["phase"].min()
    settings = ReductionSettings(
        chunk=50,
        masks=MaskSettings(
            peak_height=(-3 * depth, -0.3 * depth),
            postpulse_min_slope=None,
            prepulse_rms=None,
            peak_index=(T // 2 - 100, T // 2 + 100),
        ),
        rough_length=256,
        filter_length=256,
        scan_lengths=(64, 256),
        n_boot=0,
        n_log_bins=6,
        log_bin_range=(2e-6, 0.2e-3),
        avg_baseline=(-0.3e-3, -25e-6),
        x_ki_op=x_ki,
        noise_psd_length=256,
        prologue_detection=False,
        store_float64=True,
        scan_kde=False,
        dynamic=False,
    )
    prod = reduce_pulse_file(src, loop, settings)
    a = prod.arrays
    zeta_op = complex(*prod.meta["zeta_op_noise"])
    ta = AnalyticCoordinates(loop, F)
    tb = ExactCoordinates.from_loop(loop, F, FS, zeta_op, x_ki, dynamic=False)
    out = apply_filter_bank(
        src, [ta, tb], loop, prod.banks["prod"], readout=("max", "cmax"), chunk=33
    )
    for k in ("a", "b"):
        for key in prod.banks["prod"][k].filters:
            np.testing.assert_array_equal(out[f"resp_{k}_{key}_max"], a[f"resp_{k}_{key}"])
            np.testing.assert_array_equal(out[f"arrival_{k}_{key}"], a[f"arrival_{k}_{key}"])
            assert np.all(out[f"resp_{k}_{key}_cmax"] >= out[f"resp_{k}_{key}_max"] - 1e-12)
    for c in ("I", "Q", "phase", "dissipation", "Y", "X", "dn", "Xqp"):
        np.testing.assert_allclose(out[f"pretrig_{c}"], a[f"pretrig_{c}"], rtol=1e-12, atol=1e-15)
    for c in ("peak_index", "peak_height", "integral", "prepulse_rms", "postpulse_min_slope"):
        np.testing.assert_allclose(out[c], a[c], rtol=1e-12)
    assert int(out["peak_offset"]) == prod.meta["peak_offset"]
    # a given peak offset skips the pre-pass and gives the same metrics
    o2 = apply_filter_bank(
        src,
        [ta, tb],
        loop,
        prod.banks["prod"]["a"],
        readout=("max",),
        peak_offset=prod.meta["peak_offset"],
    )
    np.testing.assert_array_equal(o2["prepulse_rms"], out["prepulse_rms"])
