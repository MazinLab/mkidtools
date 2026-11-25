"""End-to-end tests of the streaming pulse engine on a synthetic pulse run.

The synthetic run has a known resonator-state pulse (δ(1/Q_i) and a quasiparticle detuning
δy_qp with a KI shift slaved to the stored energy), mixer and readout-chain distortion, white
I/Q noise, and a dark-count prologue of smaller pulses.
"""

import tracemalloc

import numpy as np
import pytest

from mkidtools.models.iq_inversion import s21_from_state
from mkidtools.pulses import (
    AnalogPulseSource,
    ArrayPulseSource,
    LoopParams,
    MaskSettings,
    ReductionSettings,
    reduce_pulse_file,
)
from mkidtools.pulses.coordinates import AnalyticCoordinates, ExactCoordinates
from mkidtools.pulses.synthetic import double_exponential, raw_from_s21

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
FS = 0.8e6
T = 2000
N = 500
N_DARK = 80
A_Y, A_X = 2.5e-6, 1.0e-5
SIGMA_RAW = 1.5e-4


def _ki_y(inv_qi, y_qp, x_ki, w_op, Q_c):
    y = y_qp + x_ki
    for _ in range(300):
        w = inv_qi + 1 / Q_c + 2j * y
        y = 0.5 * y + 0.5 * (y_qp + x_ki * np.abs(w_op) ** 2 / np.abs(w) ** 2)
    return y


@pytest.fixture(scope="module")
def synthetic():
    loop = LoopParams.from_mkc(MKC)
    x_ki = loop.x_ki_op_swenson(F)
    inv_qi0 = 1 / loop.Q_i
    y_op = loop.x_bias(F)
    w_op = complex(inv_qi0 + 1 / loop.Q_c, 2 * y_op)
    y_qp0 = y_op - x_ki  # KI part at the operating point is x_KI (n/n_op = 1)
    t = np.arange(T) / FS
    s = double_exponential(t, T // 2 / FS, 2e-6, 30e-6)
    amp = np.where(np.arange(N) < N_DARK, 0.3, 1.0)[:, None]
    inv_qi = inv_qi0 + A_Y * amp * s
    y = _ki_y(inv_qi, y_qp0 + A_X * amp * s, x_ki, w_op, loop.Q_c)
    rng = np.random.default_rng(7)
    s21 = s21_from_state(inv_qi, y, loop.Q_c, loop.asym)
    s21n = np.full((4, 40000), complex(s21_from_state(inv_qi0, y_op, loop.Q_c, loop.asym)))
    # circular amplifier (HEMT) noise enters before the IQ mixer, i.e. on S21 itself
    sig = SIGMA_RAW / abs(loop.baseline(np.array([F]))[0])
    s21_noisy = s21 + sig * (rng.normal(size=s21.shape) + 1j * rng.normal(size=s21.shape))
    raw = raw_from_s21(s21_noisy, loop, F)
    s21n = s21n + sig * (rng.normal(size=s21n.shape) + 1j * rng.normal(size=s21n.shape))
    noise = raw_from_s21(s21n, loop, F)
    src = ArrayPulseSource(raw, noise, F, FS)
    depth = -AnalyticCoordinates(loop, F)(s21[N_DARK : N_DARK + 1])["phase"].min()
    settings = ReductionSettings(
        chunk=500,
        masks=MaskSettings(
            peak_height=(-3 * depth, -0.6 * depth),
            postpulse_min_slope=None,
            prepulse_rms=None,
            peak_index=(T // 2 - 100, T // 2 + 100),
        ),
        rough_length=500,
        scan_lengths=(64, 128, 256, 500),
        n_boot=50,
        n_log_bins=12,
        log_bin_range=(2e-6, 0.4e-3),
        avg_baseline=(-0.6e-3, -25e-6),
        x_ki_op=x_ki,
        noise_psd_length=500,
    )
    truth = {"Y": 1e6 * A_Y * s, "Xqp": 1e6 * A_X * s, "x_ki": x_ki, "depth": depth}
    return loop, src, settings, truth


@pytest.fixture(scope="module")
def reduced(synthetic):
    loop, src, settings, _ = synthetic
    return reduce_pulse_file(src, loop, settings)


@pytest.mark.integration
def test_dark_prologue_and_masks(reduced):
    m = reduced.meta
    assert abs(m["changepoint"]["index"] - N_DARK) <= 3
    assert m["n_mask_final"] == N - N_DARK
    assert reduced.arrays["is_prologue"].sum() == m["changepoint"]["index"]


@pytest.mark.integration
def test_photopeak_response_and_resolution(reduced, synthetic):
    a, m = reduced.arrays, reduced.meta
    sel = a["sel_photopeak"]
    # the response is the amplitude in units of the unit-depth template: the phase depth
    depth = synthetic[3]["depth"]
    assert np.median(a["resp_a_phase"][sel]) == pytest.approx(depth, rel=0.01)
    assert m["template_scale"]["a"] == pytest.approx(depth, rel=0.01)
    L = m["filter_length"]
    row = next(r for r in m["scan"] if r["L"] == L and r["set"] == "a" and r["filter"] == "phase")
    assert row["R_gauss_lin"] == pytest.approx(row["R_noise_lin"], rel=0.15)
    row2 = next(r for r in m["scan"] if r["L"] == L and r["set"] == "a" and r["filter"] == "2d")
    assert row2["R_gauss_lin"] == pytest.approx(row2["R_noise_lin"], rel=0.15)


@pytest.mark.integration
def test_exact_coordinates_recover_injected_state(reduced, synthetic):
    _, _, _, truth = synthetic
    a = reduced.arrays
    ch = [str(c) for c in a["avg_channels"]]
    sl = slice(T // 2 - 20, T // 2 + 200)
    for c in ("Y", "Xqp"):
        avg = a["avg_pp_mean"][ch.index(c)].astype(float)
        tr = truth[c]
        assert np.max(avg) == pytest.approx(np.max(tr), rel=0.03)
        assert np.sqrt(np.mean((avg[sl] - tr[sl]) ** 2)) < 0.03 * np.max(tr)


@pytest.mark.integration
def test_chunk_boundaries_do_not_change_results(synthetic, reduced):
    loop, src, settings, _ = synthetic
    from dataclasses import replace

    other = reduce_pulse_file(src, loop, replace(settings, chunk=73))
    a0, a1 = reduced.arrays, other.arrays
    for k in a0:
        if a0[k].dtype == bool or a0[k].dtype.kind in "iuU":
            assert np.array_equal(a0[k], a1[k]), k
        else:
            x0, x1 = a0[k].astype(complex), a1[k].astype(complex)
            np.testing.assert_allclose(
                x1, x0, rtol=1e-6, atol=1e-6 * np.nanmax(np.abs(x0)), err_msg=k
            )


@pytest.mark.integration
def test_peak_memory_scales_with_chunk(synthetic):
    """Traced peak allocation grows ∝ chunk × n_samples with a bounded cost per sample."""
    from dataclasses import replace

    loop, src, settings, _ = synthetic
    peaks = {}
    for chunk in (50, 200):
        tracemalloc.start()
        reduce_pulse_file(src, loop, replace(settings, chunk=chunk, scan_lengths=(500,), n_boot=10))
        peaks[chunk] = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    per_sample = (peaks[200] - peaks[50]) / (150 * T)
    assert per_sample < 400  # bytes per (record × sample) in a block
    assert peaks[50] < 60e6


@pytest.mark.integration
def test_analog_source_reads_blocks(tmp_path):
    """AnalogPulseSource reads per-block memory maps of a structured float16 .npy."""
    rng = np.random.default_rng(0)
    n, t = 37, 64
    arr = np.zeros((1, n, t), dtype=[("I", "<f2"), ("Q", "<f2")])
    arr["I"] = rng.normal(size=(1, n, t))
    arr["Q"] = rng.normal(size=(1, n, t))
    np.save(tmp_path / "pulse_240101_000000.npy", arr)
    meta = {"parameters": {"n_pulses": n, "sample_rate": 0.8, "source": 620.0, "attenuation": 52.0}}
    np.savez(
        tmp_path / "pulse_240101_000000.npz",
        freqs=np.array([3.8]),
        pulses=np.array("D:\\x\\pulse_240101_000000.npy"),
        zero=np.zeros(1, dtype=[("I", "<f4"), ("Q", "<f4")]),
        metadata=meta,
    )
    noise = np.zeros((1, 1, 2, 100), dtype=[("I", "<f2"), ("Q", "<f2")])
    noise["I"] = 1.0
    np.savez(
        tmp_path / "noise_240101_000000.npz", noise=noise, freqs=np.array([[3.8]]), metadata=meta
    )
    src = AnalogPulseSource(
        tmp_path / "pulse_240101_000000.npz", tmp_path / "noise_240101_000000.npz"
    )
    got = np.concatenate([b for _, b in src.iter_chunks(10)])
    np.testing.assert_array_equal(got.real, arr["I"][0].astype(float))
    np.testing.assert_array_equal(got.imag, arr["Q"][0].astype(float))
    rows = list(src.noise_rows())
    assert len(rows) == 2 and np.all(rows[0] == 1.0)


class _StoredEnergyB(ExactCoordinates):
    """Example plug-in: set (b) plus a KI-subtracted detuning with its own constant."""

    k_ppm = None  # set per test

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.polarity = {**ExactCoordinates.polarity, "Xn": 1}
        self.channels = (*self.channels, "Xn")

    def __call__(self, s21):
        out = super().__call__(s21)
        out["Xn"] = out["X"] - self.k_ppm * out["dn"]
        return out


@pytest.mark.integration
def test_pluggable_transform_b(synthetic, reduced):
    from dataclasses import replace

    loop, src, settings, truth = synthetic
    _StoredEnergyB.k_ppm = 1e6 * truth["x_ki"]

    def factory(loop, f_tone, fs, zeta_op, x_ki_op, dynamic=True):
        return _StoredEnergyB(
            loop.Q_c, loop.asym, f_tone, fs, zeta_op, truth["x_ki"], dynamic=dynamic
        )

    st = replace(
        settings,
        filter_channels={"a": ("phase", "dissipation"), "b": ("Xn", "Y")},
        scan_filters=(("a", "phase"), ("b", "Xn")),
        n_boot=0,
    )
    p = reduce_pulse_file(src, loop, st, transform_b=factory)
    # Xn is Xqp computed by the plug-in: identical responses to the default set (b)
    np.testing.assert_allclose(p.arrays["resp_b_Xn"], reduced.arrays["resp_b_Xqp"], rtol=1e-5)
    assert "Xn" in [str(c) for c in p.arrays["avg_channels"]]


@pytest.mark.integration
def test_dynamic_set_b_filters_via_plugin(synthetic, reduced):
    """Ring-down-corrected channels drive the set-(b) filters through the ``transform_b`` hook.

    The static (Xqp, Y) pair mixes a lagging X with the instantaneous stored energy dn; the
    time-consistent pair is (Xqp_dyn, Y_dyn).  The factory ignores the engine's ``dynamic=False``
    request for the filtering transform and always builds the dynamic channels.
    """
    from dataclasses import replace

    loop, src, settings, truth = synthetic

    def factory(loop, f_tone, fs, zeta_op, x_ki_op, dynamic=True):
        return ExactCoordinates.from_loop(loop, f_tone, fs, zeta_op, truth["x_ki"], dynamic=True)

    st = replace(
        settings,
        filter_channels={"a": ("phase", "dissipation"), "b": ("Xqp_dyn", "Y_dyn")},
        scan_filters=(("a", "phase"), ("b", "Xqp_dyn"), ("b", "2d")),
        n_boot=0,
    )
    p = reduce_pulse_file(src, loop, st, transform_b=factory)
    r_dyn = p.arrays["resp_b_Xqp_dyn"]
    r_static = reduced.arrays["resp_b_Xqp"]
    ok = p.arrays["sel_photopeak"] & np.isfinite(r_dyn) & np.isfinite(r_static)
    assert ok.sum() > 100
    assert np.corrcoef(r_dyn[ok], r_static[ok])[0, 1] > 0.9
    assert np.all(np.isfinite(p.arrays["resp_b_2d"][p.arrays["scan_rows"]]))


@pytest.mark.integration
def test_ladder_and_relative_masks(synthetic, reduced):
    """Per-pulse ladder (all six filters, int16 arrivals) and photopeak-relative masks."""
    from dataclasses import replace

    from mkidtools.pulses.metrics import RelativeMaskRule

    loop, src, settings, truth = synthetic
    a, m = reduced.arrays, reduced.meta
    nL, nF = len(settings.scan_lengths), len(settings.scan_filters)
    assert a["scan_resp"].shape == (nL, nF, a["scan_rows"].size)
    assert a["scan_resp"].dtype == np.float32
    assert [str(f) for f in a["scan_filters"]] == [f"{k}_{f}" for k, f in settings.scan_filters]
    # ladder arrivals agree with the production arrival at the production length
    li = list(settings.scan_lengths).index(m["filter_length"])
    fi = [str(f) for f in a["scan_filters"]].index("a_phase")
    arr = a["scan_arrival_cs"][li, fi] / 100.0 + int(a["scan_arrival_ref"])
    np.testing.assert_allclose(arr, a["arrival_a_phase"][a["scan_rows"]], atol=0.006)
    np.testing.assert_allclose(a["scan_resp"][li, fi], a["resp_a_phase"][a["scan_rows"]], rtol=1e-6)
    # a rule anchored at this run's own photopeak and noise reproduces the stock windows
    rule = RelativeMaskRule(
        reference=settings.masks,
        mu_ref=m["photopeak_mode_rad"],
        sigma_ref=m["sigma_noise_phase_rad"],
    )
    p = reduce_pulse_file(src, loop, replace(settings, mask_rule=rule, n_boot=0))
    assert p.meta["masks_effective"]["peak_height"] == pytest.approx(
        list(settings.masks.peak_height), rel=1e-12
    )
    np.testing.assert_array_equal(p.arrays["mask_final"], a["mask_final"])
    np.testing.assert_array_equal(p.arrays["mask_final_fixed"], a["mask_final"])


@pytest.mark.integration
def test_forced_prologue(synthetic):
    from dataclasses import replace

    loop, src, settings, _ = synthetic
    p = reduce_pulse_file(
        src, loop, replace(settings, prologue_index=50, n_boot=0, scan_lengths=(500,))
    )
    assert p.arrays["is_prologue"].sum() == 50
    assert p.meta["changepoint"]["forced"]


# --------------------------------------------------------------------------- long records
T_LONG = 4000  # long records: 4000 samples, trigger at 2000, decay tau ~ 150 samples


@pytest.fixture(scope="module")
def synthetic_long():
    """4000-sample records with a slow (150-sample) decay, for filters up to N/2 = 2000."""
    loop = LoopParams.from_mkc(MKC)
    x_ki = loop.x_ki_op_swenson(F)
    inv_qi0 = 1 / loop.Q_i
    y_op = loop.x_bias(F)
    w_op = complex(inv_qi0 + 1 / loop.Q_c, 2 * y_op)
    n = 160
    t = np.arange(T_LONG) / FS
    s = double_exponential(t, T_LONG // 2 / FS, 2e-6, 190e-6)
    inv_qi = inv_qi0 + A_Y * s[None, :] * np.ones((n, 1))
    y = _ki_y(inv_qi, y_op - x_ki + A_X * s[None, :], x_ki, w_op, loop.Q_c)
    rng = np.random.default_rng(11)
    s21 = s21_from_state(inv_qi, y, loop.Q_c, loop.asym)
    s21n = np.full((3, 60000), complex(s21_from_state(inv_qi0, y_op, loop.Q_c, loop.asym)))
    sig = SIGMA_RAW / abs(loop.baseline(np.array([F]))[0])
    s21 = s21 + sig * (rng.normal(size=s21.shape) + 1j * rng.normal(size=s21.shape))
    s21n = s21n + sig * (rng.normal(size=s21n.shape) + 1j * rng.normal(size=s21n.shape))
    raw = raw_from_s21(s21, loop, F)
    src = ArrayPulseSource(raw, raw_from_s21(s21n, loop, F), F, FS)
    depth = -AnalyticCoordinates(loop, F)(s21_from_state(inv_qi[:1], y[:1], loop.Q_c, loop.asym))[
        "phase"
    ].min()
    no_masks = MaskSettings(
        peak_height=None, postpulse_min_slope=None, prepulse_rms=None, peak_index=None
    )
    settings = ReductionSettings(
        chunk=64,
        masks=no_masks,
        prologue_detection=False,
        scan_selection="all",
        scan_kde=False,
        rough_length=1000,
        filter_length=2000,
        scan_lengths=(256, 1000, 2000),
        n_boot=0,
        n_log_bins=8,
        log_bin_range=(2e-6, 1.0e-3),
        avg_baseline=(-1.2e-3, -25e-6),
        x_ki_op=x_ki,
        noise_psd_length=1000,
    )
    return loop, src, settings, depth, raw


@pytest.mark.integration
def test_long_filters_on_4000_sample_records(synthetic_long):
    """Ladder to L = N/2 = 2000: unbiased amplitude, noise-limited R, stable arrivals."""
    loop, src, settings, depth, raw = synthetic_long
    p = reduce_pulse_file(src, loop, settings)
    a, m = p.arrays, p.meta
    n = src.n_pulses
    # no masks and scan_selection='all': every record has the ladder
    assert m["n_mask_final"] == n and m["scan_selection"] == "all"
    np.testing.assert_array_equal(a["scan_rows"], np.arange(n))
    np.testing.assert_array_equal(a["record_index"], np.arange(n))
    names = [str(f) for f in a["scan_filters"]]
    fi = names.index("a_phase")
    for li, L in enumerate(settings.scan_lengths):
        r = a["scan_resp"][li, fi].astype(float)
        assert np.median(r) == pytest.approx(depth, rel=0.01), L
        row = next(
            x for x in m["scan"] if x["L"] == L and x["set"] == "a" and x["filter"] == "phase"
        )
        if L >= 1000:  # the filter covers the decay: measured scatter = noise prediction
            assert row["sigma_gauss"] == pytest.approx(row["sigma_noise"], rel=0.2), L
    assert all("fwhm_kde" not in x and "R_gauss_lin" in x for x in m["scan"])  # scan_kde=False
    sig = {x["L"]: x["sigma_noise"] for x in m["scan"] if x["set"] == "a" and x["filter"] == "2d"}
    assert sig[2000] < sig[256]
    # arrivals of the longest filter agree with the production arrivals (same length)
    li = list(settings.scan_lengths).index(2000)
    arr = a["scan_arrival_cs"][li, fi] / 100.0 + int(a["scan_arrival_ref"])
    np.testing.assert_allclose(arr, a["arrival_a_phase"], atol=0.006)
    assert np.all(np.abs(a["arrival_a_phase"] - np.median(a["arrival_a_phase"])) < 2.0)
    # every production filter has an arrival; pre-trigger means of the raw I/Q are exact
    for k in ("a_phase", "a_dissipation", "a_2d", "b_Xqp", "b_Y", "b_2d"):
        assert np.all(np.isfinite(a[f"arrival_{k}"])), k
    w = m["pretrigger_window_samples"]
    assert w == [0, T_LONG // 2 - settings.pretrigger_guard]
    np.testing.assert_allclose(a["pretrig_I"], raw.real[:, : w[1]].mean(axis=1), rtol=1e-5)
    np.testing.assert_allclose(a["pretrig_Q"], raw.imag[:, : w[1]].mean(axis=1), rtol=1e-5)
    for c in ("phase", "dissipation", "Y", "X", "dn", "Xqp"):
        assert np.all(np.isfinite(a[f"pretrig_{c}"])), c
    # pre-trigger phase sits at the operating point: |mean| << pulse depth
    assert np.max(np.abs(a["pretrig_phase"])) < 0.02 * depth


@pytest.mark.integration
def test_explicit_template_rows(synthetic, reduced):
    """Template (and averages) from given records: here the 0.3-amplitude dark pulses."""
    from dataclasses import replace

    loop, src, settings, truth = synthetic
    rows = np.arange(5, N_DARK)  # absolute record numbers, all in the prologue
    st = replace(settings, template_rows=rows, n_boot=0, start=5, stop=N)
    p = reduce_pulse_file(src, loop, st)
    a, m = p.arrays, p.meta
    assert m["template_selection"] == "explicit template_rows"
    assert m["n_template"] == rows.size
    np.testing.assert_array_equal(a["record_index"][a["sel_template"]], rows)
    assert m["settings"]["template_rows"]["n"] == rows.size
    # the template is the mean of the small (dark) pulses, not of the main line
    scale = m["template_scale"]["a"]
    assert scale < 0.6 * truth["depth"]
    dark = a["record_index"] < N_DARK
    assert np.median(a["resp_a_phase"][dark]) == pytest.approx(scale, rel=0.02)
    # averages follow the template rows: their phase minimum is the template depth
    ch = [str(c) for c in a["avg_channels"]]
    assert a["avg_pp_mean"][ch.index("phase")].min() == pytest.approx(-scale, rel=0.01)
    assert m["photopeak"]["n"] == m["averages"]["n_photopeak"] <= rows.size
    # the phase response is nonlinear, so the large pulses differ in shape from this template
    main = a["record_index"] >= N_DARK
    ref = np.median(reduced.arrays["resp_a_phase"][N_DARK:])
    assert np.median(a["resp_a_phase"][main]) != pytest.approx(ref, rel=0.01)
    with pytest.raises(ValueError, match="template_rows"):
        reduce_pulse_file(src, loop, replace(st, template_rows=(0, 1, 2)))


def _dynamic_b(loop, f_tone, fs, zeta_op, x_ki_op, dynamic=True):
    """Module-level (picklable) set-(b) factory with ring-down-corrected channels."""
    return ExactCoordinates.from_loop(loop, f_tone, fs, zeta_op, x_ki_op, dynamic=True)


@pytest.mark.integration
def test_run_task_passes_transform_b(synthetic, tmp_path):
    """The pool driver forwards ``ReductionTask.transform_b`` to the engine."""
    from dataclasses import replace

    from mkidtools.pulses.driver import ReductionTask, run_task

    loop, src, settings, _ = synthetic
    stamp = "241021_000000"
    n = 200
    arr = np.zeros((1, n, T), dtype=[("I", "<f4"), ("Q", "<f4")])
    arr["I"][0], arr["Q"][0] = src.pulses[:n].real, src.pulses[:n].imag
    np.save(tmp_path / f"pulse_{stamp}.npy", arr)
    meta = {"parameters": {"n_pulses": n, "sample_rate": FS / 1e6, "source": 405.0}}
    meta["parameters"]["attenuation"] = 65.0
    np.savez(
        tmp_path / f"pulse_{stamp}.npz",
        freqs=np.array([F / 1e9]),
        pulses=np.array(f"D:\\x\\pulse_{stamp}.npy"),
        zero=np.zeros(1, dtype=[("I", "<f4"), ("Q", "<f4")]),
        metadata=meta,
    )
    noise = np.zeros((1, 1) + src.noise.shape, dtype=[("I", "<f4"), ("Q", "<f4")])
    noise["I"][0, 0], noise["Q"][0, 0] = src.noise.real, src.noise.imag
    np.savez(
        tmp_path / f"noise_{stamp}.npz", noise=noise, freqs=np.array([[F / 1e9]]), metadata=meta
    )
    st = replace(
        settings,
        filter_channels={"a": ("phase", "dissipation"), "b": ("Xqp_dyn", "Y_dyn")},
        scan_filters=(("a", "phase"), ("b", "2d")),
        scan_lengths=(500,),
        n_boot=0,
    )
    task = ReductionTask(
        key=stamp,
        pulse_path=str(tmp_path / f"pulse_{stamp}.npz"),
        noise_path=str(tmp_path / f"noise_{stamp}.npz"),
        loop=loop,
        settings=st,
        out_stem=str(tmp_path / "out" / stamp),
        transform_b=_dynamic_b,
    )
    res = run_task(task)
    assert res["ok"], res.get("error")
    with np.load(tmp_path / "out" / f"{stamp}.npz") as z:
        assert "resp_b_Xqp_dyn" in z.files and "arrival_b_2d" in z.files
