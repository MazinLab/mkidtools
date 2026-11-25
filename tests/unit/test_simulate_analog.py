"""Tests of :func:`mkidtools.simulate.write_analog_run` through the full analog-readout chain.

A synthetic run is written once per module; the tests read it back with the analog-readout
readers, fit its sweep, reduce its pulse runs and check that the truth is recovered.
"""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("yaml")
pytest.importorskip("pandas")

from mkidtools.fitting import fit_s21  # noqa: E402
from mkidtools.io.analog_readout import (  # noqa: E402
    AnalogPulseFile,
    build_manifest,
    read_noise,
    read_sweep,
    wavelength_to_energy_ev,
)
from mkidtools.pulses import (  # noqa: E402
    AnalogPulseSource,
    LoopParams,
    ReductionSettings,
    make_calibration,
    reduce_pulse_file,
)
from mkidtools.pulses.calibration import kde_fwhm_fast  # noqa: E402
from mkidtools.simulate import write_analog_run  # noqa: E402

N_PULSES = 400


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("analog")
    truth = write_analog_run(root, n_pulses=N_PULSES, n_noise_samples=20000, seed=1)
    return root, truth


@pytest.fixture(scope="module")
def fit(run):
    _, truth = run
    sw = read_sweep(truth["sweep_path"])
    return fit_s21(
        sw.to_sweep_data(),
        mixer=True,
        nonlinear=True,
        quadratic_gain=True,
        iq_offset=sw.iq_offset,
    )


@pytest.mark.unit
def test_files_match_the_readers(run):
    root, truth = run
    man = build_manifest(root, resonators={"A": 4.5e9})
    pulses = man[man.kind == "pulse"].sort_values("stamp")
    assert len(pulses) == 3 and (man.kind == "sweep").sum() == 1
    assert not man.exclude.any(), man.exclude_reason.tolist()
    assert np.allclose(pulses.wavelength_nm, [400.0, 550.0, 800.0])
    assert np.allclose(pulses.energy_eV, wavelength_to_energy_ev(pulses.wavelength_nm))
    assert (pulses.n_pulses_actual == N_PULSES).all()
    assert (pulses.n_pulses_config == N_PULSES).all()
    assert (pulses.resonator == "A").all() and pulses.sweep_is_latest.all()
    assert [p.name for p in truth["pulse_paths"]] == [Path(p).name for p in pulses.pulse_path]

    pf = AnalogPulseFile(truth["pulse_paths"][0])
    assert pf.shape == (1, N_PULSES, 4000) and pf.dtype == np.dtype([("I", "<f2"), ("Q", "<f2")])
    assert pf.f_bias == pytest.approx(truth["f_tone"]) and pf.sample_rate == pytest.approx(8e5)
    nz = read_noise(truth["noise_paths"][0])
    assert nz.n_samples >= 1000 and nz.f_bias == pytest.approx(truth["f_tone"])
    sw = read_sweep(truth["sweep_path"])
    assert sw.iq_offset == pytest.approx(truth["gamma"] + 1j * truth["delta"], abs=1e-5)
    assert sw.noise_bias_frequency == pytest.approx(truth["f_tone"])


@pytest.mark.unit
def test_seeded(tmp_path):
    kw = dict(n_pulses=10, n_noise_samples=1000, wavelengths_nm=(500.0,), seed=3)
    t1 = write_analog_run(tmp_path / "a", **kw)
    t2 = write_analog_run(tmp_path / "b", **kw)
    r1 = AnalogPulseFile(t1["pulse_paths"][0]).read()
    r2 = AnalogPulseFile(t2["pulse_paths"][0]).read()
    assert np.array_equal(r1, r2)


@pytest.mark.unit
def test_sweep_fit_recovers_resonator(run, fit):
    _, truth = run
    assert fit.f_r == pytest.approx(truth["f_r"], rel=1e-6)
    assert fit.Q_i == pytest.approx(truth["Q_i"], rel=0.05)
    assert fit.Q_c == pytest.approx(truth["Q_c"], rel=0.03)
    p = fit.params
    assert p["alpha"].value == pytest.approx(truth["alpha"], rel=0.02)
    assert p["beta"].value == pytest.approx(truth["beta"], abs=0.02)
    assert p["a"].value == pytest.approx(truth["a"], abs=0.05)


@pytest.mark.integration
def test_pulse_reduction_and_energy_resolution(run, fit):
    root, truth = run
    loop = LoopParams.from_package(fit.params)
    man = build_manifest(root, resonators={"A": 4.5e9})
    rows = man[man.kind == "pulse"].sort_values("stamp")
    settings = ReductionSettings(scan_lengths=(256, 384, 512), scan_kde=False, n_boot=0)
    responses, medians = [], []
    for k, row in enumerate(rows.itertuples()):
        src = AnalogPulseSource(row.pulse_path, row.noise_path)
        prod = reduce_pulse_file(src, loop, settings, energy_eV=row.energy_eV)
        a = prod.arrays
        keep = a["mask_final"] & ~a["is_prologue"]
        bad = np.zeros(keep.size, dtype=bool)
        bad[truth["bad_records"][k]] = True
        assert not keep[bad].any()  # every record with a second photon is cut
        assert keep[~bad].mean() > 0.97  # and almost no clean one
        r = a["resp_a_phase"][keep].astype(float)
        responses.append(r)
        medians.append(np.median(r))
    # the optimal-filter response estimates the analytic phase depth of the pulse
    assert np.allclose(medians, truth["phase_depth_rad"], rtol=0.03)
    energies = np.asarray(rows.energy_eV)
    cal = make_calibration("quad", medians, energies)
    for r, e in zip(responses, energies, strict=True):
        en = cal(r)
        assert np.median(en) == pytest.approx(e, rel=0.03)
        R = e / kde_fwhm_fast(en)["fwhm"]
        assert 5.0 < R < 200.0
