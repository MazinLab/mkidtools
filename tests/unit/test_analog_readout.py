"""Unit tests for the analog-readout (mkidcalculator-format) readers and manifest."""

from pathlib import Path

import numpy as np
import pytest

yaml = pytest.importorskip("yaml")

from mkidtools.io.analog_readout import (  # noqa: E402
    HC_EV_NM,
    AnalogPulseFile,
    build_manifest,
    read_noise,
    read_pulse_config,
    read_reference_fit,
    read_sweep,
    read_sweep_config,
    wavelength_to_energy_ev,
)

IQ16 = np.dtype([("I", "<f2"), ("Q", "<f2")])
IQ32 = np.dtype([("I", "<f4"), ("Q", "<f4")])
WIN_DIR = "D:\\data\\20250101\\dataset1"
#: Resonator labels for the synthetic sweeps (f0 = 4.5 GHz).
RESONATORS = {"A": 4.5e9, "B": 5.1e9}


def _meta(params: dict, name: str) -> np.ndarray:
    nan = (np.nan, np.nan)
    thermo = {"thermometer": {"channel": np.nan, "temperature": nan, "resistance": nan}}
    meta = {"parameters": params, "20250101_000000": thermo, "file_name": name}
    return np.array(meta, dtype=object)


def write_sweep(ds: Path, stamp: str, x: int, *, f0=4.5, atten=52.0, temp=10.0, seed=0):
    rng = np.random.default_rng(seed)
    n, m = 40, 5
    freqs = np.linspace(f0 - 5e-4, f0 + 5e-4, n)[None, :]
    z = (rng.standard_normal((1, n)) + 1j * rng.standard_normal((1, n))).astype(np.complex64)
    z_off = (-0.009 - 0.0045j + 1e-5 * rng.standard_normal((1, m))).astype(np.complex64)
    f_off = np.linspace(freqs[0, 0], freqs[0, -1], m)[None, :]
    name = f"sweep_0_0_0_{x}_0_{stamp}.npz"
    params = {"attenuation": atten, "temperature": temp, "frequency": f0, "sample_rate": 0.8}
    np.savez(
        ds / name,
        freqs=freqs,
        z=z,
        z_offset=z_off,
        f_offset=f_off,
        calibration=np.array(None, dtype=object),
        noise_bias=np.array([f0, -0.01, 0.009]),
        metadata=_meta(params, name),
    )
    return ds / name, params


def write_sweep_config(ds: Path, stamp: str, entries: dict):
    cfg = {"parameters": entries, "sweep": {"n_atten": len(entries)}}
    with open(ds / f"config_sweep_{stamp}.yaml", "w") as fh:
        yaml.safe_dump(cfg, fh)


def write_noise(ds: Path, name: str, f0=4.5, n_traces=2, n_samples=16, seed=1):
    rng = np.random.default_rng(seed)
    noise = np.zeros((1, 1, n_traces, n_samples), dtype=IQ16)
    noise["I"] = rng.standard_normal(noise.shape)
    noise["Q"] = rng.standard_normal(noise.shape)
    psd = np.zeros((1, 1, 5), dtype=IQ32)
    psd["I"], psd["Q"] = 1.0, 2.0
    params = {"sample_rate": 0.8, "frequency": f0, "attenuation": 52.0}
    np.savez(
        ds / name,
        noise=noise,
        freqs=np.array([[f0]]),
        f_psd=np.linspace(0, 4e5, 5)[None, :],
        psd=psd,
        metadata=_meta(params, name),
    )
    return noise


def write_pulse(
    ds: Path, stamp: str, *, n_stored: int, n_config: int, source=620.0, sweep_file="", seed=2
):
    rng = np.random.default_rng(seed)
    arr = np.zeros((1, n_stored, 8), dtype=IQ16)
    arr["I"] = rng.standard_normal(arr.shape)
    arr["Q"] = rng.standard_normal(arr.shape)
    np.save(ds / f"pulse_{stamp}.npy", arr)
    params = {
        "attenuation": 52.0,
        "frequency": 4.4999,
        "n_pulses": n_config,
        "n_trace": 8,
        "sample_rate": 0.8,
        "source": source,
        "sweep_file": f"{WIN_DIR}\\{sweep_file}",
    }
    zero = np.array([(-0.00899, -0.00451)], dtype=IQ32)
    np.savez(
        ds / f"pulse_{stamp}.npz",
        freqs=np.array([4.4999]),
        pulses=np.array(f"{WIN_DIR}\\pulse_{stamp}.npy"),
        zero=zero,
        metadata=_meta(params, f"pulse_{stamp}.npz"),
    )
    with open(ds / f"config_pulse_{stamp}.yaml", "w") as fh:
        yaml.safe_dump({"parameters": params}, fh)
    return arr


def write_fit(ds: Path, name: str, sweep_file: str):
    raw = {
        "guess": {"f0_1": 4.5, "beta_1": 3.14},
        "parameters": {
            "f0": [1.0, float("nan"), float("nan"), float("nan")],
            "gamma": [0.0, float("nan"), float("nan"), float("nan")],
            "sweep_file": f"{WIN_DIR}\\{sweep_file}",
        },
        "result": {
            "f0_1": [4.5, 5e-8],
            "qi_1": [1e5, 1e3],
            "fm_1": [4.50005, 0.0],
            "alpha_1": [1.5, 4e-4],
        },
    }
    with open(ds / name, "w") as fh:
        yaml.safe_dump(raw, fh)


@pytest.mark.unit
class TestReaders:
    def test_read_sweep_raw_and_units(self, tmp_path):
        path, params = write_sweep(tmp_path, "250101_160000", 1, atten=57.0, temp=40.0)
        sw = read_sweep(path)
        with np.load(path, allow_pickle=True) as d:
            z64 = d["z"][0]
            zo = d["z_offset"][0]
            f = d["freqs"][0]
        assert sw.z.dtype == np.complex128 and np.array_equal(sw.z, z64.astype(np.complex128))
        assert np.allclose(sw.freqs, f * 1e9, rtol=1e-15)
        assert sw.iq_offset == complex(np.mean(zo))  # mkidcalculator's gamma + i delta
        assert sw.imbalance_calibration is None
        assert sw.attenuation_dB == 57.0 and sw.setpoint_mK == 40.0
        assert sw.sweep_index == 1 and sw.stamp == "250101_160000"
        assert np.isclose(sw.noise_bias_frequency, 4.5e9)
        sd = sw.to_sweep_data()
        assert sd.temperature == pytest.approx(0.040) and sd.power_vna_dbm == -57.0
        assert np.array_equal(sd.s21, sw.z)

    def test_read_noise(self, tmp_path):
        raw = write_noise(tmp_path, "noise_250101_160100.npz")
        nz = read_noise(tmp_path / "noise_250101_160100.npz")
        assert nz.shape == (1, 1, 2, 16) and nz.n_traces == 2 and nz.n_samples == 16
        assert nz.f_bias == pytest.approx(4.5e9) and nz.sample_rate == pytest.approx(8e5)
        expected = raw["I"][0, 0].astype(float) + 1j * raw["Q"][0, 0].astype(float)
        assert np.array_equal(nz.z, expected)
        assert np.all(nz.psd_q == 2.0)
        lazy = read_noise(tmp_path / "noise_250101_160100.npz", load_traces=False)
        assert lazy.z is None and lazy.shape == nz.shape

    def test_configs(self, tmp_path):
        write_sweep_config(
            tmp_path,
            "250101_160000",
            {
                "sweep_0_0_0_0_0_250101_160000.npz": {"attenuation": 52.0, "temperature": 120.0},
                "sweep_0_0_0_1_0_250101_160000.npz": {"attenuation": 57.0, "temperature": 120.0},
            },
        )
        cfg = read_sweep_config(tmp_path / "config_sweep_250101_160000.yaml")
        assert cfg.stamp == "250101_160000" and len(cfg.entries) == 2
        assert cfg.setpoint_mK() == 120.0
        assert cfg.setpoint_mK({"250101_160000": 130.0}) == 130.0
        write_pulse(tmp_path, "250101_170000", n_stored=3, n_config=5, sweep_file="s.npz")
        pc = read_pulse_config(tmp_path / "config_pulse_250101_170000.yaml")
        assert pc.n_pulses == 5 and pc.source_nm == 620.0 and pc.sweep_file == "s.npz"
        assert pc.tone == pytest.approx(4.4999e9) and pc.sample_rate == pytest.approx(8e5)

    def test_reference_fit(self, tmp_path):
        write_fit(tmp_path, "fit_0_0_0_0_1_0_250101_160000.yaml", "sweep_0_0_0_1_0_x.npz")
        ref = read_reference_fit(tmp_path / "fit_0_0_0_0_1_0_250101_160000.yaml")
        assert ref.result["f0"] == (4.5, 5e-8)
        assert ref.guess["beta"] == 3.14
        assert ref.vary == {"f0": True, "gamma": False}
        assert ref.sweep_file == "sweep_0_0_0_1_0_x.npz"
        pp = ref.package_params()
        assert pp["f_r"] == pytest.approx(4.5e9) and pp["f_m"] == pytest.approx(4.50005e9)
        assert pp["Q_i"] == 1e5 and pp["alpha"] == 1.5

    def test_energy(self):
        assert wavelength_to_energy_ev(HC_EV_NM) == pytest.approx(1.0)
        assert wavelength_to_energy_ev(620.0) == pytest.approx(1.99975, rel=1e-5)


@pytest.mark.unit
class TestPulseFile:
    def test_header_resolution_and_chunks(self, tmp_path):
        arr = write_pulse(tmp_path, "250101_170000", n_stored=7, n_config=7)
        pf = AnalogPulseFile(tmp_path / "pulse_250101_170000.npz")
        assert pf.npy_path == tmp_path / "pulse_250101_170000.npy"  # Windows path → basename
        assert pf.shape == (1, 7, 8) and pf.n_pulses == 7 and pf.n_samples == 8
        assert pf.dtype == IQ16
        assert pf.f_bias == pytest.approx(4.4999e9)
        assert pf.zero == pytest.approx(complex(np.float32(-0.00899), np.float32(-0.00451)))
        assert pf.energy_eV == pytest.approx(HC_EV_NM / 620.0)
        assert not pf.truncated
        expected = arr["I"][0].astype(float) + 1j * arr["Q"][0].astype(float)
        with pf:
            blocks = list(pf.iter_chunks(chunk=3))
            assert [b.shape for b in blocks] == [(3, 8), (3, 8), (1, 8)]
            assert all(b.dtype == np.complex128 for b in blocks)
            assert np.array_equal(np.concatenate(blocks), expected)
            part = list(pf.iter_chunks(chunk=10, start=2, stop=5))
            assert len(part) == 1 and np.array_equal(part[0], expected[2:5])
            assert np.array_equal(pf.read(1, 3), expected[1:3])
            assert pf.read(5, 5).shape == (0, 8)
            assert isinstance(pf.open(), np.memmap)

    def test_truncated(self, tmp_path):
        write_pulse(tmp_path, "250101_170000", n_stored=4, n_config=10)
        pf = AnalogPulseFile(tmp_path / "pulse_250101_170000.npz")
        assert pf.truncated and pf.n_pulses == 4 and pf.n_pulses_config == 10

    def test_missing_npy(self, tmp_path):
        write_pulse(tmp_path, "250101_170000", n_stored=2, n_config=2)
        (tmp_path / "pulse_250101_170000.npy").unlink()
        with pytest.raises(FileNotFoundError):
            AnalogPulseFile(tmp_path / "pulse_250101_170000.npz")


def _make_dataset(root: Path) -> Path:
    """Two sweep blocks, three pulse runs (one truncated), one aborted block."""
    ds = root / "mono"
    ds.mkdir()
    s1 = "250101_160000"  # base-temperature sweep used by the pulses
    s2 = "250101_160500"  # second block at "120 mK" (to be corrected)
    bad = "250101_161000"  # aborted block
    for stamp, temp in [(s1, 10.0), (s2, 120.0), (bad, 80.0)]:
        entries = {}
        for x, att in enumerate([52.0, 57.0] if stamp == s2 else [52.0]):
            _, params = write_sweep(root / "mono", stamp, x, atten=att, temp=temp, seed=x)
            entries[f"sweep_0_0_0_{x}_0_{stamp}.npz"] = params
            write_noise(ds, f"noise_0_0_0_{x}_0_{stamp}.npz")
        write_sweep_config(ds, stamp, entries)
    write_fit(ds, f"fit_0_0_0_0_0_0_{s1}.yaml", f"sweep_0_0_0_0_0_{s1}.npz")
    for k in range(3):  # repeated attempts on s2 X=1: not a reference
        write_fit(ds, f"fit_{k}_0_0_0_1_0_{s2}.yaml", f"sweep_0_0_0_1_0_{s2}.npz")
    sweep_file = f"sweep_0_0_0_0_0_{s1}.npz"
    # pulse runs taken in decreasing-energy order; noise files named by stamp
    for stamp, nm, n_stored, n_cfg in [
        ("250101_170000", 1070.0, 5, 5),
        ("250101_171000", 620.0, 2, 5),  # truncated
        ("250101_172000", 405.0, 3, 3),  # configured short: valid
    ]:
        write_pulse(ds, stamp, n_stored=n_stored, n_config=n_cfg, source=nm, sweep_file=sweep_file)
        write_noise(ds, f"noise_{stamp}.npz")
    return ds


@pytest.mark.unit
class TestManifest:
    def test_pairing_exclusion_and_corrections(self, tmp_path):
        _make_dataset(tmp_path)
        rows = build_manifest(
            tmp_path,
            resonators=RESONATORS,
            temperature_overrides_mK={"250101_160500": 130.0},
            drop_blocks=("250101_161000",),
            notes={("250101_160500", 0): "hard sweep"},
            as_dataframe=False,
        )
        pulses = [r for r in rows if r["kind"] == "pulse"]
        sweeps = [r for r in rows if r["kind"] == "sweep"]
        assert len(pulses) == 3 and len(sweeps) == 3  # aborted block dropped
        assert all("250101_161000" not in r["sweep_path"] for r in sweeps)
        for r in pulses:  # noise paired by timestamp, not list position
            assert Path(r["noise_path"]).name == f"noise_{r['stamp']}.npz"
            assert Path(r["sweep_path"]).name == "sweep_0_0_0_0_0_250101_160000.npz"
            assert r["T_setpoint_mK"] == 10.0 and r["resonator"] == "A"
            assert r["sweep_is_latest"] is False  # a later sweep block exists
        by_stamp = {r["stamp"]: r for r in pulses}
        trunc = by_stamp["250101_171000"]
        assert trunc["truncated"] and trunc["exclude"] and "truncated" in trunc["exclude_reason"]
        assert trunc["n_pulses_actual"] == 2 and trunc["n_pulses_config"] == 5
        short = by_stamp["250101_172000"]
        assert not short["truncated"] and not short["exclude"]
        assert by_stamp["250101_170000"]["energy_eV"] == pytest.approx(HC_EV_NM / 1070.0)
        s2 = {r["sweep_index"]: r for r in sweeps if r["stamp"] == "250101_160500"}
        assert s2[0]["T_setpoint_mK"] == 130.0 and s2[0]["T_logged_mK"] == 120.0
        assert s2[0]["note"].startswith("hard sweep") and "corrected" in s2[0]["note"]
        assert s2[1]["reference_fit"] == "" and "repeated" in s2[1]["note"]
        assert s2[1]["attenuation_dB"] == 57.0
        base = [r for r in sweeps if r["stamp"] == "250101_160000"][0]
        assert Path(base["reference_fit"]).name == "fit_0_0_0_0_0_0_250101_160000.yaml"
        assert Path(base["noise_path"]).name == "noise_0_0_0_0_0_250101_160000.npz"
        assert base["iq_offset_re"] == pytest.approx(-0.009, abs=1e-4)

    def test_dataframe(self, tmp_path):
        pytest.importorskip("pandas")
        _make_dataset(tmp_path)
        df = build_manifest(tmp_path, resonators=RESONATORS)
        assert {"exclude", "exclude_reason", "note", "T_setpoint_mK"} <= set(df.columns)
        assert len(df) == 7  # nothing dropped without drop_blocks
        assert df["exclude"].sum() == 1

    def test_resonators_required(self, tmp_path):
        _make_dataset(tmp_path)
        with pytest.raises(ValueError, match="resonators"):
            build_manifest(tmp_path, as_dataframe=False)


def _make_split_dataset(root: Path) -> None:
    """Pulses in ``opt/`` whose sweep_file names a sweep stored in the sibling ``ps/``."""
    opt, ps = root / "opt", root / "ps"
    opt.mkdir()
    ps.mkdir()
    s = "250102_140500"
    bad = "250102_140000"  # aborted block with the same sweep file pattern
    entries = {}
    for x, att in enumerate([60.0, 61.0]):
        _, params = write_sweep(ps, s, x, f0=5.1, atten=att, temp=10.0, seed=x)
        entries[f"sweep_0_0_0_{x}_0_{s}.npz"] = params
        write_noise(ps, f"noise_0_0_0_{x}_0_{s}.npz", f0=5.1)
    write_sweep_config(ps, s, entries)
    _, p_bad = write_sweep(ps, bad, 0, f0=5.1, atten=60.0, temp=10.0)
    write_sweep_config(ps, bad, {f"sweep_0_0_0_0_0_{bad}.npz": p_bad})
    for stamp, nm in [("250102_141000", 405.0), ("250102_142000", 650.0)]:
        write_pulse(
            opt, stamp, n_stored=3, n_config=3, source=nm, sweep_file=f"sweep_0_0_0_1_0_{s}.npz"
        )
        write_noise(opt, f"noise_{stamp}.npz")


@pytest.mark.unit
class TestManifestSweepDirs:
    def test_default_does_not_search_siblings(self, tmp_path):
        _make_split_dataset(tmp_path)
        rows = build_manifest(tmp_path, resonators={"C": 5.1e9}, as_dataframe=False)
        pulses = [r for r in rows if r["kind"] == "pulse"]
        assert len(pulses) == 2
        assert all(r["exclude"] and "missing or dropped" in r["exclude_reason"] for r in pulses)

    def test_sibling_folder_lookup(self, tmp_path):
        _make_split_dataset(tmp_path)
        rows = build_manifest(
            tmp_path,
            resonators={"C": 5.1e9},
            drop_blocks=("250102_140000",),
            sweep_dirs=("ps",),
            as_dataframe=False,
        )
        pulses = [r for r in rows if r["kind"] == "pulse"]
        sweeps = [r for r in rows if r["kind"] == "sweep"]
        assert len(sweeps) == 2  # no duplicate rows for a searched data set; aborted block dropped
        assert all(r["resonator"] == "C" and r["dataset"] == "ps" for r in sweeps)
        for r in pulses:
            assert not r["exclude"], r["exclude_reason"]
            assert r["dataset"] == "opt"
            assert Path(r["sweep_path"]).parent.name == "ps"
            assert Path(r["sweep_path"]).name == "sweep_0_0_0_1_0_250102_140500.npz"
            assert r["sweep_index"] == 1 and r["sweep_stamp"] == "250102_140500"
            assert r["T_setpoint_mK"] == 10.0  # set point of the paired sweep's block
            assert Path(r["noise_path"]).name == f"noise_{r['stamp']}.npz"
            assert r["sweep_is_latest"] is True  # the last sweep before the run, across folders

    def test_folder_outside_root_is_lookup_only(self, tmp_path):
        data = tmp_path / "data"
        data.mkdir()
        _make_split_dataset(data)
        ext = tmp_path / "elsewhere"
        (data / "ps").rename(ext)
        rows = build_manifest(
            data,
            resonators={"C": 5.1e9},
            drop_blocks=("250102_140000",),
            sweep_dirs=(ext,),
            as_dataframe=False,
        )
        assert [r["kind"] for r in rows] == ["pulse", "pulse"]  # external sweeps get no rows
        assert all(not r["exclude"] and Path(r["sweep_path"]).parent == ext.resolve() for r in rows)
        with pytest.raises(FileNotFoundError):
            build_manifest(data, resonators={"C": 5.1e9}, sweep_dirs=("nope",), as_dataframe=False)
