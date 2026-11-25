"""Unit tests for loading a directory of single-power Keysight CSVs.

Covers ``load_csv``'s optional ``temperature``/``power_vna_dbm``/
``resonator_freq_nominal`` overrides, and the
``load_power_sweep_csv_directory`` loader built on top of them, for
filenames that carry only a power field (e.g. ``-35dBm.csv``, as exported
by the Keysight E5080B for a manual power sweep at a single, externally
tracked temperature).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mkidtools.io._csv import load_csv
from mkidtools.io._loader import load_power_sweep_csv_directory

pytestmark = pytest.mark.unit

# Matches the header layout of a Keysight E5080B export, with a placeholder serial
# number and date (header lines start with "!" and are not parsed).
_HEADER = (
    "!CSV A.01.01\n"
    "!Keysight Technologies,E5080B,MY00000000,A.17.35.14\n"
    "!Date: Monday, January 1, 2024 12:00:00\n"
    "!Source: Standard\n"
    "\n"
    "BEGIN CH1_DATA\n"
    "Freq(Hz),S21(REAL),S21(IMAG)\n"
)


def _write_keysight_csv(
    path: Path,
    freqs: np.ndarray,
    re_s21: np.ndarray,
    im_s21: np.ndarray,
) -> None:
    """Write a synthetic CSV in the exact Keysight E5080B format."""
    lines = [_HEADER.rstrip("\n")]
    for f, re_, im_ in zip(freqs, re_s21, im_s21, strict=True):
        lines.append(f"{f:.0f},{re_:.8f},{im_:.7f}")
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")


def _make_power_sweep_dir(
    tmp_path: Path,
    powers_dbm: list[float],
    n: int = 11,
    f0: float = 4.25e9,
    span: float = 1e6,
) -> np.ndarray:
    """Write one synthetic CSV per power in ``powers_dbm``; return the freq grid."""
    freqs = np.linspace(f0 - span / 2, f0 + span / 2, n)
    for p in powers_dbm:
        theta = np.linspace(0, 1, n)
        re_s21 = np.cos(theta) * (1 + p / 100)
        im_s21 = np.sin(theta) * (1 + p / 100)
        _write_keysight_csv(tmp_path / f"{p:g}dBm.csv", freqs, re_s21, im_s21)
    return freqs


class TestLoadCsvOverrides:
    """load_csv's explicit temperature/power/frequency overrides."""

    def test_power_only_filename_needs_explicit_temperature(self, tmp_path):
        freqs = np.linspace(4.0e9, 4.001e9, 11)
        path = tmp_path / "-40dBm.csv"
        _write_keysight_csv(path, freqs, np.ones(11), np.zeros(11))

        with pytest.raises(ValueError, match="temperature"):
            load_csv(path)

    def test_explicit_temperature_with_power_parsed_from_filename(self, tmp_path):
        freqs = np.linspace(4.0e9, 4.001e9, 11)
        path = tmp_path / "-40dBm.csv"
        _write_keysight_csv(path, freqs, np.ones(11), np.zeros(11))

        sweep = load_csv(path, temperature=0.100)
        assert sweep.temperature == pytest.approx(0.100)
        assert sweep.power_vna_dbm == pytest.approx(-40.0)
        assert sweep.resonator_freq_nominal is None
        np.testing.assert_array_equal(sweep.freqs, freqs)

    def test_explicit_args_override_filename(self, tmp_path):
        freqs = np.linspace(4.0e9, 4.001e9, 11)
        path = tmp_path / "-40dBm.csv"
        _write_keysight_csv(path, freqs, np.ones(11), np.zeros(11))

        sweep = load_csv(
            path,
            temperature=0.100,
            power_vna_dbm=-99.0,
            resonator_freq_nominal=1e9,
            input_attenuation_dB=30.0,
        )
        assert sweep.temperature == pytest.approx(0.100)
        assert sweep.power_vna_dbm == pytest.approx(-99.0)
        assert sweep.resonator_freq_nominal == pytest.approx(1e9)
        assert sweep.input_attenuation_dB == pytest.approx(30.0)
        assert sweep.power_at_device_dbm == pytest.approx(-99.0 - 30.0)

    def test_full_filename_parsing_still_works_with_no_overrides(self, tmp_path):
        """Filenames with frequency, power and temperature fields need no overrides."""
        freqs = np.linspace(4.0e9, 4.001e9, 11)
        path = tmp_path / "DeviceA_5p12345GHz-65dBm_80mK.csv"
        _write_keysight_csv(path, freqs, np.ones(11), np.zeros(11))

        sweep = load_csv(path)
        assert sweep.temperature == pytest.approx(0.080)
        assert sweep.power_vna_dbm == pytest.approx(-65.0)
        assert sweep.resonator_freq_nominal == pytest.approx(5.12345e9)
        assert sweep.input_attenuation_dB == pytest.approx(0.0)


class TestLoadPowerSweepCsvDirectory:
    def test_powers_order_and_arrays(self, tmp_path):
        powers = [-80, -60, -35, -45]
        freqs = _make_power_sweep_dir(tmp_path, powers)

        mps = load_power_sweep_csv_directory(
            tmp_path, temperature=0.020, input_attenuation_dB=60.0
        )

        expected_sorted = sorted(float(p) for p in powers)
        assert mps.vna_powers == expected_sorted
        assert list(mps.s21_by_power.keys()) == expected_sorted
        np.testing.assert_array_equal(mps.freqs, freqs)
        assert mps.temperature == pytest.approx(0.020)
        assert mps.input_attenuation_dB == pytest.approx(60.0)
        assert mps.powers_at_device_dbm == pytest.approx(
            [p - 60.0 for p in expected_sorted]
        )
        for p in powers:
            assert len(mps.s21_by_power[float(p)]) == len(freqs)

    def test_resonator_freq_nominal_is_attached(self, tmp_path):
        _make_power_sweep_dir(tmp_path, [-40, -50])

        mps = load_power_sweep_csv_directory(
            tmp_path,
            temperature=0.020,
            input_attenuation_dB=0.0,
            resonator_freq_nominal=4.25e9,
        )
        assert mps.resonator_freq_nominal == pytest.approx(4.25e9)

    def test_mismatched_grid_raises(self, tmp_path):
        freqs1 = np.linspace(4.0e9, 4.001e9, 11)
        freqs2 = np.linspace(4.0e9, 4.002e9, 11)  # different grid
        _write_keysight_csv(tmp_path / "-40dBm.csv", freqs1, np.ones(11), np.zeros(11))
        _write_keysight_csv(tmp_path / "-50dBm.csv", freqs2, np.ones(11), np.zeros(11))

        with pytest.raises(ValueError, match="[Gg]rid"):
            load_power_sweep_csv_directory(
                tmp_path, temperature=0.020, input_attenuation_dB=0.0
            )

    def test_duplicate_power_raises(self, tmp_path):
        freqs = np.linspace(4.0e9, 4.001e9, 11)
        _write_keysight_csv(tmp_path / "a_-40dBm.csv", freqs, np.ones(11), np.zeros(11))
        _write_keysight_csv(tmp_path / "b_-40dBm.csv", freqs, np.ones(11), np.zeros(11))

        with pytest.raises(ValueError, match="[Dd]uplicate"):
            load_power_sweep_csv_directory(
                tmp_path, temperature=0.020, input_attenuation_dB=0.0
            )

    def test_no_matching_files_raises(self, tmp_path):
        with pytest.raises(ValueError):
            load_power_sweep_csv_directory(
                tmp_path, temperature=0.020, input_attenuation_dB=0.0
            )
