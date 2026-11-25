"""Unit tests for tolerant CSV filename parsing."""

from __future__ import annotations

import pytest

from mkidtools.io._filename import parse_csv_filename


@pytest.mark.unit
def test_strict_convention_is_unchanged():
    """The documented convention parses frequency, power and temperature."""
    meta = parse_csv_filename("DeviceA_5p12345GHz-65dBm_80mK.csv")

    assert meta["resonator_freq_hz"] == pytest.approx(5.12345e9)
    assert meta["power_vna_dbm"] == pytest.approx(-65.0)
    assert meta["temperature_k"] == pytest.approx(0.080)


@pytest.mark.unit
def test_reversed_order_without_frequency():
    """A feedline sweep name: temperature before power, no GHz field."""
    meta = parse_csv_filename("Ch5_verniers_30mK-65dBm.csv")

    assert meta["resonator_freq_hz"] is None
    assert meta["power_vna_dbm"] == pytest.approx(-65.0)
    assert meta["temperature_k"] == pytest.approx(0.030)


@pytest.mark.unit
def test_reversed_order_with_frequency():
    meta = parse_csv_filename("dev_4p4GHz_100mK_-70dBm.csv")

    assert meta["resonator_freq_hz"] == pytest.approx(4.4e9)
    assert meta["temperature_k"] == pytest.approx(0.100)
    assert meta["power_vna_dbm"] == pytest.approx(-70.0)


@pytest.mark.unit
def test_power_sign_is_normalised_to_negative():
    """MKID readout power is always negative however it is written."""
    assert parse_csv_filename("x_30mK_65dBm.csv")["power_vna_dbm"] == -65.0
    assert parse_csv_filename("x_30mK_-65dBm.csv")["power_vna_dbm"] == -65.0


@pytest.mark.unit
def test_fractional_temperature_and_power():
    meta = parse_csv_filename("x_7.003mK_-62.5dBm.csv")

    assert meta["temperature_k"] == pytest.approx(0.007003)
    assert meta["power_vna_dbm"] == pytest.approx(-62.5)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "missing"),
    [
        ("Ch5_verniers_30mK.csv", "power"),
        ("Ch5_verniers_-65dBm.csv", "temperature"),
        ("Ch5_verniers.csv", "temperature"),
    ],
)
def test_missing_required_fields_raise(name, missing):
    """Temperature and power stay mandatory; the error must say which is absent."""
    with pytest.raises(ValueError, match=missing):
        parse_csv_filename(name)
