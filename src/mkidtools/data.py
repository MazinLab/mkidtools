"""Core data containers for S21 sweep data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass
class SweepData:
    """A single S21 frequency sweep at a fixed temperature and readout power.

    Parameters
    ----------
    freqs : ndarray
        Probe frequencies [Hz], shape (N,).
    s21 : ndarray
        Complex S21 transmission, shape (N,).
    temperature : float
        Physical temperature of the device [K].
    power_vna_dbm : float
        Readout power as reported by the VNA [dBm].  This is the
        instrument setting, not the power actually arriving at the device.
        Subtract :attr:`input_attenuation_dB` to get the power at the
        device input; see :attr:`power_at_device_dbm`.
    input_attenuation_dB : float, optional
        Total attenuation between the VNA output and the device input
        [dB], including all cryogenic attenuators and cable loss.
        Default 0.0 (no correction applied).
    resonator_freq_nominal : float, optional
        Approximate resonant frequency used to identify the resonator [Hz].
        Parsed from the source filename when available.
    source_file : str, optional
        Path to the file this sweep was loaded from, for traceability.
    """

    freqs: NDArray[np.float64]
    s21: NDArray[np.complex128]
    temperature: float
    power_vna_dbm: float
    input_attenuation_dB: float = 0.0
    resonator_freq_nominal: float | None = None
    source_file: str | None = None

    def __post_init__(self) -> None:
        self.freqs = np.asarray(self.freqs, dtype=np.float64)
        self.s21 = np.asarray(self.s21, dtype=np.complex128)
        if self.freqs.shape != self.s21.shape:
            raise ValueError(
                f"freqs and s21 must have the same shape, "
                f"got {self.freqs.shape} and {self.s21.shape}"
            )

    @property
    def power_at_device_dbm(self) -> float:
        """Power at the device input [dBm] = VNA power − input attenuation."""
        return self.power_vna_dbm - self.input_attenuation_dB


@dataclass
class MultiPowerSweep:
    """S21 sweeps at multiple readout powers at a fixed temperature.

    This is the natural representation of a single NPZ file, which stores
    one frequency array and S21 data for several power levels.

    Parameters
    ----------
    freqs : ndarray
        Probe frequencies [Hz], shape (N,). Shared across all power levels.
    s21_by_power : dict
        Mapping from VNA-reported readout power [dBm] to complex S21
        array, shape (N,).  Keys are VNA settings (the file-encoded
        powers); use :meth:`powers_at_device_dbm` for the corrected
        values.
    temperature : float
        Physical temperature of the device [K].
    input_attenuation_dB : float, optional
        Total VNA-to-device attenuation [dB].  Default 0.0.
    resonator_freq_nominal : float, optional
        Approximate resonant frequency used to identify the resonator [Hz].
    source_file : str, optional
        Path to the file this sweep was loaded from, for traceability.
    """

    freqs: NDArray[np.float64]
    s21_by_power: dict[float, NDArray[np.complex128]]
    temperature: float
    input_attenuation_dB: float = 0.0
    resonator_freq_nominal: float | None = None
    source_file: str | None = None

    def __post_init__(self) -> None:
        self.freqs = np.asarray(self.freqs, dtype=np.float64)
        self.s21_by_power = {
            float(p): np.asarray(s21, dtype=np.complex128)
            for p, s21 in self.s21_by_power.items()
        }

    @property
    def vna_powers(self) -> list[float]:
        """Sorted list of VNA-reported readout powers [dBm]."""
        return sorted(self.s21_by_power)

    @property
    def powers_at_device_dbm(self) -> list[float]:
        """Sorted list of device-input powers [dBm] (VNA − attenuation)."""
        return [p - self.input_attenuation_dB for p in self.vna_powers]

    def at_power(self, power_vna_dbm: float) -> SweepData:
        """Extract a single-power SweepData for the given VNA power.

        Parameters
        ----------
        power_vna_dbm : float
            VNA-reported readout power to select [dBm]. Must exactly match
            a key in ``s21_by_power`` (i.e. one of :attr:`vna_powers`).

        Returns
        -------
        SweepData
        """
        if power_vna_dbm not in self.s21_by_power:
            raise KeyError(
                f"Power {power_vna_dbm} dBm not in this sweep. "
                f"Available VNA powers: {self.vna_powers}"
            )
        return SweepData(
            freqs=self.freqs.copy(),
            s21=self.s21_by_power[power_vna_dbm].copy(),
            temperature=self.temperature,
            power_vna_dbm=power_vna_dbm,
            input_attenuation_dB=self.input_attenuation_dB,
            resonator_freq_nominal=self.resonator_freq_nominal,
            source_file=self.source_file,
        )
