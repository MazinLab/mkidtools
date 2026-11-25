"""Pulse and noise record sources for the streaming reduction engine.

The engine reads pulse records in blocks through :class:`PulseSource`.  Two
implementations are provided:

- :class:`AnalogPulseSource` reads an analog-readout run (``pulse_<stamp>.npz`` + ``.npy``
  and the timestamp-paired ``noise_<stamp>.npz``).  Each block is read through its own
  short-lived ``numpy.memmap`` of exactly that block, which is dropped before the next
  block, so the mapped pages of a large (hundreds of MB) ``.npy`` never accumulate in the
  process's resident set (a single long-lived map of the whole file would count every page
  touched towards RSS on macOS).
- :class:`ArrayPulseSource` wraps in-memory arrays (tests, synthetic data).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from mkidtools.io.analog_readout import AnalogPulseFile

__all__ = ["PulseSource", "AnalogPulseSource", "ArrayPulseSource"]


@runtime_checkable
class PulseSource(Protocol):
    """Interface of a pulse-run source.

    Attributes
    ----------
    n_pulses, n_samples : int
        Stored records and samples per record.
    f_bias : float
        Readout tone [Hz] of the pulse records.
    f_bias_noise : float
        Readout tone [Hz] of the noise record.
    sample_rate : float
        Sampling rate [Hz].
    """

    n_pulses: int
    n_samples: int
    f_bias: float
    f_bias_noise: float
    sample_rate: float

    def iter_chunks(
        self, chunk: int, start: int = 0, stop: int | None = None
    ) -> Iterator[tuple[int, NDArray[np.complex128]]]:
        """Yield (first index, raw I + iQ block of shape (n, n_samples), complex128)."""
        ...

    def noise_rows(self) -> Iterator[NDArray[np.complex128]]:
        """Yield the raw noise record rows (complex128, 1-D) one at a time."""
        ...

    def describe(self) -> dict:
        """JSON-serialisable provenance."""
        ...


class AnalogPulseSource:
    """Analog-readout pulse run with its timestamp-paired noise record.

    Parameters
    ----------
    pulse_path : str or Path
        ``pulse_<stamp>.npz``.
    noise_path : str or Path
        ``noise_<stamp>.npz`` (the same stamp; the manifest pairs them).
    channel : int, optional
        Readout channel.  Default 0.
    noise_index : int, optional
        Noise index (0 = on-resonance tone).  Default 0.
    """

    def __init__(
        self,
        pulse_path: str | Path,
        noise_path: str | Path,
        channel: int = 0,
        noise_index: int = 0,
    ) -> None:
        self.pf = AnalogPulseFile(pulse_path, channel=channel)
        self.noise_path = Path(noise_path)
        self.channel = int(channel)
        self.noise_index = int(noise_index)
        self.n_pulses = self.pf.n_pulses
        self.n_samples = self.pf.n_samples
        self.f_bias = self.pf.f_bias
        self.sample_rate = self.pf.sample_rate
        with open(self.pf.npy_path, "rb") as fh:
            version = np.lib.format.read_magic(fh)
            if version == (1, 0):
                np.lib.format.read_array_header_1_0(fh)
            else:
                np.lib.format.read_array_header_2_0(fh)
            self._data_offset = fh.tell()
        self._itemsize = self.pf.dtype.itemsize
        with np.load(self.noise_path, allow_pickle=True) as d:
            self.f_bias_noise = (
                float(np.asarray(d["freqs"])[self.channel].reshape(-1)[self.noise_index]) * 1e9
            )
            meta = d["metadata"].item()
        self.noise_sample_rate = float(meta["parameters"]["sample_rate"]) * 1e6
        if self.noise_sample_rate != self.sample_rate:
            raise ValueError("noise and pulse sample rates differ")

    def iter_chunks(
        self, chunk: int, start: int = 0, stop: int | None = None
    ) -> Iterator[tuple[int, NDArray[np.complex128]]]:
        """Yield (i0, raw block) with a per-block memory map (bounded RSS)."""
        if chunk < 1:
            raise ValueError("chunk must be >= 1")
        stop = self.n_pulses if stop is None else min(int(stop), self.n_pulses)
        T = self.n_samples
        base = self._data_offset + self.channel * self.n_pulses * T * self._itemsize
        for i0 in range(max(int(start), 0), stop, chunk):
            i1 = min(i0 + chunk, stop)
            mm = np.memmap(
                self.pf.npy_path,
                dtype=self.pf.dtype,
                mode="r",
                offset=base + i0 * T * self._itemsize,
                shape=(i1 - i0, T),
            )
            out = np.empty((i1 - i0, T), dtype=np.complex128)
            out.real = mm["I"]
            out.imag = mm["Q"]
            del mm
            yield i0, out

    def noise_rows(self) -> Iterator[NDArray[np.complex128]]:
        """Yield the noise rows (float16 I/Q → complex128), one row in memory at a time."""
        with np.load(self.noise_path, allow_pickle=True) as d:
            raw = d["noise"][self.channel, self.noise_index]
        for r in raw:
            z = np.empty(r.shape, dtype=np.complex128)
            z.real = r["I"]
            z.imag = r["Q"]
            yield z

    def describe(self) -> dict:
        """Provenance."""
        return {
            "kind": "AnalogPulseSource",
            "pulse_npz": str(self.pf.npz_path),
            "pulse_npy": str(self.pf.npy_path),
            "noise_npz": str(self.noise_path),
            "channel": self.channel,
            "noise_index": self.noise_index,
            "n_pulses_stored": self.n_pulses,
            "n_pulses_config": self.pf.n_pulses_config,
            "n_samples": self.n_samples,
            "f_bias_Hz": self.f_bias,
            "f_bias_noise_Hz": self.f_bias_noise,
            "sample_rate_Hz": self.sample_rate,
            "source_nm": self.pf.source_nm,
            "energy_eV": self.pf.energy_eV,
            "attenuation_dB": self.pf.attenuation_dB,
            "stamp": self.pf.stamp,
            "pulse_zero": [self.pf.zero.real, self.pf.zero.imag],
        }


class ArrayPulseSource:
    """In-memory pulse records and noise rows (tests and synthetic studies).

    Parameters
    ----------
    pulses : ndarray, complex, shape (n_pulses, n_samples)
        Raw I + iQ records.
    noise : ndarray, complex, shape (n_rows, n_noise_samples)
        Raw noise rows.
    f_bias : float
        Tone [Hz].
    sample_rate : float
        [Hz].
    f_bias_noise : float, optional
        Noise tone [Hz] (default ``f_bias``).
    """

    def __init__(
        self,
        pulses: NDArray[np.complex128],
        noise: NDArray[np.complex128],
        f_bias: float,
        sample_rate: float,
        f_bias_noise: float | None = None,
    ) -> None:
        self.pulses = np.asarray(pulses)
        self.noise = np.atleast_2d(np.asarray(noise))
        self.n_pulses, self.n_samples = self.pulses.shape
        self.f_bias = float(f_bias)
        self.f_bias_noise = float(f_bias if f_bias_noise is None else f_bias_noise)
        self.sample_rate = float(sample_rate)

    def iter_chunks(
        self, chunk: int, start: int = 0, stop: int | None = None
    ) -> Iterator[tuple[int, NDArray[np.complex128]]]:
        """Yield (i0, block) copies as complex128."""
        stop = self.n_pulses if stop is None else min(int(stop), self.n_pulses)
        for i0 in range(max(int(start), 0), stop, chunk):
            i1 = min(i0 + chunk, stop)
            yield i0, np.array(self.pulses[i0:i1], dtype=np.complex128)

    def noise_rows(self) -> Iterator[NDArray[np.complex128]]:
        """Yield the noise rows as complex128."""
        for r in self.noise:
            yield np.array(r, dtype=np.complex128)

    def describe(self) -> dict:
        """Provenance."""
        return {
            "kind": "ArrayPulseSource",
            "n_pulses_stored": self.n_pulses,
            "n_samples": self.n_samples,
            "f_bias_Hz": self.f_bias,
            "f_bias_noise_Hz": self.f_bias_noise,
            "sample_rate_Hz": self.sample_rate,
        }
