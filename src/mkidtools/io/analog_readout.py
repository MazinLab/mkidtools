"""Readers for analog-readout (``analogreadout`` / mkidcalculator-format) data.

The analog (homodyne IQ-mixer) readout acquisition software ``analogreadout``
(N. Zobrist, https://github.com/zobristnicholas/analogreadout) writes, per
acquisition block with timestamp ``<stamp>`` = ``YYMMDD_HHMMSS``:

- ``config_sweep_<stamp>.yaml`` — one entry per sweep file of the block
  (``attenuation`` [dB], ``temperature`` set point [mK], ``frequency`` = band
  centre [GHz], ``span`` [MHz], ...) plus a ``sweep`` summary block;
- ``sweep_0_0_0_X_0_<stamp>.npz`` — X = attenuation index within the block:
  ``freqs`` (1, N) f8 [GHz], ``z`` (1, N) c8 raw mixer output I + iQ,
  ``z_offset`` (1, M) c8 and ``f_offset`` (1, M) f8 [GHz] (mixer output with
  the signal removed, at M frequencies spanning the band), ``calibration``
  (mixer-imbalance calibration data or None), ``noise_bias`` (3,) and
  ``metadata`` (dict with ``parameters``);
- ``noise_0_0_0_X_0_<stamp>.npz`` (with a sweep) or ``noise_<stamp>.npz`` (with
  a pulse run): ``noise`` (channel, index, n_traces, n_samples) structured
  [('I', f2), ('Q', f2)], ``freqs`` (channel, index) [GHz], ``f_psd``, ``psd``,
  ``metadata``;
- ``pulse_<stamp>.npz`` (≈2 KB): ``freqs`` (channel,) tone [GHz], ``pulses`` =
  the acquisition machine's (Windows) path of ``pulse_<stamp>.npy``, ``zero``
  (channel,) structured I/Q f4, ``metadata``; the ``.npy`` (channel, N, n_trace)
  structured float16 I/Q (up to 800 MB) sits next to the npz;
- ``config_pulse_<stamp>.yaml`` — ``attenuation``, ``frequency`` [GHz],
  ``n_pulses``, ``n_trace``, ``sample_rate`` [MHz], ``source`` [nm] and
  ``sweep_file`` (the sweep used to set the tone).

How mkidcalculator treats the raw I/Q
-------------------------------------
Line references are to mkidcalculator version 0.10.1, commit b6cfda7
(https://github.com/zobristnicholas/mkidcalculator/tree/b6cfda7ad351d71f78b1a99483402d0ec5c39c84).

- **No transformation at load time.**  ``AnalogReadoutLoop`` (mkidcalculator
  ``io/data.py`` L143–160,
  https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/io/data.py#L143-L160)
  maps ``f``←``freqs``, ``z``←``z``, ``offset``←``z_offset``,
  ``imbalance``←``calibration`` (``structured_to_complex``, ``io/utils.py``
  L297–301,
  https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/io/utils.py#L297-L301),
  selecting ``[:, index, ...]`` then ``[channel]`` (``io/data.py`` L101–134,
  https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/io/data.py#L101-L134).
  ``z`` is fitted raw; nothing is subtracted.
- **The offset enters only through the model.**  ``basic_fit``
  (``experiments/loop_fitting.py`` L240–245,
  https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/experiments/loop_fitting.py#L240-L245)
  passes ``offset=loop.offset_calibration`` (= ``z_offset``) and
  ``imbalance=loop.imbalance_calibration`` to ``S21.guess``, which sets
  γ + iδ = ``np.mean(offset)`` (``models/s21.py`` L408,
  https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/s21.py#L408)
  as the mixer offset, fixed unless ``fit_offset`` (``models/s21.py``
  L517–518,
  https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/s21.py#L517-L518).
  The fitted model is mixer[baseline × resonance] with the offset *added*
  (``models/s21.py`` L120–136 and L193–212,
  https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/s21.py#L120-L136,
  https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/s21.py#L193-L212),
  i.e. equivalent to fitting z − mean(z_offset).  The frequency dependence of
  ``z_offset`` across ``f_offset`` is ignored (averaged).
  :attr:`AnalogSweep.iq_offset` reproduces that mean bit for bit (complex64
  mean, as mkidcalculator).
- **Imbalance.**  With ``calibration`` None (no imbalance calibration
  recorded) the guess is α = 1, β = 0 (``models/s21.py`` L409–430,
  https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/s21.py#L409-L430),
  overridable by keywords.  The acquisition GUI's reference fits record their
  settings in the fit yaml ``guess``/``parameters`` blocks; with, e.g.,
  ``beta=3.14`` and ``fit_imbalance=True`` there, α and β are fitted per sweep.
- **Weights.**  σ_I and σ_Q are estimated separately from the data
  (``models/utils.py`` L28–43,
  https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/utils.py#L28-L43,
  minimum over 10-point detrended windows; ``experiments/loop_fitting.py``
  L143–144,
  https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/experiments/loop_fitting.py#L143-L144)
  and divide the real and imaginary residuals (``models/s21.py`` L215–255,
  https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/s21.py#L215-L255).
- **Pulses and noise.**  Traces are ``I + 1j*Q`` straight from the float16
  arrays (``io/data.py`` L54–70, L179–181 and L204–211,
  https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/io/data.py#L54-L70,
  https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/io/data.py#L179-L181,
  https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/io/data.py#L204-L211);
  phase and dissipation are computed with ``S21.calibrate`` at the *sweep's*
  fit parameters (``io/utils.py`` L132–136,
  https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/io/utils.py#L132-L136,
  → ``models/s21.py`` L296 and L318,
  https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/s21.py#L296,
  https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/s21.py#L318),
  i.e. the sweep's mean(z_offset) is subtracted, the imbalance inverted and
  the baseline at ``f_bias`` divided out.  The pulse file's own ``zero`` is
  exposed as ``Pulse.offset`` (``io/pulse.py`` L115–118,
  https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/io/pulse.py#L115-L118)
  but **never used** by any computation; ``f_offset`` and ``noise_bias`` are
  not read at all.
- **Pairing.**  ``Loop.add_pulses`` sorts pulses by (f_bias, max energy)
  (``io/loop.py`` L301,
  https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/io/loop.py#L301)
  but ``add_noise`` sorts noise by f_bias only (``io/loop.py`` L337–338,
  https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/io/loop.py#L337-L338),
  and ``process_pulses`` pairs them by list index (``io/loop.py`` L734,
  https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/io/loop.py#L734).
  With one tone per data set the noise list keeps file order while the pulse
  list is energy-sorted, so pulse runs get the wrong noise.
  :func:`build_manifest` pairs pulse and noise by timestamp instead.

This module returns the raw data unchanged (complex128, frequencies in Hz);
the offset and imbalance are applied by the model
(:func:`mkidtools.models.s21.mixer`, :func:`~mkidtools.models.s21.calibrate_iq`).

The ``noise_bias`` triple is [f_bias (GHz), Re, Im] of z − mean(z_offset)
interpolated at the noise tone f_bias (checked against measured sweep files
to 1e-6), i.e. the acquisition software itself treats z − mean(z_offset) as
the offset-free signal.

``metadata`` entries are pickled Python dicts, so these readers load npz files
with ``allow_pickle=True``: use them only on trusted local data.

References
----------
.. [1] N. Zobrist, mkidcalculator, https://github.com/zobristnicholas/mkidcalculator
       (GPL-3.0); these readers follow its analog-readout loaders
       (``analogreadout_trace``, ``AnalogReadoutLoop``, ``AnalogReadoutNoise``
       and ``AnalogReadoutPulse`` in ``io/data.py`` L23–250,
       https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/io/data.py#L23-L250)
       for the file format written by ``analogreadout`` [2]_.
.. [2] N. Zobrist, analogreadout, https://github.com/zobristnicholas/analogreadout
       (GPL-3.0); the acquisition software that writes these files.
"""

from __future__ import annotations

import logging
import re
import zipfile
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from typing import Any

import numpy as np
import numpy.lib.format as npformat
from numpy.typing import NDArray
from scipy import constants

from mkidtools.data import SweepData

logger = logging.getLogger(__name__)

__all__ = [
    "HC_EV_NM",
    "MKC_TO_PACKAGE",
    "AnalogSweep",
    "AnalogNoise",
    "AnalogPulseFile",
    "SweepConfig",
    "PulseConfig",
    "ReferenceFit",
    "read_sweep",
    "read_noise",
    "read_sweep_config",
    "read_pulse_config",
    "read_reference_fit",
    "wavelength_to_energy_ev",
    "build_manifest",
]

#: h·c/e in eV·nm (CODATA, as ``mkidcalculator.io.utils.ev_nm_convert``,
#: ``io/utils.py`` L228–234,
#: https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/io/utils.py#L228-L234).
HC_EV_NM: float = constants.h * constants.c / constants.e * 1e9

#: mkidcalculator / loopfit parameter name → (package name, scale to package units).
MKC_TO_PACKAGE: dict[str, tuple[str, float]] = {
    "f0": ("f_r", 1e9),
    "qi": ("Q_i", 1.0),
    "qc": ("Q_c", 1.0),
    "xa": ("x_a", 1.0),
    "a": ("a", 1.0),
    "gain0": ("g0", 1.0),
    "gain1": ("g1", 1.0),
    "gain2": ("g2", 1.0),
    "phase0": ("phi0", 1.0),
    "phase1": ("phi1", 1.0),
    "fm": ("f_m", 1e9),
    "alpha": ("alpha", 1.0),
    "beta": ("beta", 1.0),
    "gamma": ("gamma", 1.0),
    "delta": ("delta", 1.0),
}

_STAMP = r"(\d{6}_\d{6})"
_SWEEP_RE = re.compile(r"^sweep_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_" + _STAMP + r"\.npz$")
_SWEEP_NOISE_RE = re.compile(r"^noise_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_" + _STAMP + r"\.npz$")
_PULSE_RE = re.compile(r"^pulse_" + _STAMP + r"\.npz$")
_FIT_RE = re.compile(r"^fit_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_" + _STAMP + r"\.yaml$")


def _yaml_load(path: Path) -> dict:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError("reading analog-readout yaml files requires PyYAML") from exc
    with open(path) as fh:
        return yaml.safe_load(fh)


def _windows_basename(path: str) -> str:
    """Base name of a path written on the (Windows) acquisition machine."""
    return PureWindowsPath(str(path)).name


def _stamp_of(name: str) -> str | None:
    m = re.search(_STAMP + r"\.(npz|npy|yaml)$", name)
    return m.group(1) if m else None


def wavelength_to_energy_ev(wavelength_nm: float | NDArray) -> float | NDArray:
    """Photon energy E = hc/λ.

    Parameters
    ----------
    wavelength_nm : float or ndarray
        Vacuum wavelength [nm].

    Returns
    -------
    float or ndarray
        Photon energy [eV].
    """
    return HC_EV_NM / np.asarray(wavelength_nm, dtype=float)


def _npy_header(fh: Any) -> tuple[tuple[int, ...], bool, np.dtype]:
    version = npformat.read_magic(fh)
    if version == (1, 0):
        return npformat.read_array_header_1_0(fh)
    if version == (2, 0):
        return npformat.read_array_header_2_0(fh)
    raise ValueError(f"unsupported .npy format version {version}")


def _npz_member_header(path: Path, key: str) -> tuple[tuple[int, ...], bool, np.dtype]:
    """Shape, Fortran flag and dtype of one array in an npz without reading it."""
    with zipfile.ZipFile(path) as zf, zf.open(key + ".npy") as fh:
        return _npy_header(fh)


def _structured_iq(arr: NDArray) -> NDArray[np.complex128]:
    """I + iQ (complex128) from a structured [('I',..),('Q',..)] or complex array."""
    if arr.dtype.names is not None:
        out = np.empty(arr.shape, dtype=np.complex128)
        out.real = arr["I"]
        out.imag = arr["Q"]
        return out
    return np.asarray(arr, dtype=np.complex128)


# ---------------------------------------------------------------------------
# Sweeps
# ---------------------------------------------------------------------------


@dataclass
class AnalogSweep:
    """One analog-readout frequency sweep (raw, untransformed).

    Attributes
    ----------
    path : Path
        The ``sweep_*.npz`` file.
    channel : int
        Readout channel selected.
    freqs : ndarray, float64, shape (N,)
        Probe frequencies [Hz].
    z : ndarray, complex128, shape (N,)
        Raw mixer output I + iQ (ADC units), exactly as stored (complex64 upcast).
    z_offset : ndarray, complex128, shape (M,)
        Mixer output with the signal removed, at ``f_offset``.
    f_offset : ndarray, float64, shape (M,)
        Frequencies of the offset measurements [Hz].
    iq_offset : complex
        mean(``z_offset``) computed as mkidcalculator does (complex64 mean): the
        γ + iδ of the reference fits.
    imbalance_calibration : ndarray or None
        Mixer-imbalance calibration data (``calibration``), None if absent.
    noise_bias : ndarray or None
        Raw ``noise_bias`` triple [f_bias (GHz), I, Q] (see module docstring).
    metadata : dict
        The acquisition metadata (``parameters`` + per-timestamp thermometry).
    """

    path: Path
    channel: int
    freqs: NDArray[np.float64]
    z: NDArray[np.complex128]
    z_offset: NDArray[np.complex128]
    f_offset: NDArray[np.float64]
    iq_offset: complex
    imbalance_calibration: NDArray[np.complex128] | None
    noise_bias: NDArray[np.float64] | None
    metadata: dict = field(repr=False)

    @property
    def parameters(self) -> dict:
        """The ``metadata['parameters']`` dict (acquisition settings)."""
        return self.metadata.get("parameters", {})

    @property
    def stamp(self) -> str | None:
        """Block timestamp ``YYMMDD_HHMMSS`` from the file name."""
        return _stamp_of(self.path.name)

    @property
    def sweep_index(self) -> int | None:
        """Attenuation index X of ``sweep_0_0_0_X_0_<stamp>.npz``."""
        m = _SWEEP_RE.match(self.path.name)
        return int(m.group(4)) if m else None

    @property
    def attenuation_dB(self) -> float:
        """Readout attenuation setting [dB]."""
        return float(self.parameters["attenuation"])

    @property
    def setpoint_mK(self) -> float:
        """Logged temperature set point [mK] (uncorrected; see the manifest)."""
        return float(self.parameters["temperature"])

    @property
    def center_frequency(self) -> float:
        """Requested band centre [Hz]."""
        return float(self.parameters["frequency"]) * 1e9

    @property
    def noise_bias_frequency(self) -> float | None:
        """Noise tone [Hz] from ``noise_bias``."""
        return None if self.noise_bias is None else float(self.noise_bias[0]) * 1e9

    def to_sweep_data(self, temperature_K: float | None = None) -> SweepData:
        """Package :class:`~mkidtools.data.SweepData` of the raw sweep.

        Parameters
        ----------
        temperature_K : float, optional
            Bath temperature [K].  Default: the logged set point (mK → K).

        Returns
        -------
        SweepData
            ``s21`` is the raw mixer output; ``power_vna_dbm`` holds
            −attenuation [dBm], the power into the cryostat under the
            power-chain assumption in the Notes.  ``input_attenuation_dB`` is
            left at 0: the cryostat input line (cold attenuators plus cables,
            e.g. ~40 dB + ~10 dB, uncertain by a few dB) is for the caller to
            apply.  Fit with ``fit_s21(..., mixer=True, iq_offset=self.iq_offset)``.

        Notes
        -----
        ``power_vna_dbm = −attenuation`` assumes the standard analog-readout
        power chain: a +14 dBm synthesiser output, a −14 dB splitter, then the
        recorded attenuator setting, so the two fixed terms cancel.  With a
        different setup (another synthesiser power, splitter or extra
        components before the cryostat) the power into the cryostat differs
        from −attenuation, and you must correct ``power_vna_dbm`` yourself (or
        fold the difference into ``input_attenuation_dB``).
        """
        t = self.setpoint_mK * 1e-3 if temperature_K is None else float(temperature_K)
        return SweepData(
            freqs=self.freqs,
            s21=self.z,
            temperature=t,
            power_vna_dbm=-self.attenuation_dB,
            resonator_freq_nominal=self.center_frequency,
            source_file=str(self.path),
        )


def read_sweep(path: str | Path, channel: int = 0) -> AnalogSweep:
    """Read an analog-readout ``sweep_*.npz``.

    Parameters
    ----------
    path : str or Path
        Sweep file.
    channel : int, optional
        Channel index (first axis of the arrays).  Default 0.

    Returns
    -------
    AnalogSweep
        Raw arrays, frequencies converted GHz → Hz.
    """
    path = Path(path)
    with np.load(path, allow_pickle=True) as d:
        freqs = np.asarray(d["freqs"][channel], dtype=np.float64) * 1e9
        z_raw = d["z"][channel]
        zo_raw = d["z_offset"][channel]
        fo = np.asarray(d["f_offset"][channel], dtype=np.float64) * 1e9
        cal = d["calibration"]
        cal = None if cal.dtype.kind == "O" and cal.item() is None else _structured_iq(cal)
        nb = d["noise_bias"] if "noise_bias" in d.files else None
        nb = None if nb is None or (nb.dtype.kind == "O" and nb.item() is None) else nb
        meta = d["metadata"].item()
    return AnalogSweep(
        path=path,
        channel=channel,
        freqs=freqs,
        z=np.asarray(z_raw, dtype=np.complex128),
        z_offset=np.asarray(zo_raw, dtype=np.complex128),
        f_offset=fo,
        iq_offset=complex(np.mean(zo_raw)),
        imbalance_calibration=cal,
        noise_bias=None if nb is None else np.asarray(nb, dtype=np.float64),
        metadata=meta,
    )


# ---------------------------------------------------------------------------
# Noise
# ---------------------------------------------------------------------------


@dataclass
class AnalogNoise:
    """Noise timestreams at a fixed tone.

    Attributes
    ----------
    path : Path
        The ``noise_*.npz`` file.
    channel, index : int
        Channel and noise index (0 = on resonance) selected.
    f_bias : float
        Tone frequency [Hz].
    sample_rate : float
        Sample rate [Hz].
    shape : tuple of int
        Full shape of the stored ``noise`` array (channel, index, n_traces, n_samples).
    z : ndarray, complex128, shape (n_traces, n_samples), or None
        Raw I + iQ traces (None when read with ``load_traces=False``).
    f_psd : ndarray
        Frequencies of the stored PSD [Hz].
    psd_i, psd_q : ndarray
        Stored I and Q PSDs (acquisition-side estimate, raw units²/Hz).
    metadata : dict
        Acquisition metadata.
    """

    path: Path
    channel: int
    index: int
    f_bias: float
    sample_rate: float
    shape: tuple[int, ...]
    z: NDArray[np.complex128] | None
    f_psd: NDArray[np.float64]
    psd_i: NDArray[np.float64]
    psd_q: NDArray[np.float64]
    metadata: dict = field(repr=False)

    @property
    def parameters(self) -> dict:
        """The ``metadata['parameters']`` dict."""
        return self.metadata.get("parameters", {})

    @property
    def n_traces(self) -> int:
        """Number of stored traces."""
        return int(self.shape[2])

    @property
    def n_samples(self) -> int:
        """Samples per trace."""
        return int(self.shape[3])


def read_noise(
    path: str | Path,
    channel: int = 0,
    index: int = 0,
    *,
    load_traces: bool = True,
    dtype: type = np.complex128,
) -> AnalogNoise:
    """Read an analog-readout ``noise_*.npz``.

    Parameters
    ----------
    path : str or Path
        Noise file.
    channel : int, optional
        Channel index.  Default 0.
    index : int, optional
        Noise index (0 = on-resonance; >0 = off-resonance points when
        recorded).  Default 0, as mkidcalculator (``io/data.py`` L183–184,
        https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/io/data.py#L183-L184).
    load_traces : bool, optional
        Read the traces (e.g. 32 MB of float16 for 10 traces × 800000
        samples).  Default True.
    dtype : numpy dtype, optional
        Complex dtype of the returned traces.  Default complex128
        (10 × 800000 traces → 128 MB; complex64 halves it, losslessly for
        float16 data).

    Returns
    -------
    AnalogNoise
    """
    path = Path(path)
    shape, _, _ = _npz_member_header(path, "noise")
    with np.load(path, allow_pickle=True) as d:
        f_bias = float(np.asarray(d["freqs"])[channel].reshape(-1)[index]) * 1e9
        meta = d["metadata"].item()
        f_psd = np.asarray(d["f_psd"][channel], dtype=np.float64)
        psd = d["psd"][channel, index]
        z = None
        if load_traces:
            raw = d["noise"][channel, index]
            z = np.empty(raw.shape, dtype=dtype)
            z.real = raw["I"]
            z.imag = raw["Q"]
            del raw
    rate = float(meta["parameters"]["sample_rate"]) * 1e6
    return AnalogNoise(
        path=path,
        channel=channel,
        index=index,
        f_bias=f_bias,
        sample_rate=rate,
        shape=tuple(int(s) for s in shape),
        z=z,
        f_psd=f_psd,
        psd_i=np.asarray(psd["I"], dtype=np.float64),
        psd_q=np.asarray(psd["Q"], dtype=np.float64),
        metadata=meta,
    )


# ---------------------------------------------------------------------------
# Configs and reference fits
# ---------------------------------------------------------------------------


@dataclass
class SweepConfig:
    """``config_sweep_<stamp>.yaml``: the sweeps of one acquisition block.

    Attributes
    ----------
    path : Path
    stamp : str
    entries : dict
        Sweep file name → its parameter dict (``attenuation`` [dB],
        ``temperature`` set point [mK], ``frequency`` [GHz], ``span`` [MHz], ...).
    sweep : dict
        The ``sweep`` summary block.
    """

    path: Path
    stamp: str
    entries: dict[str, dict]
    sweep: dict

    def setpoint_mK(self, overrides: Mapping[str, float] | None = None) -> float:
        """Block temperature set point [mK], with optional per-stamp override."""
        if overrides and self.stamp in overrides:
            return float(overrides[self.stamp])
        temps = {float(v["temperature"]) for v in self.entries.values()}
        if len(temps) != 1:
            raise ValueError(f"{self.path.name}: several set points {sorted(temps)}")
        return temps.pop()


def read_sweep_config(path: str | Path) -> SweepConfig:
    """Read ``config_sweep_<stamp>.yaml``.

    Parameters
    ----------
    path : str or Path

    Returns
    -------
    SweepConfig
    """
    path = Path(path)
    raw = _yaml_load(path)
    entries = raw.get("parameters") or raw.get("parameter_dict") or {}
    sweep = raw.get("sweep") or raw.get("sweep_dict") or {}
    return SweepConfig(path=path, stamp=_stamp_of(path.name) or "", entries=entries, sweep=sweep)


@dataclass
class PulseConfig:
    """``config_pulse_<stamp>.yaml``.

    Attributes
    ----------
    path : Path
    stamp : str
    attenuation_dB : float
    tone : float
        Readout tone [Hz].
    n_pulses : int
        Configured number of pulses.
    n_trace : int
        Samples per pulse record.
    sample_rate : float
        [Hz].
    source_nm : float
        Optical source wavelength [nm] (``source`` in the configuration).
    sweep_file : str
        Base name of the sweep used to set the tone.
    parameters : dict
        Raw parameter dict.
    """

    path: Path
    stamp: str
    attenuation_dB: float
    tone: float
    n_pulses: int
    n_trace: int
    sample_rate: float
    source_nm: float
    sweep_file: str
    parameters: dict = field(repr=False)


def read_pulse_config(path: str | Path) -> PulseConfig:
    """Read ``config_pulse_<stamp>.yaml``.

    Parameters
    ----------
    path : str or Path

    Returns
    -------
    PulseConfig
    """
    path = Path(path)
    p = _yaml_load(path)["parameters"]
    return PulseConfig(
        path=path,
        stamp=_stamp_of(path.name) or "",
        attenuation_dB=float(p["attenuation"]),
        tone=float(p["frequency"]) * 1e9,
        n_pulses=int(p["n_pulses"]),
        n_trace=int(p["n_trace"]),
        sample_rate=float(p["sample_rate"]) * 1e6,
        source_nm=float(np.atleast_1d(p["source"])[0]),
        sweep_file=_windows_basename(p["sweep_file"]),
        parameters=p,
    )


@dataclass
class ReferenceFit:
    """A ``fit_*.yaml`` written by the acquisition GUI.

    The GUI fits with ``mkidcalculator.experiments.basic_fit`` (lmfit
    least-squares on ``mkidcalculator.models.S21``; see ``procedure.log``,
    "lmfit report ... basic_fit"), not with the compiled ``loopfit`` — the two
    implement the same model.

    Attributes
    ----------
    path : Path
    sweep_file : str
        Base name of the fitted sweep.
    result : dict
        Name → (value, stderr) in mkidcalculator names and units (GHz, ns),
        the GUI's ``_1`` suffix removed.  Derived: ``q0``, ``fr``, ``tau``.
    guess : dict
        Name → starting value.
    vary : dict
        Name → whether the parameter was free.
    """

    path: Path
    sweep_file: str
    result: dict[str, tuple[float, float]]
    guess: dict[str, float]
    vary: dict[str, bool]

    def package_params(self) -> dict[str, float]:
        """Result values in package names and units (Hz), see :data:`MKC_TO_PACKAGE`."""
        out = {}
        for name, (ours, scale) in MKC_TO_PACKAGE.items():
            if name in self.result:
                out[ours] = self.result[name][0] * scale
        return out


def read_reference_fit(path: str | Path) -> ReferenceFit:
    """Read a ``fit_*.yaml`` from the acquisition GUI.

    Parameters
    ----------
    path : str or Path

    Returns
    -------
    ReferenceFit
    """
    path = Path(path)
    raw = _yaml_load(path)

    def strip(k: str) -> str:
        return re.sub(r"_\d+$", "", k)

    result = {strip(k): (float(v[0]), float(v[1])) for k, v in raw["result"].items()}
    guess = {strip(k): float(v) for k, v in raw.get("guess", {}).items()}
    par = raw.get("parameters", {})
    vary = {
        k: bool(v[0])
        for k, v in par.items()
        if isinstance(v, list) and len(v) == 4 and np.isfinite(v[0])
    }
    return ReferenceFit(
        path=path,
        sweep_file=_windows_basename(par.get("sweep_file", "")),
        result=result,
        guess=guess,
        vary=vary,
    )


# ---------------------------------------------------------------------------
# Pulses
# ---------------------------------------------------------------------------


class AnalogPulseFile:
    """Lazy handle on one pulse run (``pulse_<stamp>.npz`` + ``.npy``).

    The small npz is read on construction; the large ``.npy`` (resolved by base
    name next to the npz, as mkidcalculator does, ``io/data.py`` L54–59,
    https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/io/data.py#L54-L59)
    is only inspected through its header until :meth:`open` /
    :meth:`iter_chunks` memory-map it.

    Parameters
    ----------
    path : str or Path
        The ``pulse_<stamp>.npz`` file.
    channel : int, optional
        Channel index.  Default 0.

    Attributes
    ----------
    npz_path, npy_path : Path
    channel : int
    f_bias : float
        Readout tone [Hz] (npz ``freqs``).
    zero : complex
        The file's ``zero`` (I/Q with the signal removed, at the tone).  Not
        used by mkidcalculator, which subtracts the sweep's mean(z_offset).
    shape : tuple of int
        (channel, n_pulses, n_samples) of the ``.npy``.
    dtype : numpy.dtype
        Structured [('I', f2), ('Q', f2)].
    metadata : dict
    """

    def __init__(self, path: str | Path, channel: int = 0) -> None:
        self.npz_path = Path(path)
        self.channel = int(channel)
        with np.load(self.npz_path, allow_pickle=True) as d:
            self.f_bias = float(np.asarray(d["freqs"]).reshape(-1)[self.channel]) * 1e9
            ref = d["pulses"]
            self._pulses_ref = str(ref.item()) if ref.dtype.kind in "USO" else None
            zero = d["zero"]
            self.zero = complex(_structured_iq(np.atleast_1d(zero))[self.channel])
            self.metadata: dict = d["metadata"].item()
        if self._pulses_ref is None:
            raise ValueError(f"{self.npz_path.name}: pulses are stored inline, not in a .npy")
        self.npy_path = self.npz_path.parent / _windows_basename(self._pulses_ref)
        if not self.npy_path.is_file():
            raise FileNotFoundError(f"pulse data {self.npy_path} not found")
        with open(self.npy_path, "rb") as fh:
            shape, fortran, dtype = _npy_header(fh)
        if fortran:
            raise ValueError(f"{self.npy_path.name}: Fortran-ordered pulse arrays not supported")
        self.shape: tuple[int, ...] = tuple(int(s) for s in shape)
        self.dtype: np.dtype = dtype
        self._mm: np.memmap | None = None

    def __repr__(self) -> str:
        return (
            f"AnalogPulseFile({self.npz_path.name!r}, shape={self.shape}, "
            f"source={self.source_nm} nm, tone={self.f_bias / 1e9:.9f} GHz)"
        )

    # metadata ---------------------------------------------------------------

    @property
    def parameters(self) -> dict:
        """The ``metadata['parameters']`` dict (same content as the config yaml)."""
        return self.metadata.get("parameters", {})

    @property
    def stamp(self) -> str | None:
        """Run timestamp."""
        return _stamp_of(self.npz_path.name)

    @property
    def n_pulses(self) -> int:
        """Pulses actually stored (from the ``.npy`` header)."""
        return self.shape[1]

    @property
    def n_samples(self) -> int:
        """Samples per pulse record."""
        return self.shape[2]

    @property
    def n_pulses_config(self) -> int:
        """Pulses requested in the configuration."""
        return int(self.parameters["n_pulses"])

    @property
    def truncated(self) -> bool:
        """True when fewer pulses were stored than configured (aborted run)."""
        return self.n_pulses < self.n_pulses_config

    @property
    def attenuation_dB(self) -> float:
        """Readout attenuation [dB]."""
        return float(self.parameters["attenuation"])

    @property
    def sample_rate(self) -> float:
        """Sample rate [Hz]."""
        return float(self.parameters["sample_rate"]) * 1e6

    @property
    def source_nm(self) -> float:
        """Source wavelength [nm]."""
        return float(np.atleast_1d(self.parameters["source"])[0])

    @property
    def energy_eV(self) -> float:
        """Photon energy [eV]."""
        return float(wavelength_to_energy_ev(self.source_nm))

    @property
    def sweep_file(self) -> str:
        """Base name of the sweep used to set the tone."""
        return _windows_basename(self.parameters.get("sweep_file", ""))

    # data -------------------------------------------------------------------

    def open(self) -> np.memmap:
        """Memory-map the ``.npy`` read-only (structured, full shape)."""
        if self._mm is None:
            self._mm = np.load(self.npy_path, mmap_mode="r")
        return self._mm

    def close(self) -> None:
        """Drop the memory map."""
        self._mm = None

    def __enter__(self) -> AnalogPulseFile:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def iter_chunks(
        self, chunk: int = 2000, start: int = 0, stop: int | None = None
    ) -> Iterator[NDArray[np.complex128]]:
        """Yield the raw pulse records as complex128 blocks I + iQ.

        Parameters
        ----------
        chunk : int, optional
            Records per block.  Default 2000 (2000 × 4000 × 16 B = 128 MB).
        start, stop : int, optional
            Record range [start, stop); ``stop`` defaults to the stored count.

        Yields
        ------
        ndarray, complex128, shape (n, n_samples)
            Raw mixer output, exactly the stored float16 values, n ≤ ``chunk``.
            Calibrate with :func:`mkidtools.models.s21.calibrate_iq` at
            ``f = self.f_bias``.
        """
        if chunk < 1:
            raise ValueError("chunk must be >= 1")
        stop = self.n_pulses if stop is None else min(int(stop), self.n_pulses)
        start = max(int(start), 0)
        mm = self.open()
        for i0 in range(start, stop, chunk):
            i1 = min(i0 + chunk, stop)
            blk = mm[self.channel, i0:i1]
            out = np.empty(blk.shape, dtype=np.complex128)
            out.real = blk["I"]
            out.imag = blk["Q"]
            yield out

    def read(self, start: int = 0, stop: int | None = None) -> NDArray[np.complex128]:
        """Records [start, stop) as one complex128 array (mind the memory)."""
        stop = self.n_pulses if stop is None else min(int(stop), self.n_pulses)
        n = max(stop - start, 0)
        if n == 0:
            return np.empty((0, self.n_samples), dtype=np.complex128)
        return next(self.iter_chunks(chunk=n, start=start, stop=stop))


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


def _classify(freq_hz: float, resonators: Mapping[str, float], tol_hz: float) -> str:
    best = min(resonators, key=lambda k: abs(resonators[k] - freq_hz))
    return best if abs(resonators[best] - freq_hz) <= tol_hz else "unknown"


def _inventory_sweeps(
    ds: Path,
    *,
    resonators: Mapping[str, float],
    resonator_tolerance: float,
    overrides: Mapping[str, float],
    drop: set[str],
    notes: Mapping[tuple[str, int], str],
) -> dict[str, dict]:
    """Manifest rows of the sweeps in one folder, keyed by sweep file name."""
    configs = {c.stamp: c for c in map(read_sweep_config, ds.glob("config_sweep_*.yaml"))}
    fits: dict[tuple[str, int], list[Path]] = {}
    for fp in ds.glob("fit_*.yaml"):
        m = _FIT_RE.match(fp.name)
        if m:
            fits.setdefault((m.group(7), int(m.group(5))), []).append(fp)
    sweep_files = sorted(
        (p for p in ds.glob("sweep_*.npz") if _SWEEP_RE.match(p.name)),
        key=lambda p: (_SWEEP_RE.match(p.name).group(6), int(_SWEEP_RE.match(p.name).group(4))),
    )
    sweep_info: dict[str, dict] = {}
    for sp in sweep_files:
        m = _SWEEP_RE.match(sp.name)
        stamp, x = m.group(6), int(m.group(4))
        if stamp in drop:
            logger.info("dropping %s (block %s)", sp.name, stamp)
            continue
        cfg = configs.get(stamp)
        entry = cfg.entries.get(sp.name, {}) if cfg else {}
        with np.load(sp, allow_pickle=True) as d:
            off = complex(np.mean(d["z_offset"][0]))
        t_logged = float(entry["temperature"]) if "temperature" in entry else np.nan
        t_set = overrides.get(stamp, t_logged)
        tone = float(entry.get("frequency", np.nan))
        noise = ds / f"noise_0_0_0_{x}_0_{stamp}.npz"
        fit_list = fits.get((stamp, x), [])
        ref = str(fit_list[0]) if len(fit_list) == 1 else ""
        note = notes.get((stamp, x), "")
        if len(fit_list) > 1 and not note:
            note = f"{len(fit_list)} repeated GUI fit attempts; not a reference"
        if overrides.get(stamp) is not None:
            tn = f"set point corrected {t_logged:g} -> {t_set:g} mK by the experimenter"
            note = f"{note}; {tn}" if note else tn
        sweep_info[sp.name] = {
            "dataset": ds.name,
            "kind": "sweep",
            "stamp": stamp,
            "sweep_index": x,
            "resonator": _classify(tone * 1e9, resonators, resonator_tolerance),
            "wavelength_nm": np.nan,
            "energy_eV": np.nan,
            "attenuation_dB": float(entry.get("attenuation", np.nan)),
            "tone_GHz": tone,
            "T_setpoint_mK": t_set,
            "T_logged_mK": t_logged,
            "n_pulses_actual": np.nan,
            "n_pulses_config": np.nan,
            "truncated": False,
            "exclude": False,
            "exclude_reason": "",
            "note": note,
            "sweep_stamp": stamp,
            "sweep_is_latest": np.nan,
            "iq_offset_re": off.real,
            "iq_offset_im": off.imag,
            "pulse_zero_re": np.nan,
            "pulse_zero_im": np.nan,
            "sample_rate_MHz": float(entry.get("sample_rate", np.nan)),
            "n_samples": np.nan,
            "reference_fit": ref,
            "pulse_path": "",
            "npy_path": "",
            "noise_path": str(noise) if noise.is_file() else "",
            "sweep_path": str(sp),
            "config_path": str(cfg.path) if cfg else "",
        }
    return sweep_info


def build_manifest(
    root: str | Path,
    *,
    resonators: Mapping[str, float] | None = None,
    resonator_tolerance: float = 5e6,
    temperature_overrides_mK: Mapping[str, float] | None = None,
    drop_blocks: Iterable[str] = (),
    notes: Mapping[tuple[str, int], str] | None = None,
    sweep_dirs: Iterable[str | Path] = (),
    as_dataframe: bool = True,
) -> Any:
    """Inventory every pulse run and sweep under ``root``, paired by timestamp.

    Parameters
    ----------
    root : str or Path
        Data root; each sub-directory is a data set (e.g. one folder per
        measurement run).
    resonators : mapping of str to float
        Label → approximate resonance frequency [Hz] for the ``resonator``
        column, e.g. ``resonators={"A": 4.5e9, "B": 5.1e9}``.  Required even
        though it defaults to None: omitting it raises ValueError.  A tone
        farther than ``resonator_tolerance`` from every label is labelled
        ``"unknown"``.
    resonator_tolerance : float, optional
        Maximum |tone − f_label| [Hz] for a label.  Default 5 MHz.
    temperature_overrides_mK : mapping, optional
        Block stamp → corrected set point [mK], for blocks whose logged set
        point is known to be wrong, e.g. ``{"250101_120000": 130.0}``.
    drop_blocks : iterable of str, optional
        Block stamps whose sweeps are left out, e.g. an aborted block whose
        ``z`` is all zeros.
    notes : mapping, optional
        (block stamp, sweep index) → free-text note for the ``note`` column,
        e.g. to flag a sweep whose acquisition-GUI fits failed.
    sweep_dirs : iterable of str or Path, optional
        Extra folders searched, in order, for a pulse run's ``sweep_file`` (by base name)
        when the run's own data set has no such sweep, e.g. ``("ps1",)`` when the pulses
        in ``opt1/`` were biased from a sweep taken in the sibling folder ``ps1/``.
        Relative paths are resolved against ``root``.  A folder that is a data set under
        ``root`` reuses its inventoried sweeps; any other folder is inventoried for the
        lookup only (its sweeps get no rows of their own).  ``drop_blocks``, the
        temperature overrides and ``notes`` apply to these sweeps too.  Default () (own
        data set only).
    as_dataframe : bool, optional
        Return a ``pandas.DataFrame`` (default) or a list of dicts.

    Returns
    -------
    pandas.DataFrame or list of dict
        One row per pulse run (``kind='pulse'``) and per sweep
        (``kind='sweep'``), sorted by data set, kind and stamp.  Columns:
        ``dataset, kind, stamp, sweep_index, resonator, wavelength_nm,
        energy_eV, attenuation_dB, tone_GHz, T_setpoint_mK, T_logged_mK,
        n_pulses_actual, n_pulses_config, truncated, exclude, exclude_reason,
        note, sweep_stamp, sweep_is_latest, iq_offset_re, iq_offset_im,
        pulse_zero_re, pulse_zero_im, sample_rate_MHz, n_samples,
        reference_fit, pulse_path, npy_path, noise_path, sweep_path,
        config_path``.  Paths are absolute.

    Raises
    ------
    FileNotFoundError
        If ``root`` or a folder in ``sweep_dirs`` does not exist.
    ValueError
        If ``resonators`` is not given.

    Notes
    -----
    Pairing is by timestamp, never by list position: a pulse run
    ``pulse_<s>.npz`` gets ``noise_<s>.npz`` and the sweep named in its
    config (``sweep_file``); ``sweep_is_latest`` records whether that is also
    the last sweep of the data set taken before the run.  A sweep
    ``sweep_0_0_0_X_0_<s>.npz`` gets ``noise_0_0_0_X_0_<s>.npz``.  Pulse
    temperatures are the set point of the paired sweep's block.  A pulse run
    is excluded when fewer pulses were stored than configured (an aborted run)
    or when its noise or sweep file is missing.  ``reference_fit`` is the
    acquisition GUI's ``fit_0_0_0_0_X_0_<s>.yaml`` when exactly one fit exists
    for that sweep (repeated fits ``fit_k_...`` are not references).

    With ``sweep_dirs`` the sweep is looked up in the run's own data set first, then
    in each extra folder in order (first match wins), and ``sweep_is_latest`` compares
    against the sweeps of all searched folders.
    """
    root = Path(root)
    overrides = dict(temperature_overrides_mK or {})
    drop = set(drop_blocks)
    notes = dict(notes or {})
    rows: list[dict] = []

    datasets = sorted(p for p in root.iterdir() if p.is_dir())
    extra_dirs: list[Path] = []
    for d in sweep_dirs:
        p = Path(d)
        p = (p if p.is_absolute() else root / p).resolve()
        if not p.is_dir():
            raise FileNotFoundError(f"sweep folder {p} not found")
        extra_dirs.append(p)
    if resonators is None:
        raise ValueError(
            "build_manifest needs an explicit resonators mapping (label -> approximate "
            "resonance frequency [Hz]) to label each sweep and pulse run, e.g. "
            'resonators={"A": 4.5e9, "B": 5.1e9}'
        )
    resonators = dict(resonators)
    inv_kw = {
        "resonators": resonators,
        "resonator_tolerance": resonator_tolerance,
        "overrides": overrides,
        "drop": drop,
        "notes": notes,
    }

    sweeps_by_dir: dict[Path, dict[str, dict]] = {}
    for ds in datasets:
        sweeps_by_dir[ds.resolve()] = _inventory_sweeps(ds, **inv_kw)
        rows.extend(sweeps_by_dir[ds.resolve()].values())
    for p in extra_dirs:
        if p not in sweeps_by_dir:  # outside root: lookup only, no rows
            sweeps_by_dir[p] = _inventory_sweeps(p, **inv_kw)

    for ds in datasets:
        searched = [ds.resolve()] + [p for p in extra_dirs if p != ds.resolve()]
        for pz in sorted(p for p in ds.glob("pulse_*.npz") if _PULSE_RE.match(p.name)):
            stamp = _PULSE_RE.match(pz.name).group(1)
            pf = AnalogPulseFile(pz)
            cfg_path = ds / f"config_pulse_{stamp}.yaml"
            n_cfg = (
                read_pulse_config(cfg_path).n_pulses if cfg_path.is_file() else pf.n_pulses_config
            )
            noise = ds / f"noise_{stamp}.npz"
            sw = next(
                (
                    sweeps_by_dir[p][pf.sweep_file]
                    for p in searched
                    if pf.sweep_file in sweeps_by_dir[p]
                ),
                None,
            )
            candidates = [s for p in searched for s in sweeps_by_dir[p].values()]
            earlier = [s for s in candidates if s["stamp"] < stamp]
            latest = max(earlier, key=lambda s: (s["stamp"], s["sweep_index"])) if earlier else None
            reasons = []
            if pf.n_pulses < n_cfg:
                reasons.append(
                    f"truncated: {pf.n_pulses} of {n_cfg} pulses stored (aborted run; "
                    "setup wrong, e.g. source still on the previous wavelength)"
                )
            if not noise.is_file():
                reasons.append("missing noise file")
            if sw is None:
                reasons.append(f"paired sweep {pf.sweep_file} missing or dropped")
            rows.append(
                {
                    "dataset": ds.name,
                    "kind": "pulse",
                    "stamp": stamp,
                    "sweep_index": sw["sweep_index"] if sw else np.nan,
                    "resonator": _classify(pf.f_bias, resonators, resonator_tolerance),
                    "wavelength_nm": pf.source_nm,
                    "energy_eV": pf.energy_eV,
                    "attenuation_dB": pf.attenuation_dB,
                    "tone_GHz": pf.f_bias / 1e9,
                    "T_setpoint_mK": sw["T_setpoint_mK"] if sw else np.nan,
                    "T_logged_mK": sw["T_logged_mK"] if sw else np.nan,
                    "n_pulses_actual": pf.n_pulses,
                    "n_pulses_config": n_cfg,
                    "truncated": pf.n_pulses < n_cfg,
                    "exclude": bool(reasons),
                    "exclude_reason": "; ".join(reasons),
                    "note": "",
                    "sweep_stamp": sw["stamp"] if sw else "",
                    "sweep_is_latest": bool(sw is not None and latest is sw),
                    "iq_offset_re": sw["iq_offset_re"] if sw else np.nan,
                    "iq_offset_im": sw["iq_offset_im"] if sw else np.nan,
                    "pulse_zero_re": pf.zero.real,
                    "pulse_zero_im": pf.zero.imag,
                    "sample_rate_MHz": pf.sample_rate / 1e6,
                    "n_samples": pf.n_samples,
                    "reference_fit": sw["reference_fit"] if sw else "",
                    "pulse_path": str(pz),
                    "npy_path": str(pf.npy_path),
                    "noise_path": str(noise) if noise.is_file() else "",
                    "sweep_path": sw["sweep_path"] if sw else "",
                    "config_path": str(cfg_path) if cfg_path.is_file() else "",
                }
            )

    rows.sort(key=lambda r: (r["dataset"], r["kind"], r["stamp"], r["sweep_index"]))
    if not as_dataframe:
        return rows
    import pandas as pd

    return pd.DataFrame(rows)
