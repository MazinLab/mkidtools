"""Load S21 sweep data from NPZ files.

NPZ file structure
------------------
Each file contains:

- ``freqs``: 1D float64 array of probe frequencies [Hz].
- One key per VNA-reported power level, e.g. ``'-75'``, ``'-65'``, etc.
  Each is a 1D complex128 array of S21 values aligned with ``freqs``.

The temperature and nominal resonator frequency are encoded in the filename
(see :mod:`mkidtools.io._filename`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mkidtools.data import MultiPowerSweep
from mkidtools.io._filename import parse_npz_filename


def load_npz(
    path: str | Path,
    input_attenuation_dB: float = 0.0,
) -> MultiPowerSweep:
    """Load all power levels from an NPZ file into a :class:`MultiPowerSweep`.

    Parameters
    ----------
    path : str or Path
        Path to the ``.npz`` file.
    input_attenuation_dB : float, optional
        Total VNA-to-device attenuation [dB], attached to the returned
        container.  Default 0.0.

    Returns
    -------
    MultiPowerSweep
        All power levels stored in the file, with temperature and nominal
        resonator frequency parsed from the filename.  Dict keys are the
        VNA-reported powers (filename labels).
    """
    path = Path(path)
    meta = parse_npz_filename(path)

    data = np.load(path, allow_pickle=False)
    freqs = data["freqs"]

    s21_by_power: dict[float, np.ndarray] = {}
    for key in data.files:
        if key == "freqs":
            continue
        try:
            power_vna_dbm = float(key)
        except ValueError:
            continue  # skip unrecognised keys
        s21_by_power[power_vna_dbm] = data[key]

    return MultiPowerSweep(
        freqs=freqs,
        s21_by_power=s21_by_power,
        temperature=meta["temperature_k"],
        input_attenuation_dB=input_attenuation_dB,
        resonator_freq_nominal=meta["resonator_freq_hz"],
        source_file=str(path),
    )
