"""Load S21 sweep data from Keysight VNA CSV files.

CSV file format (Keysight E5080B and similar)
----------------------------------------------
Lines beginning with ``!`` are comments/metadata and are skipped.
The data section is delimited by ``BEGIN CH1_DATA`` / ``END CH1_DATA`` markers
(or starts after the last comment if no explicit marker is present).
The first non-comment line after the marker is a column header, e.g.::

    Freq(Hz),S21(REAL),S21(IMAG),S21_Mem(REAL),S21_Mem(IMAG)

Only ``Freq(Hz)``, ``S21(REAL)``, and ``S21(IMAG)`` columns are loaded.
Memory-trace columns (``S21_Mem``) are ignored.

Temperature and readout power are encoded in the filename
(see :mod:`mkidtools.io._filename`).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from mkidtools.data import SweepData
from mkidtools.io._filename import parse_csv_filename, parse_power_from_filename


def load_csv(
    path: str | Path,
    *,
    temperature: float | None = None,
    power_vna_dbm: float | None = None,
    input_attenuation_dB: float = 0.0,
    resonator_freq_nominal: float | None = None,
) -> SweepData:
    """Load a single-power S21 sweep from a Keysight CSV file.

    Temperature, readout power, and resonator frequency are parsed from the
    filename (see :mod:`mkidtools.io._filename`) for whichever of these
    are not supplied explicitly.  This supports filenames that only carry a
    subset of these fields — e.g. a manual power-sweep export named like
    ``-35dBm.csv`` (power only, temperature tracked externally).

    Parameters
    ----------
    path : str or Path
        Path to the ``.csv`` file.
    temperature : float, optional
        Physical temperature of the device [K]. If not supplied, parsed
        from the filename; if it cannot be parsed either, a ``ValueError``
        is raised (a sweep cannot be interpreted physically without one).
    power_vna_dbm : float, optional
        VNA-reported readout power [dBm]. If not supplied, parsed from the
        filename.
    input_attenuation_dB : float, optional
        Total VNA-to-device attenuation [dB]. Default 0.0.
    resonator_freq_nominal : float, optional
        Approximate resonant frequency [Hz]. If not supplied, parsed from
        the filename when possible (``None`` if the filename carries no
        ``GHz`` field).

    Returns
    -------
    SweepData
        Single sweep with any unsupplied fields filled in from the filename.

    Raises
    ------
    ValueError
        If ``temperature`` is not supplied and cannot be parsed from the
        filename.
    """
    path = Path(path)

    if temperature is None:
        # This also doubles as the source of `power_vna_dbm` and
        # `resonator_freq_nominal` below when those are not supplied — but
        # its ValueError (raised when no mK field is found) is what we want
        # to propagate here, since there is no temperature to fall back to.
        meta = parse_csv_filename(path)
        temperature = meta["temperature_k"]
        if power_vna_dbm is None:
            power_vna_dbm = meta["power_vna_dbm"]
        if resonator_freq_nominal is None:
            resonator_freq_nominal = meta["resonator_freq_hz"]

    if power_vna_dbm is None:
        power_vna_dbm = parse_power_from_filename(path)

    freqs, re_s21, im_s21 = _parse_keysight_csv(path)

    return SweepData(
        freqs=freqs,
        s21=re_s21 + 1j * im_s21,
        temperature=temperature,
        power_vna_dbm=power_vna_dbm,
        input_attenuation_dB=input_attenuation_dB,
        resonator_freq_nominal=resonator_freq_nominal,
        source_file=str(path),
    )


# ---------------------------------------------------------------------------
# Internal CSV parsing
# ---------------------------------------------------------------------------

_BEGIN_MARKER = re.compile(r"^\s*BEGIN\s+\S+", re.IGNORECASE)
_END_MARKER = re.compile(r"^\s*END\b", re.IGNORECASE)


def _parse_keysight_csv(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (freqs_hz, re_s21, im_s21) arrays from a Keysight CSV file.

    Parameters
    ----------
    path : Path
        Path to the CSV file.

    Returns
    -------
    freqs_hz : ndarray, float64
    re_s21 : ndarray, float64
    im_s21 : ndarray, float64
    """
    lines = path.read_text().splitlines()

    # Locate the header line (first non-comment, non-blank, non-BEGIN line)
    freq_col: int | None = None
    re_col: int | None = None
    im_col: int | None = None

    data_lines: list[str] = []
    in_data_block = False

    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("!"):
            continue
        if _BEGIN_MARKER.match(stripped):
            in_data_block = True
            continue
        if _END_MARKER.match(stripped):
            in_data_block = False  # noqa: F841
            break  # done with data section

        # First non-control line after BEGIN (or first non-control line overall)
        # is the column header
        if freq_col is None:
            headers = [h.strip().upper() for h in stripped.split(",")]
            freq_col = _find_col(headers, "FREQ")
            re_col = _find_col(headers, "S21(REAL)")
            im_col = _find_col(headers, "S21(IMAG)")
            if freq_col is None or re_col is None or im_col is None:
                raise ValueError(
                    f"Could not find required columns (Freq, S21(REAL), S21(IMAG)) "
                    f"in {path.name}. Header: {headers}"
                )
            continue

        data_lines.append(stripped)

    if not data_lines:
        raise ValueError(f"No data rows found in {path.name}")

    n = len(data_lines)
    freqs = np.empty(n, dtype=np.float64)
    re_s21 = np.empty(n, dtype=np.float64)
    im_s21 = np.empty(n, dtype=np.float64)

    for i, line in enumerate(data_lines):
        parts = line.split(",")
        freqs[i] = float(parts[freq_col])
        re_s21[i] = float(parts[re_col])
        im_s21[i] = float(parts[im_col])

    return freqs, re_s21, im_s21


def _find_col(headers: list[str], name: str) -> int | None:
    """Return the index of the first header containing *name*, or None."""
    name_up = name.upper()
    for i, h in enumerate(headers):
        if name_up in h:
            return i
    return None
