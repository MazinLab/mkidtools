"""Parse resonator frequency, temperature, and power from data filenames.

Supported filename conventions
--------------------------------
NPZ — simple::

    {freq_ghz}ghz_{temp_mk}mK.npz
    e.g. 4.500ghz_10.000mK.npz

NPZ — nominal (VNA-controlled sweep with nominal setpoint + readback)::

    {freq_ghz}ghz_nominal_{nominal_mk}mK_{precise_mk}.npz
    e.g. 4.500ghz_nominal_20mK_20.005000.npz

NPZ — baseline (base temperature, no nominal label)::

    {freq_ghz}ghz_baseline_{precise_mk}.npz
    e.g. 4.500ghz_baseline_10.000000.npz

CSV — Keysight manual sweep::

    {device}_{freq_ghz_pdecimal}GHz-{power_dbm}dBm_{temp_mk}mK.csv
    e.g. Dev1_4p50000GHz-65dBm_80mK.csv
    (note: 'p' is used as decimal separator in the frequency field)

CSV — tolerant fallback, for names that do not follow the order above::

    ...{temp_mk}mK...{power_dbm}dBm...   (any order, other text ignored)
    e.g. Dev1_feedline_30mK-65dBm.csv

    The ``GHz`` field is optional here, because a multi-resonator feedline
    sweep has no single nominal resonator frequency; ``resonator_freq_hz`` is
    then ``None``.  Temperature and power are still required, since a sweep
    cannot be interpreted physically without them.

All temperatures are returned in Kelvin; frequencies in Hz.
"""

from __future__ import annotations

import re
from pathlib import Path

# ---------------------------------------------------------------------------
# NPZ patterns
# ---------------------------------------------------------------------------

# 4.500ghz_10.000mK  (simple)
_NPZ_SIMPLE = re.compile(
    r"(?P<freq>[\d.]+)ghz_(?P<temp>[\d.]+)mk",
    re.IGNORECASE,
)

# 4.500ghz_nominal_20mK_20.005000  or  4.500ghz_baseline_10.000000
_NPZ_LABELED = re.compile(
    r"(?P<freq>[\d.]+)ghz_(?:nominal_\d+mk|baseline)_(?P<temp>[\d.]+)",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# CSV pattern
# ---------------------------------------------------------------------------

# Dev1_4p50000GHz-65dBm_80mK  (p = decimal point in freq)
_CSV_PATTERN = re.compile(
    r"(?P<freq>[\dp]+)ghz[-_](?P<power>-?\d+)dbm[-_](?P<temp>\d+)mk",
    re.IGNORECASE,
)

# Order-independent fallback tokens, e.g. Dev1_feedline_30mK-65dBm
_TOKEN_FREQ = re.compile(r"(?P<freq>[\d]+[\dp.]*)\s*ghz", re.IGNORECASE)
_TOKEN_POWER = re.compile(r"(?P<power>-?\d+(?:\.\d+)?)\s*dbm", re.IGNORECASE)
_TOKEN_TEMP = re.compile(r"(?P<temp>\d+(?:\.\d+)?)\s*mk", re.IGNORECASE)


def _p_to_dot(s: str) -> str:
    """Replace 'p' decimal separator with '.' (e.g. '4p50000' → '4.50000')."""
    return s.replace("p", ".")


def parse_npz_filename(path: str | Path) -> dict[str, float]:
    """Parse resonator frequency and temperature from an NPZ filename.

    Parameters
    ----------
    path : str or Path
        Path to the NPZ file. Only the filename stem is examined.

    Returns
    -------
    dict with keys:
        ``resonator_freq_hz`` : float
            Nominal resonator frequency [Hz].
        ``temperature_k`` : float
            Device temperature [K].

    Raises
    ------
    ValueError
        If the filename does not match any known NPZ convention.
    """
    stem = Path(path).stem

    # Try labeled pattern first (more specific)
    m = _NPZ_LABELED.search(stem)
    if m:
        freq_hz = float(m.group("freq")) * 1e9
        temp_k = float(m.group("temp")) * 1e-3
        return {"resonator_freq_hz": freq_hz, "temperature_k": temp_k}

    # Fall back to simple pattern
    m = _NPZ_SIMPLE.search(stem)
    if m:
        freq_hz = float(m.group("freq")) * 1e9
        temp_k = float(m.group("temp")) * 1e-3
        return {"resonator_freq_hz": freq_hz, "temperature_k": temp_k}

    raise ValueError(f"Cannot parse NPZ filename: {Path(path).name!r}")


def parse_csv_filename(path: str | Path) -> dict[str, float | None]:
    """Parse resonator frequency, temperature, and power from a CSV filename.

    The strict convention documented in this module is tried first.  If it does
    not match, the frequency, power, and temperature tokens are searched for
    independently, so that names carrying them in a different order — or with
    no frequency at all, as for a multi-resonator feedline sweep — still parse.

    Parameters
    ----------
    path : str or Path
        Path to the CSV file. Only the filename stem is examined.

    Returns
    -------
    dict with keys:
        ``resonator_freq_hz`` : float or None
            Nominal resonator frequency [Hz], or ``None`` if the filename
            carries no ``GHz`` field.  Callers that need a single resonator
            frequency must handle ``None``: a feedline sweep spanning many
            resonators has no meaningful value here.
        ``temperature_k`` : float
            Device temperature [K].
        ``power_vna_dbm`` : float
            VNA-reported readout power [dBm] (filename setting; not yet
            corrected for input-line attenuation).

    Raises
    ------
    ValueError
        If no temperature (``mK``) or no power (``dBm``) field can be found.
        Both are required, since a sweep cannot be interpreted physically
        without them, whereas a missing frequency merely means the file is not
        about one particular resonator.
    """
    stem = Path(path).stem

    m = _CSV_PATTERN.search(stem)
    if m:
        return {
            "resonator_freq_hz": float(_p_to_dot(m.group("freq"))) * 1e9,
            "temperature_k": float(m.group("temp")) * 1e-3,
            # Always negative for MKID readout
            "power_vna_dbm": -abs(float(m.group("power"))),
        }

    freq_match = _TOKEN_FREQ.search(stem)
    power_match = _TOKEN_POWER.search(stem)
    temp_match = _TOKEN_TEMP.search(stem)

    missing = [
        name
        for name, match in (("temperature (mK)", temp_match), ("power (dBm)", power_match))
        if match is None
    ]
    if missing:
        raise ValueError(
            f"Cannot parse CSV filename {Path(path).name!r}: no {' or '.join(missing)} field found."
        )
    assert temp_match is not None and power_match is not None  # narrowed by `missing`

    return {
        "resonator_freq_hz": (
            float(_p_to_dot(freq_match.group("freq"))) * 1e9 if freq_match else None
        ),
        "temperature_k": float(temp_match.group("temp")) * 1e-3,
        "power_vna_dbm": -abs(float(power_match.group("power"))),
    }


def parse_power_from_filename(path: str | Path) -> float:
    """Parse only the VNA readout power from a filename.

    Useful for filenames that carry a power field but no temperature field
    (e.g. a directory of manual power-sweep CSVs taken at one fixed,
    externally-tracked temperature, named like ``-35dBm.csv``), where the
    stricter :func:`parse_csv_filename` would fail because it also requires
    a temperature token.

    Parameters
    ----------
    path : str or Path
        Path to the file. Only the filename stem is examined.

    Returns
    -------
    float
        VNA-reported readout power [dBm] (filename setting; not yet
        corrected for input-line attenuation). Always ≤ 0, per MKID
        readout convention.

    Raises
    ------
    ValueError
        If no power (``dBm``) field can be found in the filename.
    """
    stem = Path(path).stem
    m = _TOKEN_POWER.search(stem)
    if m is None:
        raise ValueError(
            f"Cannot parse power from filename {Path(path).name!r}: no dBm field found."
        )
    return -abs(float(m.group("power")))
