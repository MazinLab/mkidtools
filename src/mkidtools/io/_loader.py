"""High-level functions for loading temperature-sweep datasets from directories."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from mkidtools.data import MultiPowerSweep, SweepData
from mkidtools.io._csv import load_csv
from mkidtools.io._filename import parse_csv_filename, parse_npz_filename
from mkidtools.io._npz import load_npz


def list_resonators(
    directory: str | Path,
    freq_tolerance_hz: float = 1e6,
) -> list[float]:
    """Discover distinct resonator/sweep frequencies present in a directory.

    Parses the frequency from each NPZ and CSV filename and groups them by
    proximity.  Useful when a directory contains temperature sweeps for
    multiple resonators (each with its own files), and you need to know
    which ``resonator_freq`` values to pass to :func:`load_temperature_sweep`.

    Parameters
    ----------
    directory : str or Path
        Directory to scan for ``.npz`` and ``.csv`` files.
    freq_tolerance_hz : float, optional
        Frequencies within this tolerance are considered the same resonator.
        Default: 1 MHz.

    Returns
    -------
    list[float]
        Sorted list of distinct nominal frequencies [Hz] found in filenames.

    Notes
    -----
    For single-resonator files, the frequency in the filename is the resonator
    frequency.  For feedline files, it is the sweep band center — not a
    resonator frequency.  This function reports whatever is in the filenames;
    it does not distinguish the two cases.
    """
    directory = Path(directory)
    raw_freqs: list[float] = []

    for path in directory.glob("*.npz"):
        try:
            meta = parse_npz_filename(path)
            raw_freqs.append(meta["resonator_freq_hz"])
        except ValueError:
            continue

    for path in directory.glob("*.csv"):
        try:
            meta = parse_csv_filename(path)
        except ValueError:
            continue
        # A feedline sweep carries no single resonator frequency to report
        if meta["resonator_freq_hz"] is not None:
            raw_freqs.append(meta["resonator_freq_hz"])

    if not raw_freqs:
        return []

    # Group by proximity
    raw_freqs.sort()
    groups: list[list[float]] = [[raw_freqs[0]]]
    for f in raw_freqs[1:]:
        if f - groups[-1][-1] < freq_tolerance_hz:
            groups[-1].append(f)
        else:
            groups.append([f])

    return [float(np.mean(g)) for g in groups]


def load_temperature_sweep(
    directory: str | Path,
    power_vna_dbm: float,
    resonator_freq: float | None = None,
    freq_tolerance_hz: float = 1e6,
    input_attenuation_dB: float = 0.0,
) -> list[SweepData]:
    """Load sweeps from a directory and return them sorted by temperature.

    Handles NPZ files (one resonator per file) and Keysight CSV files.
    For NPZ files, ``power_vna_dbm`` selects which power level to extract.

    When a directory contains files for multiple resonators (distinguished by
    the frequency in the filename), pass ``resonator_freq`` to select only
    files belonging to one resonator.  Files whose filename frequency differs
    from ``resonator_freq`` by more than ``freq_tolerance_hz`` are skipped.

    For wide-band feedline NPZ files that contain multiple resonators within
    a single file, use :func:`load_feedline_temperature_sweep` instead.

    Parameters
    ----------
    directory : str or Path
        Directory containing ``.npz`` or ``.csv`` sweep files.
    power_vna_dbm : float
        VNA-reported readout power to select [dBm].  For NPZ files, must
        match one of the power-level keys stored in each file.  For CSV
        files, files whose filename power does not match are skipped.
    resonator_freq : float, optional
        Nominal resonant frequency [Hz] used to filter files.  Only files
        whose filename frequency is within ``freq_tolerance_hz`` of this
        value are loaded.  Use :func:`list_resonators` to discover which
        frequencies are available in a directory.

        If ``None``, all files are loaded regardless of filename frequency
        (appropriate when the directory contains only one resonator).
    freq_tolerance_hz : float, optional
        Maximum allowed difference [Hz] between ``resonator_freq`` and a
        file's filename frequency for the file to be included.
        Default: 1 MHz.
    input_attenuation_dB : float, optional
        Total VNA-to-device attenuation [dB], attached to every returned
        sweep so downstream code can recover the at-device power.
        Default 0.0.

    Returns
    -------
    list[SweepData]
        One entry per file, sorted by temperature in ascending order.

    Raises
    ------
    ValueError
        If no matching sweep files are found.
    """
    directory = Path(directory)

    sweeps: list[SweepData] = []

    for path in sorted(directory.glob("*.npz")):
        try:
            meta = parse_npz_filename(path)
        except ValueError:
            continue

        # Filter by resonator frequency if specified
        if resonator_freq is not None:  # noqa: SIM102
            if abs(meta["resonator_freq_hz"] - resonator_freq) > freq_tolerance_hz:
                continue

        try:
            multi = load_npz(path, input_attenuation_dB=input_attenuation_dB)
        except (ValueError, KeyError):
            continue

        if power_vna_dbm not in multi.s21_by_power:
            continue

        sweeps.append(multi.at_power(power_vna_dbm))

    for path in sorted(directory.glob("*.csv")):
        try:
            meta = parse_csv_filename(path)
        except ValueError:
            continue

        if resonator_freq is not None:
            # Cannot match a frequency filter if the filename carries none
            if meta["resonator_freq_hz"] is None:
                continue
            if abs(meta["resonator_freq_hz"] - resonator_freq) > freq_tolerance_hz:
                continue

        if meta["power_vna_dbm"] != power_vna_dbm:
            continue

        try:
            sweep = load_csv(path)
        except (ValueError, KeyError):
            continue
        sweep.input_attenuation_dB = input_attenuation_dB
        sweeps.append(sweep)

    if not sweeps:
        available = list_resonators(directory)
        msg = (
            f"No sweep files found in {directory} "
            f"with power_vna_dbm={power_vna_dbm} dBm"
        )
        if resonator_freq is not None:
            msg += f" near {resonator_freq / 1e9:.3f} GHz"
        if available:
            avail_str = ", ".join(f"{f/1e9:.3f}" for f in available)
            msg += f". Available frequencies: {avail_str} GHz"
        raise ValueError(msg)

    sweeps.sort(key=lambda s: s.temperature)
    return sweeps


def load_temperature_power_directory(
    directory: str | Path,
    input_attenuation_dB: float = 0.0,
    resonator_freq: float | None = None,
    freq_tolerance_hz: float = 1e6,
) -> list[MultiPowerSweep]:
    """Load every NPZ in a directory as a ``MultiPowerSweep`` sorted by T.

    Use this for directories of single-resonator NPZ files where each file
    holds S21 sweeps at multiple powers (one file per temperature, as written by
    automated VNA power-and-temperature sweeps).

    Parameters
    ----------
    directory : str or Path
        Directory containing single-resonator ``.npz`` files.
    input_attenuation_dB : float, optional
        Total VNA-to-device attenuation [dB], attached to each loaded
        :class:`MultiPowerSweep`.  Default 0.0.
    resonator_freq : float, optional
        If supplied, only files whose filename frequency is within
        ``freq_tolerance_hz`` of this value are loaded.
    freq_tolerance_hz : float, optional
        Tolerance for matching the resonator frequency.  Default 1 MHz.

    Returns
    -------
    list[MultiPowerSweep]
        One entry per file, sorted by temperature in ascending order.
        For a power-only sweep (single file) the list has length one.

    Raises
    ------
    ValueError
        If no matching NPZ files are found.
    """
    directory = Path(directory)
    sweeps: list[MultiPowerSweep] = []
    for path in sorted(directory.glob("*.npz")):
        try:
            meta = parse_npz_filename(path)
        except ValueError:
            continue
        if resonator_freq is not None:  # noqa: SIM102
            if abs(meta["resonator_freq_hz"] - resonator_freq) > freq_tolerance_hz:
                continue
        try:
            sweeps.append(load_npz(path, input_attenuation_dB=input_attenuation_dB))
        except (ValueError, KeyError):
            continue

    if not sweeps:
        msg = f"No NPZ files found in {directory}"
        if resonator_freq is not None:
            msg += f" near {resonator_freq / 1e9:.3f} GHz"
        raise ValueError(msg)

    sweeps.sort(key=lambda s: s.temperature)
    return sweeps


def load_feedline_temperature_sweep(
    directory: str | Path,
    power_vna_dbm: float,
    resonator_id_kwargs: dict | None = None,
    match_radius_hz: float = 10e6,
    input_attenuation_dB: float = 0.0,
) -> dict[float, list[SweepData]]:
    """Load a feedline directory and group sweeps by resonator across temperatures.

    Each file in the directory is expected to be a wide-band feedline NPZ covering
    multiple resonators.  The frequency in the filename is the sweep band center,
    not an individual resonator frequency.

    This function:

    1. Loads every file at ``power_vna_dbm``.
    2. Runs :func:`~mkidtools.resonator_id.find_resonators` on each sweep to
       locate and window individual resonators.
    3. Groups the windowed sweeps across temperatures by matching resonators to
       within ``match_radius_hz`` of a common nominal frequency, determined from
       the lowest-temperature file (where resonances are sharpest and best-defined).

    Parameters
    ----------
    directory : str or Path
        Directory containing feedline ``.npz`` files.
    power_vna_dbm : float
        VNA-reported readout power level to extract from each file [dBm].
    resonator_id_kwargs : dict, optional
        Extra keyword arguments forwarded to
        :func:`~mkidtools.resonator_id.find_resonators`, e.g.
        ``{'min_q': 2000, 'min_depth_db': 0.5}``.
    match_radius_hz : float, optional
        Maximum frequency offset [Hz] between a resonator found at temperature T
        and its nominal frequency (determined at base temperature) for them to be
        considered the same resonator.  Should be larger than the expected thermal
        shift but smaller than half the minimum resonator spacing.
        Default: 10 MHz.
    input_attenuation_dB : float, optional
        Total VNA-to-device attenuation [dB].  Default 0.0.

    Returns
    -------
    dict mapping float → list[SweepData]
        Keys are nominal resonator frequencies [Hz] (from the lowest-temperature
        file).  Values are lists of :class:`~mkidtools.data.SweepData` sorted
        by temperature in ascending order.  Resonators that are not detected at
        every temperature are still included; missing temperatures simply have no
        entry in the list.

    Raises
    ------
    ValueError
        If no recognisable feedline NPZ files are found.
    """
    # Avoid circular import — resonator_id imports from data, not from io
    from mkidtools.resonator_id import find_resonators

    directory = Path(directory)
    resonator_id_kwargs = resonator_id_kwargs or {}

    # Load all files and run resonator identification
    all_sweeps_by_temp: list[tuple[float, list]] = []  # (temp_k, [candidates])

    for path in sorted(directory.glob("*.npz")):
        try:
            multi = load_npz(path, input_attenuation_dB=input_attenuation_dB)
        except ValueError:
            continue
        if power_vna_dbm not in multi.s21_by_power:
            continue
        sweep = multi.at_power(power_vna_dbm)
        candidates = find_resonators(sweep, **resonator_id_kwargs)
        if candidates:
            all_sweeps_by_temp.append((sweep.temperature, candidates))

    if not all_sweeps_by_temp:
        raise ValueError(
            f"No feedline NPZ files found in {directory} "
            f"with power_vna_dbm={power_vna_dbm} dBm"
        )

    all_sweeps_by_temp.sort(key=lambda x: x[0])

    # Use the lowest-temperature file to define the nominal resonator frequencies.
    # Resonances are sharpest (highest Q, deepest dip) at low temperature.
    _, base_candidates = all_sweeps_by_temp[0]
    nominal_freqs = [c.freq_hz for c in base_candidates]

    # Build result dict: nominal_freq → list of SweepData sorted by temperature
    result: dict[float, list[SweepData]] = {f: [] for f in nominal_freqs}

    for _temp, candidates in all_sweeps_by_temp:
        candidate_freqs = np.array([c.freq_hz for c in candidates])
        for nominal in nominal_freqs:
            if len(candidate_freqs) == 0:
                continue
            distances = np.abs(candidate_freqs - nominal)
            best_idx = int(np.argmin(distances))
            if distances[best_idx] <= match_radius_hz:
                result[nominal].append(candidates[best_idx].sweep)

    return result


def load_power_sweep_csv_directory(
    directory: str | Path,
    temperature: float,
    input_attenuation_dB: float,
    *,
    pattern: str = "*dBm.csv",
    resonator_freq_nominal: float | None = None,
) -> MultiPowerSweep:
    """Load a directory of single-power Keysight CSVs into one ``MultiPowerSweep``.

    Use this for a directory of manual power-sweep CSV exports taken at one
    fixed temperature that is not encoded in the filename — e.g. Keysight
    E5080B files named like ``-35dBm.csv`` — where :func:`load_temperature_sweep`
    and :func:`load_temperature_power_directory` do not apply because there is
    no per-file temperature to parse.

    Parameters
    ----------
    directory : str or Path
        Directory containing the CSV files.
    temperature : float
        Physical temperature of the device [K], applied to every file (it is
        not parsed from the filename).
    input_attenuation_dB : float
        Total VNA-to-device attenuation [dB], attached to the returned
        :class:`~mkidtools.data.MultiPowerSweep`.
    pattern : str, optional
        Glob pattern (relative to ``directory``) selecting the CSV files.
        Default ``"*dBm.csv"``.
    resonator_freq_nominal : float, optional
        Approximate resonant frequency [Hz], attached to the returned sweep.
        Default None.

    Returns
    -------
    MultiPowerSweep
        One entry per file, keyed by VNA-reported readout power [dBm]
        (sorted ascending).

    Raises
    ------
    ValueError
        If no files match ``pattern``, if two files parse to the same VNA
        power, or if the files do not share a common frequency grid.
    """
    directory = Path(directory)
    paths = sorted(directory.glob(pattern))
    if not paths:
        raise ValueError(f"No files matching {pattern!r} found in {directory}")

    freqs: NDArray[np.float64] | None = None
    sweeps_by_power: dict[float, NDArray[np.complex128]] = {}

    for path in paths:
        sweep = load_csv(
            path,
            temperature=temperature,
            resonator_freq_nominal=resonator_freq_nominal,
        )
        power = sweep.power_vna_dbm
        if power in sweeps_by_power:
            raise ValueError(
                f"Duplicate VNA power {power} dBm found in {directory} "
                f"(from {path.name!r})"
            )
        if freqs is None:
            freqs = sweep.freqs
        elif not np.array_equal(freqs, sweep.freqs):
            raise ValueError(
                f"Frequency grid in {path.name!r} does not match the grid "
                f"established by {paths[0].name!r}"
            )
        sweeps_by_power[power] = sweep.s21

    assert freqs is not None  # paths is non-empty, so the loop ran at least once
    s21_by_power = {p: sweeps_by_power[p] for p in sorted(sweeps_by_power)}

    return MultiPowerSweep(
        freqs=freqs,
        s21_by_power=s21_by_power,
        temperature=temperature,
        input_attenuation_dB=input_attenuation_dB,
        resonator_freq_nominal=resonator_freq_nominal,
        source_file=str(directory),
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _window_sweep(
    sweep: SweepData, center_hz: float, half_width_hz: float
) -> SweepData | None:
    """Return a frequency-windowed copy of ``sweep``, or None if no overlap.

    Parameters
    ----------
    sweep : SweepData
    center_hz : float
        Window centre frequency [Hz].
    half_width_hz : float
        Half-width of the window [Hz].

    Returns
    -------
    SweepData or None
        Windowed sweep, or None if no frequency points fall within the window.
    """
    mask = (sweep.freqs >= center_hz - half_width_hz) & (
        sweep.freqs <= center_hz + half_width_hz
    )
    if not mask.any():
        return None

    return SweepData(
        freqs=sweep.freqs[mask],
        s21=sweep.s21[mask],
        temperature=sweep.temperature,
        power_vna_dbm=sweep.power_vna_dbm,
        input_attenuation_dB=sweep.input_attenuation_dB,
        resonator_freq_nominal=sweep.resonator_freq_nominal,
        source_file=sweep.source_file,
    )
