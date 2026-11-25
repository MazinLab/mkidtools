"""mkidtools: analysis tools for microwave kinetic inductance detectors (MKIDs).

S21 resonator fits for VNA and analog-readout data, temperature and power sweeps
(Mattis-Bardeen, TLS, readout heating), analog-readout photon-pulse processing,
resonator identification, and superconductivity models.  See the documentation in
``docs/`` (built with ``mkdocs serve``) and the tutorials in ``docs/tutorials/``.
"""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _version

try:
    __version__ = _version("mkidtools")
except PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "unknown"

from mkidtools.data import MultiPowerSweep, SweepData
from mkidtools.fitting import (
    ModelSpec,
    ParameterAtBoundWarning,
    PowerSweepFitResult,
    ResonatorFitResult,
    S21FitResult,
    fit_power_sweep,
    fit_power_sweep_ladder,
    fit_resonator_sweep,
    fit_s21,
    fit_s21_many,
    fit_s21_self_consistent,
    guess_s21_params,
    profile_parameter,
    strip_baseline,
)
from mkidtools.io import (
    list_resonators,
    load_csv,
    load_feedline_temperature_sweep,
    load_npz,
    load_power_sweep_csv_directory,
    load_temperature_power_directory,
    load_temperature_sweep,
)
from mkidtools.models.iq_inversion import (
    invert_s21_state,
    invert_s21_state_dynamic,
    ki_corrected_detuning,
    photon_number_from_zeta,
    s21_from_state,
    stored_energy_ratio,
    zeta_from_s21,
)
from mkidtools.models.multilayer_conductivity import conductivity_profile, sheet_impedance
from mkidtools.models.multilayer_kinetic_inductance import nonlinear_kinetic_inductance
from mkidtools.models.s21 import calibrate_iq
from mkidtools.models.usadel_multilayer import (
    Layer,
    Stack,
    UsadelOptions,
    fixed_gap,
    minigap,
    solve_gap,
    solve_spectral,
    stack_tc,
    supercurrent,
)
from mkidtools.resonator_id import (
    PhaseSlopeScan,
    PhaseSlopeThresholdTooLow,
    ResonatorCandidate,
    find_resonators,
    find_resonators_phase,
    phase_slope_prominence_scan,
)

__all__ = [
    "SweepData",
    "MultiPowerSweep",
    "list_resonators",
    "load_csv",
    "load_npz",
    "load_temperature_sweep",
    "load_temperature_power_directory",
    "load_feedline_temperature_sweep",
    "load_power_sweep_csv_directory",
    "ResonatorCandidate",
    "find_resonators",
    "find_resonators_phase",
    "PhaseSlopeScan",
    "PhaseSlopeThresholdTooLow",
    "phase_slope_prominence_scan",
    "S21FitResult",
    "fit_s21",
    "fit_s21_many",
    "guess_s21_params",
    "strip_baseline",
    "ResonatorFitResult",
    "fit_resonator_sweep",
    "ParameterAtBoundWarning",
    "ModelSpec",
    "fit_power_sweep",
    "fit_power_sweep_ladder",
    "PowerSweepFitResult",
    "fit_s21_self_consistent",
    "profile_parameter",
    "calibrate_iq",
    "zeta_from_s21",
    "invert_s21_state",
    "invert_s21_state_dynamic",
    "s21_from_state",
    "stored_energy_ratio",
    "photon_number_from_zeta",
    "ki_corrected_detuning",
    "Layer",
    "Stack",
    "UsadelOptions",
    "stack_tc",
    "solve_gap",
    "fixed_gap",
    "minigap",
    "solve_spectral",
    "supercurrent",
    "conductivity_profile",
    "sheet_impedance",
    "nonlinear_kinetic_inductance",
]
