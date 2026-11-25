"""End-to-end per-sweep S21 fits → MB + TLS fit on the ``temperature_sweep`` tutorial dataset.

Loose assertions only: the fit must converge, produce physically
plausible values and leave no free parameter on a bound.  Numeric ground
truth is unknown — that's what the diagnostic plot test is for (run
separately).

The fit setup is the recommended one for this dataset: one resonator (the
folder holds three), the measured input attenuation, the DC transport T_c and a
free gap ratio.  Each of these is needed for the TLS pair (F·tanδ, Pc) to be
identifiable.  Pc is the knee of the loss-vs-power curve, so the internal
powers must be on the right absolute scale for the lowest ones to reach it.
If every point sits far above Pc, only F·tanδ·Pc^½ is constrained and the
pair slides along that valley, typically onto a bound.

The tutorial datasets live outside git (see :mod:`mkidtools.datasets`); the
test is marked ``realdata`` and skips unless ``MKIDTOOLS_TUTORIAL_DATA`` points
at them.  The input attenuation and film T_c come from the dataset's
``metadata.yaml`` (keys ``input_attenuation_dB`` and ``T_c_K``; see the
``temperature_sweep_metadata`` fixture in ``tests/conftest.py``).
"""

from __future__ import annotations

import numpy as np
import pytest

from mkidtools import (
    fit_resonator_sweep,
    fit_s21,
    list_resonators,
    load_temperature_power_directory,
)
from mkidtools.models.tls import pc_dbm_from_photon_number

# Pc start and bounds as TLS saturation photon numbers.  Converted to dBm at
# the probe frequency below.
_NC_INIT = 10.0
_NC_BOUNDS = (1e-3, 1e5)


def _collect_per_sweep_fits(multipower_sweeps, max_temps=None):
    """Run fit_s21 on every (T, P) cell and gather flat arrays."""
    T_list, Pvna_list = [], []
    fr_list, qi_list, qc_list = [], [], []
    if max_temps is not None:
        multipower_sweeps = multipower_sweeps[:max_temps]
    for mps in multipower_sweeps:
        for p_vna in mps.vna_powers:
            sweep = mps.at_power(p_vna)
            try:
                fit = fit_s21(sweep)
            except Exception:
                continue
            if not fit.success:
                continue
            qi = fit.params["Q_i"].value
            qc = fit.params["Q_c"].value
            if qi <= 0 or qc <= 0 or not np.isfinite(qi) or not np.isfinite(qc):
                continue
            T_list.append(sweep.temperature)
            Pvna_list.append(p_vna)
            fr_list.append(fit.f_r)
            qi_list.append(qi)
            qc_list.append(qc)
    return (
        np.asarray(T_list, dtype=np.float64),
        np.asarray(Pvna_list, dtype=np.float64),
        np.asarray(fr_list, dtype=np.float64),
        np.asarray(qi_list, dtype=np.float64),
        np.asarray(qc_list, dtype=np.float64),
    )


@pytest.mark.integration
@pytest.mark.realdata
def test_real_data_TP_fit_converges(temperature_sweep_dir, temperature_sweep_metadata):
    """Smoke test: per-sweep fits → MB + TLS fit over one resonator of the dataset."""
    # Total VNA-output → device-input attenuation [dB] of the measurement setup.
    attenuation_db = temperature_sweep_metadata["input_attenuation_dB"]
    # Film T_c [K] from DC transport.  Held fixed; the fitted gap ratio inherits it.
    T_c = temperature_sweep_metadata["T_c_K"]
    # The highest-frequency resonator is the only one of the three whose
    # base-temperature sweep reaches the unsaturated TLS plateau (n̄ ≈ 0.6
    # photons at the lowest power), so its Pc is measured rather than
    # extrapolated.
    resonator_hz = max(list_resonators(temperature_sweep_dir))
    sweeps = load_temperature_power_directory(
        temperature_sweep_dir,
        input_attenuation_dB=attenuation_db,
        resonator_freq=resonator_hz,
    )
    # All 8 temperatures x 7 powers; a single resonator fits in seconds.
    T, P_vna, f_r, Q_i, Q_c = _collect_per_sweep_fits(sweeps)
    assert T.size >= 20, f"too few good per-sweep fits: {T.size}"

    f_probe = float(np.median(f_r))
    Pc_dbm_bounds = tuple(float(pc_dbm_from_photon_number(n_c, f_probe)) for n_c in _NC_BOUNDS)

    # Gap ratio free, alpha fixed (the two are strongly correlated at fixed T_c).
    # Pinning the ratio at BCS 1.764 with this T_c misfits f_r(T) and Q_i(T),
    # the TLS term absorbs the misfit and Pc runs to its lower bound.
    result = fit_resonator_sweep(
        temperatures=T,
        f_r=f_r,
        Q_i=Q_i,
        Q_c=Q_c,
        powers_vna_dbm=P_vna,
        input_attenuation_dB=attenuation_db,
        T_c=T_c,
        f_probe=f_probe,
        fit_bcs_ratio=True,
        alpha_init=1.0,
        bcs_ratio_init=1.5,
        gamma_ratio_init=0.01,
        F_tan_delta_init=1e-5,
        Pc_dbm_init=float(pc_dbm_from_photon_number(_NC_INIT, f_probe)),
        Pc_dbm_bounds=Pc_dbm_bounds,
    )
    assert result.success
    assert result.params_at_bounds == ()
    assert result.mode in ("T", "TP")
    assert result.F_tan_delta >= 0.0
    assert result.Q_i_floor > 1e3  # positive, not absurdly small
    assert -150.0 < result.Pc_dbm < 0.0
