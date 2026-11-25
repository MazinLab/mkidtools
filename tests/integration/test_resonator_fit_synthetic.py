"""Synthetic round-trip tests for fit_resonator_sweep, one per mode.

Each test:

1. Generates noisy synthetic (f_r, Q_i) data on a (T, P) grid using
   ``predict_fr_qi`` with known ground-truth parameters.  Internal power is
   computed from a constant Q_c and the model-generated Q_i (self-consistent
   to first order) so the fitter's own P_int calculation matches the truth.
2. Calls ``fit_resonator_sweep`` and asserts that the recovered parameters
   are within tolerance of truth.
"""

from __future__ import annotations

import numpy as np
import pytest

from mkidtools.fitting.sweep_fit import fit_resonator_sweep
from mkidtools.models.temperature_model import predict_fr_qi
from mkidtools.models.tls import internal_power_dbm

# Hf-like test parameters (matches the existing temperature-fit test setup).
_T_C = 0.395
_F_PROBE = 5e9
_ALPHA = 0.96
_BCS_RATIO = 1.5
_Q_C = 1e5  # measurement Q_c (constant for these tests)
_ATTENUATION = 50.0  # dB on the input lines


def _self_consistent_truth(
    T: np.ndarray,
    P_vna: np.ndarray | None,
    truth: dict,
    n_iter: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Forward-model Q_i with a few P_int <-> Q_i refinement passes."""
    Q_c_arr = np.full(T.shape, _Q_C)
    P_int = None
    if P_vna is not None:
        P_dev = P_vna - _ATTENUATION
    f_r, Q_i = predict_fr_qi(
        T,
        T_c=_T_C,
        bcs_ratio=truth["bcs_ratio"],
        gamma_ratio=truth["gamma_ratio"],
        f_probe=_F_PROBE,
        f_r_base=_F_PROBE,
        Q_i_floor_inv=truth["Q_i_floor_inv"],
        alpha=truth["alpha"],
    )
    if P_vna is None:
        return f_r, Q_i, None
    for _ in range(n_iter):
        P_int = internal_power_dbm(P_dev, Q_i, Q_c_arr)
        f_r, Q_i = predict_fr_qi(
            T,
            T_c=_T_C,
            bcs_ratio=truth["bcs_ratio"],
            gamma_ratio=truth["gamma_ratio"],
            f_probe=_F_PROBE,
            f_r_base=_F_PROBE,
            Q_i_floor_inv=truth["Q_i_floor_inv"],
            alpha=truth["alpha"],
            powers_int_dbm=P_int,
            F_tan_delta=truth["F_tan_delta"],
            Pc_dbm=truth["Pc_dbm"],
        )
    return f_r, Q_i, P_int


def _add_noise(f_r, Q_i, fr_ppm=0.1, qi_frac=0.02, seed=42):
    rng = np.random.default_rng(seed)
    f_r_n = f_r * (1 + fr_ppm * 1e-6 * rng.standard_normal(f_r.size))
    Q_i_n = Q_i * (1 + qi_frac * rng.standard_normal(Q_i.size))
    return f_r_n, Q_i_n


# ---------------------------------------------------------------------------
# T-only mode  (existing behavior, plus the new entry point)
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_temperature_only_recovers_gamma_and_floor():
    truth = dict(
        gamma_ratio=0.006,
        bcs_ratio=_BCS_RATIO,
        alpha=_ALPHA,
        Q_i_floor_inv=1.0 / 200_000,
        F_tan_delta=0.0,
        Pc_dbm=-60.0,
    )
    T = np.linspace(0.010, 0.250, 15)
    f_r_true, Q_i_true, _ = _self_consistent_truth(T, P_vna=None, truth=truth)
    f_r, Q_i = _add_noise(f_r_true, Q_i_true)

    result = fit_resonator_sweep(
        temperatures=T,
        f_r=f_r,
        Q_i=Q_i,
        T_c=_T_C,
        f_probe=_F_PROBE,
        alpha_init=_ALPHA,
        bcs_ratio_init=_BCS_RATIO,
        fit_alpha=False,
        fit_bcs_ratio=False,
        fit_tls=False,
    )
    assert result.success
    assert result.mode == "T"
    assert np.isclose(result.gamma_ratio, truth["gamma_ratio"], rtol=0.3)
    assert np.isclose(result.Q_i_floor, 1.0 / truth["Q_i_floor_inv"], rtol=0.2)


# ---------------------------------------------------------------------------
# P-only mode  (fixed T, varying power; recovers F·tanδ and Pc)
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_power_only_recovers_fd_and_pc():
    truth = dict(
        gamma_ratio=0.006,
        bcs_ratio=_BCS_RATIO,
        alpha=_ALPHA,
        Q_i_floor_inv=1.0 / 5e5,
        F_tan_delta=1.5e-5,
        Pc_dbm=-70.0,
    )
    P_vna = np.array([-80.0, -75.0, -70.0, -65.0, -60.0, -55.0, -50.0, -45.0, -40.0])
    T = np.full(P_vna.size, 0.030)  # 30 mK, deep TLS regime

    f_r_true, Q_i_true, _ = _self_consistent_truth(T, P_vna=P_vna, truth=truth)
    f_r, Q_i = _add_noise(f_r_true, Q_i_true, fr_ppm=0.05, qi_frac=0.01)

    result = fit_resonator_sweep(
        temperatures=T,
        f_r=f_r,
        Q_i=Q_i,
        Q_c=np.full(T.size, _Q_C),
        powers_vna_dbm=P_vna,
        input_attenuation_dB=_ATTENUATION,
        T_c=_T_C,
        f_probe=_F_PROBE,
        alpha_init=_ALPHA,
        bcs_ratio_init=_BCS_RATIO,
        F_tan_delta_init=1e-5,
        Pc_dbm_init=-80.0,
    )
    assert result.success
    assert result.mode == "P"
    assert np.isclose(result.F_tan_delta, truth["F_tan_delta"], rtol=0.4)
    # Pc recovery is the hardest — the sat curve at fixed T is broad.
    assert abs(result.Pc_dbm - truth["Pc_dbm"]) < 10.0
    assert np.isclose(result.Q_i_floor, 1.0 / truth["Q_i_floor_inv"], rtol=0.3)


# ---------------------------------------------------------------------------
# T+P mode  (full 2D scan; everything fittable)
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_T_and_P_recovers_all_parameters():
    truth = dict(
        gamma_ratio=0.006,
        bcs_ratio=_BCS_RATIO,
        alpha=_ALPHA,
        Q_i_floor_inv=1.0 / 5e5,
        F_tan_delta=1.5e-5,
        Pc_dbm=-70.0,
    )
    T_grid = np.linspace(0.010, 0.250, 10)
    P_grid = np.array([-80.0, -70.0, -60.0, -50.0])
    T2, P2 = np.meshgrid(T_grid, P_grid, indexing="ij")
    T = T2.ravel()
    P_vna = P2.ravel()

    f_r_true, Q_i_true, _ = _self_consistent_truth(T, P_vna=P_vna, truth=truth)
    f_r, Q_i = _add_noise(f_r_true, Q_i_true, fr_ppm=0.05, qi_frac=0.01)

    result = fit_resonator_sweep(
        temperatures=T,
        f_r=f_r,
        Q_i=Q_i,
        Q_c=np.full(T.size, _Q_C),
        powers_vna_dbm=P_vna,
        input_attenuation_dB=_ATTENUATION,
        T_c=_T_C,
        f_probe=_F_PROBE,
        alpha_init=_ALPHA,
        bcs_ratio_init=_BCS_RATIO,
        F_tan_delta_init=1e-5,
        Pc_dbm_init=-80.0,
    )
    assert result.success
    assert result.mode == "TP"
    assert np.isclose(result.gamma_ratio, truth["gamma_ratio"], rtol=0.4)
    assert np.isclose(result.F_tan_delta, truth["F_tan_delta"], rtol=0.4)
    assert abs(result.Pc_dbm - truth["Pc_dbm"]) < 10.0
    assert np.isclose(result.Q_i_floor, 1.0 / truth["Q_i_floor_inv"], rtol=0.3)


@pytest.mark.integration
def test_uncertainties_available_for_TLS_params():
    truth = dict(
        gamma_ratio=0.006,
        bcs_ratio=_BCS_RATIO,
        alpha=_ALPHA,
        Q_i_floor_inv=1.0 / 5e5,
        F_tan_delta=1e-5,
        Pc_dbm=-70.0,
    )
    T_grid = np.linspace(0.010, 0.200, 8)
    P_grid = np.array([-80.0, -65.0, -50.0])
    T2, P2 = np.meshgrid(T_grid, P_grid, indexing="ij")
    T = T2.ravel()
    P_vna = P2.ravel()
    f_r_true, Q_i_true, _ = _self_consistent_truth(T, P_vna=P_vna, truth=truth)
    f_r, Q_i = _add_noise(f_r_true, Q_i_true, fr_ppm=0.05, qi_frac=0.01)

    result = fit_resonator_sweep(
        temperatures=T,
        f_r=f_r,
        Q_i=Q_i,
        Q_c=np.full(T.size, _Q_C),
        powers_vna_dbm=P_vna,
        input_attenuation_dB=_ATTENUATION,
        T_c=_T_C,
        f_probe=_F_PROBE,
        alpha_init=_ALPHA,
        bcs_ratio_init=_BCS_RATIO,
    )
    assert result.success
    summary = result.param_summary()
    for name in ["gamma_ratio", "Q_i_floor_inv", "F_tan_delta", "Pc_dbm"]:
        val, err = summary[name]
        assert err is not None, f"{name} stderr is None"
        assert err > 0, f"{name} stderr is not positive"
