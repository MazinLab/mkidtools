"""Tests for the synthetic-data generators in mkidtools.simulate (sweeps and power sweeps)."""

from __future__ import annotations

import numpy as np
import pytest

from mkidtools.data import MultiPowerSweep, SweepData
from mkidtools.fitting import fit_s21
from mkidtools.resonator_id import find_resonators_phase
from mkidtools.simulate import (
    example_power_model,
    make_feedline_sweep,
    make_power_sweep,
    make_s21_sweep,
    make_temperature_sweep,
    resonator_s21,
)


@pytest.mark.unit
def test_resonator_s21_depth_and_far_field():
    f_r, Q_i, Q_c = 5e9, 1e5, 5e4
    Q_r = 1 / (1 / Q_i + 1 / Q_c)
    assert resonator_s21(f_r, f_r, Q_i, Q_c) == pytest.approx(1 - Q_r / Q_c)
    assert abs(resonator_s21(f_r * 1.1, f_r, Q_i, Q_c) - 1) < 1e-3


@pytest.mark.unit
def test_make_s21_sweep_is_seeded_and_fit_recovers_truth():
    a, truth = make_s21_sweep(f_r=4.5e9, Q_i=2e5, Q_c=3e4, x_a=1e-6, seed=3)
    b, _ = make_s21_sweep(f_r=4.5e9, Q_i=2e5, Q_c=3e4, x_a=1e-6, seed=3)
    assert isinstance(a, SweepData) and np.array_equal(a.s21, b.s21)
    fit = fit_s21(a)
    linewidth = truth["f_r"] / truth["Q_r"]
    assert abs(fit.f_r - truth["f_r"]) < 1e-3 * linewidth
    assert fit.Q_i == pytest.approx(truth["Q_i"], rel=0.02)
    assert fit.Q_c == pytest.approx(truth["Q_c"], rel=0.02)


@pytest.mark.unit
def test_make_feedline_sweep_resonators_are_found():
    truth = [4.10e9, 4.2537e9, 4.40e9]
    sweep = make_feedline_sweep([(f, 3e5, 3e5) for f in truth], noise=1e-4, seed=1)
    found = sorted(c.freq_hz for c in find_resonators_phase(sweep))
    assert np.allclose(found, truth, rtol=1e-5)


@pytest.mark.unit
def test_make_temperature_sweep_truth_and_tls():
    T = np.linspace(0.05, 0.35, 7)
    sweeps, truth = make_temperature_sweep(T, F_tan_delta=2e-5, seed=2)
    assert [s.temperature for s in sweeps] == pytest.approx(T)
    assert truth["f_r"][0] == pytest.approx(5e9)
    # Mattis-Bardeen: f_r falls and the loss rises at the highest temperatures
    assert truth["f_r"][-1] < truth["f_r"][0]
    assert truth["Q_i"][-1] < truth["Q_i"][0]
    assert truth["P_int_dbm"] is not None and truth["P_int_dbm"].shape == T.shape
    _, no_tls = make_temperature_sweep(T)
    assert no_tls["P_int_dbm"] is None


@pytest.mark.unit
def test_make_power_sweep_keys_and_shapes():
    powers = np.array([-110.0, -100.0, -90.0])
    sweep, sol = make_power_sweep(example_power_model(), powers, input_attenuation_dB=60.0, n_f=101)
    assert isinstance(sweep, MultiPowerSweep)
    assert sorted(sweep.s21_by_power) == pytest.approx(sorted(powers + 60.0))
    assert all(z.shape == (101,) for z in sweep.s21_by_power.values())
    assert sweep.input_attenuation_dB == 60.0


@pytest.mark.unit
def test_example_power_model_switches():
    full = example_power_model()
    bare = example_power_model(tls=False, heating=False)
    assert full.f_r0 == bare.f_r0
    assert getattr(bare, "tls_A_eff", 0.0) == 0.0
    assert getattr(bare, "inv_Q_qp0", 0.0) == 0.0


@pytest.mark.unit
def test_make_temperature_sweep_power_grid_is_consistent():
    T = np.array([0.05, 0.10, 0.20])
    P = [-80.0, -60.0]
    sweeps, truth = make_temperature_sweep(T, power_vna_dbm=P, F_tan_delta=2e-5, seed=4)
    assert len(sweeps) == T.size * len(P)
    # temperature-major order, one entry per sweep
    assert [s.temperature for s in sweeps] == pytest.approx(np.repeat(T, len(P)))
    assert [s.power_vna_dbm for s in sweeps] == pytest.approx(np.tile(P, T.size))
    assert truth["P_vna_dbm"] == pytest.approx(np.tile(P, T.size))
    f = truth["f_r"].reshape(T.size, len(P))
    q = truth["Q_i"].reshape(T.size, len(P))
    # one model evaluation: only the first (T, P) point sits exactly at f_r_base
    assert f[0, 0] == pytest.approx(5e9)
    # higher power saturates the TLS: less TLS loss, and a different TLS frequency shift
    assert np.all(q[:, 1] > q[:, 0])
    assert not np.allclose(f[:, 1], f[:, 0], rtol=1e-9)
