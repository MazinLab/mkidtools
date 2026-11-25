"""Tests for the parallel S21 fitter and the BLAS-thread helper."""

from __future__ import annotations

import os
import warnings

import numpy as np
import pytest

from mkidtools.data import SweepData
from mkidtools.fitting import fit_s21, fit_s21_many
from mkidtools.simulate import make_s21_sweep
from mkidtools.utils.parallel import BLAS_ENV, default_n_workers, single_threaded_blas


def _sweeps(n: int) -> list[SweepData]:
    return [make_s21_sweep(f_r=5e9 + 2e6 * i, seed=i)[0] for i in range(n)]


def _bad_sweep() -> SweepData:
    # three points cannot constrain an eight-parameter model: fit_s21 raises
    return SweepData(freqs=np.arange(3.0), s21=np.ones(3, complex), temperature=0.01,
                     power_vna_dbm=-70.0)  # fmt: skip


@pytest.mark.unit
def test_single_worker_matches_loop():
    sweeps = _sweeps(3)
    out = fit_s21_many(sweeps, n_workers=1)
    for sweep, fit in zip(sweeps, out, strict=True):
        ref = fit_s21(sweep)
        assert fit.f_r == ref.f_r and fit.Q_i == ref.Q_i


@pytest.mark.integration
def test_parallel_matches_loop_and_restores_environment(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    sweeps = _sweeps(4)
    out = fit_s21_many(sweeps, n_workers=2)
    for sweep, fit in zip(sweeps, out, strict=True):
        ref = fit_s21(sweep)
        assert fit.f_r == ref.f_r and fit.Q_i == ref.Q_i
    assert os.environ["OMP_NUM_THREADS"] == "7"
    assert "MKL_NUM_THREADS" not in os.environ


@pytest.mark.integration
def test_per_sweep_kwargs_and_failures_warn():
    # a = 0.5 is clearly nonlinear, so fit_s21's AIC test keeps the nonlinear model
    sweeps = [make_s21_sweep(a=0.5, seed=1)[0], _bad_sweep()]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fit_s21_many(sweeps, n_workers=2, per_sweep_kwargs=[{"nonlinear": True}, {}])
    assert out[0] is not None and out[0].nonlinear
    assert out[1] is None
    assert any("sweep 1" in str(w.message) for w in caught if w.category is RuntimeWarning)


@pytest.mark.unit
def test_errors_raise_lists_failures():
    with pytest.raises(RuntimeError, match="1 of 1 S21 fits failed"):
        fit_s21_many([_bad_sweep()], n_workers=1, errors="raise")


@pytest.mark.unit
def test_argument_checks():
    assert fit_s21_many([]) == []
    with pytest.raises(ValueError, match="per_sweep_kwargs"):
        fit_s21_many(_sweeps(2), n_workers=1, per_sweep_kwargs=[{}])
    with pytest.raises(ValueError, match="errors"):
        fit_s21_many(_sweeps(1), n_workers=1, errors="ignore")


@pytest.mark.unit
def test_single_threaded_blas_sets_and_restores(monkeypatch):
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "4")
    monkeypatch.delenv("VECLIB_MAXIMUM_THREADS", raising=False)
    with single_threaded_blas():
        assert all(os.environ[k] == v for k, v in BLAS_ENV.items())
    assert os.environ["OPENBLAS_NUM_THREADS"] == "4"
    assert "VECLIB_MAXIMUM_THREADS" not in os.environ


@pytest.mark.unit
def test_default_n_workers_bounds():
    assert default_n_workers(0) == 1
    assert default_n_workers(1) == 1
    assert 1 <= default_n_workers(10_000) <= (os.cpu_count() or 1)
