"""Tests for mkidtools.em._ops: FFT convolution and preconditioned conjugate gradients."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import convolve2d

from mkidtools.em import ConvergenceError
from mkidtools.em._ops import Convolution2D, fft_workers, pcg, signed_offsets


def _kernel(dj, di):
    return 1.0 / np.sqrt((dj * 0.7) ** 2 + di**2 + 0.3)


def _direct(x, kfun):
    ny, nx = x.shape
    dj = np.arange(-(ny - 1), ny)[:, None]
    di = np.arange(-(nx - 1), nx)[None, :]
    full = convolve2d(x, kfun(dj, di), mode="full")
    return full[ny - 1 : 2 * ny - 1, nx - 1 : 2 * nx - 1]


@pytest.mark.unit
def test_signed_offsets():
    assert signed_offsets(6).tolist() == [0, 1, 2, 3, -2, -1]
    assert signed_offsets(5).tolist() == [0, 1, 2, -2, -1]


@pytest.mark.unit
def test_convolution_matches_direct_and_batches():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((13, 17))
    conv = Convolution2D(_kernel, x.shape, workers=1)
    assert conv(x) == pytest.approx(_direct(x, _kernel), rel=1e-11, abs=1e-11)
    assert conv.spectrum.dtype == np.float64          # even kernel: real spectrum
    stack = np.stack([x, 2 * x])
    out = conv(stack)
    assert out.shape == stack.shape
    assert out[1] == pytest.approx(2 * out[0], rel=1e-12)
    with pytest.raises(ValueError):
        conv(np.zeros((3, 3)))


@pytest.mark.unit
def test_convolution_asymmetric_kernel_and_sampled_input():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((8, 9))

    def kfun(dj, di):
        return np.exp(-0.3 * (dj - 0.5) ** 2 - 0.2 * di**2) * (1 + 0.1 * di)

    conv = Convolution2D(kfun, x.shape, workers=1)
    assert np.iscomplexobj(conv.spectrum)
    assert conv(x) == pytest.approx(_direct(x, kfun), rel=1e-10, abs=1e-12)
    dj = signed_offsets(conv.padded_shape[0])[:, None]
    di = signed_offsets(conv.padded_shape[1])[None, :]
    conv2 = Convolution2D(kfun(dj, di), x.shape, workers=1)
    assert conv2(x) == pytest.approx(conv(x))
    with pytest.raises(ValueError):
        Convolution2D(np.zeros((3, 3)), x.shape)


@pytest.mark.unit
def test_convolution_periodic_axis():
    rng = np.random.default_rng(2)
    ny, nx = 10, 7
    x = rng.standard_normal((ny, nx))

    def kfun(dj, di):            # kernel already periodic along y with period ny
        return np.cos(2 * np.pi * dj / ny) + 0.5 * np.exp(-np.abs(di))

    conv = Convolution2D(kfun, (ny, nx), periodic=(True, False), workers=1)
    assert conv.padded_shape[0] == ny
    out = conv(x)
    ref = np.zeros_like(x)
    for j in range(ny):
        for i in range(nx):
            jj, ii = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
            ref[j, i] = np.sum(kfun((j - jj) % ny, i - ii) * x)
    assert out == pytest.approx(ref, rel=1e-10, abs=1e-12)


def _spd(n, seed=0, cond=100.0):
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return q @ np.diag(np.geomspace(1.0, cond, n)) @ q.T


@pytest.mark.unit
def test_pcg_solves_and_warm_starts():
    A = _spd(40)
    b = np.arange(40.0)
    res = pcg(lambda v: A @ v, b, rtol=1e-12)
    assert res.converged
    assert A @ res.x == pytest.approx(b, rel=1e-9, abs=1e-9)
    assert res.residual == pytest.approx(b - A @ res.x, abs=1e-8)
    warm = pcg(lambda v: A @ v, b, x0=res.x + 1e-6, rtol=1e-12)
    assert warm.iterations < res.iterations
    jac = pcg(lambda v: A @ v, b, precond=lambda r: r / np.diag(A), rtol=1e-12)
    assert jac.x == pytest.approx(res.x, rel=1e-8)


@pytest.mark.unit
def test_pcg_works_on_grid_arrays_and_zero_rhs():
    A = _spd(12)
    b = np.arange(12.0).reshape(3, 4)
    res = pcg(lambda v: (A @ v.ravel()).reshape(v.shape), b, rtol=1e-12)
    assert res.x.shape == (3, 4)
    zero = pcg(lambda v: v, np.zeros(5))
    assert zero.iterations == 0 and np.all(zero.x == 0)


@pytest.mark.unit
def test_pcg_failures_raise():
    A = _spd(30, cond=1e6)
    b = np.ones(30)
    with pytest.raises(ConvergenceError):
        pcg(lambda v: A @ v, b, maxiter=2, rtol=1e-14)
    res = pcg(lambda v: A @ v, b, maxiter=2, rtol=1e-14, raise_on_failure=False)
    assert not res.converged and res.iterations == 2
    with pytest.raises(ConvergenceError):
        pcg(lambda v: -v, b)
    with pytest.raises(ConvergenceError):
        pcg(lambda v: v, b, precond=lambda r: -r)


@pytest.mark.unit
def test_fft_workers_environment(monkeypatch):
    monkeypatch.setenv("MKIDTOOLS_FFT_WORKERS", "3")
    assert fft_workers() == 3
    monkeypatch.delenv("MKIDTOOLS_FFT_WORKERS")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    assert fft_workers() == 1
    monkeypatch.delenv("OMP_NUM_THREADS")
    assert fft_workers() >= 1
