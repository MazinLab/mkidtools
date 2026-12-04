"""Numerical kernels behind the solver's backend boundary.

Everything that dominates the run time of :mod:`mkidtools.em` lives here: zero-padded FFT
convolution with a translation-invariant kernel, and a preconditioned conjugate-gradient solver.
They act on full-grid arrays (zero outside the metal) rather than on gathered vectors, and use only
array operations that have direct equivalents in GPU array libraries. A GPU backend can then replace
this module without touching the physics code.

Thread use
----------
``scipy.fft`` runs with :func:`fft_workers` threads. That is every CPU core by default, one
inside worker processes started under :func:`mkidtools.utils.parallel.single_threaded_blas`
(``OMP_NUM_THREADS=1``), or the value of the ``MKIDTOOLS_FFT_WORKERS`` environment variable.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import scipy.fft as _fft
from numpy.typing import NDArray

from mkidtools.em.errors import ConvergenceError

__all__ = ["Convolution2D", "PCGResult", "fft_workers", "pcg", "signed_offsets"]


def fft_workers() -> int:
    """Number of threads for ``scipy.fft``.

    Returns
    -------
    int
        ``MKIDTOOLS_FFT_WORKERS`` if set; 1 if ``OMP_NUM_THREADS`` is ``"1"`` (single-threaded
        worker processes); otherwise the number of CPU cores.
    """
    env = os.environ.get("MKIDTOOLS_FFT_WORKERS")
    if env:
        return max(1, int(env))
    if os.environ.get("OMP_NUM_THREADS") == "1":
        return 1
    return os.cpu_count() or 1


def signed_offsets(n: int) -> NDArray[np.int64]:
    """Signed grid offsets of the indices of a length-``n`` FFT axis.

    Index ``m`` maps to ``m`` for ``m <= n // 2`` and to ``m − n`` otherwise, so a kernel sampled
    at these offsets and transformed gives circular convolution with the kernel centred on index 0.

    Parameters
    ----------
    n : int
        FFT length.

    Returns
    -------
    ndarray of int64
    """
    m = np.arange(n, dtype=np.int64)
    return np.where(m <= n // 2, m, m - n)


class Convolution2D:
    """Aperiodic (or partly periodic) 2-D convolution of grid arrays with a fixed kernel.

    Computes ``y[j, i] = Σ_{j′, i′} k(j − j′, i − i′) x[j′, i′]`` for arrays of shape ``(ny, nx)``
    (or a stack ``(..., ny, nx)``), with ``k`` given at integer cell offsets.

    Parameters
    ----------
    kernel : callable or ndarray
        Either ``kernel(dj, di) -> values`` evaluated on broadcast integer offset arrays, or the
        kernel already sampled on the padded FFT grid (shape :attr:`padded_shape`, offsets as in
        :func:`signed_offsets`).
    shape : tuple of int
        Grid shape ``(ny, nx)``.
    periodic : tuple of bool, optional
        Per axis (y, x): convolve circularly with period ``n`` along that axis. The kernel must
        then already contain the periodic image sum along it.
    workers : int, optional
        FFT threads; default :func:`fft_workers`.

    Notes
    -----
    Non-periodic axes are zero-padded to ``next_fast_len(2n − 1)``, which makes the circular
    convolution equal to the aperiodic one on the grid. When the sampled kernel is even in both
    offsets its spectrum is real and is stored as float64, halving the memory and the work of each
    product.
    """

    def __init__(
        self,
        kernel: Callable[[NDArray, NDArray], NDArray] | NDArray,
        shape: tuple[int, int],
        *,
        periodic: tuple[bool, bool] = (False, False),
        workers: int | None = None,
    ) -> None:
        ny, nx = (int(shape[0]), int(shape[1]))
        if ny < 1 or nx < 1:
            raise ValueError("grid shape must be positive")
        self.shape = (ny, nx)
        self.periodic = (bool(periodic[0]), bool(periodic[1]))
        self.padded_shape = self.padded_shape_for(self.shape, self.periodic)
        self.workers = fft_workers() if workers is None else int(workers)
        if kernel is None:            # spectrum supplied by from_spectrum
            return
        if callable(kernel):
            dj = signed_offsets(self.padded_shape[0])[:, None]
            di = signed_offsets(self.padded_shape[1])[None, :]
            k = np.asarray(kernel(dj, di), dtype=float)
            k = np.broadcast_to(k, self.padded_shape)
        else:
            k = np.asarray(kernel, dtype=float)
            if k.shape != self.padded_shape:
                raise ValueError(
                    f"sampled kernel must have shape {self.padded_shape}, got {k.shape}"
                )
        spec = _fft.rfft2(k, workers=self.workers)
        scale = float(np.max(np.abs(spec))) or 1.0
        if np.max(np.abs(spec.imag)) <= 1e-12 * scale:
            spec = np.ascontiguousarray(spec.real)
        self.spectrum = spec

    @classmethod
    def from_spectrum(
        cls,
        spectrum: NDArray,
        shape: tuple[int, int],
        *,
        periodic: tuple[bool, bool] = (False, False),
        workers: int | None = None,
    ) -> Convolution2D:
        """Build from a precomputed ``rfft2`` spectrum of the kernel on the padded grid.

        Parameters
        ----------
        spectrum : ndarray
            Real or complex array of shape ``(Py, Px // 2 + 1)``, where ``(Py, Px)`` is the padded
            shape this class would choose for ``shape`` and ``periodic``.
        shape, periodic, workers
            As for the constructor.
        """
        obj = cls(None, shape, periodic=periodic, workers=workers)  # type: ignore[arg-type]
        expected = (obj.padded_shape[0], obj.padded_shape[1] // 2 + 1)
        if spectrum.shape != expected:
            raise ValueError(f"spectrum must have shape {expected}, got {spectrum.shape}")
        obj.spectrum = spectrum
        return obj

    @staticmethod
    def padded_shape_for(
        shape: tuple[int, int], periodic: tuple[bool, bool] = (False, False)
    ) -> tuple[int, int]:
        """The padded FFT shape used for a grid of ``shape``."""
        return tuple(
            int(n) if per else _fft.next_fast_len(2 * int(n) - 1, real=True)
            for n, per in zip(shape, periodic, strict=True)
        )

    def __call__(self, x: NDArray) -> NDArray:
        """Convolve ``x`` (shape ``(..., ny, nx)``) with the kernel; returns the same shape."""
        x = np.asarray(x, dtype=float)
        if x.shape[-2:] != self.shape:
            raise ValueError(f"expected trailing shape {self.shape}, got {x.shape[-2:]}")
        X = _fft.rfft2(x, s=self.padded_shape, axes=(-2, -1), workers=self.workers)
        X *= self.spectrum
        y = _fft.irfft2(X, s=self.padded_shape, axes=(-2, -1), workers=self.workers)
        return y[..., : self.shape[0], : self.shape[1]]


@dataclass
class PCGResult:
    """Result of :func:`pcg`.

    Attributes
    ----------
    x : ndarray
        Solution estimate.
    residual : ndarray
        Recurrence residual ``b − A x`` (equal to the true residual up to rounding).
    iterations : int
        Iterations performed.
    residual_norm : float
        ``‖residual‖₂``.
    converged : bool
        Whether ``residual_norm <= max(rtol‖b‖, atol)``.
    """

    x: NDArray
    residual: NDArray
    iterations: int
    residual_norm: float
    converged: bool


def _dot(a: NDArray, b: NDArray) -> float:
    return float(np.vdot(a.ravel(), b.ravel()).real)


def pcg(
    apply_A: Callable[[NDArray], NDArray],
    b: NDArray,
    *,
    x0: NDArray | None = None,
    precond: Callable[[NDArray], NDArray] | None = None,
    rtol: float = 1e-8,
    atol: float = 0.0,
    maxiter: int = 2000,
    raise_on_failure: bool = True,
) -> PCGResult:
    """Preconditioned conjugate gradients for a symmetric positive-definite operator.

    Parameters
    ----------
    apply_A : callable
        ``apply_A(x)`` returns ``A x`` for an array shaped like ``b``.
    b : ndarray
        Right-hand side, any shape (full-grid arrays are fine: keep them zero outside the mask
        and make ``apply_A`` and ``precond`` do the same).
    x0 : ndarray, optional
        Initial guess (warm start); zero by default.
    precond : callable, optional
        ``precond(r)`` returns ``M⁻¹ r`` for a symmetric positive-definite ``M``.
    rtol, atol : float, optional
        Stop when ``‖r‖₂ <= max(rtol‖b‖₂, atol)``.
    maxiter : int, optional
        Maximum number of iterations.
    raise_on_failure : bool, optional
        Raise :class:`~mkidtools.em.errors.ConvergenceError` when the tolerance is not met
        (default); otherwise return with ``converged=False``.

    Returns
    -------
    PCGResult

    Raises
    ------
    ConvergenceError
        If the tolerance is not reached, or if ``A`` or ``M`` is found not to be positive definite.

    Notes
    -----
    Standard PCG (Saad, *Iterative Methods for Sparse Linear Systems*, Alg. 9.1). It returns the
    residual vector, which callers use for the second-order-accurate energy estimate
    ``xᵀb ≈ xᵀ A x + xᵀ r``.
    """
    b = np.asarray(b, dtype=float)
    bnorm = float(np.sqrt(_dot(b, b)))
    tol = max(rtol * bnorm, atol)
    if x0 is None:
        x = np.zeros_like(b)
        r = b.copy()
    else:
        x = np.array(x0, dtype=float, copy=True)
        r = b - apply_A(x)
    rnorm = float(np.sqrt(_dot(r, r)))
    if rnorm <= tol:
        return PCGResult(x, r, 0, rnorm, True)
    z = precond(r) if precond is not None else r
    rz = _dot(r, z)
    if rz <= 0:
        raise ConvergenceError("preconditioner is not positive definite")
    p = z.copy()
    it = 0
    while it < maxiter:
        it += 1
        Ap = apply_A(p)
        pAp = _dot(p, Ap)
        if pAp <= 0:
            raise ConvergenceError(f"operator is not positive definite (pᵀAp = {pAp:.3e})")
        alpha = rz / pAp
        x += alpha * p
        r -= alpha * Ap
        rnorm = float(np.sqrt(_dot(r, r)))
        if rnorm <= tol:
            return PCGResult(x, r, it, rnorm, True)
        z = precond(r) if precond is not None else r
        rz_new = _dot(r, z)
        if rz_new <= 0:
            raise ConvergenceError("preconditioner is not positive definite")
        p *= rz_new / rz
        p += z
        rz = rz_new
    if raise_on_failure:
        raise ConvergenceError(
            f"PCG did not converge in {maxiter} iterations: ‖r‖ = {rnorm:.3e} > {tol:.3e}"
        )
    return PCGResult(x, r, it, rnorm, False)
