"""Integral kernels of the method of moments on a uniform grid of rectangular cells."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import scipy.constants as _const
import scipy.fft as _fft
from numpy.typing import NDArray

from mkidtools.em._ops import signed_offsets

__all__ = [
    "cell_inverse_distance",
    "cell_inverse_distance_at_height",
    "height_correction_stencil",
    "potential_kernel_spectrum",
    "potential_precond_spectrum",
]

EPS0: float = _const.epsilon_0

#: Beyond this distance, in units of the larger cell side, the kernel uses its multipole form.
R_SWITCH: float = 64.0


def _F(x: NDArray, y: NDArray) -> NDArray:
    """Antiderivative of 1/√(x² + y²) in x and y: x·asinh(y/|x|) + y·asinh(x/|y|)."""
    ax, ay = np.abs(x), np.abs(y)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(ax == 0, 0.0, x * np.arcsinh(y / np.where(ax == 0, 1.0, ax)))
        b = np.where(ay == 0, 0.0, y * np.arcsinh(x / np.where(ay == 0, 1.0, ay)))
    return a + b


def cell_inverse_distance(
    X: NDArray, Y: NDArray, hx: float, hy: float, *, r_switch: float = R_SWITCH
) -> NDArray:
    """Integral of ``1/|r − r′|`` over a ``hx × hy`` cell centred on the origin, at ``r = (X, Y)``.

    Parameters
    ----------
    X, Y : array_like
        Field-point offsets from the cell centre [m], broadcast together.
    hx, hy : float
        Cell sides [m].
    r_switch : float, optional
        Use the multipole form beyond ``r_switch·max(hx, hy)``.

    Returns
    -------
    ndarray
        The integral [m] (area over distance).

    Notes
    -----
    Near the cell, the exact value ``F(x₂,y₂) − F(x₁,y₂) − F(x₂,y₁) + F(x₁,y₁)``, with
    ``F(x, y) = x asinh(y/|x|) + y asinh(x/|y|)``. Far away this difference loses about
    ``log₁₀(R/h)²`` digits to cancellation, so beyond ``r_switch`` cells the expansion

        A/R + A[hx²(2X² − Y²) + hy²(2Y² − X²)]/(24R⁵),   A = hx·hy,

    is used. Its first neglected term is of relative size (h/R)⁴, about 6e-8 at the switch.
    """
    X, Y = np.broadcast_arrays(np.asarray(X, dtype=float), np.asarray(Y, dtype=float))
    R2 = X * X + Y * Y
    far = (r_switch * max(hx, hy)) ** 2 < R2
    out = np.empty(X.shape)
    if np.any(~far):
        x, y = X[~far], Y[~far]
        x1, x2 = x - 0.5 * hx, x + 0.5 * hx
        y1, y2 = y - 0.5 * hy, y + 0.5 * hy
        out[~far] = _F(x2, y2) - _F(x1, y2) - _F(x2, y1) + _F(x1, y1)
    if np.any(far):
        x, y, r2 = X[far], Y[far], R2[far]
        r = np.sqrt(r2)
        A = hx * hy
        num = hx * hx * (2 * x * x - y * y) + hy * hy * (2 * y * y - x * x)
        quad = num / (24.0 * r2 * r2 * r)
        out[far] = A / r + A * quad
    return out


def _F_z(x: NDArray, y: NDArray, z: float) -> NDArray:
    """Antiderivative of 1/√(x² + y² + z²) in x and y, up to terms in x or y alone:
    x·asinh(y/√(x² + z²)) + y·asinh(x/√(y² + z²)) − z·atan(xy/(zR)), R = √(x² + y² + z²)."""
    if z == 0.0:
        return _F(x, y)
    R = np.sqrt(x * x + y * y + z * z)
    return (
        x * np.arcsinh(y / np.sqrt(x * x + z * z))
        + y * np.arcsinh(x / np.sqrt(y * y + z * z))
        - z * np.arctan(x * y / (z * R))
    )


def cell_inverse_distance_at_height(
    X: NDArray, Y: NDArray, hx: float, hy: float, z: float
) -> NDArray:
    """Integral of ``1/|r − r′|`` over a ``hx × hy`` cell centred on the origin, seen from a point
    at in-plane offset ``(X, Y)`` and height ``z`` above it.

    Parameters
    ----------
    X, Y : array_like
        In-plane offsets of the field point from the cell centre [m], broadcast together.
    hx, hy : float
        Cell sides [m].
    z : float
        Height of the field point above the cell's plane [m]; zero gives
        :func:`cell_inverse_distance` (exact form, no multipole switch).

    Returns
    -------
    ndarray
        The integral [m].

    Notes
    -----
    Exact: ``F(x₂,y₂) − F(x₁,y₂) − F(x₂,y₁) + F(x₁,y₁)`` with ``F`` the antiderivative of
    ``1/√(x² + y² + z²)``. Meant for near-field offsets (tens of cells), where the difference
    loses few digits to cancellation.
    """
    X, Y = np.broadcast_arrays(np.asarray(X, dtype=float), np.asarray(Y, dtype=float))
    x1, x2 = X - 0.5 * hx, X + 0.5 * hx
    y1, y2 = Y - 0.5 * hy, Y + 0.5 * hy
    z = float(z)
    return _F_z(x2, y2, z) - _F_z(x1, y2, z) - _F_z(x2, y1, z) + _F_z(x1, y1, z)


def height_correction_stencil(hx: float, hy: float, z: float, radius: float) -> NDArray:
    """``∫_cell dA′/|r − r′|`` in the plane minus the same at height ``z``, on cell offsets.

    The partial inductance between a face element in the plane and one at height ``z`` is the
    in-plane one minus this difference (times the elements' ``(μ₀/4π)ℓ/w``). The difference
    falls off as ``A z²/(2ρ³)``, so it is kept only within ``radius``.

    Parameters
    ----------
    hx, hy : float
        Cell sides [m].
    z : float
        Height [m].
    radius : float
        Half-size of the stencil [m] (at least one cell).

    Returns
    -------
    ndarray, shape (2·nj + 1, 2·ni + 1)
        Entry ``[nj + dj, ni + di]`` is the difference for an offset of ``(di·hx, dj·hy)`` [m].
    """
    ni = max(1, int(np.ceil(radius / hx)))
    nj = max(1, int(np.ceil(radius / hy)))
    di = np.arange(-ni, ni + 1)[None, :] * hx
    dj = np.arange(-nj, nj + 1)[:, None] * hy
    return cell_inverse_distance_at_height(di, dj, hx, hy, 0.0) - cell_inverse_distance_at_height(
        di, dj, hx, hy, z
    )


@lru_cache(maxsize=8)
def potential_kernel_spectrum(
    padded_shape: tuple[int, int], hx: float, hy: float, eps_eff: float, workers: int
) -> NDArray:
    """Real ``rfft2`` spectrum of the cell potential kernel ``P(Δ)`` on a padded grid.

    ``P(Δ) = ∫_cell dA′/(4πε₀ε_eff|r − r′|)`` [V per C/m²], sampled at the signed offsets of the
    padded FFT grid. Cached, because sweeps reuse the same grid.
    """
    dj = signed_offsets(padded_shape[0])[:, None]
    di = signed_offsets(padded_shape[1])[None, :]
    k = cell_inverse_distance(di * hx, dj * hy, hx, hy) / (4.0 * np.pi * EPS0 * eps_eff)
    spec = _fft.rfft2(k, workers=workers)
    return np.ascontiguousarray(spec.real)


@lru_cache(maxsize=8)
def potential_precond_spectrum(
    padded_shape: tuple[int, int], hx: float, hy: float, eps_eff: float
) -> NDArray:
    """Spectrum of the continuum inverse of the potential kernel, ``2ε₀ε_eff(|k| + k_floor)``.

    The 1/r kernel of a charge sheet has the continuum symbol ``1/(2ε₀ε_eff|k|)``; its inverse,
    with a floor at the box wavenumber, is a symmetric positive-definite preconditioner for the
    method of moments. (The DFT of the sampled cell kernel tends to the continuum symbol, so no
    area factor is needed.)
    """
    ky = 2.0 * np.pi * _fft.fftfreq(padded_shape[0], d=hy)
    kx = 2.0 * np.pi * _fft.rfftfreq(padded_shape[1], d=hx)
    k = np.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)
    k_floor = 2.0 * np.pi / max(padded_shape[0] * hy, padded_shape[1] * hx)
    return np.ascontiguousarray(2.0 * EPS0 * eps_eff * (k + k_floor))


@lru_cache(maxsize=16)
def inverse_distance_spectrum(
    padded_shape: tuple[int, int], hx: float, hy: float, scale: float, workers: int
) -> NDArray:
    """Real ``rfft2`` spectrum of ``scale · ∫_cell dA′/|r − r′|`` sampled on a padded grid.

    Used for the partial inductances of face elements, ``(μ₀/4π)(ℓ/w) ∫ dA′/|r − r′|``.
    """
    dj = signed_offsets(padded_shape[0])[:, None]
    di = signed_offsets(padded_shape[1])[None, :]
    k = scale * cell_inverse_distance(di * hx, dj * hy, hx, hy)
    return np.ascontiguousarray(_fft.rfft2(k, workers=workers).real)


@lru_cache(maxsize=8)
def distance_spectrum(padded_shape: tuple[int, int], hx: float, hy: float, workers: int) -> NDArray:
    """Real ``rfft2`` spectrum of the centre-to-centre distance ``|Δr|`` between cells.

    The self term is the mean distance between two random points of one cell, which for a square
    cell of side h is 0.5214·h (computed here by quadrature for rectangular cells).
    """
    dj = signed_offsets(padded_shape[0])[:, None]
    di = signed_offsets(padded_shape[1])[None, :]
    d = np.hypot(di * hx, dj * hy)
    d[0, 0] = _mean_distance_in_cell(hx, hy)
    return np.ascontiguousarray(_fft.rfft2(d, workers=workers).real)


def _mean_distance_in_cell(hx: float, hy: float, n: int = 64) -> float:
    """Mean distance between two independent uniform points of an hx × hy rectangle."""
    # the difference of two uniform points has a triangular density on each axis
    u = (np.arange(n) + 0.5) / n
    dx, dy = hx * u[:, None], hy * u[None, :]
    w = 4.0 * (1.0 - u[:, None]) * (1.0 - u[None, :]) / n**2
    return float(np.sum(w * np.hypot(dx, dy)))
