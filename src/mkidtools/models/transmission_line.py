"""Lossless transmission-line cascades: ABCD matrices and S-parameters.

A section of lossless line with impedance Z, length l and phase velocity v has, at frequency f,
the transfer (ABCD) matrix

    [[cos βl,          j Z sin βl],
     [j sin(βl) / Z,   cos βl    ]],    β = 2πf/v,

relating the voltage and current at its input to those at its output (current flowing into the
input and out of the output). A chain of sections multiplies their matrices in order, the first
section at port 1. The S-parameters between real port impedances Z₀₁ (port 1) and Z₀₂ (port 2)
follow from the chain's matrix [[A, B], [C, D]] with ``Δ = A Z₀₂ + B + C Z₀₁Z₀₂ + D Z₀₁``:

    S11 = (A Z₀₂ + B − C Z₀₁Z₀₂ − D Z₀₁)/Δ,    S12 = 2(AD − BC)√(Z₀₁Z₀₂)/Δ,
    S21 = 2√(Z₀₁Z₀₂)/Δ,                        S22 = (−A Z₀₂ + B − C Z₀₁Z₀₂ + D Z₀₁)/Δ.

The time convention is ``e^{jωt}``: a matched line of electrical length βl has ``S21 = e^{−jβl}``.
Together with :func:`mkidtools.em.loaded_line_parameters` (per-period Z and v of a loaded
feedline) this gives the feedline's transmission away from the resonances, for example the
ripple from an uneven loading along the line.

References
----------
- D. M. Pozar, *Microwave Engineering*, 4th ed. (Wiley, 2011), Secs. 4.4 and 2.4.
- D. A. Frickey, "Conversions between S, Z, Y, h, ABCD, and T parameters which are valid for
  complex source and load impedances", IEEE Trans. Microw. Theory Tech. 42, 205 (1994).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["abcd_to_s", "cascade_abcd", "cascade_s_parameters", "line_abcd"]


def line_abcd(f: ArrayLike, Z: float, length: float, v: float) -> NDArray[np.complex128]:
    """ABCD matrix of one lossless line section.

    Parameters
    ----------
    f : array_like
        Frequency [Hz].
    Z : float
        Characteristic impedance [Ω].
    length : float
        Length [m].
    v : float
        Phase velocity [m/s].

    Returns
    -------
    ndarray, shape f.shape + (2, 2)
        ``[[cos βl, jZ sin βl], [j sin(βl)/Z, cos βl]]`` with ``β = 2πf/v``.

    References
    ----------
    - D. M. Pozar, *Microwave Engineering*, 4th ed. (Wiley, 2011), Table 4.1.
    """
    f = np.asarray(f, dtype=float)
    theta = 2.0 * np.pi * f * length / v
    c, s = np.cos(theta), np.sin(theta)
    out = np.empty(f.shape + (2, 2), dtype=complex)
    out[..., 0, 0] = c
    out[..., 0, 1] = 1j * Z * s
    out[..., 1, 0] = 1j * s / Z
    out[..., 1, 1] = c
    return out


def cascade_abcd(
    f: ArrayLike, Z: ArrayLike, length: ArrayLike, v: ArrayLike
) -> NDArray[np.complex128]:
    """ABCD matrix of a chain of lossless line sections, the first at port 1.

    Parameters
    ----------
    f : array_like
        Frequency [Hz].
    Z : array_like, shape (n,)
        Characteristic impedance of every section [Ω].
    length : float or array_like, shape (n,)
        Length of every section [m].
    v : float or array_like, shape (n,)
        Phase velocity of every section [m/s].

    Returns
    -------
    ndarray, shape f.shape + (2, 2)
        The product of the sections' matrices (:func:`line_abcd`).

    References
    ----------
    - D. M. Pozar, *Microwave Engineering*, 4th ed. (Wiley, 2011), Sec. 4.4.
    """
    f = np.asarray(f, dtype=float)
    Z, length, v = np.broadcast_arrays(
        np.atleast_1d(np.asarray(Z, dtype=float)),
        np.atleast_1d(np.asarray(length, dtype=float)),
        np.atleast_1d(np.asarray(v, dtype=float)),
    )
    if Z.ndim != 1:
        raise ValueError("Z, length and v must be scalars or 1-D arrays of the sections")
    if np.any(Z <= 0) or np.any(v <= 0) or np.any(length < 0):
        raise ValueError("Z and v must be positive and length non-negative")
    out = np.broadcast_to(np.eye(2, dtype=complex), f.shape + (2, 2)).copy()
    for z, ln, vv in zip(Z, length, v, strict=True):
        out = out @ line_abcd(f, z, ln, vv)
    return out


def abcd_to_s(
    abcd: ArrayLike, Z0: float = 50.0, Z0_out: float | None = None
) -> NDArray[np.complex128]:
    """S-parameters of a two-port from its ABCD matrix, between real port impedances.

    Parameters
    ----------
    abcd : array_like, shape (..., 2, 2)
        ABCD matrices.
    Z0 : float, optional
        Impedance of port 1 [Ω].
    Z0_out : float, optional
        Impedance of port 2 [Ω]; default ``Z0``.

    Returns
    -------
    ndarray, shape (..., 2, 2)
        ``[[S11, S12], [S21, S22]]`` (power waves, ``e^{jωt}``).

    References
    ----------
    - D. A. Frickey, IEEE Trans. Microw. Theory Tech. 42, 205 (1994), Table I.
    """
    m = np.asarray(abcd, dtype=complex)
    z1 = float(Z0)
    z2 = z1 if Z0_out is None else float(Z0_out)
    if z1 <= 0 or z2 <= 0:
        raise ValueError("port impedances must be positive")
    A, B, C, D = m[..., 0, 0], m[..., 0, 1], m[..., 1, 0], m[..., 1, 1]
    den = A * z2 + B + C * z1 * z2 + D * z1
    r = np.sqrt(z1 * z2)
    out = np.empty(m.shape, dtype=complex)
    out[..., 0, 0] = (A * z2 + B - C * z1 * z2 - D * z1) / den
    out[..., 0, 1] = 2.0 * (A * D - B * C) * r / den
    out[..., 1, 0] = 2.0 * r / den
    out[..., 1, 1] = (-A * z2 + B - C * z1 * z2 + D * z1) / den
    return out


def cascade_s_parameters(
    f: ArrayLike,
    Z: ArrayLike,
    length: ArrayLike,
    v: ArrayLike,
    Z0: float = 50.0,
    Z0_out: float | None = None,
) -> NDArray[np.complex128]:
    """S-parameters of a chain of lossless line sections between real port impedances.

    Parameters
    ----------
    f : array_like
        Frequency [Hz].
    Z : array_like, shape (n,)
        Characteristic impedance of every section [Ω], the first at port 1.
    length : float or array_like, shape (n,)
        Length of every section [m].
    v : float or array_like, shape (n,)
        Phase velocity of every section [m/s].
    Z0 : float, optional
        Impedance of port 1 [Ω].
    Z0_out : float, optional
        Impedance of port 2 [Ω]; default ``Z0``.

    Returns
    -------
    ndarray, shape f.shape + (2, 2)
        ``[[S11, S12], [S21, S22]]``; ``S[..., 1, 0]`` is S21.

    Examples
    --------
    A loaded feedline from :func:`mkidtools.em.loaded_line_parameters`:

    >>> S = cascade_s_parameters(f, line.Z, line.period, line.phase_velocity)  # doctest: +SKIP
    >>> s21 = S[..., 1, 0]                                                       # doctest: +SKIP

    References
    ----------
    - D. M. Pozar, *Microwave Engineering*, 4th ed. (Wiley, 2011), Secs. 4.3–4.4.
    """
    return abcd_to_s(cascade_abcd(f, Z, length, v), Z0, Z0_out)
