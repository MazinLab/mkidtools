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

**Screening a placement.** To first order in the reflections (single scattering), a chain of
sections reflects

    Γ₁(f) = Σₖ rₖ e^{−2jωτₖ},    rₖ = (Zₖ₊₁ − Zₖ)/(Zₖ₊₁ + Zₖ) ≈ ½ Δln Z,

with τₖ the one-way delay from port 1 to step k. A component of ln Z that varies with period Λ
along the line therefore reflects at its Bragg frequency ``f = v/2Λ``, where the round-trip
phase over one period is 2π. :func:`first_order_reflection` evaluates Γ₁, and
:func:`reflection_screen` compares a placement of the sections with random reorders of the same
sections: a quick test of whether an array's layout order makes the feedline ripple, before
the cascade. Γ₁ equals S11 up to paths with three or more reflections (a path back to port 1
has an odd number), so its relative error grows as |Γ₁|²: a few per cent up to |Γ₁| ≈ 0.3.
Beyond that it still locates strong reflections but overstates them; the cascade gives the
depth.

References
----------
- D. M. Pozar, *Microwave Engineering*, 4th ed. (Wiley, 2011), Secs. 4.4 and 2.4.
- D. A. Frickey, "Conversions between S, Z, Y, h, ABCD, and T parameters which are valid for
  complex source and load impedances", IEEE Trans. Microw. Theory Tech. 42, 205 (1994).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "ReflectionScreen",
    "abcd_to_s",
    "cascade_abcd",
    "cascade_s_parameters",
    "first_order_reflection",
    "line_abcd",
    "random_order_reflection",
    "reflection_screen",
]


def _sections(Z, length, v) -> tuple[NDArray, NDArray, NDArray]:
    """Z, length and v broadcast to 1-D arrays of the sections, checked."""
    Z, length, v = np.broadcast_arrays(
        np.atleast_1d(np.asarray(Z, dtype=float)),
        np.atleast_1d(np.asarray(length, dtype=float)),
        np.atleast_1d(np.asarray(v, dtype=float)),
    )
    if Z.ndim != 1:
        raise ValueError("Z, length and v must be scalars or 1-D arrays of the sections")
    if np.any(Z <= 0) or np.any(v <= 0) or np.any(length < 0):
        raise ValueError("Z and v must be positive and length non-negative")
    return Z, length, v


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
    Z, length, v = _sections(Z, length, v)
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


def _steps(Z, length, v, Z0, Z0_out):
    """Step reflections r, their one-way delays τ [s] and positions x [m] along the line."""
    Z, length, v = _sections(Z, length, v)
    zz = Z
    tau = np.cumsum(length / v)[:-1]
    x = np.cumsum(length)[:-1]
    if Z0 is not None:
        zz = np.concatenate([[float(Z0)], zz])
        tau = np.concatenate([[0.0], tau])
        x = np.concatenate([[0.0], x])
    if Z0_out is not None or Z0 is not None:
        zo = float(Z0 if Z0_out is None else Z0_out)
        zz = np.concatenate([zz, [zo]])
        tau = np.concatenate([tau, [float(np.sum(length / v))]])
        x = np.concatenate([x, [float(np.sum(length))]])
    if np.any(zz <= 0):
        raise ValueError("port impedances must be positive")
    r = (zz[1:] - zz[:-1]) / (zz[1:] + zz[:-1])
    return r, tau, x


def _gamma(f: NDArray, r: NDArray, tau: NDArray) -> NDArray[np.complex128]:
    w = 2.0 * np.pi * f.reshape(-1)
    return (np.exp(-2j * np.outer(w, tau)) @ r).reshape(f.shape)


def first_order_reflection(
    f: ArrayLike,
    Z: ArrayLike,
    length: ArrayLike,
    v: ArrayLike,
    Z0: float | None = None,
    Z0_out: float | None = None,
) -> NDArray[np.complex128]:
    """Reflection of a chain of line sections to first order (single scattering).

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
        Impedance of port 1 [Ω]. With it, the steps from the ports into the chain count; without
        it only the steps between sections do (as if each end were matched to its section).
    Z0_out : float, optional
        Impedance of port 2 [Ω]; default ``Z0``.

    Returns
    -------
    ndarray of complex, shape f.shape
        ``Γ₁(f) = Σₖ rₖ exp(−2jωτₖ)``, with ``rₖ = (Zₖ₊₁ − Zₖ)/(Zₖ₊₁ + Zₖ)`` the reflection of
        step k and τₖ its one-way delay from port 1; equal to S11 of
        :func:`cascade_s_parameters` to first order in the rₖ (``e^{jωt}``).

    Notes
    -----
    Paths with three or more reflections are neglected (a path back to port 1 has an odd
    number), so the relative error is of order ``|Γ₁|²``: a few per cent for ``|Γ₁|`` up to about
    0.3. Where the chain reflects strongly ``|Γ₁|`` can exceed 1.

    References
    ----------
    - D. M. Pozar, *Microwave Engineering*, 4th ed. (Wiley, 2011), Ch. 5 (theory of small
      reflections).
    """
    f = np.asarray(f, dtype=float)
    r, tau, _ = _steps(Z, length, v, Z0, Z0_out)
    return _gamma(f, r, tau)


@dataclass
class ReflectionScreen:
    """First-order reflection of a placement and of random reorders, from
    :func:`reflection_screen`.

    Attributes
    ----------
    f : ndarray
        Frequency [Hz].
    power : ndarray
        ``|Γ₁|²`` of the sections in the order given.
    shuffled : ndarray
        Mean ``|Γ₁|²`` over random reorders of the same sections: the level a random placement
        gives (:func:`random_order_reflection`, or a Monte Carlo average with ``n_shuffles``).
    shuffled_std : ndarray or None
        Standard deviation of ``|Γ₁|²`` over the reorders (Monte Carlo only).
    n_shuffles : int
        Number of reorders; 0 for the exact average.
    steps : ndarray of complex
        Reflection ``rₖ`` of every step between sections, in the order given.
    delays : ndarray
        One-way delay τₖ of every step from port 1 [s].
    positions : ndarray
        Position of every step along the line [m].
    """

    f: NDArray[np.float64]
    power: NDArray[np.float64]
    shuffled: NDArray[np.float64]
    shuffled_std: NDArray[np.float64] | None
    n_shuffles: int
    steps: NDArray[np.float64] = field(repr=False)
    delays: NDArray[np.float64] = field(repr=False)
    positions: NDArray[np.float64] = field(repr=False)

    def ratio(self, f_min: float | None = None, f_max: float | None = None) -> float:
        """Reflected power of the placement over that of a random order, in a band.

        Parameters
        ----------
        f_min, f_max : float, optional
            Band edges [Hz]; default the whole frequency range.

        Returns
        -------
        float
            ``Σ power / Σ shuffled`` over the frequencies in the band: above 1 the placement
            reflects more than a random order, below 1 less.
        """
        sel = np.ones(self.f.shape, bool)
        if f_min is not None:
            sel &= self.f >= f_min
        if f_max is not None:
            sel &= self.f <= f_max
        if not sel.any():
            raise ValueError("no frequencies in the band")
        return float(self.power[sel].sum() / self.shuffled[sel].sum())

    def contributions(self, f0: float) -> tuple[NDArray[np.float64], NDArray[np.complex128]]:
        """Each step's share of Γ₁ at one frequency, to find where a reflection comes from.

        Parameters
        ----------
        f0 : float
            Frequency [Hz], for example a dip of the transmission.

        Returns
        -------
        positions : ndarray
            Position of every step along the line [m].
        terms : ndarray of complex
            ``rₖ exp(−2jω₀τₖ)``; they sum to ``Γ₁(f0)``. Their running sum along the line shows
            the sections over which the reflection builds up.
        """
        return self.positions, self.steps * np.exp(-4j * np.pi * float(f0) * self.delays)


def reflection_screen(
    f: ArrayLike,
    Z: ArrayLike,
    length: ArrayLike,
    v: ArrayLike,
    *,
    n_shuffles: int | None = None,
    seed: int | np.random.Generator | None = None,
) -> ReflectionScreen:
    """Screen a placement of line sections for reflections against random reorders.

    For an array, the sections are the rows of a feedline in their layout order (from
    :func:`mkidtools.em.loaded_line_parameters` or a fit to it). A periodic pattern in the
    order reflects at its Bragg frequency ``v/2Λ``; a random order spreads the same impedance
    variation over all frequencies, and a slowly varying order reflects little.

    Parameters
    ----------
    f : array_like
        Frequency [Hz].
    Z : array_like, shape (n,)
        Characteristic impedance of every section [Ω], in the order along the line.
    length : float or array_like, shape (n,)
        Length of every section [m].
    v : float or array_like, shape (n,)
        Phase velocity of every section [m/s].
    n_shuffles : int, optional
        Average over this many random reorders (each moves a section's Z, length and v together)
        instead of using the exact average over all orders (:func:`random_order_reflection`).
        The Monte Carlo average also gives the spread, ``shuffled_std``.
    seed : int or numpy.random.Generator, optional
        For the reorders.

    Returns
    -------
    ReflectionScreen

    Notes
    -----
    Only the steps between sections count, not those from the ports: they are the same for
    every order up to the end sections, and the cascade (:func:`cascade_s_parameters`) handles
    them. The first-order reflection (:func:`first_order_reflection`) is linear in the steps, so
    ``power`` locates the reflections of a placement and ``ratio`` compares placements; the
    depth of a strong dip needs the cascade. The cost is one product of an (n_f × n) matrix with
    a vector for the placement, and as much for the exact average (``n_shuffles`` products
    with the Monte Carlo average).

    References
    ----------
    - D. M. Pozar, *Microwave Engineering*, 4th ed. (Wiley, 2011), Ch. 5 (theory of small
      reflections) and Sec. 8.1 (periodic structures).
    """
    f = np.asarray(f, dtype=float)
    Z, length, v = _sections(Z, length, v)
    if Z.size < 3:
        raise ValueError("need at least three sections")
    r, tau, x = _steps(Z, length, v, None, None)
    power = np.abs(_gamma(f, r, tau)) ** 2
    if n_shuffles is None:
        return ReflectionScreen(
            f=f, power=power, shuffled=random_order_reflection(f, Z, length, v),
            shuffled_std=None, n_shuffles=0, steps=r, delays=tau, positions=x,
        )
    if n_shuffles < 1:
        raise ValueError("n_shuffles must be at least 1")
    rng = np.random.default_rng(seed)
    acc = np.zeros(f.shape)
    acc2 = np.zeros(f.shape)
    for _ in range(n_shuffles):
        p = rng.permutation(Z.size)
        rs, ts, _ = _steps(Z[p], length[p], v[p], None, None)
        ps = np.abs(_gamma(f, rs, ts)) ** 2
        acc += ps
        acc2 += ps**2
    mean = acc / n_shuffles
    std = np.sqrt(np.maximum(acc2 / n_shuffles - mean**2, 0.0))
    return ReflectionScreen(
        f=f, power=power, shuffled=mean, shuffled_std=std, n_shuffles=int(n_shuffles),
        steps=r, delays=tau, positions=x,
    )


def random_order_reflection(
    f: ArrayLike, Z: ArrayLike, length: ArrayLike, v: ArrayLike, *, chunk: int = 1024
) -> NDArray[np.float64]:
    """Mean first-order reflected power over all orders of the same line sections.

    The level a random placement of an array's rows gives (the reference of
    :func:`reflection_screen`). It depends only on the set of sections, not on their order, so
    for a frequency plan it can be computed once and reused for every candidate placement.

    Parameters
    ----------
    f : array_like
        Frequency [Hz].
    Z : array_like, shape (n,)
        Characteristic impedance of every section [Ω] (n ≥ 3; the order does not matter).
    length : float or array_like, shape (n,)
        Length of every section [m].
    v : float or array_like, shape (n,)
        Phase velocity of every section [m/s].
    chunk : int, optional
        Rows per block of the O(n²) sums (memory ``chunk × n``).

    Returns
    -------
    ndarray, shape f.shape
        ``E|Γ₁(f)|²`` over the n! orders, with ``Γ₁`` as in :func:`first_order_reflection`
        without the port steps.

    Notes
    -----
    With ``g(a, b) = tanh((ln Z_b − ln Z_a)/2)`` the reflection of a step from section a to b,
    and d_b the one-way delay of section b,

        E|Γ₁|² = (1/n) Σ_b q_b + 2/(n(n−1)) Σ_b (q_b − C_b²) cos(2ω d_b),

    where ``q_b = Σ_a g(a, b)²`` and ``C_b = Σ_a g(a, b)``. The first term is the n − 1 steps
    on their own. The second is the pairs of neighbouring steps, which share section b and differ
    in phase by its round trip. Pairs of steps with no section in common average to zero,
    because exchanging the two sections of one step flips its sign. That cancellation is exact
    when all sections have the same delay. Otherwise the phase between such steps depends on the
    sections between them, and the result is approximate: within about 2 % of a Monte Carlo
    average for phase velocities that vary by ±11 % with the loading.
    """
    f = np.asarray(f, dtype=float)
    Z, length, v = _sections(Z, length, v)
    n = Z.size
    if n < 3:
        raise ValueError("need at least three sections")
    x = np.log(Z)
    d = length / v
    C = np.empty(n)
    q = np.empty(n)
    for s in range(0, n, int(chunk)):
        G = np.tanh(0.5 * (x[s:s + chunk, None] - x[None, :]))     # G[b, a] = g(a, b)
        C[s:s + chunk] = G.sum(axis=1)
        q[s:s + chunk] = (G**2).sum(axis=1)
    w = 2.0 * np.pi * f.reshape(-1)
    cross = np.cos(2.0 * np.outer(w, d)) @ (q - C**2)
    return (q.sum() / n + 2.0 / (n * (n - 1)) * cross).reshape(f.shape)
