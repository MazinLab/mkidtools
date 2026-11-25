"""Sub-sample readouts of optimal-filter outputs (band-limited interpolation).

An optimal filter applied circularly to a record of N samples (:func:`~mkidtools.pulses.
filters.circular_responses`) gives the filtered trace y[n] on the sample grid.  The stock
response is its largest sample; for a pulse whose filtered peak is narrow the integer-sample
readout loses up to a few per cent of the amplitude depending on where the photon arrived
relative to the sampling clock, which broadens the line.  The readouts here evaluate the
*band-limited* interpolant of y between samples,

    y(x) = Re Σ_k P_k w_k e^{iω_k x},     ω_k = 2πk/N,

with P the rfft of y (bins k = 0 … N//2) and w_k the Hermitian weights (1/N for k = 0 and,
for even N, k = N/2; 2/N otherwise), so y(n) = y[n] at integer n.

Readouts of a filtered trace (all vectorised over events):

- ``max``: y[j], j = argmax_n y[n] (mkidcalculator ``Pulse.compute_responses``,
  ``io/pulse.py`` L868–970,
  https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/io/pulse.py#L868-L970);
- ``vertex``: the value of the parabola through y[j−1], y[j], y[j+1] at its vertex;
- ``cmax``: :func:`cmax_readout`, the Newton maximum of the band-limited y(x) near j;
- ``fixed``: y(τ₀) at the lag τ₀ where the filtered template peaks (:func:`template_lag`);
- ``aligned``: y(τ₀ + δ_e), δ_e the event's arrival offset given by one common reference filter
  (:func:`reference_offset`, :func:`aligned_readout`).

Index convention: positions are *raw circular indices* of ``irfft(P)`` (no mkidcalculator
``pad_back`` advance).  The record index of :func:`circular_responses` is
``(raw − bank.pad_back) mod N``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mkidtools.pulses.filters import FilterBank, parabolic_vertex

__all__ = [
    "READOUTS",
    "interp_weights",
    "filtered_spectrum",
    "eval_bandlimited",
    "cmax_readout",
    "aligned_readout",
    "template_lag",
    "reference_offset",
    "readouts",
]

#: Readout names understood by :func:`readouts`.
READOUTS = ("max", "vertex", "cmax", "fixed", "aligned")


def interp_weights(n_samples: int) -> NDArray[np.float64]:
    """Hermitian weights for evaluating a real trace from its rfft at a fractional index.

    Parameters
    ----------
    n_samples : int
        Record length N [samples].

    Returns
    -------
    ndarray, shape (N//2 + 1,)
        1/N at k = 0 (and k = N/2 for even N), 2/N elsewhere.
    """
    N = int(n_samples)
    w = np.full(N // 2 + 1, 2.0)
    w[0] = 1.0
    if N % 2 == 0:
        w[-1] = 1.0
    return w / N


def filtered_spectrum(
    spectra: Mapping[str, NDArray[np.complex128]], bank: FilterBank, key: str, n_samples: int
) -> NDArray[np.complex128]:
    """rfft of the filtered traces (raw circular index, as :func:`circular_responses`).

    Parameters
    ----------
    spectra : mapping
        Channel → rfft of the traces, shape (n, N//2 + 1).
    bank : FilterBank
    key : str
        Filter key: one of ``bank.channels`` or ``"2d"``.
    n_samples : int
        Record length N.

    Returns
    -------
    ndarray, complex, shape (n, N//2 + 1)
    """
    fsp = bank.spectra(int(n_samples))
    c0, c1 = bank.channels
    if key == "2d":
        return spectra[c0] * fsp["2d"][0] + spectra[c1] * fsp["2d"][1]
    if key not in (c0, c1):
        raise KeyError(f"filter key {key!r} is not one of {bank.channels} or '2d'")
    return spectra[key] * fsp[key]


def eval_bandlimited(
    P: NDArray[np.complex128], tau: ArrayLike, n_samples: int
) -> NDArray[np.float64]:
    """Band-limited value of real traces with rfft P at raw index τ.

    Parameters
    ----------
    P : ndarray, complex, shape (n, N//2 + 1)
        rfft of the traces.
    tau : float or ndarray, shape (n,)
        Raw circular index [samples] (fractional allowed), one for all traces or one each.
    n_samples : int
        Record length N.

    Returns
    -------
    ndarray, shape (n,)
        y(τ) = Re Σ_k P_k w_k exp(2πi k τ/N).
    """
    N = int(n_samples)
    k = np.arange(N // 2 + 1)
    ph = np.exp(2j * np.pi * np.multiply.outer(np.atleast_1d(np.asarray(tau, float)), k) / N)
    return (P * ph * interp_weights(N)).real.sum(axis=-1)


_TAYLOR: dict = {}


def _taylor_tables(N: int, order: int) -> tuple:
    """Signed powers of ω_k (even and odd orders), the N-th roots of unity and 1/m!."""
    if (N, order) not in _TAYLOR:
        om = 2 * np.pi * np.arange(N // 2 + 1) / N
        m = np.arange(order + 1)
        sgn = np.where((m // 2) % 2 == 0, 1.0, -1.0)
        W = om[:, None] ** m[None, :] * sgn[None, :]
        root = np.exp(2j * np.pi * np.arange(N) / N)
        inv_fact = 1.0 / np.array([math.factorial(int(i)) for i in m], dtype=float)
        _TAYLOR[(N, order)] = (
            np.ascontiguousarray(W[:, 0::2]),
            np.ascontiguousarray(W[:, 1::2]),
            root,
            inv_fact,
        )
    return _TAYLOR[(N, order)]


def _argmax_vertex(
    y: NDArray[np.float64],
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Integer argmax j, parabolic offset, y[j] and the vertex value of traces y (n, N)."""
    N = y.shape[-1]
    j = np.argmax(y, axis=1)
    r = np.arange(y.shape[0])
    ym, y0, yp = y[r, (j - 1) % N], y[r, j], y[r, (j + 1) % N]
    frac = parabolic_vertex(ym, y0, yp)
    return j, frac, y0, y0 - 0.25 * (ym - yp) * frac


def cmax_readout(
    P: NDArray[np.complex128],
    j: ArrayLike | None = None,
    frac: ArrayLike | None = None,
    *,
    n_samples: int,
    n_iter: int = 4,
    order: int = 48,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Newton maximum of the band-limited filtered trace near its largest sample.

    Parameters
    ----------
    P : ndarray, complex, shape (n, N//2 + 1)
        rfft of the filtered traces (raw circular index), e.g. :func:`filtered_spectrum`.
    j : ndarray of int, shape (n,), optional
        Integer-sample maximum of each trace.  Default: computed from ``irfft(P)``.
    frac : ndarray, shape (n,), optional
        Parabolic-vertex offset from ``j`` [samples] (the Newton start).  Default: computed.
    n_samples : int
        Record length N [samples].
    n_iter : int, optional
        Newton iterations.  Default 4.
    order : int, optional
        Order of the Taylor expansion about ``j``.  Default 48.

    Returns
    -------
    value : ndarray, shape (n,)
        Band-limited value at the maximum (response units of the filter).
    position : ndarray, shape (n,)
        Raw circular index of the maximum, j + u [samples] (may lie slightly outside
        [0, N); the record index is ``(position − bank.pad_back) mod N``).

    Notes
    -----
    The iteration starts at the parabolic vertex u₀ = ``frac`` and steps by −y′/y″ where
    y″ < 0 (else no step), each step clipped to ±½ sample.
    The derivatives of y(x) = Re Σ_k P_k w_k e^{iω_k x} are taken from its Taylor series about
    the integer maximum, y^{(m)}(j) = Re Σ_k B_k (iω_k)^m with B_k = P_k w_k e^{iω_k j}, which
    costs two real matrix products instead of a complex exponential per iteration.
    |u| ≤ ½ + ½·n_iter (2.5 for the defaults), where the order-48 truncation is < 1e-12
    relative; it equals the direct evaluation to ~1e-14.  The offset from the integer
    maximum is u = position − j.
    """
    N = int(n_samples)
    P = np.asarray(P)
    if j is None or frac is None:
        y = np.fft.irfft(P, N, axis=-1)
        j0, f0, _, _ = _argmax_vertex(y)
        j = j0 if j is None else j
        frac = f0 if frac is None else frac
    j = np.asarray(j, dtype=np.int64)
    We, Wo, root, inv_fact = _taylor_tables(N, order)
    kk = np.arange(N // 2 + 1)
    B = P * interp_weights(N) * root[np.multiply.outer(j, kk) % N]
    C = np.empty((P.shape[0], order + 1))
    C[:, 0::2] = B.real @ We
    C[:, 1::2] = -(B.imag @ Wo)

    def deriv(u: NDArray, d: int) -> NDArray:
        acc = C[:, order] * inv_fact[order - d]
        for m in range(order - 1, d - 1, -1):
            acc = acc * u + C[:, m] * inv_fact[m - d]
        return acc

    u = np.array(frac, dtype=float)
    for _ in range(int(n_iter)):
        d1, d2 = deriv(u, 1), deriv(u, 2)
        step = np.where(d2 < 0, -d1 / np.where(d2 < 0, d2, -1.0), 0.0)
        u = u + np.clip(step, -0.5, 0.5)
    return deriv(u, 0), j + u


def aligned_readout(
    P: NDArray[np.complex128], tau0: float, delta: ArrayLike, n_samples: int
) -> NDArray[np.float64]:
    """Filtered output at a common lag plus each event's reference arrival offset.

    Parameters
    ----------
    P : ndarray, complex, shape (n, N//2 + 1)
        rfft of the filtered traces (raw circular index).
    tau0 : float
        Raw-index lag where this filter's output on the template peaks
        (:func:`template_lag`) [samples].
    delta : float or ndarray, shape (n,)
        Arrival offset of each event from the template, from one common reference filter
        (:func:`reference_offset`) [samples].  ``delta = 0`` gives the ``fixed`` readout.
    n_samples : int
        Record length N.

    Returns
    -------
    ndarray, shape (n,)
        y(τ₀ + δ_e) by band-limited (Fourier) interpolation.

    Notes
    -----
    Evaluated as ((P · e^{2πikδ/N}) · e^{2πikτ₀/N} w_k).real summed over k.  It does not
    search the output of the filter being read, so it has no maximum-selection bias.
    """
    N = int(n_samples)
    kk = np.arange(N // 2 + 1)
    Ef = np.exp(2j * np.pi * kk * float(tau0) / N) * interp_weights(N)
    d = np.asarray(delta, dtype=float)
    if d.ndim == 0 and d == 0.0:
        return (P @ Ef).real
    Ee = np.exp(2j * np.pi * np.multiply.outer(np.atleast_1d(d), kk) / N)
    return ((P * Ee) @ Ef).real


def template_lag(
    bank: FilterBank,
    key: str,
    template_full: Mapping[str, NDArray[np.float64]] | NDArray[np.float64],
) -> float:
    """Raw-index vertex of the filtered full-record template.

    Parameters
    ----------
    bank : FilterBank
    key : str
        Filter key (a channel of the bank or ``"2d"``).
    template_full : mapping or ndarray
        Full-record (length N) template of the bank's two channels: a mapping channel → (N,)
        or an array of shape (2, N) in ``bank.channels`` order.

    Returns
    -------
    float
        j + parabolic offset of the maximum of the filtered template (raw circular index):
        the lag τ₀ that the template alignment fixes (``fixed``/``aligned`` readouts).
    """
    c0, c1 = bank.channels
    if isinstance(template_full, Mapping):
        t = np.array([template_full[c0], template_full[c1]], dtype=np.float64)
    else:
        t = np.asarray(template_full, dtype=np.float64)
    N = t.shape[-1]
    spec = {c0: np.fft.rfft(t[0])[None, :], c1: np.fft.rfft(t[1])[None, :]}
    y = np.fft.irfft(filtered_spectrum(spec, bank, key, N), N, axis=-1)
    j, frac, _, _ = _argmax_vertex(y)
    return float(j[0] + frac[0])


def reference_offset(
    P_ref: NDArray[np.complex128], ref_lag: float, n_samples: int
) -> NDArray[np.float64]:
    """Arrival offset δ_e of each event from the template, by one reference filter.

    Parameters
    ----------
    P_ref : ndarray, complex, shape (n, N//2 + 1)
        rfft of the reference filter's output (raw circular index).
    ref_lag : float
        :func:`template_lag` of the reference filter [samples].
    n_samples : int
        Record length N.

    Returns
    -------
    ndarray, shape (n,)
        (argmax + parabolic vertex) − ``ref_lag``, wrapped to [−N/2, N/2) [samples].
    """
    N = int(n_samples)
    y = np.fft.irfft(P_ref, N, axis=-1)
    j, frac, _, _ = _argmax_vertex(y)
    d = (j + frac) - float(ref_lag)
    return (d + N / 2) % N - N / 2


def readouts(
    P: NDArray[np.complex128],
    n_samples: int,
    which: Sequence[str] = ("max", "vertex", "cmax"),
    *,
    tau0: float | None = None,
    delta: ArrayLike | None = None,
    n_iter: int = 4,
    order: int = 48,
) -> dict[str, NDArray]:
    """Several readouts of the same filtered traces.

    Parameters
    ----------
    P : ndarray, complex, shape (n, N//2 + 1)
        rfft of the filtered traces (raw circular index).
    n_samples : int
        Record length N.
    which : sequence of str
        Subset of :data:`READOUTS`.
    tau0 : float, optional
        Template lag (needed for ``fixed`` and ``aligned``).
    delta : ndarray, shape (n,), optional
        Reference arrival offsets (needed for ``aligned``).
    n_iter, order : int
        :func:`cmax_readout` settings.

    Returns
    -------
    dict
        Readout name → value (n,); plus ``argmax`` (raw integer index j, int64), ``frac``
        (parabolic offset), ``vertex_pos`` (raw j + frac) and, with ``cmax``, ``cmax_pos``
        (raw position of the band-limited maximum).
    """
    bad = set(which) - set(READOUTS)
    if bad:
        raise ValueError(f"unknown readouts {sorted(bad)}; choose from {READOUTS}")
    N = int(n_samples)
    y = np.fft.irfft(P, N, axis=-1)
    j, frac, y0, yv = _argmax_vertex(y)
    out: dict[str, NDArray] = {"argmax": j.astype(np.int64), "frac": frac, "vertex_pos": j + frac}
    if "max" in which:
        out["max"] = y0
    if "vertex" in which:
        out["vertex"] = yv
    if "cmax" in which:
        out["cmax"], out["cmax_pos"] = cmax_readout(
            P, j, frac, n_samples=N, n_iter=n_iter, order=order
        )
    if "fixed" in which or "aligned" in which:
        if tau0 is None:
            raise ValueError("the fixed/aligned readouts need tau0 (template_lag)")
        if "fixed" in which:
            out["fixed"] = aligned_readout(P, tau0, 0.0, N)
        if "aligned" in which:
            if delta is None:
                raise ValueError("the aligned readout needs delta (reference_offset)")
            out["aligned"] = aligned_readout(P, tau0, delta, N)
    return out
