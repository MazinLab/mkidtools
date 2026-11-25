"""Forward model of the resonator field and of the sampled dynamic (ring-down-corrected) inversion.

The exact-state inversion used for the pulses
(``mkidtools.pulses.coordinates.ExactCoordinates``) recovers the resonator state
:math:`w = 1/Q_r + 2iy` from the field :math:`\\zeta = 1 - S_{21}` through

.. math::  w_{dyn} = \\frac{1/\\hat Q_c - (2/\\omega)\\,\\dot\\zeta}{\\zeta},

which is the driven-resonator equation below solved exactly for :math:`w(t)` at each instant.
It holds for any time dependence, not only in steady state (where :math:`\\dot\\zeta = 0`):

.. math::
    \\dot\\zeta = \\frac{\\omega}{2}\\left(1/\\hat Q_c - w(t)\\,\\zeta\\right),\\qquad 1/\\hat Q_c =
    (1 - i\\,\\mathrm{asym})/Q_c.

On sampled data :math:`\\dot\\zeta` is estimated by central differences, which is exact only when
:math:`\\zeta` changes slowly on the sample interval.  Right after a photon hit the field rings up
on the resonator time :math:`2/(\\omega|w|)` (~3.5 us for Q_r = 5e4 at 4.5 GHz) and the
estimator is biased at the percent level for several ring times. A kinetic model is therefore
compared with the data in the *measured* coordinates: its :math:`w(t)` is pushed through this
equation, an optional single-pole anti-alias filter, sampling and the same estimator.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mkidtools.models.quasiparticle import rt_density_ratio

__all__ = ["ring_field", "single_pole", "dynamic_inversion_central", "power_dependent_loss"]


def power_dependent_loss(
    u: ArrayLike,
    n_ref: ArrayLike,
    tls_A: ArrayLike = 0.0,
    tls_nsat: ArrayLike = 1.0,
    qp_invQ0: ArrayLike = 0.0,
    n_h: ArrayLike = np.inf,
    n_d: ArrayLike = np.inf,
    tls: bool = True,
    qp: bool = True,
) -> NDArray:
    """Change of the internal loss with the stored energy, relative to a reference energy.

    Parameters
    ----------
    u : array_like
        Stored energy relative to the reference, :math:`u = \\bar n/\\bar n_{ref} =
        |\\zeta|^2/|\\zeta_{ref}|^2`.
    n_ref : array_like
        Reference photon number :math:`\\bar n_{ref}` (the operating point), in the photon units of
        the
        static fit that supplied the coefficients.
    tls_A : array_like, optional
        Unsaturated TLS loss :math:`A_t` (fractional, i.e. :math:`1/Q`).
    tls_nsat : array_like, optional
        TLS saturation photon number :math:`n_s`.
    qp_invQ0 : array_like, optional
        Low-power quasiparticle loss :math:`1/Q_{qp0}` of the readout-generation model.
    n_h, n_d : array_like, optional
        Heating and direct-generation photon scales of the Rothwarf–Taylor steady state
        (:func:`mkidtools.models.quasiparticle.rt_density_ratio`, r = 0); ``inf`` disables a
        channel.
    tls, qp : bool, optional
        Include the TLS term and the drive-generated quasiparticle term.

    Returns
    -------
    d_invQ : ndarray
        :math:`\\delta(1/Q_i)(u) = L(u\\,\\bar n_{ref}) - L(\\bar n_{ref})` [fractional loss], with
        :math:`L(\\bar n) = A_t/\\sqrt{1 + \\bar n/n_s} + (\\nu(\\bar n) - 1)/Q_{qp0}`.

    Notes
    -----
    This is the static (steady-state) loss curve of a power-sweep fit, evaluated at the
    instantaneous
    stored energy; it assumes the TLS and the drive-generated quasiparticles follow the field
    instantly.  Holding a term at the operating point (``tls=False`` or ``qp=False``) is the
    opposite
    limit (response time long against the pulse).  Units of :math:`\\bar n`, :math:`n_s`,
    :math:`n_h`
    and :math:`n_d` must agree (e.g. all at the power-chain scale).
    """
    u = np.asarray(u, float)
    n_ref = np.asarray(n_ref, float)
    n = np.maximum(u, 0.0) * n_ref
    out = np.zeros(np.broadcast(u, n_ref).shape)
    if tls:
        A = np.asarray(tls_A, float)
        ns = np.asarray(tls_nsat, float)
        out = out + A * (1.0 / np.sqrt(1.0 + n / ns) - 1.0 / np.sqrt(1.0 + n_ref / ns))
    if qp:
        q0 = np.asarray(qp_invQ0, float)
        if np.any(q0 != 0.0):
            nu = rt_density_ratio(n, n_h, 0.0, n_d)
            nu0 = rt_density_ratio(n_ref, n_h, 0.0, n_d)
            out = out + q0 * (np.asarray(nu) - np.asarray(nu0))
    return out


def ring_field(
    w_mid: ArrayLike,
    h: float,
    omega: float,
    iqc: complex | ArrayLike,
    zeta0: ArrayLike,
    ki_pull: ArrayLike | None = None,
    abs2_ref: ArrayLike | None = None,
    state_nl: Callable[[NDArray], NDArray] | None = None,
) -> NDArray:
    """Integrate the driven-resonator field equation with a piecewise-constant state.

    Parameters
    ----------
    w_mid : array_like, complex, shape (M, n)
        Resonator state :math:`w = 1/Q_r + 2iy` on each step (mid-step value), *excluding* the KI
        pull when ``ki_pull`` is given.
    h : float
        Step length [s].
    omega : float or array_like (M,)
        Angular tone frequency [rad/s].
    iqc : complex or array_like (M,)
        :math:`(1 - i\\,\\mathrm{asym})/Q_c`.
    zeta0 : array_like, complex, shape (M,)
        Field at the start.
    ki_pull : array_like (M,), optional
        Kinetic-inductance detuning at the reference energy, :math:`x_{KI}`: adds
        :math:`2i\\,x_{KI}(|\\zeta|^2/|\\zeta_{ref}|^2 - 1)` to ``w`` self-consistently (midpoint
        predictor).
    abs2_ref : array_like (M,), optional
        :math:`|\\zeta_{ref}|^2` for ``ki_pull`` and ``state_nl``.
    state_nl : callable, optional
        A further power-dependent change of the state, ``state_nl(u) -> dw`` (complex, shape (M,))
        with :math:`u = |\\zeta|^2/|\\zeta_{ref}|^2` (shape (M,)), added to ``w`` self-consistently
        with
        the same midpoint predictor as the KI pull.  Use it for a loss (or pull) that follows the
        instantaneous stored energy, e.g. :func:`power_dependent_loss` (real ``dw``: a change of
        :math:`1/Q_i`).  It must vanish at ``u = 1`` for the reference state to be stationary.
        Requires ``abs2_ref``.  Default: none (the output is then bit-identical to the model
        without this option).

    Returns
    -------
    zeta : ndarray, complex, shape (M, n + 1)
        Field at the step boundaries.

    Notes
    -----
    Over a step with constant :math:`w` the solution is exact:
    :math:`\\zeta(h) = \\zeta_\\infty + (\\zeta_0 - \\zeta_\\infty)e^{-\\omega w h/2}`,
    :math:`\\zeta_\\infty = \\hat Q_c^{-1}/w`. With the KI pull the state depends on
    :math:`|\\zeta|^2`; it is evaluated at a predicted mid-step field (second order in ``h``).
    """
    w_mid = np.asarray(w_mid, complex)
    M, n = w_mid.shape
    om = np.broadcast_to(np.asarray(omega, float), (M,))
    q = np.broadcast_to(np.asarray(iqc, complex), (M,))
    z = np.array(np.broadcast_to(np.asarray(zeta0, complex), (M,)))
    out = np.empty((M, n + 1), complex)
    out[:, 0] = z
    ki = None if ki_pull is None else np.broadcast_to(np.asarray(ki_pull, float), (M,))
    a2 = None if abs2_ref is None else np.broadcast_to(np.asarray(abs2_ref, float), (M,))
    if state_nl is not None:
        if a2 is None:
            raise ValueError("state_nl needs abs2_ref")
        kiv = np.zeros(M) if ki is None else ki

        def dstate(zz: NDArray) -> NDArray:
            u = np.abs(zz) ** 2 / a2
            return 2j * kiv * (u - 1.0) + np.asarray(state_nl(u), complex)

        for k in range(n):
            w = w_mid[:, k]
            wp = w + dstate(z)
            zi = q / wp
            zh = zi + (z - zi) * np.exp(-0.25 * om * wp * h)
            w = w + dstate(zh)
            zi = q / w
            z = zi + (z - zi) * np.exp(-0.5 * om * w * h)
            out[:, k + 1] = z
        return out
    for k in range(n):
        w = w_mid[:, k]
        if ki is not None:
            wp = w + 2j * ki * (np.abs(z) ** 2 / a2 - 1.0)
            zi = q / wp
            zh = zi + (z - zi) * np.exp(-0.25 * om * wp * h)
            w = w + 2j * ki * (np.abs(zh) ** 2 / a2 - 1.0)
        zi = q / w
        z = zi + (z - zi) * np.exp(-0.5 * om * w * h)
        out[:, k + 1] = z
    return out


def single_pole(x: ArrayLike, h: float, tau: float) -> NDArray:
    """Causal single-pole low-pass along the last axis (trapezoidal input, exact pole).

    Parameters
    ----------
    x : array_like
        Signal on a uniform grid (last axis), real or complex.
    h : float
        Grid step [s].
    tau : float
        Filter time constant [s]; ``tau <= 0`` returns ``x`` unchanged.

    Returns
    -------
    y : ndarray
        Filtered signal, starting at ``x[..., 0]`` (settled before the grid).

    Notes
    -----
    :math:`y_{k+1} = a y_k + (1 - a)(x_k + x_{k+1})/2`, :math:`a = e^{-h/\\tau}`.  The group delay
    :math:`\\tau` is absorbed by onset alignment; what matters is the shape change for
    :math:`t \\lesssim 5\\tau`.
    """
    x = np.asarray(x)
    if tau <= 0:
        return x
    a = np.exp(-h / tau)
    y = np.empty_like(x)
    y[..., 0] = x[..., 0]
    for k in range(x.shape[-1] - 1):
        y[..., k + 1] = a * y[..., k] + (1 - a) * 0.5 * (x[..., k] + x[..., k + 1])
    return y


def dynamic_inversion_central(
    zeta: ArrayLike, dt: float, omega: float | ArrayLike, iqc: complex | ArrayLike
) -> NDArray:
    """Sampled dynamic inversion with central differences (interior samples only).

    Parameters
    ----------
    zeta : array_like, complex, shape (M, n)
        Sampled field.
    dt : float
        Sample interval [s].
    omega : float or array_like (M,)
        Angular tone frequency [rad/s].
    iqc : complex or array_like (M,)
        :math:`(1 - i\\,\\mathrm{asym})/Q_c`.

    Returns
    -------
    w : ndarray, complex, shape (M, n - 2)
        :math:`[\\hat Q_c^{-1} - (2/\\omega)(\\zeta_{k+1} - \\zeta_{k-1})/(2dt)]/\\zeta_k` for k = 1
        .. n-2, the estimator of ``ExactCoordinates`` (``numpy.gradient`` interior).
    """
    z = np.asarray(zeta, complex)
    om = np.asarray(omega, float)
    q = np.asarray(iqc, complex)
    if om.ndim:
        om = om[:, None]
    if q.ndim:
        q = q[:, None]
    d = (z[:, 2:] - z[:, :-2]) / (2 * dt)
    return (q - (2.0 / om) * d) / z[:, 1:-1]
