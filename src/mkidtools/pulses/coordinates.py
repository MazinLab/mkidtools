"""Pluggable coordinate transforms from calibrated S₂₁ timestreams to pulse coordinates.

Every transform maps a block of resonator-only transmission S₂₁ (shape ``(n, T)``, the
output of :meth:`mkidtools.pulses.loop.LoopParams.calibrate`) to a dict of real
``(n, T)`` channels.  The reduction engine treats them uniformly: it builds noise PSDs,
templates, filters and averages for whichever channels a transform returns, so a new
coordinate (e.g. a stored-energy coordinate, to compare its resolving power with that of the
standard ones) is added by writing one class with the :class:`CoordinateTransform` interface.

Two transforms are provided.

**Set (a), mkidcalculator analytic phase and dissipation** (:class:`AnalyticCoordinates`).
With z = S₂₁ = I + iQ, q₀ = Q_r, x the Swenson detuning at the bias tone (computed once),
κ = 1/(1 + 4q₀²x²):

    phase       = −4 q₀ κ · [ (Q + 2Q_c x_a (I − 1)) / (2 Q_c |1 − z|²) − x ],
    dissipation = −2 q₀ κ · [ (I − |z|² + 2Q_c x_a Q) / (Q_c |1 − z|²) − 1/Q_i ],

which is ``mkidcalculator.models.S21.phase_and_dissipation(form='analytic',
fr_reference=False)`` (``models/s21.py`` L258–334,
https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/s21.py#L258-L334)
term by term.

**Set (b), exact resonator state** (:class:`ExactCoordinates`, the Zobrist Θ₂/D₂
inversion of :mod:`mkidtools.models.iq_inversion`).  With ζ = 1 − S₂₁ and
1/Q̂_c = (1 − i·asym)/Q_c, the static inversion is w = (1/Q̂_c)/ζ = 1/Q_r + 2iy and the
dynamic (ring-down corrected) one w = [1/Q̂_c − (2/ω) dζ/dt]/ζ.  Relative to the operating
point w_op = (1/Q̂_c)/ζ_op (ζ_op = noise-record mean of ζ):

    Y   = 10⁶ Re(w − w_op)               = 10⁶ δ(1/Q_i),
    X   = 10⁶ Im(w − w_op)/2             = 10⁶ δy,  y = (f_tone − f_r)/f_r,
    dn  = |ζ|²/|ζ_op|² − 1               = δn̄/n̄_op  (stored energy, exact),
    Xqp = X − 10⁶ x_KI,op · dn           = 10⁶ δx_qp (KI shift removed).

The two sets are related exactly: phase = −4q₀κ(y − x) and dissipation = −2q₀κ(1/Q_i − 1/Q_i,fit),
so set (b) static (X, Y) differs from set (a) only by constant scales and offsets; the new
information is in dn, Xqp and the dynamic channels.

A third transform, :class:`GeometricCoordinates`, gives Zobrist's loop-centred polar
coordinates Θ₁ and D₁ [2]_.

References
----------
.. [1] N. Zobrist, mkidcalculator, https://github.com/zobristnicholas/mkidcalculator
       (GPL-3.0); :class:`AnalyticCoordinates` follows
       ``S21.phase_and_dissipation(form='analytic')``.
.. [2] N. Zobrist et al., J. Astron. Telesc. Instrum. Syst. 7, 010501 (2021),
       arXiv:2012.05192: the loop-centred coordinates Θ₁/D₁ and the inverted-loop
       coordinates Θ₂/D₂.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from mkidtools.pulses.loop import LoopParams

__all__ = [
    "CoordinateTransform",
    "AnalyticCoordinates",
    "ExactCoordinates",
    "GeometricCoordinates",
    "zeta_reference",
]

_EPS = np.finfo(float).eps


@runtime_checkable
class CoordinateTransform(Protocol):
    """Interface of a pulse-coordinate transform.

    Attributes
    ----------
    name : str
        Short set label used as a key prefix in the reduction products (e.g. ``"a"``).
    channels : tuple of str
        Names of the real channels returned by ``__call__``.
    polarity : dict of str to int
        Sign of a photon pulse in each channel (+1 positive-going, −1 negative-going).
        Used for template normalisation; mkidcalculator's phase and dissipation are −1.
    """

    name: str
    channels: tuple[str, ...]
    polarity: dict[str, int]

    def __call__(self, s21: NDArray[np.complex128]) -> dict[str, NDArray[np.float64]]:
        """Map calibrated S₂₁ (any shape, time on the last axis) to real channels."""
        ...

    def describe(self) -> dict:
        """JSON-serialisable description (equations, constants) for provenance."""
        ...


def zeta_reference(s21_rows: NDArray[np.complex128] | list[NDArray[np.complex128]]) -> complex:
    """Operating-point ζ_op = mean of ζ = 1 − S₂₁ over a dark (noise) record.

    Parameters
    ----------
    s21_rows : ndarray or list of ndarray, complex
        Calibrated noise S₂₁ (rows of any length).

    Returns
    -------
    zeta_op : complex
        Sample mean of 1 − S₂₁ (mean of ζ, not of |ζ|: the noise-averaged operating point,
        as :func:`mkidtools.models.iq_inversion.stored_energy_ratio` requires).
    """
    rows = [np.asarray(r) for r in (s21_rows if isinstance(s21_rows, list) else [s21_rows])]
    tot = sum(complex(np.sum(1.0 - r)) for r in rows)
    n = sum(r.size for r in rows)
    return tot / n


class AnalyticCoordinates:
    """Set (a): mkidcalculator's analytic phase and dissipation at a fixed tone.

    Parameters
    ----------
    loop : LoopParams
        Loop-fit parameters (Q_i, Q_c, x_a, f_r, a).
    f_bias : float
        Readout tone [Hz].  The Swenson detuning x(f_bias) is evaluated once here.

    Notes
    -----
    Matches ``mkidcalculator.models.S21.phase_and_dissipation(form='analytic')`` with
    ``fr_reference=False`` operation for operation (``models/s21.py`` L310–331,
    https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/s21.py#L310-L331),
    including the guard |1 − z| < eps → z = 1 − eps.  Both channels are dimensionless ("rad" for the
    phase); a photon pulse is negative-going in both.
    """

    name = "a"
    channels = ("phase", "dissipation")
    polarity = {"phase": -1, "dissipation": -1}

    def __init__(self, loop: LoopParams, f_bias: float) -> None:
        self.loop = loop
        self.f_bias = float(f_bias)
        self.q0 = loop.Q_r
        self.qc = loop.Q_c
        self.qi = loop.Q_i
        self.xa = loop.x_a
        self.x = loop.x_bias(self.f_bias)

    def __call__(self, s21: NDArray[np.complex128]) -> dict[str, NDArray[np.float64]]:
        """Phase and dissipation of calibrated S₂₁ (any shape)."""
        z = np.asarray(s21, dtype=np.complex128)
        one_minus = 1 - z
        bad = np.abs(one_minus) < _EPS
        if np.any(bad):
            z = z.copy()
            z[bad] = 1 - _EPS
            one_minus = 1 - z
        q0, qc, qi, xa, x = self.q0, self.qc, self.qi, self.xa, self.x
        i = z.real
        q = z.imag
        d2 = np.abs(one_minus) ** 2
        dx = (q + 2 * qc * xa * (i - 1)) / (2 * qc * d2) - x
        phase = -4 * q0 / (1 + 4 * q0**2 * x**2) * dx
        dqi_inv = (i - np.abs(z) ** 2 + 2 * qc * xa * q) / (qc * d2) - qi**-1
        dissipation = -2 * q0 / (1 + 4 * q0**2 * x**2) * dqi_inv
        return {"phase": phase, "dissipation": dissipation}

    def describe(self) -> dict:
        """Provenance: constants and equations."""
        return {
            "name": self.name,
            "kind": "mkidcalculator analytic phase/dissipation",
            "f_bias_Hz": self.f_bias,
            "Q_r": self.q0,
            "x_bias": self.x,
            "kappa": 1.0 / (1 + 4 * self.q0**2 * self.x**2),
            "equations": {
                "phase": "-4 q0/(1+4 q0^2 x^2) [ (Q + 2 Qc xa (I-1))/(2 Qc |1-z|^2) - x ]",
                "dissipation": (
                    "-2 q0/(1+4 q0^2 x^2) [ (I - |z|^2 + 2 Qc xa Q)/(Qc |1-z|^2) - 1/Qi ]"
                ),
            },
        }


class GeometricCoordinates:
    """Zobrist's loop-centred polar coordinates Θ₁ and D₁ (arXiv:2012.05192v1, Eqs. 3a–3b).

    Parameters
    ----------
    loop : LoopParams
        Loop fit at the readout power (Q_r, Q_c, x_a).
    zeta_op : complex
        Operating point ζ_op = ⟨1 − S₂₁⟩ over the paired noise record (calibrated).
    f_bias : float, optional
        Readout tone [Hz]; used only by :meth:`describe` for the model reference 1 − S₂₁(f_g).

    Notes
    -----
    In the ζ = 1 − S₂₁ plane the loop is a circle with centre c = Q_r/(2Q_c) − i Q_r x_a and
    radius r = |c|.  With u = ζ − c,

    Θ₁ = unwrap(arg[u · conj(ζ_op − c)])  [rad],   D₁ = |u|/r − 1  (dimensionless).

    Θ₁ is referenced to the operating point (Θ₁(ζ_op) = 0); D₁ is not (D₁(ζ_op) is the
    operating point's depth inside the loop).  Both go negative for an absorbed photon; to
    first order about the static loop, Θ₁ = −4Q_r/(1 + 4Q_r²x²) δx and
    D₁ = −2Q_r/(1 + 4Q_r²x²) δ(1/Q_i) (arXiv:2012.05192v1, Eqs. 4a–4b), the same small-signal
    limit as the analytic set (a).  For large signals they differ: set (a) inverts the
    resonance formula exactly and stays linear in δy and δ(1/Q_i), whereas Θ₁ and D₁ are an
    angle and a radius on the fitted loop, so they compress and saturate (a pure frequency
    shift gives Θ₁ = −2[arctan(2Q_r y) − arctan(2Q_r y_op)], bounded by ±π).  The pair
    (Θ₁, D₁) can be used as the two channels of a 2-D optimal filter.
    """

    name = "g"
    channels = ("theta1", "d1")
    polarity = {"theta1": -1, "d1": -1}

    def __init__(self, loop: LoopParams, zeta_op: complex, f_bias: float | None = None) -> None:
        self.Q = loop.Q_r
        self.Q_c = loop.Q_c
        self.x_a = loop.x_a
        self.c = complex(self.Q / (2 * self.Q_c), -self.Q * self.x_a)
        self.r = abs(self.c)
        self.zeta_op = complex(zeta_op)
        self.ref = np.conj(self.zeta_op - self.c) / abs(self.zeta_op - self.c)  # unit rotation
        self.f_bias = f_bias
        self.loop = loop

    def __call__(self, s21: NDArray[np.complex128]) -> dict[str, NDArray[np.float64]]:
        """Θ₁ and D₁ of calibrated S₂₁ (any shape; Θ₁ is unwrapped along the last axis)."""
        u = (1.0 - np.asarray(s21, dtype=np.complex128)) - self.c
        th = np.angle(u * self.ref)
        th = np.unwrap(th, axis=-1)
        d1 = np.abs(u) / self.r - 1.0
        return {"theta1": th, "d1": d1}

    def describe(self) -> dict:
        """Provenance: loop centre and radius, operating point, model reference."""
        d = {
            "name": self.name,
            "kind": "Zobrist geometric (loop-centred) Theta1/D1",
            "Q": self.Q,
            "Q_c": self.Q_c,
            "x_a": self.x_a,
            "centre_re_im": [self.c.real, self.c.imag],
            "radius": self.r,
            "zeta_op_re_im": [self.zeta_op.real, self.zeta_op.imag],
            "D1_at_op": abs(self.zeta_op - self.c) / self.r - 1.0,
        }
        if self.f_bias is not None:
            lp = self.loop
            iqc = complex(1.0, -lp.asym) / lp.Q_c
            zg = iqc / (1.0 / lp.Q_r + 2j * lp.x_bias(self.f_bias))
            d["zeta_model_re_im"] = [zg.real, zg.imag]
            d["model_ref_angle_vs_op_rad"] = float(
                np.angle((zg - self.c) / (self.zeta_op - self.c))
            )
            d["D1_model_op"] = abs(zg - self.c) / self.r - 1.0
        return d


class ExactCoordinates:
    """Set (b): exact resonator state (Y, X, dn, Xqp), static and ring-down corrected.

    Parameters
    ----------
    Q_c : float
        Coupling quality factor.
    asym : float
        Coupling asymmetry 2 Q_c x_a.
    f_tone : float
        Tone frequency [Hz] (sets ω in the ring-down term).
    sample_rate : float
        Sampling rate [Hz] of the timestreams (for dζ/dt).
    zeta_op : complex
        Operating-point ζ (:func:`zeta_reference` of the paired noise record).
    x_ki_op : float
        KI detuning at the operating point, x_KI,op = n̄_op/n_KI (dimensionless).
    dynamic : bool, optional
        Also return the ring-down-corrected channels ``Y_dyn``, ``X_dyn``, ``Xqp_dyn``.
        Default True.
    scale : float, optional
        Multiplier of δ(1/Q_i) and δy (default 10⁶: ppm).
    x_ki_label : str, optional
        Provenance of ``x_ki_op`` (e.g. ``"PROVISIONAL Swenson a"``).

    Notes
    -----
    Implements the static and dynamic inversions of
    :func:`~mkidtools.models.iq_inversion.invert_s21_state` and
    :func:`~mkidtools.models.iq_inversion.invert_s21_state_dynamic` (dζ/dt by
    second-order central differences along the last axis, ``numpy.gradient``), referenced
    to the operating point, plus the exact stored-energy ratio and KI subtraction
    (:func:`~mkidtools.models.iq_inversion.ki_corrected_detuning`).  Channel
    polarities for an absorbed photon: Y, X, Xqp > 0 (loss up, f_r down); dn is
    bias-dependent and is given polarity +1 nominally.
    """

    name = "b"
    polarity = {"Y": 1, "X": 1, "dn": 1, "Xqp": 1, "Y_dyn": 1, "X_dyn": 1, "Xqp_dyn": 1}

    def __init__(
        self,
        Q_c: float,
        asym: float,
        f_tone: float,
        sample_rate: float,
        zeta_op: complex,
        x_ki_op: float,
        *,
        dynamic: bool = True,
        scale: float = 1e6,
        x_ki_label: str = "",
    ) -> None:
        self.Q_c = float(Q_c)
        self.asym = float(asym)
        self.f_tone = float(f_tone)
        self.sample_rate = float(sample_rate)
        self.zeta_op = complex(zeta_op)
        if self.zeta_op == 0:
            raise ValueError("zeta_op must be nonzero")
        self.x_ki_op = float(x_ki_op)
        self.dynamic = bool(dynamic)
        self.scale = float(scale)
        self.x_ki_label = str(x_ki_label)
        self.iqc = complex(1.0, -self.asym) / self.Q_c
        self.w_op = self.iqc / self.zeta_op
        self.abs2_op = abs(self.zeta_op) ** 2
        self.omega = 2.0 * np.pi * self.f_tone
        self.channels = ("Y", "X", "dn", "Xqp") + (
            ("Y_dyn", "X_dyn", "Xqp_dyn") if self.dynamic else ()
        )

    @classmethod
    def from_loop(
        cls,
        loop: LoopParams,
        f_bias: float,
        sample_rate: float,
        zeta_op: complex,
        x_ki_op: float | None = None,
        **kwargs,
    ) -> ExactCoordinates:
        """Build from loop parameters; ``x_ki_op=None`` uses the provisional Swenson value.

        Parameters
        ----------
        loop : LoopParams
        f_bias : float
            Tone [Hz].
        sample_rate : float
            [Hz].
        zeta_op : complex
            Operating-point ζ.
        x_ki_op : float, optional
            KI detuning at the operating point.  None → :meth:`LoopParams.x_ki_op_swenson`,
            labelled ``"PROVISIONAL: Swenson a"``.
        **kwargs
            Passed to the constructor.

        Returns
        -------
        ExactCoordinates
        """
        if x_ki_op is None:
            x_ki_op = loop.x_ki_op_swenson(f_bias)
            kwargs.setdefault(
                "x_ki_label", "PROVISIONAL: (a/Q_r)/(1+4Q_r^2 x^2) from the Swenson a"
            )
        return cls(loop.Q_c, loop.asym, f_bias, sample_rate, zeta_op, x_ki_op, **kwargs)

    @property
    def tau_c(self) -> complex:
        """Complex ring-down time τ_c = 2/(ω w_op) [s] at the operating point."""
        return complex(2.0 / (self.omega * self.w_op))

    def operating_point(self) -> dict[str, float]:
        """Absolute 1/Q_i, y and |ζ|² at the operating point."""
        return {
            "inv_Qi_op": float(self.w_op.real - 1.0 / self.Q_c),
            "y_op": float(0.5 * self.w_op.imag),
            "abs2_zeta_op": float(self.abs2_op),
            "zeta_op_re": float(self.zeta_op.real),
            "zeta_op_im": float(self.zeta_op.imag),
        }

    def __call__(self, s21: NDArray[np.complex128]) -> dict[str, NDArray[np.float64]]:
        """Exact-state channels of calibrated S₂₁ (time on the last axis)."""
        zeta = 1.0 - np.asarray(s21, dtype=np.complex128)
        dw = self.iqc / zeta
        dw -= self.w_op
        s = self.scale
        out: dict[str, NDArray[np.float64]] = {}
        out["Y"] = s * dw.real
        out["X"] = (0.5 * s) * dw.imag
        del dw
        dn = np.abs(zeta)
        dn *= dn
        dn /= self.abs2_op
        dn -= 1.0
        out["dn"] = dn
        ki = s * self.x_ki_op
        out["Xqp"] = out["X"] - ki * dn
        if self.dynamic:
            # dζ/dt by second-order central differences (numpy.gradient, edge_order=1),
            # then w = [1/Q̂_c − (2/ω) dζ/dt]/ζ, all in place to bound the memory
            d = np.empty_like(zeta)
            h = 1.0 / self.sample_rate
            np.subtract(zeta[..., 2:], zeta[..., :-2], out=d[..., 1:-1])
            d[..., 1:-1] /= 2.0 * h
            d[..., 0] = (zeta[..., 1] - zeta[..., 0]) / h
            d[..., -1] = (zeta[..., -1] - zeta[..., -2]) / h
            d *= -2.0 / self.omega
            d += self.iqc
            d /= zeta
            d -= self.w_op
            out["Y_dyn"] = s * d.real
            out["X_dyn"] = (0.5 * s) * d.imag
            del d
            out["Xqp_dyn"] = out["X_dyn"] - ki * dn
        return out

    def describe(self) -> dict:
        """Provenance: constants and equations."""
        d = {
            "name": self.name,
            "kind": "exact resonator-state inversion (Zobrist Theta2/D2) + stored energy",
            "Q_c": self.Q_c,
            "asym": self.asym,
            "f_tone_Hz": self.f_tone,
            "sample_rate_Hz": self.sample_rate,
            "scale": self.scale,
            "x_ki_op": self.x_ki_op,
            "x_ki_label": self.x_ki_label,
            "tau_field_s": float(2.0 / (self.omega * abs(self.w_op))),
            "tau_c_s_re_im": [float(self.tau_c.real), float(self.tau_c.imag)],
            "dynamic": self.dynamic,
            "equations": {
                "w_static": "(1 - i asym)/Q_c / zeta,  zeta = 1 - S21",
                "w_dynamic": "[(1 - i asym)/Q_c - (2/omega) dzeta/dt] / zeta (central differences)",
                "Y": "scale * Re(w - w_op)",
                "X": "scale * Im(w - w_op)/2",
                "dn": "|zeta|^2/|zeta_op|^2 - 1",
                "Xqp": "X - scale * x_ki_op * dn",
            },
        }
        d.update(self.operating_point())
        return d
