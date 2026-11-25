"""Loop (S₂₁ sweep-fit) parameters used to calibrate pulse and noise records.

A pulse record is calibrated with the paired sweep's fitted readout chain (mixer
offset γ + iδ, imbalance α, β, gain polynomial and cable delay), exactly as
mkidcalculator does: ``compute_phase_and_dissipation`` (``io/utils.py`` L132–136,
https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/io/utils.py#L132-L136)
calls ``S21.phase_and_dissipation``, which calibrates the record with ``S21.calibrate`` at
``models/s21.py`` L296 and L318
(https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/s21.py#L296,
https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/s21.py#L318).
The resonator parameters (Q_i, Q_c, x_a, f_r, a) then set the coordinate transforms of
:mod:`mkidtools.pulses.coordinates`.

:class:`LoopParams` holds one parameter set in package units (Hz) and converts from the
package's :func:`~mkidtools.fitting.s21_fit.fit_s21` result or from mkidcalculator /
acquisition-GUI parameter names (GHz), see :data:`mkidtools.io.analog_readout.MKC_TO_PACKAGE`.

References
----------
.. [1] N. Zobrist, mkidcalculator, https://github.com/zobristnicholas/mkidcalculator
       (GPL-3.0); :func:`swenson_y_increasing` is adapted from ``nonlinearity.swenson``
       and :meth:`LoopParams.x_bias` from ``S21.x``; the calibration follows
       ``S21.calibrate``, and :meth:`LoopParams.from_mkc` reads mkidcalculator / loopfit
       parameter names.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mkidtools.io.analog_readout import MKC_TO_PACKAGE
from mkidtools.models.s21 import baseline, calibrate_iq

__all__ = ["LoopParams", "swenson_y_increasing"]


def swenson_y_increasing(y0: float, a: float) -> float:
    """Generator-detuning solution of the Swenson cubic on the increasing-sweep branch.

    Parameters
    ----------
    y0 : float
        Low-power detuning in linewidths, y₀ = Q_r (f − f_r)/f_r (dimensionless).
    a : float
        Swenson nonlinearity parameter (dimensionless).

    Returns
    -------
    y : float
        Root of 4y³ − 4y₀y² + y − (y₀ + a) = 0: the McCarrick et al. (2014) closed form
        where it applies, otherwise the smallest real root.  This is the scalar version
        of mkidcalculator ``swenson(increasing=True)`` (``models/nonlinearity.py`` L4–52,
        https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/nonlinearity.py#L4-L52),
        which is what its ``S21.x`` (``models/s21.py`` L57–91,
        https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/s21.py#L57-L91)
        evaluates at the pulse bias frequency.

    Notes
    -----
    McCarrick et al., Rev. Sci. Instrum. 85, 123117 (2014): with
    a₂ = ((y₀/3)³ + y₀/12 + a/8)² − ((y₀/3)² − 1/12)³ ≥ 0 and
    a₁ = a/8 + y₀/12 + √a₂ + (y₀/3)³ ≠ 0, y = y₀/3 + ((y₀/3)² − 1/12)/k₁ + k₁ with
    k₁ = sign(a₁)|a₁|^{1/3}.  Otherwise (three real roots) the smallest real root of the
    cubic is taken, the forward-sweep (lower) branch.
    """
    y0 = float(y0)
    a = float(a)
    if a == 0.0:
        return y0
    a2 = ((y0 / 3) ** 3 + y0 / 12 + a / 8) ** 2 - ((y0 / 3) ** 2 - 1 / 12) ** 3
    if a2 >= 0:
        a1 = a / 8 + y0 / 12 + np.sqrt(a2) + (y0 / 3) ** 3
        if a1 != 0:
            k1 = np.sign(a1) * np.abs(a1) ** (1 / 3)
            return float(y0 / 3 + ((y0 / 3) ** 2 - 1 / 12) / k1 + k1)
    roots = np.roots([4.0, -4.0 * y0, 1.0, -(y0 + a)])
    return float(np.min(roots[np.abs(roots.imag) < 1e-12 * max(1.0, abs(y0))].real))


@dataclass(frozen=True)
class LoopParams:
    """S₂₁ loop-fit parameters in package units.

    Attributes
    ----------
    f_r : float
        Low-power resonance frequency [Hz] (mkidcalculator ``f0``).
    Q_i, Q_c : float
        Internal and coupling quality factors.
    x_a : float
        Impedance-mismatch asymmetry (``xa``); asym = 2 Q_c x_a.
    a : float
        Swenson nonlinearity parameter.
    f_m : float
        Band centre of the baseline polynomial [Hz] (``fm``).
    g0, g1, g2 : float
        Gain polynomial coefficients.
    phi0, phi1 : float
        Baseline phase [rad] and linear phase slope [rad] (cable delay).
    alpha, beta, gamma, delta : float
        IQ-mixer amplitude imbalance, phase imbalance [rad] and offset γ + iδ (raw units).
    source : str
        Free-text provenance (e.g. ``"mkidcalculator basic_fit"`` or ``"fit_s21 ..."``).
    """

    f_r: float
    Q_i: float
    Q_c: float
    x_a: float
    a: float
    f_m: float
    g0: float
    g1: float
    g2: float
    phi0: float
    phi1: float
    alpha: float = 1.0
    beta: float = 0.0
    gamma: float = 0.0
    delta: float = 0.0
    source: str = ""

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_package(cls, params: Any, source: str | None = None) -> LoopParams:
        """Build from package-named parameters (``fit_s21(...).params`` or a mapping).

        Parameters
        ----------
        params : lmfit.Parameters or mapping
            Must contain f_r, Q_i, Q_c, f_m, g0, g1, phi0, phi1; x_a, a, g2 and the mixer
            parameters default to 0 (identity mixer: α = 1, β = 0) when absent.
        source : str, optional
            Provenance label.  Default: the mapping's ``source`` entry if present, else
            ``"package fit_s21"``.

        Returns
        -------
        LoopParams
        """
        if hasattr(params, "valuesdict"):
            v = dict(params.valuesdict())
        else:
            v = {k: (p.value if hasattr(p, "value") else p) for k, p in dict(params).items()}
        defaults = {
            "x_a": 0.0,
            "a": 0.0,
            "g2": 0.0,
            "alpha": 1.0,
            "beta": 0.0,
            "gamma": 0.0,
            "delta": 0.0,
        }
        kw = {}
        for name in (
            "f_r",
            "Q_i",
            "Q_c",
            "x_a",
            "a",
            "f_m",
            "g0",
            "g1",
            "g2",
            "phi0",
            "phi1",
            "alpha",
            "beta",
            "gamma",
            "delta",
        ):
            if name in v:
                kw[name] = float(v[name])
            elif name in defaults:
                kw[name] = defaults[name]
            else:
                raise KeyError(f"parameter {name!r} missing")
        if source is None:
            source = str(v.get("source", "package fit_s21"))
        return cls(**kw, source=source)

    @classmethod
    def from_mkc(cls, params: Mapping[str, Any], source: str = "mkidcalculator") -> LoopParams:
        """Build from mkidcalculator / loopfit / acquisition-GUI names (frequencies in GHz).

        Parameters
        ----------
        params : mapping
            {name: value} (or lmfit-like objects with ``.value``) with the keys of
            :data:`mkidtools.io.analog_readout.MKC_TO_PACKAGE`; ``a`` may instead be given as
            ``a_sqrt``.  ``phase2`` must be absent or zero (the package baseline has no
            quadratic phase).
        source : str, optional
            Provenance label.

        Returns
        -------
        LoopParams
        """
        v = {k: float(p.value if hasattr(p, "value") else p) for k, p in params.items()}
        if "a" not in v and "a_sqrt" in v:
            v["a"] = v["a_sqrt"] ** 2
        if abs(v.get("phase2", 0.0)) > 0.0:
            raise ValueError("phase2 != 0 is not supported by the package baseline")
        kw = {}
        for mkc_name, (ours, scale) in MKC_TO_PACKAGE.items():
            if mkc_name in v:
                kw[ours] = v[mkc_name] * scale
        kw.setdefault("g2", 0.0)
        return cls.from_package(kw, source=source)

    def to_dict(self) -> dict[str, float | str]:
        """Plain dict of all fields (JSON-serialisable)."""
        return asdict(self)

    # ------------------------------------------------------------------ derived
    @property
    def Q_r(self) -> float:
        """Loaded quality factor 1/(1/Q_i + 1/Q_c)."""
        return 1.0 / (1.0 / self.Q_i + 1.0 / self.Q_c)

    @property
    def asym(self) -> float:
        """Coupling asymmetry 2 Q_c x_a of :mod:`mkidtools.models.iq_inversion`."""
        return 2.0 * self.Q_c * self.x_a

    def x_bias(self, f: float) -> float:
        """Swenson fractional detuning x = y/Q_r at a scalar tone (increasing branch).

        Parameters
        ----------
        f : float
            Tone frequency [Hz].

        Returns
        -------
        x : float
            The detuning mkidcalculator's ``S21.x(params, f_bias)`` returns: the
            stored-energy-shifted fractional detuning of the steady state at the tone,
            on the forward-sweep branch.
        """
        q0 = self.Q_r
        y0 = q0 * (float(f) - self.f_r) / self.f_r
        if self.a == 0.0:
            return (float(f) - self.f_r) / self.f_r
        return swenson_y_increasing(y0, self.a) / q0

    def x_ki_op_swenson(self, f: float) -> float:
        """Provisional KI detuning at the operating point from the Swenson ``a``.

        Parameters
        ----------
        f : float
            Tone frequency [Hz].

        Returns
        -------
        x_ki_op : float
            (a/Q_r)/(1 + 4Q_r² x²) with x = :meth:`x_bias` (dimensionless, > 0 for a > 0).

        Notes
        -----
        From the cubic, y = y₀ + a/(1 + 4y²): the KI part of the detuning in linewidths
        is a/(1 + 4y²).  For a film with readout heating the Swenson ``a`` also absorbs
        the slow quasiparticle shift, so this over-estimates x_KI,op
        (:func:`~mkidtools.models.iq_inversion.ki_corrected_detuning`).  It is a
        *provisional* placeholder until a heating-aware power-sweep fit supplies n_KI.
        """
        x = self.x_bias(f)
        q = self.Q_r
        return (self.a / q) / (1.0 + 4.0 * q * q * x * x)

    def baseline(self, f: ArrayLike) -> NDArray[np.complex128]:
        """Readout-chain baseline g(f) (gain polynomial × cable-delay phase)."""
        return baseline(f, self.f_m, self.g0, self.g1, self.g2, self.phi0, self.phi1)

    def calibrate(self, z: ArrayLike, f: float) -> NDArray[np.complex128]:
        """Resonator-only S₂₁ = mixer⁻¹(z)/g(f) (:func:`~mkidtools.models.s21.calibrate_iq`).

        Parameters
        ----------
        z : array_like, complex
            Raw mixer output I + iQ, any shape.
        f : float
            Tone frequency [Hz].

        Returns
        -------
        ndarray, complex128
        """
        return calibrate_iq(z, f, self.calibration_dict())

    def calibration_dict(self) -> dict[str, float]:
        """The {name: value} mapping :func:`~mkidtools.models.s21.calibrate_iq` expects."""
        return {
            k: getattr(self, k)
            for k in ("f_m", "g0", "g1", "g2", "phi0", "phi1", "alpha", "beta", "gamma", "delta")
        }
