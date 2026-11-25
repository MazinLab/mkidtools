"""Baseline calibration for IQ circle visualization.

After fitting S₂₁(f), the readout-chain baseline (gain polynomial × phase
rotation) can be divided out, leaving only the normalized resonance circle
in the complex plane.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from mkidtools.models.s21 import baseline


def strip_baseline(
    f: NDArray[np.float64],
    z: NDArray[np.complex128],
    f_m: float,
    g0: float,
    g1: float,
    g2: float,
    phi0: float,
    phi1: float,
) -> NDArray[np.complex128]:
    """Remove the readout-chain baseline from measured S₂₁.

    Parameters
    ----------
    f : ndarray
        Probe frequencies [Hz].
    z : ndarray
        Measured complex S₂₁.
    f_m, g0, g1, g2, phi0, phi1 : float
        Baseline parameters (from a fit result).

    Returns
    -------
    ndarray, complex128
        Calibrated S₂₁ ≈ resonance-only response.  Traces a circle in the
        complex plane for an ideal resonator.
    """
    bl = baseline(f, f_m, g0, g1, g2, phi0, phi1)
    return z / bl
