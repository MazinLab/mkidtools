"""Variable projection of the per-power readout baseline.

A joint power-sweep fit models the measured transmission at power p as

    S₂₁,p(f) = B_p(f) · R_p(f),     B_p(f) = (c0_p + c1_p x̂) · exp(i φ₁ x_m),

with R_p the normalised resonator response (nonlinear in the physics
parameters), x_m = (f − f_m)/f_m, x̂ = x_m / max|x_m| ∈ [−1, 1], a cable-delay
phase slope φ₁ shared by all powers, and complex gain coefficients c0_p,
c1_p per power.  Given R_p and φ₁ the model is *linear* in (c0_p, c1_p), so
those coefficients are eliminated in closed form (weighted complex linear
least squares, one 2 × 2 real-symmetric system per power) and the nonlinear
optimiser only sees the projected residual.  This is the Golub–Pereyra
variable projection (VarPro) of the separable problem.

Two baseline modes are supported:

- ``"linear"``: c0_p and c1_p free per power (4 real coefficients per power);
- ``"scale_only"``: c1_p ≡ 0, only a complex scale c0_p per power
  (2 real coefficients per power).  Use this for windows only a few
  linewidths wide, where a linear gain slope is degenerate with the
  resonance asymmetry.  (A c1 shared across powers was rejected: the
  per-power complex scale c0_p would then have to multiply it, which makes
  the problem bilinear and couples all powers.)

References
----------
- Golub & Pereyra, SIAM J. Numer. Anal. 10, 413 (1973); Inverse Problems 19,
  R1 (2003).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

BASELINE_MODES: tuple[str, ...] = ("linear", "scale_only")


def _check_mode(mode: str) -> None:
    if mode not in BASELINE_MODES:
        raise ValueError(f"baseline must be one of {BASELINE_MODES}, got {mode!r}")


def baseline_coordinates(
    f: ArrayLike, f_m: float | None = None
) -> tuple[NDArray[np.float64], NDArray[np.float64], float, float]:
    """Fractional band coordinates used by the baseline.

    Parameters
    ----------
    f : array_like
        Probe frequencies [Hz], shape (N_f,).
    f_m : float, optional
        Band centre [Hz].  Default: the midpoint of the frequency range
        (the same convention as :func:`mkidtools.fitting.s21_fit.guess_s21_params`,
        so a φ₁ from :func:`~mkidtools.fitting.s21_fit.fit_s21` transfers directly).

    Returns
    -------
    x_m : ndarray
        (f − f_m)/f_m (dimensionless).
    x_hat : ndarray
        x_m / max|x_m|, in [−1, 1] (zeros for a single frequency).
    f_m : float
        Band centre used [Hz].
    x_max : float
        max|x_m| (dimensionless).
    """
    f = np.asarray(f, dtype=np.float64)
    if f_m is None:
        f_m = 0.5 * (float(f.min()) + float(f.max()))
    x_m = (f - f_m) / f_m
    x_max = float(np.max(np.abs(x_m))) if x_m.size else 0.0
    x_hat = x_m / x_max if x_max > 0.0 else np.zeros_like(x_m)
    return x_m, x_hat, float(f_m), x_max


def n_linear_real(n_powers: int, mode: str) -> int:
    """Number of real linear baseline coefficients eliminated by the projection.

    Parameters
    ----------
    n_powers : int
        Number of powers in the joint fit.
    mode : {"linear", "scale_only"}
        Baseline mode.

    Returns
    -------
    n : int
        4 per power for ``"linear"`` (complex c0, c1), 2 per power for
        ``"scale_only"`` (complex c0).  These count toward the degrees of
        freedom of the fit.
    """
    _check_mode(mode)
    return (4 if mode == "linear" else 2) * int(n_powers)


def solve_baseline_coefficients(
    Z: ArrayLike,
    R: ArrayLike,
    weights: ArrayLike,
    x_hat: ArrayLike,
    phase: ArrayLike,
    mode: str = "linear",
) -> NDArray[np.complex128]:
    """Weighted complex least-squares baseline coefficients, per power.

    Parameters
    ----------
    Z : array_like, complex, shape (N_P, N_f)
        Measured S₂₁.
    R : array_like, complex, shape (N_P, N_f)
        Normalised resonator response (model without baseline).
    weights : array_like, shape (N_P, N_f) or broadcastable
        Real residual weights w (typically taper/σ_p); the objective is
        Σ w² |Z − (c0 + c1 x̂) e^{iφ₁x_m} R|².
    x_hat : array_like, shape (N_f,)
        Normalised band coordinate in [−1, 1].
    phase : array_like, complex, shape (N_f,)
        Cable-delay factor exp(i φ₁ x_m).
    mode : {"linear", "scale_only"}, optional
        Baseline mode (default ``"linear"``).

    Returns
    -------
    coeffs : ndarray, complex, shape (N_P, 2)
        Columns (c0_p, c1_p); c1_p = 0 for ``"scale_only"``.

    Notes
    -----
    With b = e^{iφ₁x_m} R the two basis functions are b and x̂ b, whose Gram
    matrix is *real*: S_k = Σ w²|b|² x̂^k.  The normal equations
    [S0 S1; S1 S2][c0; c1] = [T0; T1] with T_k = Σ w² b* Z x̂^k are solved in
    closed form.  x̂ ∈ [−1, 1] is centred on the band, so
    det = S0 S2 − S1² ≈ S0² var(x̂) is well conditioned.  A power whose
    weights are all zero gets zero coefficients.
    """
    _check_mode(mode)
    Z = np.asarray(Z, dtype=np.complex128)
    R = np.asarray(R, dtype=np.complex128)
    w2 = np.broadcast_to(np.asarray(weights, dtype=np.float64) ** 2, Z.shape)
    x_hat = np.asarray(x_hat, dtype=np.float64)
    b = np.asarray(phase, dtype=np.complex128) * R
    a = w2 * (b.real * b.real + b.imag * b.imag)
    t = w2 * np.conj(b) * Z
    S0 = a.sum(axis=-1)
    T0 = t.sum(axis=-1)
    coeffs = np.zeros(Z.shape[:-1] + (2,), dtype=np.complex128)
    ok = S0 > 0.0
    if mode == "scale_only":
        coeffs[..., 0] = np.where(ok, T0 / np.where(ok, S0, 1.0), 0.0)
        return coeffs
    S1 = (a * x_hat).sum(axis=-1)
    S2 = (a * x_hat * x_hat).sum(axis=-1)
    T1 = (t * x_hat).sum(axis=-1)
    det = S0 * S2 - S1 * S1
    ok &= det > 0.0
    safe = np.where(ok, det, 1.0)
    coeffs[..., 0] = np.where(ok, (S2 * T0 - S1 * T1) / safe, 0.0)
    coeffs[..., 1] = np.where(ok, (S0 * T1 - S1 * T0) / safe, 0.0)
    return coeffs


def baseline_from_coefficients(
    coeffs: ArrayLike, x_hat: ArrayLike, phase: ArrayLike
) -> NDArray[np.complex128]:
    """Evaluate B_p(f) = (c0_p + c1_p x̂) e^{iφ₁x_m}.

    Parameters
    ----------
    coeffs : array_like, complex, shape (N_P, 2)
        Baseline coefficients (c0_p, c1_p).
    x_hat : array_like, shape (N_f,)
        Normalised band coordinate.
    phase : array_like, complex, shape (N_f,)
        exp(i φ₁ x_m).

    Returns
    -------
    B : ndarray, complex, shape (N_P, N_f)
    """
    c = np.asarray(coeffs, dtype=np.complex128)
    x_hat = np.asarray(x_hat, dtype=np.float64)
    return (c[..., 0:1] + c[..., 1:2] * x_hat) * np.asarray(phase, dtype=np.complex128)


def projected_residual(
    Z: ArrayLike,
    R: ArrayLike,
    weights: ArrayLike,
    x_hat: ArrayLike,
    phase: ArrayLike,
    mode: str = "linear",
) -> tuple[NDArray[np.float64], NDArray[np.complex128], NDArray[np.complex128]]:
    """Residual with the linear baseline coefficients projected out.

    Parameters
    ----------
    Z, R, weights, x_hat, phase, mode
        As in :func:`solve_baseline_coefficients`.

    Returns
    -------
    resid : ndarray, shape (2 N_P N_f,)
        w·(Z − B R), real parts of all powers then imaginary parts.
    coeffs : ndarray, complex, shape (N_P, 2)
        The optimal (c0_p, c1_p) for this R.
    B : ndarray, complex, shape (N_P, N_f)
        The corresponding baseline.

    Notes
    -----
    This is the VarPro functional: its minimum over the nonlinear
    parameters is the joint minimum over all parameters, and the Jacobian
    of this vector (by finite differences) is the Golub–Pereyra projected
    Jacobian, so JᵀJ at the minimum is the Schur complement of the full
    Gauss–Newton matrix: the covariance of the nonlinear parameters with
    the baseline coefficients marginalised.
    """
    Z = np.asarray(Z, dtype=np.complex128)
    R = np.asarray(R, dtype=np.complex128)
    w = np.broadcast_to(np.asarray(weights, dtype=np.float64), Z.shape)
    coeffs = solve_baseline_coefficients(Z, R, w, x_hat, phase, mode)
    B = baseline_from_coefficients(coeffs, x_hat, phase)
    d = w * (Z - B * R)
    return np.concatenate([d.real.ravel(), d.imag.ravel()]), coeffs, B
