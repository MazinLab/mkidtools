"""Swenson nonlinear resonance model.

When the readout power is high enough, the kinetic inductance of the
superconductor shifts the resonance frequency in a power- and
frequency-dependent way (Swenson et al., J. Appl. Phys. 113, 104501, 2013).
The fractional detuning x_g = (f − f_r)/f_r is replaced by a nonlinear
detuning x_n satisfying:

    Q·x_n = Q·x_g + a / (1 + 4·Q²·x_n²)

where a ≥ 0 is the nonlinearity parameter (proportional to readout power).

Rearranging gives a cubic in y = Q·x_n:

    4·y³ − 4·y₀·y² + y − (y₀ + a) = 0     with y₀ = Q·x_g

Bifurcation occurs at a = a_sat = 4√3/9 ≈ 0.770.

Parametric form and branch selection
------------------------------------
With tanθ = 2y (θ the phase of the intracavity field relative to the
drive), the whole response curve is y₀(θ) = tanθ/2 − a cos²θ, θ ∈ (−π/2,
π/2).  Folds are the zeros of dy₀/dθ ∝ 1 + 4a sinθ cos³θ, i.e. the real
roots of t⁴ + 2t² + 4at + 1 = 0 with t = tanθ; there are two (t_a < t_b <
0) iff a > A_SAT.  The lower piece t < t_a (low stored energy, y far below
resonance) and the upper piece t > t_b (containing the energy peak) are
stable; the middle piece is unstable.  In the bistable window
y₀ ∈ [Y_b, Y_a] (Y = y₀ at the folds) a forward (increasing-frequency)
sweep stays on the lower piece up to Y_a and then jumps to the upper piece;
a reverse sweep stays on the upper piece down to Y_b and then jumps to the
lower piece.

References
----------
- Swenson et al., J. Appl. Phys. 113, 104501 (2013), doi:10.1063/1.4794808
- McCarrick et al., Rev. Sci. Instrum. 85, 123117 (2014), doi:10.1063/1.4903855
- N. Zobrist, *Improving the Resolving Power of Ultraviolet to Near-Infrared
  Microwave Kinetic Inductance Detectors*, PhD thesis,
  University of California, Santa Barbara (2022), Appendix B, Eq. B.8
- N. Zobrist, mkidcalculator, https://github.com/zobristnicholas/mkidcalculator
  (GPL-3.0), ``swenson`` (``models/nonlinearity.py`` L4–52,
  https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/nonlinearity.py#L4-L52),
  and loopfit, https://github.com/zobristnicholas/loopfit (MIT), ``detuning``
  (``src/loopfit/ceres_fit.hpp`` L29–47,
  https://github.com/zobristnicholas/loopfit/blob/300216b0212b57abb8a240a596887bbd14772bea/src/loopfit/ceres_fit.hpp#L29-L47):
  the same cubic with the same sweep-direction convention (smallest root for an
  increasing sweep, largest for a decreasing one).  The solver here is different.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq

A_SAT: float = 4.0 * np.sqrt(3.0) / 9.0
"""Bifurcation threshold for the nonlinearity parameter a."""

_NEWTON_MAXITER = 50
_NEWTON_TOL = 1e-14


def solve_nonlinear_detuning(
    x_g: ArrayLike,
    Q: float,
    a: float,
    forward_sweep: bool = True,
) -> NDArray[np.float64]:
    """Solve the Swenson nonlinear detuning equation for x_n.

    Parameters
    ----------
    x_g : array_like
        Generator fractional detuning (f − f_r)/f_r.  Any order: the branch
        is chosen from the x_g values and the sweep direction, not from the
        array order.
    Q : float
        Loaded quality factor Q = Q_i·Q_c / (Q_i + Q_c).
    a : float
        Nonlinearity parameter.  a = 0 gives x_n = x_g (linear).
        Bifurcation occurs at a = A_SAT ≈ 0.770.
    forward_sweep : bool, optional
        If True (default), frequency is swept from low to high.  In the
        bistable window this selects the low-energy branch (the smallest
        root y = Q x_n of the cubic, far from resonance, |S₂₁| closest to 1,
        i.e. the upper |S₂₁| curve) until that branch ends at its fold,
        where the solution jumps to the high-energy branch.  If False
        (reverse sweep, high to low frequency), selects the high-energy
        branch (largest root) until it ends at the lower fold.

    Returns
    -------
    x_n : ndarray, shape same as x_g
        Nonlinear fractional detuning at each frequency point.

    Notes
    -----
    For a ≥ A_SAT the root is found by bracketed Newton iteration on the
    selected branch of the parametric response curve (see the module
    docstring), so it is converged to machine precision at every point,
    including just past a fold.  If the sweep starts inside the bistable
    window the lower-energy root is taken (the state reached by switching
    the drive on from zero energy).
    """
    x_g = np.asarray(x_g, dtype=np.float64)

    if a == 0.0:
        return x_g.copy()

    if a < A_SAT:
        return _solve_sub_bifurcation(x_g, Q, a)
    else:
        return _solve_bifurcated(x_g, Q, a, forward_sweep)


def _cubic_f(y: NDArray, y0: NDArray, a: float) -> NDArray:
    """Evaluate 4y³ − 4y₀y² + y − (y₀ + a)."""
    return 4.0 * y**3 - 4.0 * y0 * y**2 + y - (y0 + a)


def _cubic_fp(y: NDArray, y0: NDArray) -> NDArray:
    """Derivative: 12y² − 8y₀y + 1."""
    return 12.0 * y**2 - 8.0 * y0 * y + 1.0


def _solve_sub_bifurcation(
    x_g: NDArray[np.float64], Q: float, a: float
) -> NDArray[np.float64]:
    """Solve below bifurcation using vectorized Newton iteration.

    Below bifurcation there is exactly one real root, and Newton's method
    starting from y₀ (the linear solution) converges to it reliably.
    """
    y0 = Q * x_g
    y = y0.copy()

    for _ in range(_NEWTON_MAXITER):
        f = _cubic_f(y, y0, a)
        fp = _cubic_fp(y, y0)
        dy = f / fp
        y -= dy
        if np.max(np.abs(dy)) < _NEWTON_TOL:
            break

    return y / Q


def _swenson_folds(a: float) -> tuple[float, float] | None:
    """Fold points of the Swenson response curve, in t = tanθ = 2y.

    Parameters
    ----------
    a : float
        Nonlinearity parameter (≥ 0).

    Returns
    -------
    folds : (t_a, t_b) or None
        The two real roots t_a < t_b < 0 of q(t) = t⁴ + 2t² + 4at + 1, or
        None if q has no sign change (a ≤ A_SAT, no bistability).

    Notes
    -----
    dy₀/dθ = (1 + 4a sinθ cos³θ)/(2cos²θ) and sinθ cos³θ = t/(1 + t²)², so
    the folds are the zeros of q.  q' = 4(t³ + t + a) has exactly one real
    root t*, the minimum of q; folds exist iff q(t*) < 0.  For
    |t|³ ≥ 4a, t⁴ ≥ 4a|t| so q > 0, which bounds the lower root.
    """
    if a <= 0.0:
        return None
    rtol = 4.0 * np.finfo(float).eps
    t_star = brentq(lambda t: t**3 + t + a, -a - 1.0, 0.0, xtol=1e-300, rtol=rtol)

    def q(t: float) -> float:
        return t**4 + 2.0 * t**2 + 4.0 * a * t + 1.0

    if q(t_star) >= 0.0:
        return None
    lower = min(t_star, -((4.0 * a) ** (1.0 / 3.0))) - 1.0
    t_a = brentq(q, lower, t_star, xtol=1e-300, rtol=rtol)
    t_b = brentq(q, t_star, 0.0, xtol=1e-300, rtol=rtol)
    return t_a, t_b


def _bracketed_cubic_root(
    y0: NDArray[np.float64], a: float, lo: NDArray[np.float64], hi: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Root of the Swenson cubic in [lo, hi] by safeguarded Newton iteration.

    Requires cubic(lo) ≤ 0 ≤ cubic(hi) with exactly one root in between.
    Newton steps that leave the (shrinking) bracket are replaced by
    bisection, so convergence is guaranteed; the loop stops when every step
    is below 4ε|y|.
    """
    eps = np.finfo(float).eps
    lo = lo.copy()
    hi = hi.copy()
    y = np.clip(y0 + a / (1.0 + 4.0 * y0**2), lo, hi)
    for _ in range(200):
        f = _cubic_f(y, y0, a)
        fp = _cubic_fp(y, y0)
        lo = np.where(f < 0.0, y, lo)
        hi = np.where(f > 0.0, y, hi)
        with np.errstate(divide="ignore", invalid="ignore"):
            y_new = y - f / fp
        bad = ~((y_new > lo) & (y_new < hi))
        y_new = np.where(bad, 0.5 * (lo + hi), y_new)
        y_new = np.where(f == 0.0, y, y_new)
        done = (np.abs(y_new - y) <= 4.0 * eps * np.abs(y_new)) | (
            hi - lo <= 4.0 * eps * np.maximum(np.abs(lo), np.abs(hi))
        )
        y = y_new
        if np.all(done):
            break
    return y


def _solve_bifurcated(
    x_g: NDArray[np.float64], Q: float, a: float, forward_sweep: bool
) -> NDArray[np.float64]:
    """Solve at or above bifurcation on the parametric response curve.

    The response curve y₀(θ) = tanθ/2 − a cos²θ has folds at t = tanθ ∈
    {t_a, t_b} (:func:`_swenson_folds`) with y₀ values Y_a (local maximum)
    and Y_b (local minimum).  Each point is assigned to the lower stable
    piece (y < t_a/2) or the upper stable piece (y > t_b/2) by the
    branch-continuation rule, then the cubic is solved inside that piece's
    bracket, which contains exactly one root:

    - lower piece: [y₀, min(t_a/2, y₀ + a)], valid for y₀ ≤ Y_a;
    - upper piece: [max(y₀, t_b/2), y₀ + a], valid for y₀ ≥ Y_b.

    Forward sweep: upper iff y₀ > Y_a (or the sweep started on the upper
    piece).  Reverse sweep: upper iff y₀ ≥ Y_b and the sweep started on the
    upper piece.  The starting piece is the one holding the lowest-energy
    root at the first point in sweep order (unique outside the window).
    The jumps therefore sit exactly at the folds, independent of the grid.
    """
    y0 = Q * x_g
    if y0.size == 0:
        return y0.copy()
    folds = _swenson_folds(a)
    if folds is None:
        y = _bracketed_cubic_root(y0, a, y0.copy(), y0 + a)
        return y / Q

    t_a, t_b = folds
    y_a, y_b = 0.5 * t_a, 0.5 * t_b
    Y_a = y_a - a / (1.0 + t_a**2)
    Y_b = y_b - a / (1.0 + t_b**2)

    y_s = float(np.min(y0) if forward_sweep else np.max(y0))
    if y_s < Y_b:
        start_upper = False
    elif y_s > Y_a:
        start_upper = True
    else:
        ys = np.array([y_s])
        low = _bracketed_cubic_root(ys, a, ys.copy(), np.minimum(y_a, ys + a))
        up = _bracketed_cubic_root(ys, a, np.maximum(y_b, ys), ys + a)
        # Lowest stored energy n ∝ 1/(1 + 4y²): the root with larger |y|.
        start_upper = bool(abs(up[0]) > abs(low[0]))

    upper = start_upper | (y0 > Y_a) if forward_sweep else start_upper & (y0 >= Y_b)

    lo = np.where(upper, np.maximum(y0, y_b), y0)
    hi = np.where(upper, y0 + a, np.minimum(y_a, y0 + a))
    y = _bracketed_cubic_root(y0, a, lo, hi)
    return y / Q
