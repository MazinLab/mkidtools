"""S21 resonator fitting: guess, fit, and result container.

The main entry point is :func:`fit_s21`, which takes a :class:`SweepData`
and returns an :class:`S21FitResult` containing the best-fit parameters,
model evaluation, uncertainties, and calibrated data.

The fitting uses lmfit's Levenberg-Marquardt minimizer with parameter
bounds and derived-parameter expressions.  Uncertainties come from the
covariance matrix at the minimum (valid when the model is approximately
linear near the solution and noise is Gaussian — both typically true for
VNA data).

IQ-mixer (homodyne) data
------------------------
``fit_s21(..., mixer=True, iq_offset=...)`` adds the mixer term of
:func:`mkidtools.models.s21.mixer` (amplitude imbalance α, phase
imbalance β free; I/Q offset γ + iδ fixed at the measured value unless
``fit_offset``), which reproduces the model fitted by ``mkidcalculator``'s
``basic_fit`` / ``loopfit`` for analog-readout data.  The imbalance starting
point comes from an ellipse fit to the loop (:func:`guess_mixer_imbalance`).
All of this is opt-in: with the defaults (VNA data) no mixer term is fitted.

References
----------
.. [1] N. Zobrist, mkidcalculator, https://github.com/zobristnicholas/mkidcalculator
       (GPL-3.0); the mixer/offset model follows ``mkidcalculator.models.S21``
       (``S21.mixer`` and ``S21.model``, ``models/s21.py`` L120–212,
       https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/s21.py#L120-L212)
       as fitted by ``mkidcalculator.experiments.basic_fit``
       (``experiments/loop_fitting.py`` L181–253,
       https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/experiments/loop_fitting.py#L181-L253).
.. [2] N. Zobrist, loopfit, https://github.com/zobristnicholas/loopfit (MIT); the
       same model in C++ (``mixer`` and ``model`` in ``src/loopfit/ceres_fit.hpp``
       L67–89,
       https://github.com/zobristnicholas/loopfit/blob/300216b0212b57abb8a240a596887bbd14772bea/src/loopfit/ceres_fit.hpp#L67-L89),
       fitted by ``loopfit.fit``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace

import lmfit
import numpy as np
from numpy.typing import ArrayLike, NDArray

from mkidtools.data import SweepData
from mkidtools.fitting._noise import _estimate_sigma, estimate_sigma_second_difference
from mkidtools.models.s21 import baseline, calibrate_iq, mixer_inverse, s21_model

logger = logging.getLogger(__name__)

#: Default upper bound on the Swenson parameter ``a`` (just below bifurcation, 4√3/9 ≈ 0.770).
A_MAX_DEFAULT: float = 0.77
#: Names of the IQ-mixer parameters (see :func:`mkidtools.models.s21.mixer`).
MIXER_PARAMS: tuple[str, ...] = ("alpha", "beta", "gamma", "delta")
#: Starting values of ``a`` tried by ``fit_s21(..., robust_nonlinear=True)``.
_A_STARTS: tuple[float, ...] = (0.01, 0.1, 0.3, 0.6)

# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass
class S21FitResult:
    """Result of fitting S₂₁(f) to the resonator model.

    Attributes
    ----------
    params : lmfit.Parameters
        Best-fit parameters.  Access values via ``params['Q_i'].value``
        and uncertainties via ``params['Q_i'].stderr``.
    lmfit_result : lmfit.MinimizerResult
        Full lmfit result including covariance, residuals, fit statistics.
    sweep : SweepData
        The input data that was fit.
    s21_model : ndarray
        Best-fit model evaluated at the data frequencies.
    s21_calibrated : ndarray
        Data with the readout chain removed: ``mixer⁻¹(data) / baseline``
        at the best-fit parameters (just ``data / baseline`` without the
        mixer term).  Useful for IQ circle plots.
    nonlinear : bool
        Whether the nonlinearity parameter ``a`` was free in the fit.
    success : bool
        Whether the fit converged and covariance was estimated.
    sigma : tuple of float, optional
        (σ_I, σ_Q), the per-component noise used to weight the residuals,
        in the units of the data.
    """

    params: lmfit.Parameters
    lmfit_result: lmfit.MinimizerResult
    sweep: SweepData
    s21_model: NDArray[np.complex128]
    s21_calibrated: NDArray[np.complex128]
    nonlinear: bool
    success: bool
    sigma: tuple[float, float] | None = None

    @property
    def f_r(self) -> float:
        """Best-fit resonant frequency [Hz]."""
        return self.params["f_r"].value

    @property
    def Q_i(self) -> float:
        """Best-fit internal quality factor."""
        return self.params["Q_i"].value

    @property
    def Q_c(self) -> float:
        """Best-fit coupling quality factor."""
        return self.params["Q_c"].value

    @property
    def Q(self) -> float:
        """Loaded quality factor Q = Q_i·Q_c / (Q_i + Q_c)."""
        return self.Q_i * self.Q_c / (self.Q_i + self.Q_c)

    @property
    def redchi(self) -> float:
        """Reduced chi-squared of the fit."""
        return self.lmfit_result.redchi

    def param_summary(self) -> dict[str, tuple[float, float | None]]:
        """Return a dict of {name: (value, stderr)} for physics parameters.

        stderr is None when the covariance estimation failed.
        """
        names = ["f_r", "Q_i", "Q_c", "x_a", "a"]
        names += [n for n in MIXER_PARAMS if n in self.params]
        out = {}
        for name in names:
            p = self.params[name]
            out[name] = (p.value, p.stderr)
        return out

    def calibrate_iq(self, z: ArrayLike, f: ArrayLike) -> NDArray[np.complex128]:
        """Resonator-only S₂₁ of measured data at the best-fit readout chain.

        Parameters
        ----------
        z : array_like, complex
            Measured I + iQ (raw units), any shape.
        f : array_like or float
            Probe frequency [Hz], broadcastable against ``z`` (e.g. the scalar
            tone of a pulse record).

        Returns
        -------
        ndarray, complex128
            See :func:`mkidtools.models.s21.calibrate_iq`.
        """
        return calibrate_iq(z, f, self.params)


# ---------------------------------------------------------------------------
# Initial guess
# ---------------------------------------------------------------------------

# Fraction of sweep endpoints used for off-resonance baseline estimation
_BASELINE_FRAC = 0.05
# Fraction of sweep to exclude at edges when locating f_r
_FR_EDGE_FRAC = 0.1


def _fit_ellipse(x: NDArray[np.float64], y: NDArray[np.float64]) -> NDArray[np.float64]:
    """Direct least-squares ellipse fit (Halir & Flusser 1998).

    Returns the conic coefficients (A, B, C, D, E, F) of
    A x² + B xy + C y² + D x + E y + F = 0, constrained to 4AC − B² > 0.
    """
    d1 = np.column_stack([x * x, x * y, y * y])
    d2 = np.column_stack([x, y, np.ones_like(x)])
    s1, s2, s3 = d1.T @ d1, d1.T @ d2, d2.T @ d2
    t = -np.linalg.solve(s3, s2.T)
    m = s1 + s2 @ t
    m = np.vstack([m[2] / 2.0, -m[1], m[0] / 2.0])
    _, vecs = np.linalg.eig(m)
    vecs = np.real(vecs)
    cond = 4.0 * vecs[0] * vecs[2] - vecs[1] ** 2
    a1 = vecs[:, int(np.argmax(cond))]
    return np.concatenate([a1, t @ a1])


def guess_mixer_imbalance(
    z: ArrayLike, iq_offset: complex = 0.0
) -> tuple[float, float]:
    """Starting values of the IQ-mixer imbalance (α, β) from the shape of the loop.

    Parameters
    ----------
    z : array_like, complex, shape (N,)
        Measured sweep (raw mixer output) in frequency order, increasing.
    iq_offset : complex, optional
        Known I/Q offset γ + iδ, removed first.  Default 0.

    Returns
    -------
    alpha, beta : float
        Amplitude and phase [rad] imbalance (see
        :func:`mkidtools.models.s21.mixer`), β in (−π/2, 3π/2).

    Notes
    -----
    The resonator traces a circle; the baseline multiplies it by a complex
    number (rotation and scale), and the mixer maps it by the real matrix
    M = [[1, 0], [α sin β, α cos β]], so the measured loop is an ellipse whose
    quadratic form is ∝ (M Mᵀ)⁻¹ with M Mᵀ = [[1, α sin β], [α sin β, α²]].
    An ellipse fit therefore gives α and sin β; the sign of cos β = det M / α
    follows from the sense of rotation, because the bare resonance runs
    clockwise with increasing frequency (S₂₁ = 1 − (Q/Q_c)/(1 + 2iQx) goes
    1 → lower half plane → 1 − Q/Q_c → upper half plane) and the baseline
    preserves orientation.  The Swenson nonlinearity reparametrises the circle
    without changing it.  The cable-delay rotation across the loop distorts
    the ellipse slightly, so these are starting values (≈10 % in α and
    ≈0.05 rad in β on measured analog-readout sweeps), refined by the fit.
    """
    zz = np.asarray(z, dtype=np.complex128) - complex(iq_offset)
    c = np.median(zz)
    s = float(np.std(zz)) or 1.0
    x = (zz.real - c.real) / s
    y = (zz.imag - c.imag) / s
    a, b, cc, d, e, _ = _fit_ellipse(x, y)
    quad = np.array([[a, b / 2.0], [b / 2.0, cc]])
    cov = np.linalg.inv(quad)
    cov = cov / cov[0, 0]
    alpha = float(np.sqrt(abs(cov[1, 1])))
    sin_beta = float(np.clip(cov[0, 1] / alpha, -1.0, 1.0))
    centre = np.linalg.solve(2.0 * quad, -np.array([d, e]))
    angle = np.unwrap(np.angle((x - centre[0]) + 1j * (y - centre[1])))
    clockwise = angle[-1] - angle[0] < 0
    beta = float(np.arcsin(sin_beta)) if clockwise else float(np.pi - np.arcsin(sin_beta))
    return alpha, beta


def guess_s21_params(
    sweep: SweepData,
    nonlinear: bool = False,
    quadratic_gain: bool = False,
    *,
    mixer: bool = False,
    iq_offset: complex | None = None,
    fit_offset: bool = False,
    mixer_guess: tuple[float, float] | None = None,
) -> lmfit.Parameters:
    """Estimate initial S₂₁ fit parameters from raw data.

    Parameters
    ----------
    sweep : SweepData
        Raw S₂₁ frequency sweep.
    nonlinear : bool, optional
        If True, free the nonlinearity parameter ``a``.  Default: False.
    quadratic_gain : bool, optional
        If True, free the quadratic gain term ``g2``.  Default: False.
    mixer : bool, optional
        Add the IQ-mixer imbalance (``alpha``, ``beta``, free) to the
        parameters.  Default False.
    iq_offset : complex, optional
        Measured I/Q offset γ + iδ (raw units), added as ``gamma``/``delta``
        and fixed unless ``fit_offset``.  Default None (no offset parameters
        unless ``mixer`` or ``fit_offset``, in which case 0).
    fit_offset : bool, optional
        Free ``gamma`` and ``delta``.  Default False.
    mixer_guess : (float, float), optional
        Starting (α, β); default from :func:`guess_mixer_imbalance`.

    Returns
    -------
    lmfit.Parameters
        Initial parameter estimates with bounds.  With any of the mixer
        options, the resonance/baseline guesses are made on the data after
        removing the guessed mixer, and ``alpha`` (≥ 0), ``beta`` (start ± π/2), ``gamma`` and
        ``delta`` are appended.  The ``alpha`` and ``beta`` bounds are loopfit's
        (``ceres_fit.hpp`` L289–291,
        https://github.com/zobristnicholas/loopfit/blob/300216b0212b57abb8a240a596887bbd14772bea/src/loopfit/ceres_fit.hpp#L289-L291);
        mkidcalculator uses the same ``beta`` bound.
    """
    use_mixer = mixer or iq_offset is not None or fit_offset
    if use_mixer:
        offset = complex(iq_offset) if iq_offset is not None else 0j
        if mixer:
            alpha0, beta0 = (
                mixer_guess
                if mixer_guess is not None
                else guess_mixer_imbalance(sweep.s21, offset)
            )
        else:
            alpha0, beta0 = 1.0, 0.0
        z_corr = mixer_inverse(sweep.s21, alpha0, beta0, offset.real, offset.imag)
        params = guess_s21_params(
            replace(sweep, s21=z_corr), nonlinear=nonlinear, quadratic_gain=quadratic_gain
        )
        params.add("alpha", value=alpha0, min=0.0, vary=mixer)
        if mixer:
            params.add("beta", value=beta0, min=beta0 - np.pi / 2, max=beta0 + np.pi / 2)
        else:
            params.add("beta", value=beta0, vary=False)
        params.add("gamma", value=offset.real, vary=fit_offset)
        params.add("delta", value=offset.imag, vary=fit_offset)
        return params

    f = sweep.freqs
    z = sweep.s21
    N = len(f)
    f_m = 0.5 * (f[0] + f[-1])

    # ── Step 1: estimate cable delay from phase slope of endpoints ──
    n_edge = max(3, int(N * _BASELINE_FRAC))
    f_edge = np.concatenate([f[:n_edge], f[-n_edge:]])
    phase_edge = np.unwrap(np.angle(np.concatenate([z[:n_edge], z[-n_edge:]])))
    x_m_edge = (f_edge - f_m) / f_m
    # Linear fit: phase ≈ φ₀ + φ₁·x_m
    phi1_guess, phi0_guess = np.polyfit(x_m_edge, phase_edge, 1)

    # ── Step 2: remove cable delay for subsequent guessing ──
    x_m = (f - f_m) / f_m
    z_delay_removed = z * np.exp(-1j * (phi0_guess + phi1_guess * x_m))

    # ── Step 3: baseline gain from endpoints ──
    mag_edge = np.concatenate(
        [np.abs(z_delay_removed[:n_edge]), np.abs(z_delay_removed[-n_edge:])]
    )
    # Simple: just use the mean of the endpoints
    g0_guess = float(np.mean(mag_edge))
    # Linear gain slope
    g1_guess = float(np.polyfit(x_m_edge, mag_edge, 1)[0]) if len(x_m_edge) > 1 else 0.0

    # ── Step 4: locate resonance (deepest dip in inner portion) ──
    z_norm = z_delay_removed / (g0_guess + g1_guess * x_m)
    mag_norm = np.abs(z_norm)

    inner_lo = int(N * _FR_EDGE_FRAC)
    inner_hi = N - inner_lo
    inner_slice = slice(max(inner_lo, 1), max(inner_hi, inner_lo + 1))
    idx_min = inner_slice.start + np.argmin(mag_norm[inner_slice])
    f_r_guess = float(f[idx_min])
    dip_depth = float(mag_norm[idx_min])  # should be < 1

    # ── Step 5: Q from 3 dB bandwidth ──
    half_power_level = np.sqrt((1.0 + dip_depth**2) / 2.0)
    above_half = mag_norm > half_power_level
    # Find left and right crossings around the dip
    left_idx = idx_min
    while left_idx > 0 and not above_half[left_idx]:
        left_idx -= 1
    right_idx = idx_min
    while right_idx < N - 1 and not above_half[right_idx]:
        right_idx += 1
    bw = float(f[right_idx] - f[left_idx]) if right_idx > left_idx else float(f[-1] - f[0]) / 10
    Q_guess = f_r_guess / max(bw, 1.0)

    # ── Step 6: Q_c and Q_i ──
    dip_transmission = max(dip_depth, 0.01)  # guard against 0
    Q_c_guess = Q_guess / max(1.0 - dip_transmission, 0.01)
    Q_i_guess = 1.0 / max(1.0 / Q_guess - 1.0 / Q_c_guess, 1e-8)

    # Sanity bounds on Q values
    Q_i_guess = float(np.clip(Q_i_guess, 100, 1e8))
    Q_c_guess = float(np.clip(Q_c_guess, 100, 1e8))

    # ── Build lmfit Parameters ──
    params = lmfit.Parameters()

    params.add("f_r", value=f_r_guess, min=f[inner_slice][0], max=f[inner_slice][-1])
    params.add("Q_i", value=Q_i_guess, min=100, max=1e8)
    params.add("Q_c", value=Q_c_guess, min=100, max=1e8)
    params.add("x_a", value=0.0, min=-0.01, max=0.01)
    params.add("a", value=0.0, min=0.0, max=0.77, vary=nonlinear)

    params.add("g0", value=g0_guess, min=0.0)
    params.add("g1", value=g1_guess)
    params.add("g2", value=0.0, vary=quadratic_gain)
    params.add("phi0", value=phi0_guess)
    params.add("phi1", value=phi1_guess)

    # Fixed metadata parameter
    params.add("f_m", value=f_m, vary=False)

    # Derived parameters (for convenience, not fit)
    params.add("Q", expr="Q_i * Q_c / (Q_i + Q_c)")
    params.add("tau", expr="-phi1 / (2 * 3.141592653589793 * f_m)")

    return params


# ---------------------------------------------------------------------------
# Residual
# ---------------------------------------------------------------------------


def _residual(
    params: lmfit.Parameters,
    f: NDArray[np.float64],
    z_data: NDArray[np.complex128],
    sigma: float | tuple[float, float],
) -> NDArray[np.float64]:
    """Compute the weighted residual vector (2N real values).

    Parameters
    ----------
    params : lmfit.Parameters
    f : ndarray, shape (N,)
    z_data : ndarray, complex, shape (N,)
    sigma : float or (float, float)
        Noise per real component, or (σ_I, σ_Q).

    Returns
    -------
    ndarray, shape (2N,)
    """
    model = _eval_model(params, f)
    diff = model - z_data
    if isinstance(sigma, tuple):
        s_re, s_im = sigma
    else:
        s_re = s_im = sigma
    return np.concatenate([diff.real / s_re, diff.imag / s_im])


def _eval_model(
    params: lmfit.Parameters, f: NDArray[np.float64]
) -> NDArray[np.complex128]:
    """Evaluate S₂₁ model from lmfit Parameters (mixer terms only if present)."""
    mix = {name: params[name].value for name in MIXER_PARAMS if name in params}
    return s21_model(
        f,
        f_r=params["f_r"].value,
        Q_i=params["Q_i"].value,
        Q_c=params["Q_c"].value,
        f_m=params["f_m"].value,
        g0=params["g0"].value,
        g1=params["g1"].value,
        g2=params["g2"].value,
        phi0=params["phi0"].value,
        phi1=params["phi1"].value,
        x_a=params["x_a"].value,
        a=params["a"].value,
        **mix,
    )


def _resolve_sigma(
    z: NDArray[np.complex128], sigma: float | complex | str | None, mixer: bool
) -> float | tuple[float, float]:
    """Residual weights for :func:`fit_s21` (see its ``sigma`` parameter)."""
    if sigma is None:
        sigma = "components" if mixer else "scalar"
    if isinstance(sigma, str):
        if sigma == "scalar":
            return _estimate_sigma(z)
        if sigma == "components":
            s_re, s_im = estimate_sigma_second_difference(z, return_components=True)
            return (float(s_re) + 1e-30, float(s_im) + 1e-30)
        raise ValueError(f"sigma must be 'scalar', 'components' or a number, got {sigma!r}")
    if isinstance(sigma, complex):
        if not (sigma.real > 0 and sigma.imag > 0):
            raise ValueError(f"complex sigma needs positive real and imaginary parts, got {sigma}")
        return (float(sigma.real), float(sigma.imag))
    sigma = float(sigma)
    if not sigma > 0:
        raise ValueError(f"sigma must be > 0, got {sigma}")
    return sigma


# ---------------------------------------------------------------------------
# Main fitting function
# ---------------------------------------------------------------------------


def fit_s21(
    sweep: SweepData,
    nonlinear: bool = False,
    quadratic_gain: bool = False,
    params: lmfit.Parameters | None = None,
    method: str = "leastsq",
    *,
    mixer: bool = False,
    iq_offset: complex | None = None,
    fit_offset: bool = False,
    mixer_guess: tuple[float, float] | None = None,
    sigma: float | complex | str | None = None,
    a_max: float = A_MAX_DEFAULT,
    robust_nonlinear: bool | None = None,
) -> S21FitResult:
    """Fit S₂₁(f) to extract f_r, Q_i, Q_c and calibration parameters.

    Parameters
    ----------
    sweep : SweepData
        Raw frequency sweep.
    nonlinear : bool, optional
        If True, include the Swenson nonlinearity parameter ``a``.
        The fit first runs with a = 0 (linear), then refines with a freed.
        The nonlinear fit is kept only if it lowers the Akaike information
        criterion (AIC); otherwise the linear fit is returned and
        ``result.nonlinear`` is False.  Default: False.
    quadratic_gain : bool, optional
        If True, include a quadratic gain term ``g2``.  Default: False.
    params : lmfit.Parameters, optional
        Custom initial parameters.  If None, :func:`guess_s21_params` is used.
        Mixer parameters present in ``params`` are used as given.
    method : str, optional
        Minimization method passed to lmfit.  Default: ``'leastsq'``
        (Levenberg-Marquardt).
    mixer : bool, optional
        Fit the IQ-mixer amplitude and phase imbalance (α, β) of homodyne
        (analog-readout) data; see :func:`mkidtools.models.s21.mixer`.
        Default False (VNA data: no mixer term).
    iq_offset : complex, optional
        Measured I/Q offset γ + iδ of the mixer in the units of
        ``sweep.s21`` (for mkidcalculator-format data, the mean of the
        sweep's ``z_offset``).  Fixed in the fit unless ``fit_offset``.
        Default None (no offset).
    fit_offset : bool, optional
        Free γ and δ.  Default False: the offset is degenerate with the
        gain polynomial unless the gain is calibrated, so it is normally
        measured and fixed (the ``mkidcalculator`` convention).
    mixer_guess : (float, float), optional
        Starting (α, β).  Default: :func:`guess_mixer_imbalance`.
    sigma : float, complex, {"scalar", "components"} or None, optional
        Residual weights.  A float weights both components equally; a complex
        number gives (σ_I, σ_Q) as (real, imag); ``"scalar"`` is the
        package's second-difference estimate averaged over components;
        ``"components"`` estimates σ_I and σ_Q separately.  Default None:
        ``"scalar"`` without the mixer, ``"components"``
        with it (an imbalanced mixer scales the two channels differently).
    a_max : float, optional
        Upper bound on ``a`` in the nonlinear stage.  Default 0.77 (just
        below bifurcation); raise it to fit sweeps past the bifurcation.
    robust_nonlinear : bool, optional
        Multi-start the nonlinear stage: start it both from the linear-fit
        result and from the initial guess, each at a ∈ {0.01, 0.1, 0.3, 0.6}
        (those below ``a_max``), and keep the lowest χ².  Default None:
        True with ``mixer``, False otherwise (a single start from the linear
        fit at a = 0.01).  Strongly nonlinear loops
        (a ≳ 0.5) drive the linear stage far from the answer (χ² up to 10³×
        the minimum on measured analog-readout sweeps), and a nonlinear stage started
        there can stay trapped; starting from the guess avoids that.

    Returns
    -------
    S21FitResult
        Fit results including parameters, model, calibrated data, and
        uncertainty information.
    """
    f = sweep.freqs
    z = sweep.s21
    use_mixer = mixer or iq_offset is not None or fit_offset
    sig = _resolve_sigma(z, sigma, mixer)

    # ── Stage 1: linear fit ──
    if params is None:
        if use_mixer:
            p = guess_s21_params(
                sweep,
                nonlinear=False,
                quadratic_gain=quadratic_gain,
                mixer=mixer,
                iq_offset=iq_offset,
                fit_offset=fit_offset,
                mixer_guess=mixer_guess,
            )
        else:
            p = guess_s21_params(sweep, nonlinear=False, quadratic_gain=quadratic_gain)
    else:
        p = params.copy()
        p["a"].set(value=0.0, vary=False)

    result_linear = lmfit.minimize(
        _residual, p, args=(f, z, sig), method=method, max_nfev=5000
    )

    best_result = result_linear
    best_params = result_linear.params

    # ── Stage 2: nonlinear refinement ──
    if robust_nonlinear is None:
        robust_nonlinear = mixer
    if nonlinear:
        if robust_nonlinear:
            starts = [
                (src, a0) for src in (result_linear.params, p) for a0 in _A_STARTS if a0 < a_max
            ]
        else:
            starts = [(result_linear.params, 0.01)]
        result_nl = None
        for src, a0 in starts:
            p_nl = src.copy()
            p_nl["a"].set(vary=True, value=a0, min=0.0, max=a_max)
            trial = lmfit.minimize(
                _residual, p_nl, args=(f, z, sig), method=method, max_nfev=5000
            )
            if result_nl is None or trial.chisqr < result_nl.chisqr:
                result_nl = trial
        # Use the nonlinear fit if it improves AIC
        if result_nl.aic < result_linear.aic:
            best_result = result_nl
            best_params = result_nl.params
            logger.info(
                "Nonlinear fit accepted (ΔAIC=%.1f, a=%.4f)",
                result_linear.aic - result_nl.aic,
                best_params["a"].value,
            )
        else:
            logger.info("Nonlinear fit rejected by AIC; keeping linear fit.")

    # ── Build result ──
    model_eval = _eval_model(best_params, f)

    # Calibrated data: strip the mixer (if fitted) and the baseline
    if any(name in best_params for name in MIXER_PARAMS):
        z_cal = calibrate_iq(z, f, best_params)
    else:
        bl = baseline(
            f,
            f_m=best_params["f_m"].value,
            g0=best_params["g0"].value,
            g1=best_params["g1"].value,
            g2=best_params["g2"].value,
            phi0=best_params["phi0"].value,
            phi1=best_params["phi1"].value,
        )
        z_cal = z / bl

    success = best_result.success and best_result.errorbars

    if not success:
        logger.warning(
            "Fit may not have converged or covariance estimation failed. "
            "Check S21FitResult.lmfit_result for details."
        )

    sig_pair = sig if isinstance(sig, tuple) else (sig, sig)
    return S21FitResult(
        params=best_params,
        lmfit_result=best_result,
        sweep=sweep,
        s21_model=model_eval,
        s21_calibrated=z_cal,
        nonlinear=nonlinear and best_params["a"].vary,
        success=success,
        sigma=(float(sig_pair[0]), float(sig_pair[1])),
    )
