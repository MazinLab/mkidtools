"""Unit tests for mkidtools.pulses.lineshape (EMG and two-Gaussian line models)."""

import numpy as np
import pytest
from scipy import integrate

from mkidtools.pulses.lineshape import (
    curve_fwhm,
    emg_fwhm,
    emg_pdf,
    fit_emg,
    fit_two_gaussian,
    two_gaussian_pdf,
)
from mkidtools.pulses.resolution import FWHM_PER_SIGMA
from tests.unit._pulses_line_data import emg_sample, two_gaussian_sample

# Reference values from an independent reference implementation of the same EMG fit, run once
# on tests/unit/_pulses_line_data.emg_sample() with start (1, ln 0.02, ln 30, 0.3, 0.1, 0)
# (EMG_SINGLE) and on emg_sample(n=400, seed=5) with the default six starts (EMG_MULTI). The
# values are hard-coded so the test does not depend on that implementation.
EMG_SINGLE = {
    "fwhm": 0.055117696555580964,
    "theta": [
        0.9989300623774058,
        -3.8595024652662446,
        3.390328507698497,
        0.2968613244508741,
        0.08540978428468965,
        0.28346772135293696,
    ],
    "nll": -2936.659456717213,
    "n": 1500,
}
EMG_MULTI = {
    "fwhm": 0.05287516057208297,
    "theta": [
        0.99624203678243,
        -3.8404824149405945,
        2.4806893889424653,
        0.15454444330580455,
        0.05418475195699961,
        5.168507482095562,
    ],
    "nll": -803.1875166161184,
    "n": 400,
}
THETA_TRUE = np.array([1.0, np.log(0.02), np.log(30.0), 0.3, 0.1, 0.0])


@pytest.mark.unit
def test_curve_fwhm_gaussian():
    x = np.linspace(-5, 5, 20001)
    fw, xl, xr = curve_fwhm(x, np.exp(-0.5 * x**2))
    assert fw == pytest.approx(FWHM_PER_SIGMA, rel=1e-6)
    assert xl == pytest.approx(-xr, rel=1e-6)
    assert np.isnan(curve_fwhm(x, x)[0])  # maximum at the edge


@pytest.mark.unit
@pytest.mark.parametrize(
    "theta",
    [THETA_TRUE, np.array([0.98, np.log(0.03), np.log(10.0), 0.4, 0.2, 2.0])],
)
def test_emg_pdf_normalised(theta):
    a, b = 0.85, 1.15
    val, _ = integrate.quad(
        lambda x: float(emg_pdf(np.array([x]), theta, a, b)[0]), a, b, limit=200
    )
    assert val == pytest.approx(1.0, rel=2e-4)  # tail normalised by a 4001-point trapezoid


@pytest.mark.unit
def test_emg_pdf_no_tail_is_truncated_gaussian():
    th = np.array([1.0, np.log(0.03), np.log(30.0), 0.0, 0.0, 0.0])
    x = np.linspace(0.9, 1.1, 5)
    g = np.exp(-0.5 * ((x - 1) / 0.03) ** 2) / (0.03 * np.sqrt(2 * np.pi))
    from scipy.special import ndtr

    np.testing.assert_allclose(emg_pdf(x, th, 0.85, 1.15), g / (ndtr(5) - ndtr(-5)), rtol=1e-12)
    assert emg_fwhm(th) == pytest.approx(FWHM_PER_SIGMA * 0.03, rel=1e-4)


@pytest.mark.unit
def test_fit_emg_matches_reference_values():
    """EMG fits match the values from an independent reference implementation."""
    u = emg_sample()
    f = fit_emg(u, start=THETA_TRUE)
    np.testing.assert_allclose(f.theta, EMG_SINGLE["theta"], rtol=1e-10, atol=1e-12)
    assert f.nll == pytest.approx(EMG_SINGLE["nll"], rel=1e-12)
    assert f.fwhm == pytest.approx(EMG_SINGLE["fwhm"], rel=1e-10)
    assert f.n == EMG_SINGLE["n"]
    assert emg_fwhm(f.theta) == pytest.approx(f.fwhm, rel=1e-12)
    m = fit_emg(emg_sample(n=400, seed=5))
    np.testing.assert_allclose(m.theta, EMG_MULTI["theta"], rtol=1e-8, atol=1e-10)
    assert m.nll == pytest.approx(EMG_MULTI["nll"], rel=1e-12)
    assert m.fwhm == pytest.approx(EMG_MULTI["fwhm"], rel=1e-8)


@pytest.mark.unit
def test_fit_emg_recovers_parameters():
    u = emg_sample(n=1500)
    f = fit_emg(
        u, start=THETA_TRUE + np.array([0.005, 0.2, -0.3, -0.1, 0.05, 0.0]), compute_stderr=True
    )
    assert f.converged
    se = f.stderr
    assert se is not None and np.all(se > 0)
    p = f.params
    assert abs(p["mu"] - 1.0) < 4 * se[0]
    assert abs(np.log(p["sigma"]) - np.log(0.02)) < 4 * se[1]
    assert abs(p["f_tail"] - 0.3) < 4 * se[3] + 0.02
    assert abs(p["f_bg"] - 0.1) < 4 * se[4] + 0.02
    # the true signal FWHM is recovered within the statistical scatter
    assert emg_fwhm(f.theta, include_background=False) == pytest.approx(
        emg_fwhm(THETA_TRUE, include_background=False), rel=0.1
    )


@pytest.mark.unit
def test_two_gaussian_pdf_normalised():
    th = np.array([1.0, np.log(0.03), 0.93, np.log(0.02), 0.25, 0.1, 1.0])
    val, _ = integrate.quad(
        lambda x: float(two_gaussian_pdf(np.array([x]), th, 0.85, 1.15)[0]), 0.85, 1.15, limit=200
    )
    assert val == pytest.approx(1.0, rel=1e-8)


@pytest.mark.unit
def test_fit_two_gaussian_recovers_parameters():
    u = two_gaussian_sample()
    f = fit_two_gaussian(u, (0.85, 1.15), compute_stderr=True)
    assert f.converged
    p, se = f.params, f.stderr
    assert se is not None
    assert abs(p["mu1"] - 1.0) < 4 * se[0]
    assert abs(p["sigma1"] - 0.025) < 4 * 0.025 * se[1]
    assert abs(p["mu2"] - 0.93) < 4 * se[2]
    assert abs(p["f2"] - 0.25) < 4 * se[4] + 0.01
    assert f.extra["fwhm_main"] == pytest.approx(FWHM_PER_SIGMA * p["sigma1"])
    assert f.R * f.fwhm == pytest.approx(1.0)
