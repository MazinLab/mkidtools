"""Unit tests for mkidtools.pulses.calibration (energy-blind resolving-power chain)."""

import numpy as np
import pytest

from mkidtools.pulses.calibration import (
    CAL_KINDS,
    kde_fwhm_fast,
    ladder_local_R,
    local_slope_R,
    lowo_fit,
    lowo_resolving_power,
    make_calibration,
    noise_limited_R,
    secant_R,
    select_filter_length,
    windowed_energies,
    windowed_local_R,
    windowed_medians,
    windowed_secant_R,
)
from mkidtools.pulses.resolution import FWHM_PER_SIGMA, kde_fwhm
from tests.unit._pulses_line_data import LINE_E, LN_R_COEF, line_responses, r_true

# --------------------------------------------------------------------------------------------
# Reference values computed once with an independent reference implementation of the same
# energy-blind method, run on tests/unit/_pulses_line_data.line_responses(): its windowed
# medians and leave-one-line-out calibration fits, the all-lines calibration with local-slope and
# secant R, the noise-limited R (sigma_r = 0.01), and the L* filter-length rule on a 3-length
# ladder (R = 8, 12, 12.05; seeds 21, 22, 23). The values are hard-coded so the tests do not
# depend on that implementation.
WM_MED = [
    1.608452183863218,
    1.3388570501744155,
    1.1378722879277499,
    0.9679021087016019,
    0.8344800409919382,
]
WM_NIN = [736, 736, 736, 742, 760]
WM_ITER = 2
COEF_ALL = [0.050568754840449946, 0.8456158989485341, -0.22275500227828113]
R_ALL = [
    13.459593786582374,
    10.74156132505435,
    12.056130507385546,
    10.675180641765722,
    13.392774586669395,
]
R_SEC = [
    14.54268304554451,
    11.871808348814358,
    13.608072764763298,
    12.282888097636448,
    15.757673585400742,
]
R_LOWO = [
    13.567311052576605,
    10.741424822086184,
    12.045800830907055,
    10.68447944195977,
    13.56809111424984,
]
COEF_LOWO = [
    [0.056737356312479205, 0.8420972570708548, -0.22247347232250939],
    [0.05079689712777014, 0.8453752894269373, -0.22272923619783777],
    [0.05637693652790516, 0.8407738535684757, -0.2224234210183039],
    [0.047523115525033514, 0.8472387646153201, -0.2223640151423124],
    [0.03663824566348651, 0.8608390820817851, -0.22637845745885332],
]
P_LOWO = [
    0.9315672294552236,
    0.9050907669271534,
    0.8864916148966641,
    0.868447718150863,
    0.864414254123388,
]
R_NOISE = [
    63.71945953811523,
    51.45505568200943,
    42.776704808694156,
    35.75746816647417,
    30.524079925223244,
]
R_LOWO_PLAIN = [
    13.621183380319044,
    10.709464622706777,
    11.980299901469765,
    10.623176082255979,
    13.575259490488017,
]
LADDER_R = [
    [8.06031221340446, 7.96730616394237, 8.251460671841494, 7.5792023990470385, 7.339880969739514],
    [
        11.004597735272625,
        11.340711638115845,
        12.769756304094003,
        12.456553369333644,
        11.331491470431184,
    ],
    [
        10.203650000471796,
        12.478933445328853,
        11.006068549321991,
        11.66508352967583,
        12.528267243530529,
    ],
]
L_STAR = 128
# --------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def lines():
    return line_responses()


# ---------------------------------------------------------------------------- KDE
@pytest.mark.unit
def test_kde_fwhm_fast_gaussian_recovers_fwhm():
    rng = np.random.default_rng(1)
    sigma = 0.05
    x = rng.normal(1.0, sigma, 20000)
    k = kde_fwhm_fast(x)
    # kernel broadening: sqrt(sigma^2 + sigma_k^2)
    expected = FWHM_PER_SIGMA * np.hypot(sigma, k["kernel_sigma"])
    assert k["fwhm"] == pytest.approx(expected, rel=0.02)
    assert k["peak"] == pytest.approx(1.0, abs=0.005)


@pytest.mark.unit
def test_kde_fwhm_fast_agrees_with_stock_kde(lines):
    e = lines[1]
    assert kde_fwhm_fast(e)["fwhm"] == pytest.approx(kde_fwhm(e)["fwhm"], rel=0.005)


@pytest.mark.unit
def test_kde_fwhm_fast_degenerate_inputs():
    assert np.isnan(kde_fwhm_fast([1.0, 2.0])["fwhm"])
    assert np.isnan(kde_fwhm_fast(np.ones(50))["fwhm"])
    x = np.r_[np.random.default_rng(0).normal(0, 1, 500), np.nan, np.inf]
    k = kde_fwhm_fast(x, return_curve=True)
    assert np.isfinite(k["fwhm"])
    assert k["x_right"] - k["x_left"] == pytest.approx(k["fwhm"], rel=1e-9)
    assert k["pdf"].sum() * (k["x"][1] - k["x"][0]) == pytest.approx(1.0, rel=1e-3)



# ---------------------------------------------------------------------------- calibration
@pytest.mark.unit
@pytest.mark.parametrize("kind", CAL_KINDS)
def test_make_calibration_passes_near_points(kind):
    E = LINE_E[::-1][:3]
    r = r_true(E)
    cal = make_calibration(kind, r, E)
    tol = {"spline": 1e-10, "loglog": 0.005, "quad": 0.02, "linear": 0.05}[kind]
    np.testing.assert_allclose(cal(r), E, rtol=tol)
    # slope matches a finite difference
    h = 1e-6
    fd = (cal(r + h) - cal(r - h)) / (2 * h)
    np.testing.assert_allclose(cal.slope(r), fd, rtol=1e-3)


@pytest.mark.unit
def test_make_calibration_loglog_recovers_curve():
    """Five exact points of a quadratic ln r(ln E): the loglog curve is that curve."""
    r = r_true(LINE_E)
    cal = make_calibration("loglog", r[::-1], LINE_E[::-1])  # order does not matter
    assert cal.params["deg"] == 2
    np.testing.assert_allclose(cal.params["coef"], LN_R_COEF, atol=1e-10)
    e = np.linspace(0.9, 2.5, 50)
    np.testing.assert_allclose(cal(r_true(e)), e, rtol=1e-6)
    # dE/dr = E / (r p),  p = d ln r / d ln E
    p = np.polyval(np.polyder(LN_R_COEF), np.log(e))
    np.testing.assert_allclose(cal.slope(r_true(e)), e / (r_true(e) * p), rtol=1e-5)
    # three lines: a power law (degree 1)
    assert make_calibration("loglog", r[:3], LINE_E[:3]).params["deg"] == 1


@pytest.mark.unit
def test_make_calibration_linear_quad_exact():
    E = np.array([1.0, 1.5, 2.0])
    cal = make_calibration("linear", 0.4 * E, E)
    assert cal.params["k"] == pytest.approx(2.5)
    a, b = 1.7, 0.3  # responses that solve E = a r + b r^2 exactly
    r = (-a + np.sqrt(a * a + 4 * b * E)) / (2 * b)
    cal = make_calibration("quad", r, E)
    assert cal.params["a"] == pytest.approx(a, rel=1e-10)
    assert cal.params["b"] == pytest.approx(b, rel=1e-8)


@pytest.mark.unit
def test_make_calibration_unknown_kind():
    with pytest.raises(ValueError, match="unknown calibration kind"):
        make_calibration("cubic", [1, 2, 3], [1, 2, 3])



# ---------------------------------------------------------------------------- R estimators
@pytest.mark.unit
def test_R_estimators_recover_known_R():
    """Gaussian line in energy, response linear in E: secant = local = R (kernel-broadened)."""
    R_true, E0, n = 15.0, 1.5, 6000
    rng = np.random.default_rng(4)
    e = rng.normal(E0, E0 / (FWHM_PER_SIGMA * R_true), n)
    r = 0.7 * e
    cal = make_calibration("linear", [0.7 * E0, 0.7 * 2.0], [E0, 2.0])
    k = kde_fwhm_fast(e)
    R_kde = E0 / (FWHM_PER_SIGMA * np.hypot(E0 / (FWHM_PER_SIGMA * R_true), k["kernel_sigma"]))
    loc = local_slope_R(r, cal, E0)
    sec = secant_R(r)
    assert loc["R"] == pytest.approx(R_kde, rel=0.03)
    assert sec["R"] == pytest.approx(loc["R"], rel=0.01)
    assert loc["slope"] == pytest.approx(1 / 0.7)
    assert windowed_local_R(r, cal, E0) == pytest.approx(loc["R"], rel=1e-12)
    assert windowed_secant_R(r, cal, E0) == pytest.approx(sec["R"], rel=1e-12)
    # noise-limited R with the response noise of the line
    sig_r = 0.7 * E0 / (FWHM_PER_SIGMA * R_true)
    assert noise_limited_R(sig_r, cal, 0.7 * E0, E0) == pytest.approx(R_true, rel=1e-12)
    assert noise_limited_R(sig_r, None, 0.7 * E0, E0) == pytest.approx(R_true, rel=1e-12)


@pytest.mark.unit
def test_windowed_energies_drops_background(lines):
    cal = make_calibration("loglog", r_true(LINE_E), LINE_E)
    en, rw = windowed_energies(cal, lines[0], LINE_E[0])
    assert en.size == rw.size < lines[0].size
    assert en.min() >= 0.53 * LINE_E[0] and en.max() <= 1.67 * LINE_E[0]



# ---------------------------------------------------------------------------- energy-blind chain
@pytest.mark.unit
def test_windowed_medians_match_reference_values(lines):
    """Windowed medians match values from an independent reference implementation."""
    med, masks, conv = windowed_medians(lines, LINE_E)
    np.testing.assert_allclose(med, WM_MED, rtol=1e-12)
    assert [int(m.sum()) for m in masks] == WM_NIN
    assert conv["iterations"] == WM_ITER and conv["converged"]
    # the windowed medians sit on the true curve (the plain ones are pulled by the background)
    plain = np.array([np.median(x) for x in lines])
    true = r_true(LINE_E)
    assert np.max(np.abs(med / true - 1)) < np.max(np.abs(plain / true - 1))
    assert np.max(np.abs(med / true - 1)) < 0.005


@pytest.mark.unit
def test_lowo_fit_matches_reference_values():
    """Leave-one-line-out fits match an independent reference implementation."""
    med = np.asarray(WM_MED)
    for i in range(LINE_E.size):
        cal = lowo_fit(med, LINE_E, i)
        np.testing.assert_allclose(cal.params["coef"], COEF_LOWO[i], rtol=1e-10, atol=1e-13)
    # held-out line is not used
    med2 = med.copy()
    med2[2] *= 1.3
    np.testing.assert_array_equal(
        lowo_fit(med2, LINE_E, 2).params["coef"], lowo_fit(med, LINE_E, 2).params["coef"]
    )


@pytest.mark.unit
def test_lowo_resolving_power_matches_reference_values(lines):
    """Every R estimate of the chain matches an independent reference implementation."""
    res = lowo_resolving_power(lines, LINE_E, sigma_r=0.01)
    np.testing.assert_allclose(res["median"], WM_MED, rtol=1e-12)
    np.testing.assert_allclose(res["R_lowo"], R_LOWO, rtol=1e-9)
    np.testing.assert_allclose(res["R_all_lines_cal"], R_ALL, rtol=1e-9)
    np.testing.assert_allclose(res["R_secant"], R_SEC, rtol=1e-9)
    np.testing.assert_allclose(res["p_lowo"], P_LOWO, rtol=1e-9)
    np.testing.assert_allclose(res["R_noise"], R_NOISE, rtol=1e-9)
    plain = lowo_resolving_power(lines, LINE_E, use_windowed_medians=False)
    np.testing.assert_allclose(plain["R_lowo"], R_LOWO_PLAIN, rtol=1e-9)


@pytest.mark.unit
def test_lowo_resolving_power_recovers_R_and_errors():
    """Lines of known R = 12 (n = 3000): mean LOWO R within a few % of the KDE expectation."""
    R_true = 12.0
    evs = line_responses(R=R_true, n=3000, seed=31)
    res = lowo_resolving_power(evs, LINE_E, n_boot=8, n_rep=8, seed=2)
    # the KDE kernel broadens the line: sigma_k = n^-1/5 sigma (n in-window events)
    n_in = 0.92 * 3000
    R_expect = R_true / np.sqrt(1 + n_in ** (-0.4))
    assert np.mean(res["R_lowo"]) == pytest.approx(R_expect, rel=0.04)
    assert np.all(res["R_stat"] > 0) and np.all(res["R_stat"] < 0.1 * R_true)
    assert np.all(np.isfinite(res["R_slope"]))
    assert res["gain_scatter"] < 0.01


@pytest.mark.unit
def test_select_filter_length_rule():
    lengths = [64, 128, 192, 256]
    R = np.array([[8.0, 9.0], [10.0, 10.4], [10.2, 10.6], [10.1, 10.5]])
    # means 8.5, 10.2, 10.4, 10.3 -> 0.99 * 10.4 = 10.296: 128 fails, 192 is L*
    assert select_filter_length(lengths, R) == 192
    assert select_filter_length(lengths, R, tol=0.02) == 128
    assert select_filter_length(lengths, R.mean(axis=1)) == 192
    # shortest, not first, for an unsorted ladder
    assert select_filter_length([256, 192, 128], [10.3, 10.4, 10.35]) == 128
    assert select_filter_length(lengths, [np.nan, 10.0, 9.0, 8.0]) == 128
    with pytest.raises(ValueError):
        select_filter_length(lengths, [1.0, 2.0])


@pytest.mark.unit
def test_ladder_and_L_star_match_reference_values():
    """Ladder R values and the chosen L* match an independent reference implementation."""
    ladder_ev = [line_responses(R=R, seed=s) for R, s in ((8.0, 21), (12.0, 22), (12.05, 23))]
    Rm = ladder_local_R(ladder_ev, LINE_E)
    np.testing.assert_allclose(Rm, LADDER_R, rtol=1e-9)
    assert select_filter_length((64, 128, 256), Rm) == L_STAR
