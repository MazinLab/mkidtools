"""Unit tests for mkidtools.pulses.resolution and .averages."""

import numpy as np
import pytest
from scipy.interpolate import make_interp_spline

from mkidtools.pulses.averages import (
    AverageAccumulator,
    log_bin_coverage,
    log_bin_edges,
    log_bin_matrix,
)
from mkidtools.pulses.resolution import (
    FWHM_PER_SIGMA,
    bootstrap_resolving_power,
    energy_calibration,
    gaussian_resolving_power,
    kde_fwhm,
    line_resolutions,
    noise_limited_resolving_power,
    quadratic_spline_roots,
    resolving_power,
)


@pytest.mark.unit
def test_energy_calibration_passes_through_points():
    r = [0.86, 1.11, 1.44]
    e = [1.1587, 1.5120, 1.9997]
    cal = energy_calibration(r, e)
    np.testing.assert_allclose(cal(np.array([0.0] + r)), [0.0] + e, atol=1e-12)
    assert cal.k == 2
    ref = make_interp_spline(np.array([0.0] + r), np.array([0.0] + e), k=2, bc_type="not-a-knot")
    np.testing.assert_allclose(cal.c, ref.c, rtol=1e-14)


@pytest.mark.unit
def test_quadratic_spline_roots():
    from scipy.interpolate import InterpolatedUnivariateSpline

    x = np.linspace(-2, 3, 60)
    spl = InterpolatedUnivariateSpline(x, x**3 / 3 - x, k=3)  # derivative x² − 1: roots ±1
    roots = np.sort(quadratic_spline_roots(spl.derivative()))
    np.testing.assert_allclose(roots, [-1.0, 1.0], atol=1e-6)


@pytest.mark.unit
def test_kde_and_gaussian_resolution_of_a_gaussian_line():
    rng = np.random.default_rng(0)
    e0, sig = 1.5, 0.05
    e = rng.normal(e0, sig, 20000)
    k = kde_fwhm(e)
    assert k["fwhm"] == pytest.approx(FWHM_PER_SIGMA * sig, rel=0.06)
    assert k["peak"] == pytest.approx(e0, abs=0.01)
    rp = resolving_power(e, e0)
    assert rp["R"] == pytest.approx(e0 / (FWHM_PER_SIGMA * sig), rel=0.06)
    g = gaussian_resolving_power(e, e0)
    assert g["sigma"] == pytest.approx(sig, rel=0.03)
    # a low-energy tail does not drag the core fit
    tail = rng.uniform(0.5, 1.4, 2000)
    g2 = gaussian_resolving_power(np.concatenate([e, tail]), e0)
    assert g2["sigma"] == pytest.approx(sig, rel=0.06)
    b = bootstrap_resolving_power(e[:3000], e0, n_boot=30, seed=1)
    assert 0 < b["R_boot_std"] < 0.1 * b["R"]


@pytest.mark.unit
def test_noise_limited_r_linear_and_spline():
    var = 0.03**2
    lin = noise_limited_resolving_power(var, None, 2.0, response_at_line=1.4)
    assert lin["R"] == pytest.approx(1.4 / (FWHM_PER_SIGMA * 0.03))
    cal = energy_calibration([0.7, 1.0, 1.4], [1.0, 1.0 / 0.7, 2.0])  # linear: E = r/0.7
    sp = noise_limited_resolving_power(var, cal, 2.0)
    assert sp["R"] == pytest.approx(lin["R"], rel=1e-6)


@pytest.mark.unit
def test_line_resolutions_consistent():
    rng = np.random.default_rng(4)
    E = [1.16, 1.51, 2.0]
    resp = [rng.normal(0.7 * e, 0.02, 4000) for e in E]
    out = line_resolutions(resp, E, [0.02**2] * 3)
    for line, e in zip(out["lines"], E, strict=True):
        assert line["R_gauss"] == pytest.approx(line["R_noise"], rel=0.08)
        assert line["R"] == pytest.approx(line["R_noise"], rel=0.12)
        assert line["energy"] == e


@pytest.mark.unit
def test_log_bin_matrix_rows_average():
    dt = 1.25e-6
    edges = log_bin_edges(2e-6, 2.5e-3, 25)
    B = log_bin_matrix(4000, dt, 2000.3, edges)
    np.testing.assert_allclose(B.sum(axis=1), 1.0, rtol=1e-12)
    cov = log_bin_coverage(4000, dt, 2000.3, edges)
    assert np.all(cov[:-1] > 0.999) and 0.99 < cov[-1] < 1.0  # last bin runs past the record
    # a sampled ramp (sample-and-hold) averages to the bin centre within half a sample
    t = (np.arange(4000) - 2000.3) * dt
    assert np.all(np.abs(B @ t - 0.5 * (edges[1:] + edges[:-1])) <= dt / 2)


@pytest.mark.unit
def test_average_accumulator_matches_numpy_and_is_chunk_invariant():
    rng = np.random.default_rng(5)
    n, T = 300, 200
    x = {"a": rng.normal(size=(n, T)), "b": rng.normal(size=(n, T)) + 1.0}
    B = log_bin_matrix(T, 1.0, 50.0, log_bin_edges(1.0, 120.0, 6))
    W = rng.poisson(1.0, (n, 40)).astype(np.uint8)
    accs = []
    for chunk in (300, 37):
        acc = AverageAccumulator(["a", "b"], T, B, W)
        for i0 in range(0, n, chunk):
            idx = np.arange(i0, min(i0 + chunk, n))
            acc.add({k: v[idx] for k, v in x.items()}, idx)
        accs.append(acc.result())
    r0, r1 = accs
    np.testing.assert_allclose(r0["mean"][0], x["a"].mean(axis=0), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(r0["sem"][1], x["b"].std(axis=0, ddof=1) / np.sqrt(n), rtol=1e-10)
    v = np.concatenate([x["a"] @ B.T, x["b"] @ B.T], axis=1)
    np.testing.assert_allclose(r0["log_cov"], np.cov(v, rowvar=False) / n, rtol=1e-8, atol=1e-14)
    for k in ("mean", "log_mean", "log_cov", "log_boot"):
        np.testing.assert_allclose(r0[k], r1[k], rtol=1e-10, atol=1e-13)
    # bootstrap covariance ≈ sample covariance of the mean
    d0 = np.diag(r0["log_cov"])
    d1 = np.diag(r0["log_cov_boot"])
    assert np.median(d1 / d0) == pytest.approx(1.0, abs=0.35)
