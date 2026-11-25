"""Unit tests for the S21 noise estimators (fitting/_noise.py)."""

import numpy as np
import pytest

from mkidtools.fitting._noise import (
    SECOND_DIFFERENCE_VARIANCE_FACTOR,
    _estimate_sigma,
    _estimate_sigma_min_window,
    estimate_sigma,
    estimate_sigma_second_difference,
)
from mkidtools.models.s21 import s21_model


def _legacy_estimate_sigma(z, window=10):
    """Verbatim copy of the earlier window-minimum ``_estimate_sigma`` (kept as min_window)."""
    N = len(z)
    if N < 2 * window:  # noqa: SIM300 - verbatim copy
        return float(np.std(z.real)) + 1e-30
    stds = np.empty(N - window)
    for i in range(N - window):
        chunk = z[i : i + window]
        stds[i] = np.std(chunk.real, ddof=1) + np.std(chunk.imag, ddof=1)
    return float(np.min(stds) / 2.0) + 1e-30


def _white(n, sigma_re, sigma_im, seed):
    rng = np.random.default_rng(seed)
    return sigma_re * rng.normal(size=n) + 1j * sigma_im * rng.normal(size=n)


@pytest.mark.unit
def test_second_difference_constant():
    x = np.random.default_rng(0).normal(size=1_000_000)
    d2 = x[2:] - 2.0 * x[1:-1] + x[:-2]
    assert SECOND_DIFFERENCE_VARIANCE_FACTOR == 6.0
    assert d2.var() == pytest.approx(6.0, rel=0.01)


@pytest.mark.unit
@pytest.mark.parametrize("robust", [False, True])
def test_white_noise_recovered_to_2_percent(robust):
    z = _white(40001, 0.37, 0.37, seed=1)
    assert estimate_sigma_second_difference(z, robust=robust) == pytest.approx(0.37, rel=0.02)
    # The window-minimum estimator is biased low by ~2x (documented, kept for comparison).
    assert _estimate_sigma_min_window(z[:2001]) < 0.6 * 0.37


@pytest.mark.unit
def test_per_quadrature_components():
    z = _white(40001, 0.2, 0.5, seed=2)
    s_re, s_im = estimate_sigma_second_difference(z, return_components=True)
    assert s_re == pytest.approx(0.2, rel=0.02)
    assert s_im == pytest.approx(0.5, rel=0.02)
    total = estimate_sigma_second_difference(z)
    assert total == pytest.approx(np.sqrt(0.5 * (s_re**2 + s_im**2)), rel=1e-12)


def _resonance(n):
    f = np.linspace(4.2495e9, 4.2505e9, n)
    return s21_model(f, 4.25e9, 1.5e5, 3.6e4, 4.25e9, 2.3, 0.4, 0.0, 1.1, -1200.0, x_a=5e-6)


@pytest.mark.unit
@pytest.mark.parametrize("robust", [False, True])
def test_resonance_dip_and_baseline_do_not_bias(robust):
    """A high-Q dip in the middle and a sloped, delayed baseline are ignored."""
    sigma = 2e-3
    z = _resonance(4001) + _white(4001, sigma, sigma, seed=3)
    assert estimate_sigma_second_difference(z, robust=robust) == pytest.approx(sigma, rel=0.05)
    # Coarse sampling (4 points per linewidth): the dip's own curvature would
    # bias a whole-band estimate by ~20 %σ; the outer quarters see < 1 %σ.
    clean = _resonance(401)
    assert estimate_sigma_second_difference(clean) < 0.01 * sigma
    assert estimate_sigma_second_difference(clean, edge_fraction=0.5) > 0.1 * sigma


@pytest.mark.unit
def test_package_estimate_sigma_is_unbiased():
    """_estimate_sigma (used by fit_s21) is unbiased on white noise and ignores the dip."""
    vals = [_estimate_sigma(_white(2001, 1.0, 1.0, seed=s)) for s in range(20)]
    assert np.mean(vals) == pytest.approx(1.0, rel=0.05)
    legacy = [_estimate_sigma_min_window(_white(2001, 1.0, 1.0, seed=s)) for s in range(20)]
    assert np.mean(legacy) == pytest.approx(0.49, abs=0.05)
    sigma = 3e-3
    z = _resonance(1001) + _white(1001, sigma, sigma, seed=7)
    assert _estimate_sigma(z) == pytest.approx(sigma, rel=0.08)
    assert _estimate_sigma(z, window=25) == _estimate_sigma(z)  # window is ignored


@pytest.mark.unit
def test_robust_ignores_glitches():
    z = _white(20001, 0.1, 0.1, seed=4)
    z[[100, 900, 1500, 19000]] += 50.0
    assert estimate_sigma_second_difference(z, robust=True) == pytest.approx(0.1, rel=0.05)
    assert estimate_sigma_second_difference(z) > 0.3


@pytest.mark.unit
def test_legacy_estimator_values_unchanged_and_dispatch():
    for seed in range(3):
        z = _white(2001, 1.0, 1.0, seed=seed) + np.exp(1j * np.linspace(0, 3, 2001))
        assert _estimate_sigma_min_window(z) == _legacy_estimate_sigma(z)
        assert estimate_sigma(z, "min_window") == _legacy_estimate_sigma(z)
        assert _estimate_sigma(z) == estimate_sigma(z)
        assert estimate_sigma(z) == pytest.approx(estimate_sigma_second_difference(z), rel=1e-12)
    assert estimate_sigma(z, lambda x: 0.25) == 0.25
    assert np.isfinite(estimate_sigma(z[:8]))  # short sweep: whole band
    assert np.isfinite(_estimate_sigma(z[:3]))  # tiny sweep: std fallback
    with pytest.raises(ValueError, match="noise must be"):
        estimate_sigma(z, "bogus")
    with pytest.raises(ValueError, match="edge_fraction"):
        estimate_sigma_second_difference(z, edge_fraction=0.7)
    with pytest.raises(ValueError, match="points per edge"):
        estimate_sigma_second_difference(z[:8])
