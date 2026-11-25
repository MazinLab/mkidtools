"""Unit tests for the baseline variable projection (fitting/_varpro.py)."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mkidtools.fitting._varpro import (
    baseline_coordinates,
    baseline_from_coefficients,
    n_linear_real,
    projected_residual,
    solve_baseline_coefficients,
)

F0 = 4.25e9


def _problem(seed, n_p=3, n_f=201, noise=0.0, phi1=-1200.0):
    rng = np.random.default_rng(seed)
    f = np.linspace(F0 - 4e5, F0 + 4e5, n_f)
    x_m, x_hat, f_m, x_max = baseline_coordinates(f)
    phase = np.exp(1j * phi1 * x_m)
    # A resonance-like R: a Lorentzian dip with a different centre per power.
    x0 = rng.uniform(-1e-5, 1e-5, n_p)[:, None]
    R = 1.0 - 0.7 / (1.0 + 2j * 3e4 * ((f - F0) / F0 - x0))
    c = rng.normal(size=(n_p, 2)) + 1j * rng.normal(size=(n_p, 2))
    Z = baseline_from_coefficients(c, x_hat, phase) * R
    Z = Z + noise * (rng.normal(size=Z.shape) + 1j * rng.normal(size=Z.shape))
    w = rng.uniform(0.5, 2.0, size=(n_p, 1)) * np.ones((1, n_f))
    return f, x_hat, phase, R, c, Z, w


@pytest.mark.unit
def test_baseline_coordinates():
    f = np.linspace(4e9, 4.001e9, 11)
    x_m, x_hat, f_m, x_max = baseline_coordinates(f)
    assert f_m == pytest.approx(4.0005e9)
    assert x_hat.min() == pytest.approx(-1.0) and x_hat.max() == pytest.approx(1.0)
    np.testing.assert_allclose(x_m, x_hat * x_max)
    _, xh1, _, xm1 = baseline_coordinates(np.array([4e9]))
    assert xm1 == 0.0 and np.all(xh1 == 0.0)


@pytest.mark.unit
def test_recovers_known_coefficients_exactly():
    f, x_hat, phase, R, c, Z, w = _problem(0)
    got = solve_baseline_coefficients(Z, R, w, x_hat, phase, "linear")
    np.testing.assert_allclose(got, c, rtol=1e-12, atol=1e-13)
    r, coeffs, B = projected_residual(Z, R, w, x_hat, phase, "linear")
    assert np.max(np.abs(r)) < 1e-12
    np.testing.assert_allclose(B, baseline_from_coefficients(c, x_hat, phase), atol=1e-12)


@pytest.mark.unit
def test_scale_only_recovers_c0_when_c1_is_zero():
    f, x_hat, phase, R, c, _, w = _problem(1)
    c[:, 1] = 0.0
    Z = baseline_from_coefficients(c, x_hat, phase) * R
    got = solve_baseline_coefficients(Z, R, w, x_hat, phase, "scale_only")
    np.testing.assert_allclose(got, c, rtol=1e-12, atol=1e-13)


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["linear", "scale_only"])
def test_matches_lstsq_and_explicit_residual(mode):
    f, x_hat, phase, R, c, Z, w = _problem(2, noise=0.02)
    r, coeffs, B = projected_residual(Z, R, w, x_hat, phase, mode)
    n_p, n_f = Z.shape
    for p in range(n_p):
        b = phase * R[p]
        A = np.column_stack([b, x_hat * b]) if mode == "linear" else b[:, None]
        sol, *_ = np.linalg.lstsq(w[p][:, None] * A, w[p] * Z[p], rcond=None)
        np.testing.assert_allclose(coeffs[p, : sol.size], sol, rtol=1e-10)
        if mode == "scale_only":
            assert coeffs[p, 1] == 0.0
    # The projected residual is the explicit residual at those coefficients.
    explicit = w * (Z - baseline_from_coefficients(coeffs, x_hat, phase) * R)
    np.testing.assert_allclose(
        r, np.concatenate([explicit.real.ravel(), explicit.imag.ravel()]), atol=1e-14
    )
    # Normal equations: the residual is orthogonal to each basis function.
    d = (r[: r.size // 2] + 1j * r[r.size // 2 :]).reshape(Z.shape)
    for p in range(n_p):
        b = phase * R[p]
        assert abs(np.vdot(w[p] * b, d[p])) < 1e-10 * np.linalg.norm(w[p] * b)
        if mode == "linear":
            assert abs(np.vdot(w[p] * x_hat * b, d[p])) < 1e-10 * np.linalg.norm(w[p] * b)


@pytest.mark.unit
def test_zero_weight_power_gets_zero_coefficients():
    f, x_hat, phase, R, c, Z, w = _problem(3)
    w[1] = 0.0
    got = solve_baseline_coefficients(Z, R, w, x_hat, phase, "linear")
    assert np.all(got[1] == 0.0)
    np.testing.assert_allclose(got[[0, 2]], c[[0, 2]], rtol=1e-12)


@pytest.mark.unit
def test_linear_count_and_mode_validation():
    assert n_linear_real(5, "linear") == 20
    assert n_linear_real(5, "scale_only") == 10
    with pytest.raises(ValueError, match="baseline"):
        n_linear_real(3, "quadratic")
    f, x_hat, phase, R, c, Z, w = _problem(4)
    with pytest.raises(ValueError, match="baseline"):
        projected_residual(Z, R, w, x_hat, phase, "cubic")


@pytest.mark.unit
@settings(max_examples=40, deadline=None)
@given(
    seed=st.integers(0, 2**31 - 1),
    dre=st.floats(-1.0, 1.0),
    dim=st.floats(-1.0, 1.0),
    which=st.integers(0, 1),
)
def test_projection_is_optimal(seed, dre, dim, which):
    """No other choice of baseline coefficients gives a smaller residual."""
    f, x_hat, phase, R, c, Z, w = _problem(seed % 1000, n_p=2, n_f=64, noise=0.05)
    r, coeffs, _ = projected_residual(Z, R, w, x_hat, phase, "linear")
    other = coeffs.copy()
    other[0, which] += 1e-3 * (dre + 1j * dim)
    d = w * (Z - baseline_from_coefficients(other, x_hat, phase) * R)
    assert np.sum(r**2) <= np.sum(d.real**2 + d.imag**2) * (1.0 + 1e-12)
