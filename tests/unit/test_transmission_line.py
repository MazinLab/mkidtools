"""Tests for mkidtools.models.transmission_line: lossless ABCD cascades and S-parameters."""

from __future__ import annotations

import numpy as np
import pytest

from mkidtools.models import (
    abcd_to_s,
    cascade_abcd,
    cascade_s_parameters,
    first_order_reflection,
    line_abcd,
    random_order_reflection,
    reflection_screen,
)

V = 1.2e8
F = np.linspace(0.5e9, 8e9, 41)


@pytest.mark.unit
def test_matched_line_transmits_with_phase_minus_beta_l():
    S = cascade_s_parameters(F, [50.0], 0.03, V, Z0=50.0)
    beta_l = 2 * np.pi * F * 0.03 / V
    np.testing.assert_allclose(np.abs(S[:, 0, 0]), 0.0, atol=1e-14)
    np.testing.assert_allclose(S[:, 1, 0], np.exp(-1j * beta_l), rtol=1e-12)


@pytest.mark.unit
def test_splitting_a_line_into_sections_changes_nothing():
    whole = cascade_abcd(F, [70.0], 0.03, V)
    parts = cascade_abcd(F, [70.0] * 6, 0.005, V)
    np.testing.assert_allclose(parts, whole, atol=1e-12)


@pytest.mark.unit
def test_impedance_step_reflects_as_the_mismatch():
    """A vanishing section between ports Z1 and Z2 is a bare step: S11 = (Z2 − Z1)/(Z2 + Z1)."""
    z1, z2 = 50.0, 80.0
    S = cascade_s_parameters(F, [z1], 1e-12, V, Z0=z1, Z0_out=z2)
    np.testing.assert_allclose(S[:, 0, 0], (z2 - z1) / (z2 + z1), atol=1e-9)
    np.testing.assert_allclose(S[:, 1, 1], -(z2 - z1) / (z2 + z1), atol=1e-9)
    # an electrically short section between two matched ports reflects nothing in the limit
    S = cascade_s_parameters(np.array([1e6]), [z2], 1e-9, V, Z0=z1)
    assert abs(S[0, 0, 0]) < 1e-6


@pytest.mark.unit
def test_quarter_wave_transformer_matches_at_its_design_frequency():
    z1, z2, f0 = 50.0, 100.0, 5e9
    zq = np.sqrt(z1 * z2)
    length = V / f0 / 4
    S = cascade_s_parameters(np.array([f0, 0.7 * f0]), [zq], length, V, Z0=z1, Z0_out=z2)
    assert abs(S[0, 0, 0]) < 1e-12
    assert abs(S[0, 1, 0]) == pytest.approx(1.0, abs=1e-12)
    assert abs(S[1, 0, 0]) > 0.05


@pytest.mark.unit
def test_random_cascade_is_lossless_and_reciprocal():
    rng = np.random.default_rng(3)
    n = 40
    Z = 50 + 10 * rng.standard_normal(n)
    ln = 1e-3 * (1 + rng.random(n))
    v = V * (1 + 0.1 * rng.random(n))
    S = cascade_s_parameters(F, Z, ln, v, Z0=45.0, Z0_out=55.0)
    np.testing.assert_allclose(np.abs(S[:, 0, 0]) ** 2 + np.abs(S[:, 1, 0]) ** 2, 1.0, atol=1e-12)
    np.testing.assert_allclose(np.abs(S[:, 1, 1]) ** 2 + np.abs(S[:, 0, 1]) ** 2, 1.0, atol=1e-12)
    np.testing.assert_allclose(S[:, 0, 1], S[:, 1, 0], atol=1e-12)
    # unitarity: S^H S = 1
    SH = np.conj(np.swapaxes(S, -1, -2))
    np.testing.assert_allclose(SH @ S, np.broadcast_to(np.eye(2), S.shape), atol=1e-12)


@pytest.mark.unit
def test_line_abcd_has_unit_determinant_and_scalar_frequency():
    m = line_abcd(3e9, 60.0, 0.01, V)
    assert m.shape == (2, 2)
    assert m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0] == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(abcd_to_s(np.eye(2)), [[0, 1], [1, 0]], atol=1e-15)


@pytest.mark.unit
def test_bad_inputs_raise():
    with pytest.raises(ValueError):
        cascade_abcd(F, [50.0, -1.0], 1e-3, V)
    with pytest.raises(ValueError):
        cascade_abcd(F, np.ones((2, 2)), 1e-3, V)
    with pytest.raises(ValueError):
        abcd_to_s(np.eye(2), Z0=0.0)


# -- first-order reflection and the placement screen -------------------------------------------


@pytest.mark.unit
def test_first_order_reflection_matches_the_cascade_for_small_steps():
    """Γ₁ is S11 to first order: the difference is second order in the steps."""
    e = np.random.default_rng(0).standard_normal(60)
    errs = []
    for amp in (0.004, 0.008):
        Z = 50 * np.exp(amp * e)
        g = first_order_reflection(F, Z, 1e-3, V, Z0=50.0)
        s = cascade_s_parameters(F, Z, 1e-3, V, Z0=50.0)[:, 0, 0]
        errs.append(np.abs(g - s).max() / np.abs(s).max())
    assert errs[0] < 1e-3
    # a path back to port 1 has an odd number of reflections: the error is third order, the
    # relative error second order in the amplitude
    assert errs[1] / errs[0] == pytest.approx(4, rel=0.05)


@pytest.mark.unit
def test_single_step_and_uniform_line():
    z1, z2 = 50.0, 80.0
    g = first_order_reflection(F, [z2], 0.01, V, Z0=z1, Z0_out=z2)
    np.testing.assert_allclose(g, (z2 - z1) / (z2 + z1), atol=1e-15)
    np.testing.assert_allclose(first_order_reflection(F, [60.0] * 5, 1e-3, V), 0.0, atol=1e-15)
    # a uniform line between matched ports at another impedance: the two end steps
    g = first_order_reflection(F, [60.0] * 5, 1e-3, V, Z0=50.0)
    r = (60 - 50) / 110
    np.testing.assert_allclose(g, r - r * np.exp(-2j * 2 * np.pi * F * 5e-3 / V), atol=1e-12)


@pytest.mark.unit
def test_a_periodic_impedance_reflects_at_its_bragg_frequency():
    n, period_rows, p = 400, 20, 0.2e-3
    rows = np.arange(n)
    Z = 45 * np.exp(0.05 * np.sin(2 * np.pi * rows / period_rows))
    f = np.linspace(1e9, 30e9, 2901)
    scr = reflection_screen(f, Z, p, V, n_shuffles=20, seed=1)
    f_bragg = V / (2 * period_rows * p)
    assert f[np.argmax(scr.power)] == pytest.approx(f_bragg, rel=5e-3)
    assert scr.ratio(0.9 * f_bragg, 1.1 * f_bragg) > 30
    assert scr.ratio(0.2 * f_bragg, 0.6 * f_bragg) < 1      # elsewhere it reflects less than random


@pytest.mark.unit
def test_screen_shuffles_are_reproducible_and_random_order_scores_about_one():
    rng = np.random.default_rng(2)
    Z = 40 + 10 * rng.random(300)
    v = V * (1 + 0.05 * rng.random(300))
    a = reflection_screen(F, Z, 0.2e-3, v, n_shuffles=50, seed=7)
    b = reflection_screen(F, Z, 0.2e-3, v, n_shuffles=50, seed=7)
    np.testing.assert_array_equal(a.shuffled, b.shuffled)
    assert a.power == pytest.approx(np.abs(first_order_reflection(F, Z, 0.2e-3, v)) ** 2)
    ratios = [reflection_screen(F, rng.permutation(Z), 0.2e-3, v, n_shuffles=50, seed=k).ratio()
              for k in range(6)]
    assert 0.6 < np.mean(ratios) < 1.6
    assert np.all(a.shuffled_std > 0)


@pytest.mark.unit
def test_contributions_sum_to_the_reflection_and_locate_it():
    """A periodic section in the middle of a random line: at its Bragg frequency the running sum
    of the contributions grows over that section."""
    rng = np.random.default_rng(3)
    n, p = 300, 0.2e-3
    Z = 45 * np.exp(0.01 * rng.standard_normal(n))
    Z[100:200] *= np.exp(0.06 * np.sin(2 * np.pi * np.arange(100) / 10))
    f_bragg = V / (2 * 10 * p)
    scr = reflection_screen(F, Z, p, V, n_shuffles=5, seed=0)
    x, terms = scr.contributions(f_bragg)
    assert terms.sum() == pytest.approx(first_order_reflection(f_bragg, Z, p, V), rel=1e-12)
    assert x.shape == terms.shape == (n - 1,)
    np.testing.assert_allclose(x[:2], [p, 2 * p])
    total = abs(terms.sum())
    inside = abs(terms[(x > 100 * p) & (x < 200 * p)].sum())
    assert inside > 0.9 * total


@pytest.mark.unit
def test_screen_rejects_bad_input():
    with pytest.raises(ValueError):
        reflection_screen(F, [50.0], 1e-3, V)
    with pytest.raises(ValueError):
        reflection_screen(F, [50.0, 60.0], 1e-3, V, n_shuffles=0)
    scr = reflection_screen(F, [50.0, 60.0, 55.0], 1e-3, V, n_shuffles=2)
    with pytest.raises(ValueError):
        scr.ratio(20e9, 30e9)


@pytest.mark.unit
def test_random_order_average_matches_monte_carlo_and_ignores_the_order():
    """With equal section delays the closed form is exact: a long Monte Carlo average agrees
    within its standard error, and the input order does not matter."""
    rng = np.random.default_rng(4)
    Z = 45 * np.exp(0.06 * rng.standard_normal(60))
    f = np.linspace(1e9, 9e9, 41)
    exact = random_order_reflection(f, Z, 0.2e-3, V)
    np.testing.assert_allclose(random_order_reflection(f, rng.permutation(Z), 0.2e-3, V), exact,
                               rtol=1e-12)
    np.testing.assert_allclose(random_order_reflection(f, Z, 0.2e-3, V, chunk=7), exact,
                               rtol=1e-12)
    mc = reflection_screen(f, Z, 0.2e-3, V, n_shuffles=6000, seed=5)
    se = mc.shuffled_std / np.sqrt(mc.n_shuffles)
    assert np.all(np.abs(mc.shuffled - exact) < 4.5 * se)


@pytest.mark.unit
def test_random_order_average_with_loading_dependent_velocity():
    """Velocity tied to the loading (±11 %): the closed form is within a few per cent."""
    Z = np.linspace(40, 50, 120)
    v = V * Z / 45
    f = np.linspace(1e9, 9e9, 41)
    exact = random_order_reflection(f, Z, 0.2e-3, v)
    mc = reflection_screen(f, Z, 0.2e-3, v, n_shuffles=6000, seed=6)
    np.testing.assert_allclose(mc.shuffled, exact, rtol=0.05)


@pytest.mark.unit
def test_screen_uses_the_exact_average_by_default():
    rng = np.random.default_rng(8)
    Z = 40 + 10 * rng.random(100)
    scr = reflection_screen(F, Z, 0.2e-3, V)
    assert scr.n_shuffles == 0 and scr.shuffled_std is None
    np.testing.assert_allclose(scr.shuffled, random_order_reflection(F, Z, 0.2e-3, V))
    with pytest.raises(ValueError):
        random_order_reflection(F, [50.0, 60.0], 1e-3, V)
