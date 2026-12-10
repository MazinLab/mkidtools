"""Tests for mkidtools.models.transmission_line: lossless ABCD cascades and S-parameters."""

from __future__ import annotations

import numpy as np
import pytest

from mkidtools.models import abcd_to_s, cascade_abcd, cascade_s_parameters, line_abcd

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
