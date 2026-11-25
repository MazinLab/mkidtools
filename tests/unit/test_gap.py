"""Unit tests for the BCS gap equation solver."""

import numpy as np
import pytest

from mkidtools.models.gap import BCS_RATIO, K_B, bcs_gap, bcs_gap_reduced


@pytest.mark.unit
class TestBcsGapReduced:
    """Tests for the reduced gap function dr(t) = Δ(T)/Δ₀."""

    def test_zero_temperature(self):
        """At T = 0, the gap is Δ₀."""
        assert bcs_gap_reduced(0.0) == 1.0

    def test_very_low_temperature(self):
        """At T ≪ T_c, the gap is still essentially Δ₀."""
        assert np.isclose(bcs_gap_reduced(0.001), 1.0, atol=1e-6)

    def test_critical_temperature(self):
        """At T = T_c, the gap vanishes."""
        t_c = 1.0 / BCS_RATIO
        dr = bcs_gap_reduced(t_c)
        assert dr < 0.02  # very close to 0

    def test_above_critical_temperature(self):
        """Above T_c, the gap is exactly 0."""
        t_c = 1.0 / BCS_RATIO
        assert bcs_gap_reduced(t_c * 1.5) == 0.0

    def test_monotonically_decreasing(self):
        """The gap should decrease monotonically with temperature."""
        t_c = 1.0 / BCS_RATIO
        t_vals = np.linspace(0, t_c * 0.95, 100)
        dr_vals = bcs_gap_reduced(t_vals)
        assert np.all(np.diff(dr_vals) <= 0)

    def test_mid_temperature(self):
        """At T = T_c/2, the gap should be ~90-97% of Δ₀ (known BCS behavior)."""
        t_c = 1.0 / BCS_RATIO
        dr = bcs_gap_reduced(t_c / 2)
        assert 0.85 < dr < 1.0

    def test_array_input(self):
        """Should handle array input correctly."""
        t_vals = np.array([0.0, 0.1, 0.2, 0.3])
        dr_vals = bcs_gap_reduced(t_vals)
        assert dr_vals.shape == (4,)
        assert dr_vals[0] == 1.0
        assert np.all(dr_vals >= 0)

    def test_scalar_returns_float(self):
        """Scalar input should return a Python float, not an array."""
        result = bcs_gap_reduced(0.1)
        assert isinstance(result, float)


@pytest.mark.unit
class TestBcsGapPhysical:
    """Tests for the physical-units gap function Δ(T)."""

    def test_zero_temperature(self):
        """Δ(0) = bcs_ratio × k_B × T_c."""
        T_c = 0.395
        Delta_0 = bcs_gap(0.0, T_c)
        expected = BCS_RATIO * K_B * T_c
        assert np.isclose(Delta_0, expected, rtol=1e-10)

    def test_above_Tc(self):
        """Δ(T > T_c) = 0."""
        T_c = 0.395
        assert bcs_gap(0.5, T_c) == 0.0

    def test_custom_bcs_ratio(self):
        """Δ₀ should scale with bcs_ratio."""
        T_c = 0.395
        Delta_bcs = bcs_gap(0.0, T_c, bcs_ratio=BCS_RATIO)
        Delta_custom = bcs_gap(0.0, T_c, bcs_ratio=1.5)
        assert np.isclose(Delta_custom / Delta_bcs, 1.5 / BCS_RATIO, rtol=1e-6)
