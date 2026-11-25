"""Unit tests for the S21 forward model."""

import numpy as np
import pytest

from mkidtools.models.s21 import (
    baseline,
    resonance,
    resonance_from_detuning,
    s21_model,
)


@pytest.mark.unit
class TestResonance:
    """Tests for the normalized resonance function."""

    def test_on_resonance_no_asymmetry(self):
        """S21 at f = f_r with x_a = 0 should be Q_c / (Q_i + Q_c)."""
        Q_i, Q_c = 1e5, 5e4
        s = resonance(np.array([5e9]), f_r=5e9, Q_i=Q_i, Q_c=Q_c, x_a=0.0)
        expected = Q_c / (Q_i + Q_c)
        assert np.isclose(s[0], expected, rtol=1e-10)

    def test_on_resonance_pure_real_no_asymmetry(self):
        """On resonance with x_a = 0, S21 is purely real."""
        s = resonance(np.array([5e9]), f_r=5e9, Q_i=1e5, Q_c=5e4, x_a=0.0)
        assert abs(s[0].imag) < 1e-15

    def test_far_from_resonance(self):
        """|S21| → 1 far from resonance."""
        f_far = np.array([5.5e9])  # 500 MHz from 5 GHz resonance
        s = resonance(f_far, f_r=5e9, Q_i=1e5, Q_c=5e4)
        assert np.isclose(abs(s[0]), 1.0, atol=1e-6)

    def test_dip_depth_depends_on_coupling(self):
        """Deeper dip when Q_c is smaller (more coupled)."""
        f = np.array([5e9])
        s_weak = resonance(f, f_r=5e9, Q_i=1e5, Q_c=1e5)  # weakly coupled
        s_strong = resonance(f, f_r=5e9, Q_i=1e5, Q_c=1e4)  # strongly coupled
        assert abs(s_strong[0]) < abs(s_weak[0])

    def test_asymmetry_breaks_symmetry(self):
        """x_a ≠ 0 makes |S21| asymmetric around f_r."""
        f = np.linspace(4.999e9, 5.001e9, 1001)
        s_sym = resonance(f, f_r=5e9, Q_i=1e5, Q_c=5e4, x_a=0.0)
        s_asym = resonance(f, f_r=5e9, Q_i=1e5, Q_c=5e4, x_a=1e-6)

        # Symmetric case: |S21(f_r - δ)| ≈ |S21(f_r + δ)|
        mag_sym = np.abs(s_sym)
        assert np.isclose(mag_sym[0], mag_sym[-1], rtol=1e-3)

        # Asymmetric case: |S21(f_r - δ)| ≠ |S21(f_r + δ)|
        mag_asym = np.abs(s_asym)
        assert not np.isclose(mag_asym[0], mag_asym[-1], rtol=1e-4)

    def test_resonance_circle_diameter(self):
        """The resonance traces a circle of diameter Q/Q_c in the complex plane."""
        Q_i, Q_c = 1e5, 5e4
        Q = Q_i * Q_c / (Q_i + Q_c)
        f = np.linspace(4.99e9, 5.01e9, 10001)
        s = resonance(f, f_r=5e9, Q_i=Q_i, Q_c=Q_c)

        # The diameter is the max distance between any two points on the circle
        # For x_a = 0, the circle has diameter Q/Q_c centered at 1 - Q/(2*Q_c) on real axis
        expected_diameter = Q / Q_c
        # Approximate from the trace: max - min of real part
        approx_diameter = np.max(s.real) - np.min(s.real)
        assert np.isclose(approx_diameter, expected_diameter, rtol=0.02)


@pytest.mark.unit
class TestBaseline:
    """Tests for the readout chain baseline."""

    def test_flat_baseline(self):
        """g0=1, g1=g2=0, phi0=phi1=0 gives unity baseline."""
        f = np.linspace(4.9e9, 5.1e9, 100)
        f_m = 5e9
        bl = baseline(f, f_m, g0=1.0, g1=0.0, g2=0.0, phi0=0.0, phi1=0.0)
        assert np.allclose(bl, 1.0)

    def test_phase_slope_is_cable_delay(self):
        """phi1 creates a linear phase rotation across the band."""
        f = np.linspace(4.9e9, 5.1e9, 1000)
        f_m = 5e9
        phi1 = -2 * np.pi * 50e-9 * f_m  # 50 ns cable delay
        bl = baseline(f, f_m, g0=1.0, g1=0.0, g2=0.0, phi0=0.0, phi1=phi1)
        phase = np.unwrap(np.angle(bl))
        # Phase should vary linearly
        residual = phase - np.polyval(np.polyfit(f, phase, 1), f)
        assert np.max(np.abs(residual)) < 1e-10

    def test_gain_slope(self):
        """g1 creates a linear magnitude variation."""
        f = np.linspace(4.9e9, 5.1e9, 100)
        f_m = 5e9
        bl = baseline(f, f_m, g0=1.0, g1=0.5, g2=0.0, phi0=0.0, phi1=0.0)
        # At f = f_m, |baseline| = g0 = 1
        idx_center = np.argmin(np.abs(f - f_m))
        assert np.isclose(abs(bl[idx_center]), 1.0, atol=1e-3)
        # Magnitude should increase from left to right
        assert abs(bl[-1]) > abs(bl[0])


@pytest.mark.unit
class TestS21Model:
    """Tests for the full S21 = baseline × resonance model."""

    def test_composition(self):
        """s21_model should equal baseline * resonance."""
        f = np.linspace(4.99e9, 5.01e9, 500)
        kwargs = dict(
            f_r=5e9, Q_i=1e5, Q_c=5e4, f_m=5e9,
            g0=0.3, g1=0.01, g2=0.0, phi0=0.5, phi1=-100.0,
            x_a=1e-7, a=0.0,
        )
        full = s21_model(f, **kwargs)
        bl = baseline(f, kwargs["f_m"], kwargs["g0"], kwargs["g1"],
                       kwargs["g2"], kwargs["phi0"], kwargs["phi1"])
        res = resonance(f, kwargs["f_r"], kwargs["Q_i"], kwargs["Q_c"],
                        x_a=kwargs["x_a"], a=kwargs["a"])
        assert np.allclose(full, bl * res)

    def test_nonlinear_shifts_resonance_down(self):
        """For a > 0, the effective resonance shifts to lower frequency."""
        f = np.linspace(4.999e9, 5.001e9, 2001)
        kwargs = dict(
            f_r=5e9, Q_i=1e5, Q_c=5e4, f_m=5e9,
            g0=1.0, g1=0.0, g2=0.0, phi0=0.0, phi1=0.0,
        )
        s_linear = s21_model(f, **kwargs, x_a=0.0, a=0.0)
        s_nonlinear = s21_model(f, **kwargs, x_a=0.0, a=0.3)

        f_dip_linear = f[np.argmin(np.abs(s_linear))]
        f_dip_nonlinear = f[np.argmin(np.abs(s_nonlinear))]
        assert f_dip_nonlinear < f_dip_linear


@pytest.mark.unit
class TestResonanceFromDetuning:
    """resonance() must be bit-identical to the inline notch formula that
    resonance_from_detuning() implements."""

    @pytest.mark.parametrize(
        "Q_i,Q_c,x_a",
        [
            (1e5, 5e4, 0.0),
            (1e5, 5e4, 1e-6),
            (2e4, 8e4, -5e-7),
            (1e6, 1e3, 2e-5),
        ],
    )
    def test_matches_old_inline_formula(self, Q_i, Q_c, x_a):
        f = np.linspace(4.999e9, 5.001e9, 501)
        f_r = 5e9
        x_g = (f - f_r) / f_r
        x_n = x_g  # a = 0, so nonlinear solve is a no-op (matches resonance())

        # The notch formula written out inline.
        numerator = Q_c + 2j * Q_i * Q_c * (x_n + x_a)
        denominator = Q_i + Q_c + 2j * Q_i * Q_c * x_n
        expected = numerator / denominator

        actual_direct = resonance_from_detuning(x_n, Q_i, Q_c, x_a=x_a)
        assert np.array_equal(actual_direct, expected)

        actual_via_resonance = resonance(f, f_r=f_r, Q_i=Q_i, Q_c=Q_c, x_a=x_a)
        assert np.array_equal(actual_via_resonance, expected)

    def test_broadcasts_per_point_Q_i(self):
        """Q_i and x_n may both be per-point arrays."""
        x_n = np.linspace(-1e-4, 1e-4, 5)
        Q_i = np.array([1e4, 2e4, 3e4, 4e4, 5e4])
        Q_c = 5e4
        s = resonance_from_detuning(x_n, Q_i, Q_c, x_a=0.0)
        assert s.shape == x_n.shape
        for i in range(len(x_n)):
            expected = resonance_from_detuning(x_n[i], Q_i[i], Q_c, x_a=0.0)
            assert np.isclose(s[i], expected)
