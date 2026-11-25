"""Unit tests for the S21 initial parameter guess algorithm."""

import numpy as np
import pytest

from mkidtools.data import SweepData
from mkidtools.fitting.s21_fit import guess_s21_params
from mkidtools.models.s21 import s21_model


def _make_synthetic_sweep(
    f_r=5e9,
    Q_i=1e5,
    Q_c=5e4,
    g0=0.3,
    g1=0.01,
    g2=0.0,
    phi0=1.0,
    phi1=-200.0,
    x_a=0.0,
    a=0.0,
    noise_level=1e-4,
    n_points=1001,
    bw_factor=10,
):
    """Generate a synthetic S21 sweep around a resonance."""
    Q = Q_i * Q_c / (Q_i + Q_c)
    bw = f_r / Q * bw_factor
    f = np.linspace(f_r - bw / 2, f_r + bw / 2, n_points)
    f_m = 0.5 * (f[0] + f[-1])

    z = s21_model(f, f_r=f_r, Q_i=Q_i, Q_c=Q_c, f_m=f_m,
                  g0=g0, g1=g1, g2=g2, phi0=phi0, phi1=phi1,
                  x_a=x_a, a=a)
    rng = np.random.default_rng(42)
    noise = noise_level * (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f)))
    z += noise

    return SweepData(
        freqs=f, s21=z, temperature=0.01, power_vna_dbm=-70.0
    ), dict(f_r=f_r, Q_i=Q_i, Q_c=Q_c, g0=g0, g1=g1, phi0=phi0, phi1=phi1, x_a=x_a)


@pytest.mark.unit
class TestGuess:
    """Tests that the guess algorithm produces reasonable initial estimates."""

    def test_f_r_within_bandwidth(self):
        """Guessed f_r should be within one FWHM of the true value."""
        sweep, truth = _make_synthetic_sweep()
        params = guess_s21_params(sweep)
        Q = truth["Q_i"] * truth["Q_c"] / (truth["Q_i"] + truth["Q_c"])
        fwhm = truth["f_r"] / Q
        assert abs(params["f_r"].value - truth["f_r"]) < fwhm

    def test_Q_i_order_of_magnitude(self):
        """Guessed Q_i should be within a factor of 5 of truth."""
        sweep, truth = _make_synthetic_sweep()
        params = guess_s21_params(sweep)
        ratio = params["Q_i"].value / truth["Q_i"]
        assert 0.2 < ratio < 5.0

    def test_Q_c_order_of_magnitude(self):
        """Guessed Q_c should be within a factor of 5 of truth."""
        sweep, truth = _make_synthetic_sweep()
        params = guess_s21_params(sweep)
        ratio = params["Q_c"].value / truth["Q_c"]
        assert 0.2 < ratio < 5.0

    def test_g0_reasonable(self):
        """Guessed g0 should be within 50% of truth."""
        sweep, truth = _make_synthetic_sweep()
        params = guess_s21_params(sweep)
        ratio = params["g0"].value / truth["g0"]
        assert 0.5 < ratio < 2.0

    def test_high_Q_resonator(self):
        """Guess should work for high-Q resonators."""
        sweep, truth = _make_synthetic_sweep(Q_i=5e5, Q_c=2e5, n_points=5001)
        params = guess_s21_params(sweep)
        Q = truth["Q_i"] * truth["Q_c"] / (truth["Q_i"] + truth["Q_c"])
        fwhm = truth["f_r"] / Q
        assert abs(params["f_r"].value - truth["f_r"]) < 2 * fwhm

    def test_low_Q_resonator(self):
        """Guess should work for low-Q resonators."""
        sweep, truth = _make_synthetic_sweep(Q_i=5e3, Q_c=3e3)
        params = guess_s21_params(sweep)
        ratio = params["Q_i"].value / truth["Q_i"]
        assert 0.1 < ratio < 10.0

    def test_nonlinear_flag_fixes_a(self):
        """When nonlinear=False, a should be fixed to 0."""
        sweep, _ = _make_synthetic_sweep()
        params = guess_s21_params(sweep, nonlinear=False)
        assert params["a"].vary is False
        assert params["a"].value == 0.0

    def test_nonlinear_flag_frees_a(self):
        """When nonlinear=True, a should be free."""
        sweep, _ = _make_synthetic_sweep()
        params = guess_s21_params(sweep, nonlinear=True)
        assert params["a"].vary is True
