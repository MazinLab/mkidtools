"""Integration tests: generate synthetic S21 data, fit, and verify parameter recovery."""

import numpy as np
import pytest

from mkidtools.data import SweepData
from mkidtools.fitting.s21_fit import fit_s21
from mkidtools.models.s21 import s21_model


def _make_sweep(
    f_r=5e9, Q_i=1e5, Q_c=5e4,
    g0=0.3, g1=0.005, g2=0.0,
    phi0=1.0, phi1=-200.0,
    x_a=0.0, a=0.0,
    noise_level=1e-4, n_points=1001, bw_factor=10,
    seed=42,
):
    """Generate a synthetic S21 sweep with known parameters."""
    Q = Q_i * Q_c / (Q_i + Q_c)
    bw = f_r / Q * bw_factor
    f = np.linspace(f_r - bw / 2, f_r + bw / 2, n_points)
    f_m = 0.5 * (f[0] + f[-1])

    z = s21_model(f, f_r=f_r, Q_i=Q_i, Q_c=Q_c, f_m=f_m,
                  g0=g0, g1=g1, g2=g2, phi0=phi0, phi1=phi1,
                  x_a=x_a, a=a)

    rng = np.random.default_rng(seed)
    noise = noise_level * g0 * (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f)))
    z += noise

    sweep = SweepData(freqs=f, s21=z, temperature=0.01, power_vna_dbm=-70.0)
    truth = dict(f_r=f_r, Q_i=Q_i, Q_c=Q_c, g0=g0, x_a=x_a, a=a)
    return sweep, truth


@pytest.mark.integration
class TestLinearFit:
    """Round-trip tests for linear resonance (a = 0)."""

    def test_basic_recovery(self):
        """Recover f_r, Q_i, Q_c from a clean linear resonance."""
        sweep, truth = _make_sweep(noise_level=1e-4)
        result = fit_s21(sweep, nonlinear=False)

        assert result.success
        assert np.isclose(result.f_r, truth["f_r"], rtol=1e-6)
        assert np.isclose(result.Q_i, truth["Q_i"], rtol=0.05)
        assert np.isclose(result.Q_c, truth["Q_c"], rtol=0.05)

    def test_recovery_with_asymmetry(self):
        """Recover parameters when x_a ≠ 0."""
        sweep, truth = _make_sweep(x_a=5e-7, noise_level=1e-4)
        result = fit_s21(sweep, nonlinear=False)

        assert result.success
        assert np.isclose(result.f_r, truth["f_r"], rtol=1e-5)
        assert np.isclose(result.Q_i, truth["Q_i"], rtol=0.1)
        assert np.isclose(result.Q_c, truth["Q_c"], rtol=0.1)

    def test_high_Q(self):
        """Recover a high-Q resonance (Q_i = 5e5)."""
        sweep, truth = _make_sweep(Q_i=5e5, Q_c=2e5, n_points=3001, noise_level=1e-4)
        result = fit_s21(sweep, nonlinear=False)

        assert result.success
        assert np.isclose(result.f_r, truth["f_r"], rtol=1e-6)
        assert np.isclose(result.Q_i, truth["Q_i"], rtol=0.1)

    def test_low_Q(self):
        """Recover a low-Q resonance (Q_i = 5000)."""
        sweep, truth = _make_sweep(Q_i=5e3, Q_c=3e3, noise_level=1e-4)
        result = fit_s21(sweep, nonlinear=False)

        assert result.success
        assert np.isclose(result.f_r, truth["f_r"], rtol=1e-4)
        assert np.isclose(result.Q_i, truth["Q_i"], rtol=0.15)
        assert np.isclose(result.Q_c, truth["Q_c"], rtol=0.15)

    def test_noisy_data(self):
        """Fit still converges with higher noise (SNR ~ 30 dB)."""
        sweep, truth = _make_sweep(noise_level=1e-3)
        result = fit_s21(sweep, nonlinear=False)

        assert result.success
        assert np.isclose(result.f_r, truth["f_r"], rtol=1e-4)
        assert np.isclose(result.Q_i, truth["Q_i"], rtol=0.3)

    def test_uncertainties_available(self):
        """Check that stderr values are populated on a good fit."""
        sweep, _ = _make_sweep(noise_level=1e-4)
        result = fit_s21(sweep, nonlinear=False)
        summary = result.param_summary()
        for name in ["f_r", "Q_i", "Q_c"]:
            val, err = summary[name]
            assert err is not None, f"{name} stderr is None"
            assert err > 0, f"{name} stderr is not positive"
            assert err < abs(val), f"{name} stderr ({err}) exceeds value ({val})"

    def test_residuals_are_white(self):
        """Residuals should look like white noise (no structure)."""
        sweep, _ = _make_sweep(noise_level=1e-4)
        result = fit_s21(sweep, nonlinear=False)
        residual = result.s21_model - sweep.s21
        # RMS of residual should be close to the input noise level
        rms = np.sqrt(np.mean(np.abs(residual) ** 2))
        # noise_level * g0 is the actual noise std (per component)
        expected_rms = 1e-4 * 0.3 * np.sqrt(2)  # sqrt(2) for real+imag
        assert rms < 5 * expected_rms


@pytest.mark.integration
class TestNonlinearFit:
    """Round-trip tests for nonlinear resonance (a > 0)."""

    def test_moderate_nonlinearity(self):
        """Recover parameters at a = 0.3 (below bifurcation)."""
        sweep, truth = _make_sweep(a=0.3, noise_level=1e-4, n_points=2001)
        result = fit_s21(sweep, nonlinear=True)

        assert result.success
        assert np.isclose(result.f_r, truth["f_r"], rtol=1e-4)
        assert np.isclose(result.Q_i, truth["Q_i"], rtol=0.15)
        assert np.isclose(result.params["a"].value, truth["a"], atol=0.1)

    def test_strong_nonlinearity(self):
        """Recover parameters at a = 0.6 (near bifurcation)."""
        sweep, truth = _make_sweep(a=0.6, noise_level=1e-4, n_points=2001)
        result = fit_s21(sweep, nonlinear=True)

        assert result.success
        assert np.isclose(result.f_r, truth["f_r"], rtol=1e-3)
        # Q_i and a are harder to separate near bifurcation; relax tolerances
        assert np.isclose(result.Q_i, truth["Q_i"], rtol=0.3)
        assert result.params["a"].value > 0.2  # at least detected as nonlinear

    def test_linear_data_rejects_nonlinearity(self):
        """When data is truly linear, the nonlinear fit should set a ≈ 0 or be rejected by AIC."""
        sweep, truth = _make_sweep(a=0.0, noise_level=1e-4)
        result = fit_s21(sweep, nonlinear=True)

        assert result.success
        # a should be very small (fit doesn't need it)
        assert result.params["a"].value < 0.05
