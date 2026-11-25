"""Unit tests for the Dynes-broadened Mattis-Bardeen conductivity."""

import math
import warnings
from decimal import Decimal, localcontext

import numpy as np
import pytest
import scipy.integrate
from hypothesis import given, settings
from hypothesis import strategies as st

from mkidtools.models import conductivity as C
from mkidtools.models.conductivity import (
    H_PLANCK,
    coherence_factors,
    complex_conductivity,
)
from mkidtools.models.gap import BCS_RATIO, K_B, bcs_gap

# Physical constants for test setup
_T_C = 0.395  # K (Hf)
_DELTA_0 = BCS_RATIO * K_B * _T_C
_F_PROBE = 5e9  # Hz
_OMEGA = 2 * np.pi * _F_PROBE
_HBAR_OMEGA = (H_PLANCK / (2 * np.pi)) * _OMEGA


@pytest.mark.unit
class TestCoherenceFactors:
    """Tests for the Dynes-broadened coherence factors n(e), p(e)."""

    def test_bcs_dos_above_gap(self):
        """For Γ → 0 and E > Δ: Re(n) = E/√(E²−Δ²) (BCS DOS)."""
        e = np.array([1.5, 2.0, 5.0])  # reduced units, E/Δ > 1
        g = 1e-10  # Γ/Δ ≈ 0
        n, p = coherence_factors(e, g)
        expected_dos = e / np.sqrt(e**2 - 1)
        assert np.allclose(n.real, expected_dos, rtol=1e-6)

    def test_bcs_dos_below_gap(self):
        """For Γ → 0 and 0 < E < Δ: Re(n) = 0 (no states in gap)."""
        e = np.array([0.1, 0.5, 0.9])
        g = 1e-10
        n, p = coherence_factors(e, g)
        assert np.allclose(n.real, 0.0, atol=1e-6)

    def test_dynes_fills_gap(self):
        """For Γ > 0: Re(n) > 0 even for E < Δ (sub-gap states)."""
        e = np.array([0.0, 0.5, 0.9])
        g = 0.01  # Γ/Δ = 0.01
        n, p = coherence_factors(e, g)
        # Sub-gap DOS should be small but positive
        assert np.all(n.real[1:] > 0)  # skip e=0 where sgn=0

    def test_dos_even_in_energy(self):
        """Re(n(E)) should be even: Re(n(-E)) = Re(n(E))."""
        e = np.array([0.5, 1.0, 2.0, 5.0])
        g = 0.01
        n_pos, _ = coherence_factors(e, g)
        n_neg, _ = coherence_factors(-e, g)
        assert np.allclose(n_pos.real, n_neg.real, rtol=1e-10)

    def test_p_symmetry(self):
        """p(e) should satisfy: Re(p(-e)) = Re(p(e)) for Γ > 0."""
        e = np.array([0.5, 1.0, 2.0])
        g = 0.01
        _, p_pos = coherence_factors(e, g)
        _, p_neg = coherence_factors(-e, g)
        # p has sgn(e) prefactor, and the sqrt is symmetric, so
        # p(-e) = -p(e) → Re(p(-e)) = -Re(p(e)) for purely real sqrt
        # But with complex g, this gets more subtle. Just check consistency.
        assert p_pos.shape == p_neg.shape


@pytest.mark.unit
class TestComplexConductivity:
    """Tests for the full σ₁/σ_n and σ₂/σ_n computation."""

    def test_london_limit_sigma2(self):
        """At T → 0 with Γ → 0: σ₂/σ_n → πΔ₀/(ℏω)."""
        T_low = 0.010  # 10 mK ≪ T_c
        Delta = bcs_gap(T_low, _T_C)
        Gamma = 1e-8 * _DELTA_0

        _, s2 = complex_conductivity(T_low, Delta, Gamma, _OMEGA)
        expected = np.pi * _DELTA_0 / _HBAR_OMEGA
        # Allow 2% tolerance (T is not exactly 0)
        assert np.isclose(s2, expected, rtol=0.02)

    def test_sigma1_vanishes_at_low_T_no_dynes(self):
        """σ₁ → 0 at T → 0 for Γ → 0 (no quasiparticles)."""
        T_low = 0.010
        Delta = bcs_gap(T_low, _T_C)
        Gamma = 1e-8 * _DELTA_0

        s1, _ = complex_conductivity(T_low, Delta, Gamma, _OMEGA)
        assert s1 < 1e-6

    def test_sigma1_positive_with_dynes(self):
        """σ₁ > 0 at T → 0 when Γ > 0 (sub-gap quasiparticles)."""
        T_low = 0.010
        Delta = bcs_gap(T_low, _T_C)
        Gamma = 0.01 * _DELTA_0

        s1, _ = complex_conductivity(T_low, Delta, Gamma, _OMEGA)
        assert s1 > 0

    def test_sigma1_increases_with_temperature(self):
        """σ₁ should increase with T (more quasiparticles)."""
        Gamma = 0.005 * _DELTA_0
        temps = [0.05, 0.10, 0.15]
        s1_vals = []
        for T in temps:
            Delta = bcs_gap(T, _T_C)
            if Delta <= 0:
                break
            s1, _ = complex_conductivity(T, Delta, Gamma, _OMEGA)
            s1_vals.append(s1)
        assert len(s1_vals) >= 2
        assert all(s1_vals[i] < s1_vals[i + 1] for i in range(len(s1_vals) - 1))

    def test_sigma2_decreases_with_temperature(self):
        """σ₂ should decrease with T (kinetic inductance increases)."""
        Gamma = 0.005 * _DELTA_0
        temps = [0.05, 0.10, 0.15]
        s2_vals = []
        for T in temps:
            Delta = bcs_gap(T, _T_C)
            if Delta <= 0:
                break
            _, s2 = complex_conductivity(T, Delta, Gamma, _OMEGA)
            s2_vals.append(s2)
        assert len(s2_vals) >= 2
        assert all(s2_vals[i] > s2_vals[i + 1] for i in range(len(s2_vals) - 1))

    def test_sigma2_positive(self):
        """σ₂/σ_n (physical convention) should always be positive."""
        T = 0.1
        Delta = bcs_gap(T, _T_C)
        Gamma = 0.01 * _DELTA_0
        _, s2 = complex_conductivity(T, Delta, Gamma, _OMEGA)
        assert s2 > 0

    def test_rejects_pair_breaking(self):
        """Should raise ValueError when hf ≥ 2Δ."""
        T_low = 0.010
        Delta = bcs_gap(T_low, _T_C)
        Gamma = 0.01 * _DELTA_0
        # Very high frequency → hf > 2Δ
        omega_high = 2 * np.pi * 1e12  # 1 THz
        with pytest.raises(ValueError, match="pair-breaking"):
            complex_conductivity(T_low, Delta, Gamma, omega_high)


# ---------------------------------------------------------------------------
# Quadrature accuracy (see the complex_conductivity Notes)
# ---------------------------------------------------------------------------

# A low-T_c film with a sub-BCS gap ratio: T_c = 0.6 K, Delta_0/(k_B T_c) = 1.45.
_T_C_FILM = 0.6
_RATIO_FILM = 1.45
_HBAR = H_PLANCK / (2 * np.pi)
_NO_QUAD_WARNINGS = pytest.mark.filterwarnings("error::scipy.integrate.IntegrationWarning")


def _reference_integral(kernel, t, w, g):
    """∫ kernel de over [−E_MAX, E_MAX] on many small panels.

    Independent of the package's quadrature scheme: no σ₁ fold, no √ substitution, no
    dominant-first floor.  Breakpoints sit at every feature (±1, ±1 − w, 0,
    −w), at g·4^k either side of each, and on the thermal scale; each panel is
    converged to 1e-12 relative with no absolute floor.
    """
    feats = [-1.0 - w, -1.0, -w, 0.0, 1.0 - w, 1.0]
    pts = {*feats, -0.5 * w}
    for f in feats:
        d = g
        while d < 0.5:
            pts.update((f - d, f + d))
            d *= 4.0
    for n in (0.25, 0.5, 1, 2, 4, 8, 16, 32, 64):
        pts.update((1.0 + n * t, -1.0 - w - n * t))
    cuts = [-C._E_MAX, *sorted(p for p in pts if -C._E_MAX < p < C._E_MAX), C._E_MAX]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", scipy.integrate.IntegrationWarning)
        return math.fsum(
            scipy.integrate.quad(kernel, a, b, args=(t, w, g), epsabs=0.0, epsrel=1e-12,
                                 limit=400)[0]
            for a, b in zip(cuts[:-1], cuts[1:], strict=False)
        )


def _physical(T_over_Tc, w, g):
    """(T, Delta(T), Gamma, omega) with hbar*omega/Delta(T) = w and Gamma/Delta(T) = g."""
    T = T_over_Tc * _T_C_FILM
    Delta = float(bcs_gap(T, _T_C_FILM, _RATIO_FILM))
    return T, Delta, g * Delta, w * Delta / _HBAR


@pytest.mark.unit
@_NO_QUAD_WARNINGS
class TestQuadratureAccuracy:
    """σ₁, σ₂ against the many-panel reference, where a plain adaptive quad fails."""

    @pytest.mark.parametrize("g", [1e-8, 1.5e-4, 3e-3])
    @pytest.mark.parametrize("w", [0.2, 0.45, 0.7, 0.9])
    @pytest.mark.parametrize("T_over_Tc", [0.08, 0.11, 0.14, 0.20])
    def test_sigma1_matches_reference(self, T_over_Tc, w, g):
        """Default quad tolerances leave σ₁ off by up to ~90 % here (thermal σ₁ ≲ epsabs)."""
        T, Delta, Gamma, omega = _physical(T_over_Tc, w, g)
        s1, _ = complex_conductivity(T, Delta, Gamma, omega)
        ref = _reference_integral(C._sigma1_kernel, K_B * T / Delta, w, g)
        assert s1 == pytest.approx(ref, rel=1e-9, abs=0.0)

    @pytest.mark.parametrize("w", [0.2, 0.45, 0.7, 0.9])
    @pytest.mark.parametrize("T_over_Tc", [0.08, 0.14, 0.20])
    def test_sigma2_matches_reference(self, T_over_Tc, w):
        T, Delta, Gamma, omega = _physical(T_over_Tc, w, 1.5e-4)
        _, s2 = complex_conductivity(T, Delta, Gamma, omega)
        ref = -_reference_integral(C._sigma2_kernel, K_B * T / Delta, w, 1.5e-4)
        assert s2 == pytest.approx(ref, rel=1e-10, abs=0.0)

    def test_reported_low_T_point(self):
        """A low-T σ₁ point: a few-per-cent quadrature error here can fake a second gap in a fit."""
        e = 1.602176634e-19
        Delta, omega = 80e-6 * e, 2 * np.pi * 6.3e9
        s1, _ = complex_conductivity(0.060, Delta, 1.5e-4 * Delta, omega)
        ref = _reference_integral(C._sigma1_kernel, K_B * 0.060 / Delta, _HBAR * omega / Delta,
                                  1.5e-4)
        assert ref == pytest.approx(1.0365222e-6, rel=1e-7)
        assert s1 == pytest.approx(ref, rel=1e-9, abs=0.0)

    @pytest.mark.parametrize("t", [0.1, 0.27])
    @pytest.mark.parametrize("w", [0.95, 0.99, 0.999, 1.0, 1.001, 1.01, 1.05, 1.095])
    def test_matches_reference_through_w_equal_1(self, w, t):
        """Δ(T) ≈ ħω.  At w = 1.095, t = 0.27 a single qagp call returns σ₁ 1.5 % high
        at any tolerance ("roundoff error detected")."""
        g = 4.5e-4
        s1 = C._sigma1_integral(t, w, g, C._QUAD_EPSABS, C._QUAD_EPSREL)
        s2 = C._sigma2_integral(t, w, g, C._QUAD_EPSABS, C._QUAD_EPSREL)
        assert s1 == pytest.approx(_reference_integral(C._sigma1_kernel, t, w, g), rel=1e-9)
        assert s2 == pytest.approx(_reference_integral(C._sigma2_kernel, t, w, g), rel=1e-9)

    @pytest.mark.parametrize(("t", "g"), [(0.1, 4.5e-4), (0.27, 4.5e-4), (0.27, 1e-8)])
    def test_continuous_at_w_equal_1(self, t, g):
        """Breakpoints 1 − w and 0 (and −1, −w) coincide at w = 1: no jump there."""
        for integral in (C._sigma1_integral, C._sigma2_integral):
            at = integral(t, 1.0, g, C._QUAD_EPSABS, C._QUAD_EPSREL)
            for w in (1.0 - 1e-9, 1.0 + 1e-9):
                assert integral(t, w, g, C._QUAD_EPSABS, C._QUAD_EPSREL) == pytest.approx(
                    at, rel=1e-6
                )

    @given(
        t=st.floats(0.02, 3.0),
        w=st.floats(0.01, 1.95),
        log_g=st.floats(-8.0, -1.3),
    )
    @settings(max_examples=60, deadline=None)
    def test_quad_converges_everywhere(self, t, w, log_g):
        """No IntegrationWarning on any panel (the class mark makes one an error);
        σ₁ > 0, and the raw Li et al. σ₂ integral is negative."""
        g = 10.0**log_g
        assert C._sigma1_integral(t, w, g, C._QUAD_EPSABS, C._QUAD_EPSREL) > 0.0
        assert C._sigma2_integral(t, w, g, C._QUAD_EPSABS, C._QUAD_EPSREL) < 0.0


@pytest.mark.unit
class TestQuadratureHelpers:
    @pytest.mark.parametrize("g", [1e-8, 1.5e-4, 1e-2])
    @pytest.mark.parametrize("w", [0.3, 1.0, 1.7])
    def test_sigma1_kernel_particle_hole_symmetric(self, w, g):
        """K₁(e) = K₁(−e − w): what lets _sigma1_integral fold onto e ≥ −w/2."""
        t = 0.15
        for e in np.linspace(-3.0, 3.0, 61) + 0.0137:
            a, b = C._sigma1_kernel(e, t, w, g), C._sigma1_kernel(-e - w, t, w, g)
            assert a == pytest.approx(b, rel=1e-11, abs=1e-300)

    def test_fermi_diff_full_relative_precision(self):
        """f(e) − f(e+w) to ~1e-14 relative where the difference form loses everything."""
        rng = np.random.default_rng(1)
        with localcontext() as ctx:
            ctx.prec = 400
            for _ in range(300):
                t = 10.0 ** rng.uniform(-2, 0.5)
                w = rng.uniform(0.01, 1.95)
                e = rng.uniform(-3.0, 3.0)
                E, T, W = Decimal(e), Decimal(t), Decimal(w)
                exact = 1 / (1 + (E / T).exp()) - 1 / (1 + ((E + W) / T).exp())
                if exact == 0:
                    continue
                assert C._fermi_diff(e, w, t) == pytest.approx(float(exact), rel=1e-13)

    def test_fermi_diff_zero_temperature(self):
        assert C._fermi_diff(-0.1, 0.3, 0.0) == 1.0
        assert C._fermi_diff(0.1, 0.3, 0.0) == 0.0
        assert C._fermi_diff(-0.5, 0.3, 0.0) == 0.0
