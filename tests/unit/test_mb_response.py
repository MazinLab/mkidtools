"""Unit tests for the small-signal Mattis–Bardeen response coefficients."""

import math

import numpy as np
import pytest
import scipy.integrate
import scipy.special
from hypothesis import given, settings
from hypothesis import strategies as st

from mkidtools.models import mb_response as mb
from mkidtools.models.conductivity import (
    _QUAD_EPSREL,
    complex_conductivity,
    complex_conductivity_from_physical,
)
from mkidtools.models.gap import BCS_RATIO, bcs_gap
from mkidtools.models.mb_response import (
    boltzmann_response_coefficients,
    gao_response_coefficients,
    gao_response_coefficients_low_T,
    numeric_thermal_response_coefficients,
    qp_response_ratio,
    thermal_qp_density,
    thermal_qp_density_reduced,
)
from mkidtools.models.tls import H_PLANCK, K_B

# Validation film for the numeric comparison (test_conductivity.py uses the same T_c)
_TC = 0.395
_D0 = BCS_RATIO * K_B * _TC
_F_W01 = 0.1 * _D0 / H_PLANCK  # hf/Δ₀ = 0.1

# Hafnium-like case
_TC_HF = 0.35
_D0_HF = 1.764 * K_B * _TC_HF
_F_HF = 4.25e9

_IGNORE_QUAD = pytest.mark.filterwarnings("ignore::scipy.integrate.IntegrationWarning")


def _coeffs(tau, w, fn=boltzmann_response_coefficients):
    """(S1, S2) at reduced τ = kT/Δ, w = hf/Δ for the Hf gap."""
    return fn(tau * _D0_HF / K_B, _D0_HF, w * _D0_HF / H_PLANCK)


# ---------------------------------------------------------------------------
# Thermal density
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestThermalDensity:
    def test_formula(self):
        T = 0.05
        t = K_B * T / _D0
        assert thermal_qp_density_reduced(T, _D0) == pytest.approx(
            math.sqrt(2 * math.pi * t) * math.exp(-1 / t), rel=1e-14
        )
        N0 = 3.6e46  # J⁻¹ m⁻³, order of magnitude for Hf
        assert thermal_qp_density(T, _D0, N0) == pytest.approx(
            2 * N0 * _D0 * thermal_qp_density_reduced(T, _D0), rel=1e-14
        )

    def test_zero_temperature(self):
        x = thermal_qp_density_reduced(np.array([0.0, 0.05]), _D0)
        assert x[0] == 0.0 and x[1] > 0.0

    @pytest.mark.parametrize("T_over_Tc", [0.05, 0.1, 0.15])
    def test_exact_thermal_density_vs_low_T(self, T_over_Tc):
        """Exact (2/Δ₀)∫ρ f_FD → 2K₁(Δ/kT) → low-T form × (1 + 3τ/8)."""
        T = T_over_Tc * _TC
        x_exact = mb._thermal_x_qp_exact(T, _TC, BCS_RATIO)
        tau = K_B * T / _D0
        x_bessel = 2 * scipy.special.kv(1, 1 / tau)
        # Fermi–Dirac and Δ(T) corrections are O(e^{−Δ/kT})
        assert x_exact == pytest.approx(x_bessel, rel=10 * math.exp(-1 / tau) + 1e-10)
        ratio = x_exact / thermal_qp_density_reduced(T, _D0)
        assert ratio - 1 == pytest.approx(3 * tau / 8, rel=0.1)


# ---------------------------------------------------------------------------
# Gao closed forms
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestGao:
    def test_matches_unscaled_bessel(self):
        T, f = 0.1, 4e9
        xi = H_PLANCK * f / (2 * K_B * T)
        amp = math.sqrt(2 * _D0 / (math.pi * K_B * T))
        s1, s2 = gao_response_coefficients(T, _D0, f)
        assert s1 == pytest.approx(
            (2 / math.pi) * amp * math.sinh(xi) * scipy.special.k0(xi), rel=1e-13
        )
        assert s2 == pytest.approx(1 + amp * math.exp(-xi) * scipy.special.i0(xi), rel=1e-13)

    @pytest.mark.parametrize("w", [0.1, 0.33])
    def test_low_T_limit(self, w):
        """Gao → its low-T form as ξ = hf/2kT → ∞, with error ∝ 1/ξ."""
        f = w * _D0 / H_PLANCK
        l1, l2 = gao_response_coefficients_low_T(_D0, f)
        errs = []
        for xi in (100.0, 300.0, 1000.0):
            T = H_PLANCK * f / (2 * K_B * xi)
            g1, g2 = gao_response_coefficients(T, _D0, f)
            e1, e2 = abs(g1 / l1 - 1), abs((g2 - 1) / (l2 - 1) - 1)
            assert e1 < 0.15 / xi and e2 < 0.15 / xi  # asymptotic error 1/(8ξ)
            errs.append(e1)
        assert errs[0] / errs[1] == pytest.approx(3.0, rel=0.05)

    def test_large_xi_is_stable(self):
        f = 8e9
        T = H_PLANCK * f / (2 * K_B * 2000.0)  # ξ = 2000
        s1, s2 = gao_response_coefficients(T, _D0, f)
        l1, l2 = gao_response_coefficients_low_T(_D0, f)
        assert np.isfinite(s1) and np.isfinite(s2)
        assert s1 == pytest.approx(l1, rel=1e-4)

    def test_vectorised(self):
        T = np.array([0.02, 0.05, 0.1])
        s1, s2 = gao_response_coefficients(T, _D0, 4e9)
        assert s1.shape == (3,)
        assert s1[1] == pytest.approx(gao_response_coefficients(0.05, _D0, 4e9)[0], rel=1e-15)


# ---------------------------------------------------------------------------
# Exact Boltzmann integrals: numerical accuracy
# ---------------------------------------------------------------------------


def _mp_reference(tau, w):
    """30-digit tanh-sinh quadrature of the unsubstituted MB integrands."""
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 30
    tau, w = mp.mpf(tau), mp.mpf(w)

    def g1(eps):  # E = Δ(1 + ε)
        e = 1 + eps
        return (e * e + 1 + w * e) / (mp.sqrt(eps * (eps + 2)) * mp.sqrt((eps + w) * (eps + w + 2)))

    pts = [0] + [k * tau for k in (1, 5, 20, 60)] + [mp.inf]
    s1 = (2 / w) * (-mp.expm1(-w / tau)) * mp.quad(lambda x: mp.exp(-x / tau) * g1(x), pts)

    def g2(eps, u):  # E + ħω = Δ(1 + ε), u = w − ε
        e = 1 - w + eps
        return (e * e + 1 + w * e) / (mp.sqrt(eps * (eps + 2)) * mp.sqrt(u * (2 - u)))

    half = w / 2
    pa = [0] + [k * tau for k in (1, 5, 20) if k * tau < half] + [half]
    lower = mp.quad(lambda x: mp.exp(-x / tau) * g2(x, w - x), pa)
    upper = mp.quad(lambda u: mp.exp(-(w - u) / tau) * g2(w - u, u), [0, half])
    occ = -(2 / w) * (lower + upper)
    phi = (
        mp.quad(lambda x: g2(x, w - x), [0, half]) + mp.quad(lambda u: g2(w - u, u), [0, half])
    ) / w
    x_qp = 2 * mp.quad(lambda x: mp.exp(-x / tau) * (1 + x) / mp.sqrt(x * (x + 2)), pts)
    ddelta = -2 * mp.quad(lambda x: mp.exp(-x / tau) / mp.sqrt(x * (x + 2)), pts)
    return {
        k: float(v)
        for k, v in dict(sigma1=s1, dsigma2_occ=occ, phi=phi, x_qp=x_qp, ddelta=ddelta).items()
    }


def _phi_closed_form(w):
    """T = 0 Mattis–Bardeen σ₂/σ_N in complete elliptic integrals."""
    k = abs(2 - w) / (2 + w)
    m = 1 - k * k
    return 0.5 * (1 + 2 / w) * scipy.special.ellipe(m) - 0.5 * (1 - 2 / w) * scipy.special.ellipk(m)


@pytest.mark.unit
class TestBoltzmannIntegrals:
    @pytest.mark.parametrize("tau", [1e-3, 0.0078, 0.024, 0.2, 1.0])
    @pytest.mark.parametrize("w", [1e-3, 0.05, 0.33, 1.0, 1.9])
    def test_against_mpmath(self, tau, w):
        """Substituted double-precision integrals vs 30-digit quadrature.

        Measured worst case over this grid: 4e-16.
        """
        ref = _mp_reference(tau, w)
        m = mb._boltzmann_moments(tau, w)
        for key, val in ref.items():
            assert m[key] == pytest.approx(val, rel=1e-10), key

    @pytest.mark.parametrize("w", [1e-4, 0.05, 0.33, 1.0, 1.5, 1.9])
    def test_sigma2_zero_T_closed_form(self, w):
        phi, dphi = mb._sigma2_zero_T(w)
        assert phi == pytest.approx(_phi_closed_form(w), rel=1e-13)
        h = 1e-5 * w
        fd = -w * (_phi_closed_form(w + h) - _phi_closed_form(w - h)) / (2 * h)
        assert dphi == pytest.approx(fd, rel=1e-8)  # measured ≤ 1e-9 (FD-limited)

    def test_small_w_limits(self):
        phi, dphi = mb._sigma2_zero_T(1e-4)
        assert phi == pytest.approx(math.pi / 1e-4, rel=1e-4)
        assert dphi / phi == pytest.approx(1.0, rel=1e-6)

    def test_very_low_temperature(self):
        """Δ ≈ 55 µeV at 5 mK (Δ/kT ≈ 128): finite and smooth in T."""
        Delta = 55e-6 * 1.602176634e-19
        f = 4.5e9
        assert Delta / (K_B * 0.005) > 120
        s1a, s2a = boltzmann_response_coefficients(0.005, Delta, f)
        s1b, s2b = boltzmann_response_coefficients(0.0055, Delta, f)
        assert np.isfinite([s1a, s2a]).all()
        assert s1a == pytest.approx(s1b, rel=2e-3)
        assert s2a == pytest.approx(s2b, rel=2e-3)

    def test_vectorised_matches_scalar(self):
        T = np.array([0.01, 0.03, 0.08])
        f = np.array([[3e9], [5e9]])
        arr1, arr2 = boltzmann_response_coefficients(T, _D0_HF, f)
        assert arr1.shape == (2, 3)
        s1, s2 = boltzmann_response_coefficients(0.03, _D0_HF, 5e9)
        assert arr1[1, 1] == s1 and arr2[1, 1] == s2

    @pytest.mark.parametrize(("T", "f"), [(0.0, 4e9), (-0.01, 4e9), (0.02, 0.0)])
    def test_invalid_inputs(self, T, f):
        with pytest.raises(ValueError):
            boltzmann_response_coefficients(T, _D0_HF, f)

    def test_pair_breaking_frequency_rejected(self):
        with pytest.raises(ValueError):
            boltzmann_response_coefficients(0.02, _D0_HF, 2.01 * _D0_HF / H_PLANCK)


# ---------------------------------------------------------------------------
# Physics checks
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestBoltzmannPhysics:
    @pytest.mark.parametrize("w", [0.005, 0.02, 0.05])
    @pytest.mark.parametrize("tau", [0.01, 0.02, 0.05])
    def test_reduces_to_gao(self, w, tau):
        """hf/Δ, kT/Δ ≤ 0.05: exact → Gao.

        Measured on this grid: |ΔS1/S1| ≤ 1.1 %, |ΔS2/S2| ≤ 2.2 %.
        """
        b1, b2 = _coeffs(tau, w)
        g1, g2 = _coeffs(tau, w, gao_response_coefficients)
        print(f"w={w} tau={tau}: S1 {b1 / g1 - 1:+.4f}  S2 {b2 / g2 - 1:+.4f}")
        assert b1 == pytest.approx(g1, rel=0.03)
        assert b2 == pytest.approx(g2, rel=0.03)

    def test_gao_discrepancy_vanishes(self):
        """The difference shrinks as (w, τ) → 0 (O(w) + O(τ) corrections)."""
        errs = []
        for scale in (1.0, 0.25, 1 / 16):
            b1, b2 = _coeffs(0.04 * scale, 0.04 * scale)
            g1, g2 = _coeffs(0.04 * scale, 0.04 * scale, gao_response_coefficients)
            errs.append(max(abs(b1 / g1 - 1), abs(b2 / g2 - 1)))
        print("max |exact/Gao − 1| at (w, τ) = 0.04, 0.01, 0.0025:", errs)
        assert errs[0] > errs[1] > errs[2]
        assert errs[2] < 2e-3

    @settings(max_examples=60, deadline=None)
    @given(
        log_tau=st.floats(min_value=-3.0, max_value=math.log10(0.3)),
        log_w=st.floats(min_value=-3.0, max_value=math.log10(1.9)),
    )
    def test_invariants(self, log_tau, log_w):
        tau, w = 10.0**log_tau, 10.0**log_w
        s1, s2 = _coeffs(tau, w)
        assert s1 > 0.0
        assert s2 >= 1.0
        g1, g2 = _coeffs(tau, w, gao_response_coefficients)
        assert g1 > 0.0 and g2 >= 1.0

    def test_hafnium_beta(self):
        """Hf-like film, T_c = 0.35 K, 4.25 GHz (hf/Δ ≈ 0.33): β(15 mK) ∈ [2, 3].

        Also prints the Boltzmann-vs-Gao table.
        """
        w_hf = H_PLANCK * _F_HF / _D0_HF
        assert w_hf == pytest.approx(0.33, abs=0.005)
        beta = qp_response_ratio(0.015, _D0_HF, _F_HF)
        assert 2.0 <= beta <= 3.0
        print("\n T[mK]   S1_B    S2_B   beta_B |  S1_G    S2_G   beta_G")
        for T in (0.010, 0.015, 0.030, 0.060, 0.100, 0.150):
            b1, b2 = boltzmann_response_coefficients(T, _D0_HF, _F_HF)
            g1, g2 = gao_response_coefficients(T, _D0_HF, _F_HF)
            print(
                f"{T * 1e3:5.0f}  {b1:6.4f}  {b2:6.4f}  {b2 / b1:6.4f} | "
                f"{g1:6.4f}  {g2:6.4f}  {g2 / g1:6.4f}"
            )


# ---------------------------------------------------------------------------
# Validation against the full Dynes/Mattis-Bardeen conductivity
# ---------------------------------------------------------------------------


def _thermal_differential_boltzmann(T, w, rel_step):
    """dσ/dT ÷ dx_qp/dT from the Boltzmann integrals (shape changes with T)."""
    vals = {}
    for sgn in (1, -1):
        tau = K_B * T * (1 + sgn * rel_step) / _D0
        m = mb._boltzmann_moments(tau, w)
        C = math.exp(-1 / tau)
        vals[sgn] = (C * m["sigma1"], C * (m["dsigma2_occ"] + m["dsigma2_gap"]), C * m["x_qp"])
    phi = mb._sigma2_zero_T(w)[0]
    dx = vals[1][2] - vals[-1][2]
    return (vals[1][0] - vals[-1][0]) / (phi * dx), -(vals[1][1] - vals[-1][1]) / (phi * dx)


@pytest.mark.unit
@_IGNORE_QUAD
class TestNumericThermal:
    @pytest.mark.parametrize(
        ("T_over_Tc", "rel_step", "tol_S1", "tol_S2"),
        [
            # measured |rel. diff|: S1 6.3e-7, S2 4.2e-5
            (0.12, 1e-2, 1e-4, 5e-4),
            # measured: S1 8.0e-6, S2 3.7e-5
            (0.15, 1e-3, 1e-4, 5e-4),
            # measured: S1 1.5e-4, S2 3.0e-4 (finite-difference error, not quadrature)
            (0.20, 1e-3, 1e-3, 3e-3),
        ],
    )
    def test_matches_boltzmann_integrals(self, T_over_Tc, rel_step, tol_S1, tol_S2):
        """Full σ(T) finite differences = T-derivative of the exact integrals.

        This checks the Boltzmann integrals, the gap-suppression term and
        the exact thermal x_qp against an independent code path (Dynes
        conductivity + BCS gap table).  An inaccurate conductivity quadrature
        shows up here as σ₂ noise that grows as x_qp shrinks; the residual is
        ≲ 3e-4 at every temperature here.
        """
        T = T_over_Tc * _TC
        n1, n2 = numeric_thermal_response_coefficients(T, _TC, _F_W01, rel_step=rel_step)
        e1, e2 = _thermal_differential_boltzmann(T, 0.1, rel_step)
        print(f"T/Tc={T_over_Tc}: S1 {n1 / e1 - 1:+.2e}  S2 {n2 / e2 - 1:+.2e}")
        assert n1 == pytest.approx(e1, rel=tol_S1)
        assert n2 == pytest.approx(e2, rel=tol_S2)

    @pytest.mark.parametrize("T_over_Tc", [0.12, 0.15, 0.20])
    def test_boltzmann_vs_thermal(self, T_over_Tc):
        """Boltzmann ratio response vs differential thermal response.

        A thermal perturbation also changes the distribution *shape*, so
        (dσ/dT)/(dx/dT) differs from σ/x at fixed shape by O(kT/Δ).
        Measured (numeric/Boltzmann − 1) at T/T_c = 0.12, 0.15, 0.20:
        S1 −3.5 %, −5.2 %, −8.0 %; S2 −0.2 %, −0.6 %, −1.4 %.  (The 0.12 S2
        value is the first to show σ₂ quadrature noise if the quadrature degrades.)
        """
        T = T_over_Tc * _TC
        n1, n2 = numeric_thermal_response_coefficients(T, _TC, _F_W01)
        b1, b2 = boltzmann_response_coefficients(T, _D0, _F_W01)
        print(f"T/Tc={T_over_Tc}: S1 {n1 / b1 - 1:+.4f}  S2 {n2 / b2 - 1:+.4f}")
        assert n1 == pytest.approx(b1, rel=0.10)
        assert n2 == pytest.approx(b2, rel=0.03)
        assert n1 < b1  # shape effect lowers the differential S1
        assert n2 >= 1.0


# ---------------------------------------------------------------------------
# β helper
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestResponseRatio:
    def test_methods(self):
        T = 0.03
        b1, b2 = boltzmann_response_coefficients(T, _D0_HF, _F_HF)
        g1, g2 = gao_response_coefficients(T, _D0_HF, _F_HF)
        l1, l2 = gao_response_coefficients_low_T(_D0_HF, _F_HF)
        assert qp_response_ratio(T, _D0_HF, _F_HF) == pytest.approx(b2 / b1, rel=1e-15)
        assert qp_response_ratio(T, _D0_HF, _F_HF, "gao") == pytest.approx(g2 / g1, rel=1e-15)
        assert qp_response_ratio(T, _D0_HF, _F_HF, "gao_low_T") == pytest.approx(l2 / l1, rel=1e-15)

    def test_cached(self):
        qp_response_ratio.cache_clear()
        qp_response_ratio(0.02, _D0_HF, _F_HF)
        qp_response_ratio(np.float64(0.02), _D0_HF, _F_HF)
        assert qp_response_ratio.cache_info().hits == 1

    def test_invalid_method(self):
        with pytest.raises(ValueError):
            qp_response_ratio(0.02, _D0_HF, _F_HF, "exact")


# ---------------------------------------------------------------------------
# conductivity.py tolerance threading
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestConductivityTolerances:
    def test_tolerances_are_forwarded(self, monkeypatch):
        """epsabs/epsrel reach every quad call; they are part of the cache key."""
        seen = []
        real_quad = scipy.integrate.quad

        def spy(*args, **kwargs):
            seen.append((kwargs["epsabs"], kwargs["epsrel"]))
            return real_quad(*args, **kwargs)

        monkeypatch.setattr(scipy.integrate, "quad", spy)
        T, omega = 0.05, 2 * np.pi * _F_W01
        complex_conductivity(T, _D0, 0.0, omega, epsabs=1e-13, epsrel=1e-7)
        # epsrel, or looser only where the kernel's own precision floor demands it
        # (innermost sub-panels at an edge, _EDGE_ULP/g)
        assert seen and all(r >= 1e-7 for _, r in seen)
        assert sum(r == 1e-7 for _, r in seen) > len(seen) // 2
        # per-panel absolute floor max(epsabs, epsrel·|running total|)/n_panels:
        # the first panel of each integral gets epsabs/n exactly
        assert all(a > 0.0 for a, _ in seen) and min(a for a, _ in seen) < 1e-13
        seen.clear()
        complex_conductivity(T, _D0, 0.0, omega)
        assert all(r >= _QUAD_EPSREL for _, r in seen)
        assert sum(r == _QUAD_EPSREL for _, r in seen) > len(seen) // 2

        monkeypatch.setattr(scipy.integrate, "quad", real_quad)
        Delta_T = bcs_gap(T, _TC, BCS_RATIO)
        complex_conductivity_from_physical.cache_clear()
        phys = complex_conductivity_from_physical(
            T, _TC, BCS_RATIO, 0.0, _F_W01, epsabs=1e-16, epsrel=1e-6
        )
        phys_default = complex_conductivity_from_physical(T, _TC, BCS_RATIO, 0.0, _F_W01)
        assert phys == complex_conductivity(T, Delta_T, 0.0, omega, epsabs=1e-16, epsrel=1e-6)
        assert phys_default == complex_conductivity(T, Delta_T, 0.0, omega)
        assert complex_conductivity_from_physical.cache_info().currsize == 2
