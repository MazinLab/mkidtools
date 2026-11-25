"""Unit tests for the Mattis-Bardeen conductivity with the Usadel density of states.

Most of these guard the quadrature (see the Notes of
``complex_conductivity_usadel``).  A single qagp call per integral, on an
integrand with ~3800 PCHIP knots, ends every sigma_2 call with a QUADPACK
roundoff flag and carries errors of ~3e-9 relative for alpha > 0 and up to
1e-3 at alpha = 0.  Three tests here catch that: the many-panel reference
comparison (1e-12), the BCS-limit comparison of the temperature dependence
against the Dynes code, and the IntegrationWarning filter.

``TestSymmetry`` guards the coherence-factor symmetry.  The retarded functions
have ``n(-e) = n(e)^*`` and ``p(-e) = -p(e)^*``.  Treating ``n`` as even and
``p`` as odd complex functions instead flips the sign of ``Im n`` and ``Im p``
at ``e < 0``, which only ``sigma_2`` uses, and makes
``sigma_2(a)/sigma_2(0) - 1 = -3.0 a`` instead of ``-0.43 a``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from mkidtools.models import usadel_conductivity as UC
from mkidtools.models.conductivity import (
    H_PLANCK,
    _fermi_diff,
    coherence_factors,
    complex_conductivity,
)
from mkidtools.models.gap import K_B
from mkidtools.models.usadel import (
    _matsubara_sin,
    gap_self_consistent,
    pair_angle,
    spectral_gap,
)
from mkidtools.models.usadel_conductivity import (
    complex_conductivity_usadel,
    sigma2_difference,
)

_EV = 1.602176634e-19
_HBAR = H_PLANCK / (2 * np.pi)
# A low-T_c film with pair breaking: Delta_0 = 90 ueV, alpha/Delta_0 ~ 0.09, 6.5 GHz.
# Delta and alpha are held fixed across temperatures so every test at one a
# shares one cached coherence table.
_DELTA = 90e-6 * _EV
_OMEGA = 2 * np.pi * 6.5e9
_NO_QUAD_WARNINGS = pytest.mark.filterwarnings("error::scipy.integrate.IntegrationWarning")


def _reference(T: float, Delta: float, alpha: float, omega: float, order: int = 12):
    """(sigma_1, |sigma_2|) of the module's own integrand, on many more panels.

    Independent of :func:`usadel_conductivity._breakpoints`: the cuts are
    PCHIP's own breakpoints ``interp.x`` mapped to e and e + w, plus every
    feature (0, -w, +-1, +-1 - w, the spectral-gap edges +-Omega_g,
    +-Omega_g - w) and geometric offsets 1e-12..0.1 either side of each.  The
    rule is twice the package's Gauss-Legendre order.
    """
    t, w, a = K_B * T / Delta, _HBAR * omega / Delta, max(alpha / Delta, 0.0)
    interp = UC._coherence_interpolators(UC._table_key(a))
    knots = interp.x
    edge = spectral_gap(1.0, a)
    feats = np.array([0.0, -w, edge, -edge, edge - w, -edge - w, 1.0, -1.0, 1.0 - w, -1.0 - w])
    geo = np.geomspace(1e-12, 0.1, 40)
    pts = np.concatenate([knots, -knots, knots - w, -knots - w, feats,
                          (feats[:, None] + geo).ravel(), (feats[:, None] - geo).ravel()])
    pts = pts[np.abs(pts) < UC._E_MAX]
    cuts = np.unique(np.concatenate([pts, [-UC._E_MAX, UC._E_MAX]]))
    x, wt = np.polynomial.legendre.leggauss(order)
    lo, hi = cuts[:-1], cuts[1:]
    half, mid = 0.5 * (hi - lo), 0.5 * (hi + lo)
    e = (mid[:, None] + half[:, None] * x).ravel()
    weights = (half[:, None] * wt).ravel()
    k1, k2 = UC._integrands(e, t, w, interp)
    return (math.fsum(weights * UC._finite_or_zero(k1)),
            -math.fsum(weights * UC._finite_or_zero(k2)))


@pytest.mark.unit
@_NO_QUAD_WARNINGS
class TestQuadratureAccuracy:
    """The integrals are exact for the tabulated model."""

    @pytest.mark.parametrize("a", [1e-3, 0.09, 0.2])
    @pytest.mark.parametrize("T", [0.0074, 0.05, 0.09, 0.12])
    def test_matches_many_panel_reference(self, T, a):
        """A single qagp call over the table misses these by ~1e-9 (a > 0) to 1e-4 (a = 0).

        a = 0 is not integrated from the table (see
        ``test_bcs_limit_is_the_dynes_code``).  a = 1e-3 is the sharpest
        coherence peak the table still carries.
        """
        s1, s2 = complex_conductivity_usadel(T, _DELTA, a * _DELTA, _OMEGA)
        r1, r2 = _reference(T, _DELTA, a * _DELTA, _OMEGA)
        assert s2 == pytest.approx(r2, rel=1e-12, abs=0.0)
        # sigma_1 is ~1e-45 at 7.4 mK and summed from positive terms, so a
        # relative criterion is meaningful throughout.
        assert s1 == pytest.approx(r1, rel=1e-11, abs=0.0)

    def test_bcs_limit_is_the_dynes_code(self):
        """alpha = 0 is the Dynes code at Gamma = 0, on the path a temperature-sweep fit takes.

        T_c = 0.6 K, 6.3 GHz, self-consistent Delta(T).  Integrating the table
        here would leave sigma_2 ~1e-3 low, because the table stops 1e-6 of
        Delta short of the BCS 1/sqrt peak.  A single qagp call can also jump
        by ~1e-3 in sigma_2 between neighbouring temperatures when its error
        flag changes, which ruins small frequency shifts.
        """
        omega = 2 * np.pi * 6.3e9
        D0, _ = UC.usadel_delta0_and_alpha(0.6, 0.0)
        for T in (0.0, 0.0074, 0.09, 0.15):
            D = gap_self_consistent(max(T, 1e-3), 0.6, 0.0, Theta_D=252.0, Delta_guess=D0)
            assert complex_conductivity_usadel(T, D, 0.0, omega) == complex_conductivity(
                T, D, 0.0, omega)

    @pytest.mark.parametrize("a", [1e-6, 1e-5, 1e-4, 1e-3])
    def test_small_alpha_is_continuous_with_bcs(self, a):
        """sigma_2(a)/sigma_2(0) - 1 is linear in a as a -> 0+, with no step at 0.

        sigma_2(0) is the Dynes code at Gamma = 0.  The slope here (w = 0.299)
        is -0.433, measured at a = 1e-2 where the table is far from its
        resolution limit.  It is -4/(3 pi) = -0.424 as w -> 0
        (``TestSymmetry``).  Two failure modes break this.  Integrating the
        table at a = 0 puts sigma_2(0) ~1e-3 low, a step of ~+100 a at
        a = 1e-5.  The wrong negative-energy symmetry gives a slope of -3.0,
        which is 2.6e-6 off at a = 1e-6.  What is left, <= 8e-7 (at
        a = 1e-4), is the table's resolution of the sharpened coherence peak
        (see the Notes of ``complex_conductivity_usadel``).
        """
        s0 = complex_conductivity_usadel(0.09, _DELTA, 0.0, _OMEGA)[1]
        s_ref = complex_conductivity_usadel(0.09, _DELTA, 1e-2 * _DELTA, _OMEGA)[1]
        slope = (s_ref / s0 - 1.0) / 1e-2
        assert slope == pytest.approx(-4.0 / (3.0 * math.pi), rel=0.03)
        s = complex_conductivity_usadel(0.09, _DELTA, a * _DELTA, _OMEGA)[1]
        assert s / s0 - 1.0 == pytest.approx(slope * a, rel=0.0, abs=1e-6)

    def test_zero_temperature_limit(self):
        """T = 0 (step thermal factors) and T = 0.3 mK (panels split below 2t).

        With a hard gap and hbar.omega < 2 Omega_g there is no absorption at
        T = 0.  sigma_2 is flat to rounding until exp(-Omega_g/k_B T) matters.
        """
        a = 0.09 * _DELTA
        s1_0, s2_0 = complex_conductivity_usadel(0.0, _DELTA, a, _OMEGA)
        s1_r, s2_r = complex_conductivity_usadel(3e-4, _DELTA, a, _OMEGA)
        s1_7, s2_7 = complex_conductivity_usadel(0.0074, _DELTA, a, _OMEGA)
        assert s1_0 == 0.0
        assert 0.0 <= s1_r < 1e-300
        assert 0.0 < s1_7 < 1e-40
        assert s2_r == pytest.approx(s2_0, rel=1e-14)
        assert s2_7 == pytest.approx(s2_0, rel=1e-14)

    def test_pinned_values(self):
        """Regression values at Delta_0 = 90 ueV, 6.5 GHz, alpha/Delta = 0.09.

        Recorded from the edge-following table and the current kernels.  A
        change here beyond ~1e-12 means the table or the kernels changed, not
        the quadrature.  (A table whose knots do not follow the spectral-gap
        edge is off by ~1e-6 in sigma_1 and ~2e-7 in sigma_2 against the exact
        pair angle; the wrong coherence-factor symmetry moves sigma_2 by ~40 %.)
        """
        a = 0.09 * _DELTA
        want = {
            0.05: (2.3507277415827145e-07, 10.051610522312664),
            0.09: (0.0003809727536259514, 10.051195438225983),
            0.12: (0.00413897813017992, 10.046754145144343),
        }
        for T, (s1, s2) in want.items():
            got = complex_conductivity_usadel(T, _DELTA, a, _OMEGA)
            # abs=0: pytest.approx's default abs=1e-12 is 3e-6 of sigma_1 at 50 mK.
            assert got[0] == pytest.approx(s1, rel=1e-10, abs=0.0)
            assert got[1] == pytest.approx(s2, rel=1e-12, abs=0.0)


@pytest.mark.unit
@_NO_QUAD_WARNINGS
class TestTableSmoothness:
    """The table, and so sigma, is a smooth function of a.

    A grid of fixed uniform knots plus a geometric cluster that moves with the
    edge puts a kink in sigma(a) at every crossing of the two, about once per
    3e-6 in a near a = 0.03, and biases finite-difference gradients.  The
    package grid moves all its knots affinely with the edge.
    """

    @pytest.mark.parametrize("edges", [(0.5, 0.75, 1.0), (0.8587, 0.85875, 0.8588)])
    def test_knots_are_affine_in_the_edge(self, edges):
        """Same count and order at every edge, and positions linear in it.

        A fixed-plus-moving grid fails both triples: its sorted merge interleaves
        the cluster with the fixed knots differently on either side of a crossing.
        """
        k1, k2, k3 = (UC._table_knots(g) for g in edges)
        assert k1.size == k2.size == k3.size
        assert np.all(np.diff(k2) > 0.0)
        np.testing.assert_allclose(k2, 0.5 * (k1 + k3), rtol=0.0, atol=1e-15)

    def test_no_kink_at_a_fixed_moving_knot_crossing(self):
        """Third difference across a = 0.0300077, a cluster/fixed knot crossing of such a grid.

        The crossing sits on the second sample; a kink midway between two samples
        would cancel in the third difference.  On 1e-7 steps a smooth sigma_2 has
        |d3|/|d1| ~ 1e-6 here.  The kink of a fixed-plus-moving grid gives ~1e-3.
        """
        a = 0.03000764 + 1e-7 * np.arange(4)
        s2 = np.array([complex_conductivity_usadel(0.09, _DELTA, x * _DELTA, _OMEGA)[1]
                       for x in a])
        d1 = np.diff(s2)
        assert np.abs(np.diff(s2, 3)[0]) < 1e-5 * np.mean(np.abs(d1))


@pytest.mark.unit
@_NO_QUAD_WARNINGS
class TestIntegrand:
    """The vectorised integrand is the Li et al. kernel on the Usadel factors."""

    def test_coherence_conventions_at_knots(self):
        """n = cos(theta), p = -i sin(theta), with theta(-e) = theta(e)^*.

        PCHIP is exact at its knots, so this compares the table directly with
        the pair-angle solver, which returns the positive-energy branch.
        Dropping the -i silently swaps Re[p] and Im[p] in the kernels (see the
        module docstring).  ``TestSymmetry`` checks the conjugation at e < 0
        independently.
        """
        a = 0.09
        interp = UC._coherence_interpolators(a)
        e = interp.x[::97]
        sin_t, cos_t = pair_angle(e, 1.0, a, n_ladder=4000)
        for sign in (1.0, -1.0):
            nr, ni, pr, pi = UC._coherence_at(sign * e, interp)
            n, p = cos_t, -1j * sin_t
            if sign < 0:
                n, p = np.conj(n), -np.conj(p)
            np.testing.assert_allclose(nr, n.real, atol=1e-9)
            np.testing.assert_allclose(ni, n.imag, atol=1e-9)
            np.testing.assert_allclose(pr, p.real, atol=1e-9)
            np.testing.assert_allclose(pi, p.imag, atol=1e-9)

    def test_thermal_factors(self):
        """sigma_1 uses f(e) - f(e+w) to full relative precision; sigma_2 uses tanh."""
        t, w = 0.05, 0.3
        interp = UC._coherence_interpolators(0.09)
        e = np.array([-2.0, -1.2, -0.31, -0.2, -0.05, 0.4, 0.8, 1.5, 3.0])
        k1, k2 = UC._integrands(e, t, w, interp)
        nr, ni, pr, pi = UC._coherence_at(e, interp)
        nr_w, _, pr_w, _ = UC._coherence_at(e + w, interp)
        th1 = np.array([_fermi_diff(float(x), w, t) for x in e])
        np.testing.assert_allclose(k1, th1 * (nr * nr_w + pr * pr_w) / w, rtol=1e-14, atol=0)
        np.testing.assert_allclose(k2, np.tanh((e + w) / (2 * t)) * (ni * nr_w + pi * pr_w) / w,
                                   rtol=1e-14, atol=0)


def _stiffness(T: float, Delta: float, alpha: float, n_terms: int = 20000) -> float:
    """Superfluid stiffness ``S = 2 pi k_B T sum_n sin^2(theta_n)`` [J].

    Matsubara sum over n >= 0, with ``sin(theta_n)`` from the bisection solver,
    and the tail above the last term as ``int Delta^2/eps^2 = Delta^2/eps_N``.
    The low-frequency conductivity is ``sigma_2/sigma_n = 2 S/(hbar omega)``.
    Nothing here uses the real-axis pair angle or the coherence factors, so it
    does not depend on their symmetry.
    """
    eps = (2.0 * np.arange(n_terms) + 1.0) * math.pi * K_B * T
    s = _matsubara_sin(eps, Delta, alpha)
    tail = Delta * Delta / ((2.0 * n_terms + 1.0) * math.pi * K_B * T)
    return 2.0 * math.pi * K_B * T * math.fsum(s * s) + tail


@pytest.mark.unit
@_NO_QUAD_WARNINGS
class TestSymmetry:
    """n(-e) = n(e)^* and p(-e) = -p(e)^*, as for the retarded Dynes factors.

    Treating n as even and p as odd complex functions instead is invisible at
    a = 0 and in sigma_1, and costs sigma_2 ~3 a.
    """

    def test_conjugate_symmetry(self):
        """Re n and Im p even, Im n and Re p odd, between the knots too."""
        interp = UC._coherence_interpolators(0.09)
        e = np.linspace(0.0137, 4.0, 997)
        nr, ni, pr, pi = UC._coherence_at(e, interp)
        mr, mi, qr, qi = UC._coherence_at(-e, interp)
        np.testing.assert_array_equal(mr + 1j * mi, nr - 1j * ni)  # n(-e) = n(e)^*
        np.testing.assert_array_equal(qr + 1j * qi, -pr + 1j * pi)  # p(-e) = -p(e)^*
        # Not vacuous: each part is far from zero somewhere.
        assert min(np.abs(x).max() for x in (nr, ni, pr, pi)) > 0.1

    def test_bcs_limit_is_the_dynes_factors_at_signed_energies(self):
        """At a = 1e-6 the table equals the Dynes n, p at Gamma -> 0, for e < 0 too.

        The sub-gap points are the ones that discriminate.  There n and p are
        imaginary, with Im n odd and Im p even.  The wrong symmetry gives the
        opposite sign for both at e < 0, an error of 0.4-3.3 at these points.
        """
        interp = UC._coherence_interpolators(1e-6)
        e = np.array([0.2, 0.5, 0.8, 1.3, 2.0, 5.0])
        e = np.concatenate([e, -e])
        nr, ni, pr, pi = UC._coherence_at(e, interp)
        n, p = coherence_factors(e, 1e-9)
        np.testing.assert_allclose(nr + 1j * ni, n, rtol=0.0, atol=2e-5)
        np.testing.assert_allclose(pr + 1j * pi, p, rtol=0.0, atol=2e-5)

    @pytest.mark.parametrize("a", [0.01, 0.05, 0.1, 0.2])
    def test_low_frequency_sigma2_is_the_zero_temperature_stiffness(self, a):
        """sigma_2(a)/sigma_2(0) -> 1 - 4a/(3 pi) as omega, T -> 0.

        The T = 0 London kernel with Abrikosov-Gor'kov pair breaking.  With
        ``eps = Delta u (1 - a/sqrt(1 + u^2))`` the Matsubara stiffness
        integral gives ``S = Delta (pi/2 - 2a/3)`` for a <= 1 (Skalski,
        Betbeder-Matibet & Weiss, Phys. Rev. 136, A1500 (1964)).  50 mK is
        T = 0 here (e^{-Delta/k_B T} ~ 1e-9), and w = 0.0023.  The remaining
        -6e-5 a is the E_MAX = 100 cutoff of the a/e^3 tail of the sigma_2
        integrand (Notes of ``complex_conductivity_usadel``).  The wrong
        coherence-factor symmetry gives about 0.035, 0.012 and 0.007 at a = 0.01,
        0.05 and 0.1: at w -> 0 its wrong-sign e < 0 half cancels almost all of
        sigma_2.  At w = 0.28 the same error is a ratio of 0.79 at a = 0.05.
        """
        omega = 2 * np.pi * 0.05e9
        s0 = complex_conductivity_usadel(0.05, _DELTA, 0.0, omega)[1]
        s = complex_conductivity_usadel(0.05, _DELTA, a * _DELTA, omega)[1]
        assert s / s0 == pytest.approx(1.0 - 4.0 * a / (3.0 * math.pi), rel=0.0, abs=2e-5)

    @pytest.mark.parametrize("a", [0.01, 0.05, 0.1, 0.2])
    def test_low_frequency_sigma2_is_the_matsubara_stiffness(self, a):
        """sigma_2 -> 2 S/(hbar omega) at 120 mK, where S depends on T.

        ``_stiffness`` uses neither the real-axis solver nor the table.  At
        120 mK the ratio falls 1 % faster with a than at T = 0, a 2e-3 shift at
        a = 0.2, which this resolves.  The ratio and the absolute value agree
        to ~1e-5 (w = 0.0023).  The residual is the E_MAX cutoff, as above,
        plus ~4e-6 from the finite frequency.
        """
        T, omega = 0.12, 2 * np.pi * 0.05e9
        s0 = complex_conductivity_usadel(T, _DELTA, 0.0, omega)[1]
        s = complex_conductivity_usadel(T, _DELTA, a * _DELTA, omega)[1]
        S0, S = _stiffness(T, _DELTA, 0.0), _stiffness(T, _DELTA, a * _DELTA)
        assert s / s0 == pytest.approx(S / S0, rel=0.0, abs=2e-5)
        assert s == pytest.approx(2.0 * S / (_HBAR * omega), rel=2e-5, abs=0.0)


@pytest.mark.unit
@_NO_QUAD_WARNINGS
class TestPhysics:
    """Signs, monotonicity and the difference integral."""

    def test_signs_and_monotonicity(self):
        """sigma_1 >= 0 rising and sigma_2 > 0 falling with T at fixed Delta, alpha."""
        a = 0.09 * _DELTA
        T = np.linspace(0.03, 0.15, 13)
        s = np.array([complex_conductivity_usadel(float(x), _DELTA, a, _OMEGA) for x in T])
        assert np.all(s[:, 0] >= 0.0) and np.all(np.diff(s[:, 0]) > 0.0)
        assert np.all(s[:, 1] > 0.0) and np.all(np.diff(s[:, 1]) < 0.0)

    @pytest.mark.parametrize(("T", "rel"), [(0.03, 3e-2), (0.09, 1e-9)])
    def test_sigma2_difference_consistent(self, T, rel):
        """The difference integral against differencing two conductivities.

        The change is -5.6e-12 at 30 mK and -4.2e-4 at 90 mK.  Differencing two
        sigma_2 ~ 10, each good to ~1e-15 relative, leaves ~1e-14 absolute, so
        the comparison can only be as good as ``rel``.  The difference integral
        does not have that floor, which is why it exists.
        """
        T_ref, a = 0.0074, 0.09 * _DELTA
        d = sigma2_difference(T, T_ref, _DELTA, _DELTA, a, _OMEGA)
        s = (complex_conductivity_usadel(T, _DELTA, a, _OMEGA)[1]
             - complex_conductivity_usadel(T_ref, _DELTA, a, _OMEGA)[1])
        assert d < 0.0
        assert d == pytest.approx(s, rel=rel, abs=0.0)

    def test_sigma2_difference_distinct_gaps(self):
        """Delta(T) != Delta(T_ref) (distinct tables and panels) still matches the difference."""
        T, T_ref = 0.1, 0.0074
        D_T, D_ref = 0.998 * _DELTA, _DELTA
        alpha = 0.09 * _DELTA
        d = sigma2_difference(T, T_ref, D_T, D_ref, alpha, _OMEGA)
        s = (complex_conductivity_usadel(T, D_T, alpha, _OMEGA)[1]
             - complex_conductivity_usadel(T_ref, D_ref, alpha, _OMEGA)[1])
        assert d == pytest.approx(s, abs=1e-13)

    def test_rejects_bad_input(self):
        with pytest.raises(ValueError, match="Delta"):
            complex_conductivity_usadel(0.05, 0.0, 0.0, _OMEGA)
        with pytest.raises(ValueError, match="omega"):
            complex_conductivity_usadel(0.05, _DELTA, 0.0, 0.0)
        with pytest.raises(ValueError, match="pair-breaking"):
            complex_conductivity_usadel(0.05, _DELTA, 0.0, 2.1 * _DELTA / _HBAR)
