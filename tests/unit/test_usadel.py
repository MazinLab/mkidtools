"""Unit tests for the Usadel pair-breaking density of states.

The tests that matter here are the ones that would have caught the bugs found
while writing the module:

* the BCS limit, which caught a wrong ``sqrt`` branch that silently clipped the
  density of states to zero above the gap;
* the hard-gap property, which caught a branch-selection failure that left
  ``N = 0`` in a band just above ``Omega_g``;
* the self-consistency BCS ratio, which caught a missing factor of ``T`` in the
  prefactor (``Delta/(k_B T_c)`` came out ~1e5 instead of 1.764);
* the sawtooth tests, which caught the hard Matsubara cutoff making ``Delta(T)``
  rise above ``Delta_0`` by up to 2e-8 below 50 mK.

The hard-gap test is also the physically important one: vanishing sub-gap density
of states is exactly what distinguishes this model from the Dynes form, and it is
the property the resonator fits are meant to discriminate on.
"""

from __future__ import annotations

import numpy as np
import pytest

from mkidtools.models.usadel import (
    BCS_RATIO,
    K_B,
    gap_self_consistent,
    pair_angle,
    spectral_gap,
    usadel_dos,
    usadel_pair_weight,
)


@pytest.mark.unit
def test_bcs_limit_dos_matches_analytic():
    """alpha = 0 must reproduce N/N_0 = |eps|/sqrt(eps^2 - Delta^2)."""
    Delta = 1.0
    u = np.array([0.0, 0.5, 0.9, 0.999, 1.001, 1.05, 1.5, 3.0, 10.0, 100.0])
    got = usadel_dos(u * Delta, Delta, 0.0)
    want = np.where(np.abs(u) > 1.0, np.abs(u) / np.sqrt(np.abs(u * u - 1.0)), 0.0)
    # atol reflects the retarded regularisation eps -> eps + i.eta with
    # eta = 1e-12: just inside the gap edge it leaves a residual density of states
    # of order 1e-8 rather than exactly zero.  That is the intended behaviour of
    # the iota prescription, not an error, so the tolerance has to accommodate it
    # -- tightening it further would be testing eta, not the physics.
    np.testing.assert_allclose(got, want, rtol=1e-8, atol=1e-6)


@pytest.mark.unit
def test_bcs_limit_dos_is_even_in_energy():
    """The density of states must be even; the sqrt branch has to deliver that."""
    Delta = 1.0
    eps = np.array([0.3, 1.4, 2.7])
    np.testing.assert_allclose(
        usadel_dos(eps, Delta, 0.0), usadel_dos(-eps, Delta, 0.0), rtol=1e-12
    )


@pytest.mark.unit
@pytest.mark.parametrize("a", [0.02, 0.05, 0.1, 0.3, 0.6])
def test_spectral_gap_is_hard(a):
    """N(eps) vanishes strictly below Omega_g and is positive just above it.

    This is the qualitative difference from the Dynes form, which has non-zero
    density of states all the way to the Fermi level.
    """
    Delta = 1.0
    Omega_g = spectral_gap(Delta, a)
    assert 0.0 < Omega_g < Delta
    below = usadel_dos(np.array([0.0, 0.3 * Omega_g, 0.95 * Omega_g]), Delta, a)
    above = usadel_dos(np.array([1.05 * Omega_g, 1.3 * Omega_g]), Delta, a)
    assert np.all(below < 1e-9), f"non-zero sub-gap DOS at alpha/Delta = {a}: {below}"
    assert np.all(above > 1e-3), f"DOS did not switch on above Omega_g: {above}"


@pytest.mark.unit
def test_spectral_gap_matches_zobrist_figure_2_2():
    """alpha = 0.1 Delta gives Omega_g = 0.695 Delta, as plotted in Fig. 2.2."""
    assert spectral_gap(1.0, 0.1) == pytest.approx(0.695, abs=5e-4)


@pytest.mark.unit
def test_spectral_gap_closes_in_gapless_regime():
    """Omega_g -> 0 once alpha reaches Delta."""
    assert spectral_gap(1.0, 1.0) == 0.0
    assert spectral_gap(1.0, 2.0) == 0.0
    assert spectral_gap(1.0, 0.999) < 1e-3


@pytest.mark.unit
@pytest.mark.parametrize("a", [0.0, 0.05, 0.2])
def test_dos_approaches_normal_state_at_high_energy(a):
    """N/N_0 -> 1 well above the gap, for any pair breaking."""
    got = usadel_dos(np.array([50.0, 200.0]), 1.0, a)
    np.testing.assert_allclose(got, 1.0, rtol=2e-3)


@pytest.mark.unit
def test_pair_angle_satisfies_the_usadel_equation():
    """The returned (sin, cos) pair must solve Eq. 2.6 at every energy.

    Returning ``theta`` and recovering ``cos`` via ``cos(arcsin(x))`` loses the
    branch for ``|sin theta| > 1``, so the pair is returned directly; this test
    pins that contract.
    """
    Delta, alpha = 1.0, 0.08
    eps = np.array([0.1, 0.5, 0.8, 0.9, 1.0, 1.5, 4.0])
    sin_t, cos_t = pair_angle(eps, Delta, alpha)
    residual = Delta * cos_t + 1j * eps * sin_t - alpha * sin_t * cos_t
    np.testing.assert_allclose(np.abs(residual), 0.0, atol=1e-8)
    np.testing.assert_allclose(sin_t**2 + cos_t**2, 1.0, atol=1e-8)


@pytest.mark.unit
def test_pair_angle_scalar_and_array_agree():
    """A scalar call must give the same answer as an array call.

    Branch selection walks a dense internal ladder precisely so that a scalar
    call cannot land on the wrong sheet; without it, scalar calls can return
    zero density of states just above the gap edge.
    """
    Delta, alpha = 1.0, 0.1
    eps = np.array([0.72, 0.9, 1.1])
    arr = usadel_dos(eps, Delta, alpha)
    one_at_a_time = np.array([float(usadel_dos(e, Delta, alpha)[0]) for e in eps])
    np.testing.assert_allclose(arr, one_at_a_time, rtol=1e-6)


@pytest.mark.unit
def test_pair_weight_is_zero_below_the_gap():
    """The spectral current weighting also vanishes inside the hard gap."""
    Delta, alpha = 1.0, 0.1
    Omega_g = spectral_gap(Delta, alpha)
    below = usadel_pair_weight(np.array([0.2 * Omega_g, 0.9 * Omega_g]), Delta, alpha)
    np.testing.assert_allclose(below, 0.0, atol=1e-8)


@pytest.mark.unit
def test_self_consistency_recovers_bcs_ratio():
    """alpha = 0 must give Delta_0/(k_B T_c) = pi/exp(gamma) at low temperature."""
    T_c = 0.63
    Delta = gap_self_consistent(1e-3, T_c, 0.0)
    assert Delta / (K_B * T_c) == pytest.approx(BCS_RATIO, rel=1e-3)


@pytest.mark.unit
def test_self_consistent_gap_decreases_with_temperature():
    """Delta(T) must fall monotonically toward T_c."""
    T_c = 0.63
    temps = np.array([0.01, 0.2, 0.35, 0.45, 0.55])
    gaps = np.array([gap_self_consistent(T, T_c, 0.0) for T in temps])
    assert np.all(np.diff(gaps) < 0)


@pytest.mark.unit
def test_pair_breaking_suppresses_gap_and_edge():
    """Increasing alpha lowers both Delta and, faster, the measurable edge.

    The ordering is the physical content: with T_c pinned to its measured value,
    the *edge* falls much faster than the order parameter, which is how a film
    with an ordinary T_c can show a strongly sub-BCS activation energy.
    """
    T_c = 0.63
    ratios, edges = [], []
    for a_over_d in (0.0, 0.02, 0.04, 0.08):
        Delta = BCS_RATIO * K_B * T_c
        for _ in range(40):
            new = gap_self_consistent(1e-3, T_c, a_over_d * Delta, Delta_guess=Delta)
            if new <= 0 or abs(new - Delta) < 1e-14 * Delta:
                Delta = new or Delta
                break
            Delta = new
        ratios.append(Delta / (K_B * T_c))
        edges.append(spectral_gap(Delta, a_over_d * Delta) / (K_B * T_c))
    assert np.all(np.diff(ratios) < 0), f"Delta/kTc not monotone: {ratios}"
    assert np.all(np.diff(edges) < 0), f"Omega_g/kTc not monotone: {edges}"
    # The edge must move substantially more than the order parameter.
    assert (ratios[0] - ratios[-1]) < 0.5 * (edges[0] - edges[-1])


@pytest.mark.unit
def test_self_consistency_is_insensitive_to_the_debye_cutoff():
    """A factor of two in Theta_D must not move Delta appreciably.

    The cutoff enters only through a difference of digamma functions, which grows
    logarithmically.  This matters because the Debye temperature of an alloy film
    is often not precisely known.
    """
    T_c = 0.63
    a = 0.04 * BCS_RATIO * K_B * T_c
    d1 = gap_self_consistent(0.05, T_c, a, Theta_D=252.0)
    d2 = gap_self_consistent(0.05, T_c, a, Theta_D=504.0)
    # abs=0: pytest.approx's default abs=1e-12 would pass any two gaps in joules.
    assert d1 == pytest.approx(d2, rel=0.02, abs=0)


@pytest.mark.unit
def test_gap_self_consistent_rejects_nonpositive_delta_request():
    """pair_angle must refuse a non-physical order parameter rather than return junk."""
    with pytest.raises(ValueError):
        pair_angle(np.array([1.0]), 0.0, 0.1)


@pytest.mark.unit
def test_matsubara_tail_keeps_gap_flat_at_low_temperature():
    """Delta(T) must be flat below ~0.1 T_c for alpha > 0, not just for alpha = 0.

    This is a regression test for the subtlest bug found in this module.  Above a
    cutoff the Matsubara sum uses an asymptotic form instead of solving, and the
    *number* of terms above that cutoff changes with temperature.  Using the
    alpha = 0 asymptote there makes the truncation error temperature dependent and
    injects a spurious ~1e-6 temperature dependence into Delta(T) -- which is
    invisible at alpha = 0, where that asymptote is exact, but corrupts the
    predicted frequency response at the ~0.5 ppm level, comparable to the real
    signal.  Carrying the expansion to first order in alpha removes it.
    """
    from mkidtools.models.usadel import _MATSUBARA_CUT  # noqa: F401

    T_c, a_over_d = 0.63, 0.0376
    Delta_0 = BCS_RATIO * K_B * T_c
    for _ in range(30):
        new = gap_self_consistent(1e-3, T_c, a_over_d * Delta_0, Delta_guess=Delta_0)
        assert new > 0, "self-consistency collapsed: the asymptotic tail went negative"
        if abs(new - Delta_0) < 1e-15 * Delta_0:
            Delta_0 = new
            break
        Delta_0 = new
    alpha = a_over_d * Delta_0

    ref = gap_self_consistent(0.0074, T_c, alpha, Delta_guess=Delta_0)
    for T in (0.020, 0.030, 0.050):
        ratio = gap_self_consistent(T, T_c, alpha, Delta_guess=Delta_0) / ref
        assert abs(ratio - 1.0) < 1e-8, (
            f"Delta(T) is not flat at T = {T * 1e3:.0f} mK: deviation {ratio - 1:.2e}. "
            "Check the series tail in _matsubara_gap_sum."
        )


@pytest.mark.unit
def test_gap_is_insensitive_to_the_matsubara_cut():
    """Moving the solve/series split must not move Delta(T), for alpha > 0.

    Above the cut the sum is the exact power series, so the split is invisible
    to rounding.  With a first-order tail correction it would hold only to ~1e-9.
    """
    import mkidtools.models.usadel as U

    T_c = 0.63
    alpha = 0.0376 * BCS_RATIO * K_B * T_c
    original = U._MATSUBARA_CUT
    gaps = []
    try:
        for cut in (10.0, 50.0, 400.0):
            U._MATSUBARA_CUT = cut
            gaps.append(gap_self_consistent(0.060, T_c, alpha))
    finally:
        U._MATSUBARA_CUT = original
    # abs=0: pytest.approx's default abs=1e-12 would pass any two gaps in joules
    # (it hid the 7e-6 cut dependence of the first-order tail).
    assert gaps[0] == pytest.approx(gaps[1], rel=1e-14, abs=0)
    assert gaps[2] == pytest.approx(gaps[1], rel=1e-14, abs=0)


def _delta0(T_c: float, a_over_d: float, Theta_D: float = 252.0) -> float:
    """Zero-temperature gap at fixed alpha/Delta_0 (the usadel_delta0_and_alpha fixed point)."""
    Delta_0 = BCS_RATIO * K_B * T_c
    for _ in range(60):
        new = gap_self_consistent(
            1e-3, T_c, a_over_d * Delta_0, Theta_D=Theta_D, Delta_guess=Delta_0
        )
        if abs(new - Delta_0) <= 1e-15 * Delta_0:
            return new
        Delta_0 = new
    return Delta_0


@pytest.mark.unit
@pytest.mark.parametrize("a_over_d", [0.03, 0.09])
def test_gap_never_exceeds_its_zero_temperature_value(a_over_d):
    """Delta(T) <= Delta_0 at typical temperature-sweep temperatures (7.5-60 mK).

    A hard Matsubara cutoff puts Delta(T)/Delta_0 - 1 at up to ~1e-8 above zero
    at 7-40 mK, against a true thermal drop < 1e-9 there.
    """
    T_c = 0.6
    Delta_0 = _delta0(T_c, a_over_d)
    alpha = a_over_d * Delta_0
    temps = [0.0075, 0.030, 0.040, 0.050, 0.060]
    rel = np.array(
        [gap_self_consistent(T, T_c, alpha, Delta_guess=Delta_0) / Delta_0 - 1 for T in temps]
    )
    assert np.all(rel <= 1e-14), f"Delta(T) above Delta_0: {rel}"
    assert np.all(np.diff(rel) <= 1e-14), f"Delta(T) not monotone: {rel}"
    # Activated thermal drop, not noise, by 50 mK.
    assert rel[3] < -1e-10


@pytest.mark.unit
def test_gap_has_no_sawtooth_in_temperature():
    """No step in Delta(T) where the Matsubara cutoff index n_c jumps.

    At 40 mK n_c = floor(Theta_D/(2 pi T) - 1/2) changes every ~40 uK, and a hard
    cutoff would move Delta by ~1e-7 relative at each jump.  The thermal variation
    over 2 uK is a few 1e-14, so the second difference must be at rounding level.
    """
    T_c, a_over_d = 0.60, 0.03
    Delta_0 = _delta0(T_c, a_over_d)
    alpha = a_over_d * Delta_0
    temps = np.linspace(0.0399, 0.0401, 101)
    n_c = np.floor(252.0 / (2 * np.pi * temps) - 0.5)
    assert len(np.unique(n_c)) >= 3  # the grid does cross cutoff jumps
    rel = np.array([gap_self_consistent(T, T_c, alpha, Delta_guess=Delta_0) for T in temps])
    rel = rel / Delta_0 - 1
    assert np.max(np.abs(np.diff(rel, 2))) < 1e-13


@pytest.mark.unit
def test_gap_is_smooth_in_the_debye_temperature():
    """Delta must vary smoothly with Theta_D, which also moves the cutoff index."""
    T_c, T = 0.60, 0.040
    alpha = 0.03 * BCS_RATIO * K_B * T_c
    thetas = np.linspace(252.0, 252.3, 16)  # n_c changes every 2 pi T = 0.25 K
    gaps = np.array([gap_self_consistent(T, T_c, alpha, Theta_D=th) for th in thetas])
    rel = gaps / gaps[0]
    # The dependence is real but weak, ~alpha/(k Theta_D) = 1.2e-4 across a factor
    # e, so it has a slope (~1e-8 per step) and curvature.  A hard-cutoff jump would
    # be a ~1e-7 step; the third difference removes the smooth part.
    assert np.all(np.abs(np.diff(rel)) < 3e-8)
    assert np.max(np.abs(np.diff(rel, 3))) < 1e-14


@pytest.mark.unit
@pytest.mark.parametrize("a", [0.0, 0.03, 0.3, 0.9])
def test_sin_series_matches_bisection(a):
    """The power series behind the analytic tail agrees with the bisected solution."""
    import mkidtools.models.usadel as U

    Q = U._sin_series_table()
    kk, jj = np.indices(Q.shape)
    b = np.sum(Q * (1 - a) ** np.maximum(kk - jj, 0) * a**jj, axis=1)
    # Low orders against the closed forms in _sin_series_table's Notes.
    d = 1 - a
    assert b[:4] == pytest.approx([0.0, d, -a * d, d * (a * a - d * d / 2)], abs=1e-16)
    E = 1.0
    for y in (1 / 4, 1 / 50):
        exact = U._matsubara_sin(np.array([E / y]), (1 - a) * E, a * E)[0]
        series = float(np.sum(b * y ** np.arange(len(b))))
        assert series == pytest.approx(exact, rel=2e-15, abs=1e-300)


@pytest.mark.unit
@pytest.mark.parametrize("Theta_D", [252.0, np.inf])
def test_suppressed_tc_is_abrikosov_gorkov(Theta_D):
    """T_c under pair breaking follows AG exactly, with the smooth Debye edge.

    Linearising the gap equation in Delta (sin theta -> Delta/(eps + alpha))
    gives ln(T_c0/T_c) = psi(1/2 + alpha/(2 pi k T_c)) - psi(1/2)
    - ln(1 + alpha/(k Theta_D)).  The last term is the edge; it vanishes in
    the weak-coupling limit.  This checks the analytic tail to all orders in
    alpha.
    """
    import scipy.optimize
    from scipy.special import digamma

    from mkidtools.models.usadel import suppressed_tc

    T_c0 = 0.60
    alpha = 0.1 * BCS_RATIO * K_B * T_c0
    edge = np.log1p(alpha / (K_B * Theta_D)) if np.isfinite(Theta_D) else 0.0

    def ag(T):
        return np.log(T_c0 / T) - digamma(0.5 + alpha / (2 * np.pi * K_B * T)) + digamma(0.5) + edge

    expected = scipy.optimize.brentq(ag, 0.3 * T_c0, T_c0, xtol=1e-15)
    got = suppressed_tc(T_c0, alpha, Theta_D=Theta_D)
    assert got == pytest.approx(expected, rel=1e-9, abs=0)


@pytest.mark.unit
def test_gap_rejects_a_debye_cutoff_at_the_gap():
    """A cutoff within a few gaps is outside weak coupling and the edge series."""
    with pytest.raises(ValueError, match="Theta_D"):
        gap_self_consistent(0.05, 0.60, 0.0, Theta_D=3.0)
