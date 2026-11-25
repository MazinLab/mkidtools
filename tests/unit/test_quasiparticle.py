"""Unit tests for the steady-state Rothwarf–Taylor readout-heating model."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mkidtools.models.quasiparticle import (
    heating_scale_from_slope,
    heating_slope_from_scale,
    qp_detuning,
    qp_inverse_q,
    rt_density_ratio,
    rt_density_ratio_derivative,
)

# log10(s) in [-8, 8] and r in [0, 0.999]
_log_s = st.floats(min_value=-8.0, max_value=8.0, allow_nan=False)
_r = st.floats(min_value=0.0, max_value=0.999, allow_nan=False)


def _residual(nu, s, r):
    """Relative residual of (1 − r)ν² + (r − s)ν − 1 = 0."""
    terms = np.array([(1.0 - r) * nu * nu, (r - s) * nu, -1.0])
    return abs(terms.sum()) / np.abs(terms).max()


@pytest.mark.unit
class TestDensityRatio:
    def test_zero_power_is_one(self):
        for r in (0.0, 0.3, 0.9, 0.999):
            assert rt_density_ratio(0.0, 10.0, r) == pytest.approx(1.0, rel=1e-15)

    def test_infinite_heating_scale_is_one(self):
        n = np.array([0.0, 1.0, 1e3, 1e9])
        assert np.all(rt_density_ratio(n, np.inf, 0.4) == 1.0)

    @settings(max_examples=300, deadline=None)
    @given(log_s=_log_s, r=_r)
    def test_quadratic_identity(self, log_s, r):
        s = 10.0**log_s
        nu = rt_density_ratio(s, 1.0, r)
        assert _residual(nu, s, r) < 1e-14

    @settings(max_examples=100, deadline=None)
    @given(log_s=_log_s, log_nh=st.floats(min_value=-3.0, max_value=6.0), r=_r)
    def test_depends_only_on_ratio(self, log_s, log_nh, r):
        n_h = 10.0**log_nh
        s = 10.0**log_s
        assert rt_density_ratio(s * n_h, n_h, r) == pytest.approx(
            rt_density_ratio(s, 1.0, r), rel=1e-13
        )

    def test_pure_recombination_closed_form(self):
        s = np.logspace(-8, 8, 161)
        nu = rt_density_ratio(s, 1.0, 0.0)
        # (s + √(s²+4))/2 is itself stable for s > 0 (no cancellation).
        np.testing.assert_allclose(nu, 0.5 * (s + np.sqrt(s * s + 4.0)), rtol=1e-14)

    @pytest.mark.parametrize("r", [0.0, 0.2, 0.5, 0.9, 0.999])
    def test_at_least_one_and_monotone(self, r):
        n = np.concatenate([[0.0], np.logspace(-6, 8, 400)])
        nu = rt_density_ratio(n, 3.0, r)
        assert np.all(nu >= 1.0)
        assert np.all(np.diff(nu) > 0.0)

    @pytest.mark.parametrize("r", [0.0, 0.3, 0.9, 0.999])
    def test_large_s_asymptote(self, r):
        s = 1e8
        nu = rt_density_ratio(s, 1.0, r)
        # Next order: ν = s/(1−r) − r/(1−r) + O(1/s)
        assert nu == pytest.approx(s / (1.0 - r), rel=1e-5)
        assert nu == pytest.approx((s - r) / (1.0 - r), rel=1e-10)

    @pytest.mark.parametrize("s", [0.1, 0.5, 0.9])
    def test_linear_loss_limit(self, s):
        """r → 1: ν → 1/(1 − s) for s < 1 (runaway at s = 1)."""
        # Relative deviation is −(1 − r)·s/(1 − s)² to first order.
        for eps in (1e-6, 1e-7, 1e-8):
            nu = rt_density_ratio(s, 1.0, 1.0 - eps)
            dev = nu * (1.0 - s) - 1.0
            assert dev == pytest.approx(-eps * s / (1.0 - s) ** 2, rel=1e-2)

    def test_small_s_expansion(self):
        for r in (0.0, 0.5, 0.99):
            s = 1e-7
            assert rt_density_ratio(s, 1.0, r) - 1.0 == pytest.approx(s / (2.0 - r), rel=1e-6)

    def test_scalar_and_array_shapes(self):
        assert isinstance(rt_density_ratio(2.0, 1.0), float)
        out = rt_density_ratio(np.ones((2, 3)), np.array([1.0, 2.0, 3.0]))
        assert out.shape == (2, 3)

    @pytest.mark.parametrize("r", [-0.1, 1.0, 1.5])
    def test_invalid_r(self, r):
        with pytest.raises(ValueError):
            rt_density_ratio(1.0, 1.0, r)

    @pytest.mark.parametrize("n_h", [0.0, -1.0])
    def test_invalid_n_h(self, n_h):
        with pytest.raises(ValueError):
            rt_density_ratio(1.0, n_h)


@pytest.mark.unit
class TestDerivative:
    @pytest.mark.parametrize("r", [0.0, 0.4, 0.95])
    @pytest.mark.parametrize("n", [1e-3, 0.7, 5.0, 300.0])
    def test_against_finite_difference(self, n, r):
        n_h = 2.5
        h = 1e-5 * n
        fd = (rt_density_ratio(n + h, n_h, r) - rt_density_ratio(n - h, n_h, r)) / (2 * h)
        assert rt_density_ratio_derivative(n, n_h, r) == pytest.approx(fd, rel=1e-7)

    @pytest.mark.parametrize("r", [0.0, 0.4, 0.95])
    def test_zero_power_slope(self, r):
        n_h = 7.0
        assert rt_density_ratio_derivative(0.0, n_h, r) == pytest.approx(
            1.0 / (n_h * (2.0 - r)), rel=1e-15
        )


@pytest.mark.unit
class TestObservables:
    def test_inverse_q_scales_with_nu(self):
        n = np.logspace(-2, 4, 50)
        nu = rt_density_ratio(n, 10.0, 0.3)
        np.testing.assert_allclose(qp_inverse_q(n, 2e-6, 10.0, 0.3), 2e-6 * nu, rtol=1e-15)

    def test_detuning(self):
        n = np.logspace(-2, 4, 50)
        nu = rt_density_ratio(n, 10.0, 0.3)
        dx = qp_detuning(n, 2e-6, 10.0, 0.3, beta=2.4)
        np.testing.assert_allclose(dx, 1.2 * (nu - 1.0) * 2e-6, rtol=1e-15)
        assert qp_detuning(0.0, 2e-6, 10.0, beta=2.4) == 0.0
        # Positive: heating pushes f_r down (x = x_g + δx convention).
        assert np.all(dx > 0.0)

    def test_detuning_requires_beta(self):
        with pytest.raises(TypeError):
            qp_detuning(1.0, 1e-6, 1.0)  # type: ignore[call-arg]

    def test_detuning_to_loss_ratio_is_beta_over_two(self):
        n, inv_q0, n_h, beta = 40.0, 3e-6, 5.0, 2.7
        d_inv_q = qp_inverse_q(n, inv_q0, n_h) - inv_q0
        assert qp_detuning(n, inv_q0, n_h, beta=beta) / d_inv_q == pytest.approx(beta / 2)


@pytest.mark.unit
class TestSlopeScale:
    @pytest.mark.parametrize("r", [0.0, 0.5, 0.99])
    def test_round_trip(self, r):
        inv_q0 = 4e-6
        for n_h in (1e-2, 3.0, 1e5):
            K_h = heating_slope_from_scale(n_h, inv_q0, r)
            assert heating_scale_from_slope(K_h, inv_q0, r) == pytest.approx(n_h, rel=1e-14)

    @pytest.mark.parametrize("r", [0.0, 0.5, 0.99])
    def test_slope_matches_derivative_of_inverse_q(self, r):
        inv_q0, n_h = 4e-6, 12.0
        K_h = heating_slope_from_scale(n_h, inv_q0, r)
        assert K_h == pytest.approx(inv_q0 * rt_density_ratio_derivative(0.0, n_h, r), rel=1e-14)
        # And against a finite-difference slope of 1/Q_qp at n → 0
        h = 1e-6
        fd = (qp_inverse_q(h, inv_q0, n_h, r) - qp_inverse_q(0.0, inv_q0, n_h, r)) / h
        assert K_h == pytest.approx(fd, rel=1e-6)

    def test_zero_slope_is_no_heating(self):
        assert heating_scale_from_slope(0.0, 1e-6) == np.inf
        assert heating_slope_from_scale(np.inf, 1e-6) == 0.0


# ---------------------------------------------------------------------------
# Direct (energy-proportional) generation channel, s_d = n̄/n_d
# ---------------------------------------------------------------------------


def _old_nu(n, n_h, r):
    """Reference copy of the one-channel root, without the direct-generation term n_d."""
    s = np.asarray(n, dtype=np.float64) / np.asarray(n_h, dtype=np.float64)
    b = r - s
    D = np.sqrt(b * b + 4.0 * (1.0 - r))
    with np.errstate(divide="ignore", invalid="ignore"):
        nu = np.where(b >= 0.0, 2.0 / (b + D), (D - b) / (2.0 * (1.0 - r)))
    return nu, D


@pytest.mark.unit
class TestDirectChannel:
    @settings(max_examples=200, deadline=None)
    @given(_log_s, st.floats(min_value=-8.0, max_value=8.0), _r)
    def test_quadratic_identity(self, log_s, log_sd, r):
        s, s_d = 10.0**log_s, 10.0**log_sd
        nu = rt_density_ratio(1e3, 1e3 / s, r, 1e3 / s_d)
        terms = np.array([(1.0 - r) * nu * nu, (r - s) * nu, -(1.0 + s_d)])
        assert abs(terms.sum()) / np.abs(terms).max() < 1e-14
        assert nu >= 1.0

    def test_default_is_bitwise_one_channel(self):
        n = np.logspace(-8, 10, 2001)
        for r in (0.0, 0.3, 0.9, 0.999):
            nu0, D0 = _old_nu(n, 3e4, r)
            np.testing.assert_array_equal(rt_density_ratio(n, 3e4, r), nu0)
            np.testing.assert_array_equal(rt_density_ratio(n, 3e4, r, np.inf), nu0)
            np.testing.assert_array_equal(rt_density_ratio_derivative(n, 3e4, r), nu0 / (3e4 * D0))
            np.testing.assert_array_equal(qp_inverse_q(n, 2e-6, 3e4, r), nu0 * 2e-6)
            np.testing.assert_array_equal(
                qp_detuning(n, 2e-6, 3e4, r, beta=2.1), 0.5 * 2.1 * (nu0 - 1.0) * 2e-6
            )

    def test_pure_direct_r0_is_sqrt(self):
        n = np.logspace(-6, 10, 400)
        np.testing.assert_allclose(
            rt_density_ratio(n, np.inf, 0.0, 5e3), np.sqrt(1 + n / 5e3), 1e-15
        )

    def test_pure_direct_high_r_is_linear(self):
        r, n_d = 0.9999, 1.0
        s_d = np.logspace(-2, 1, 50)  # 1 + s_d << r²/(4(1 − r)) ≈ 2500
        nu = rt_density_ratio(s_d * n_d, np.inf, r, n_d)
        np.testing.assert_allclose(nu, (1 + s_d) / r, rtol=1e-2)

    @settings(max_examples=60, deadline=None)
    @given(
        st.floats(min_value=-4.0, max_value=6.0),
        st.floats(min_value=1.0, max_value=6.0),
        st.floats(min_value=1.0, max_value=6.0),
        _r,
    )
    def test_derivative_against_high_precision(self, log_n, log_nh, log_nd, r):
        import mpmath as mp

        n, n_h, n_d = 10.0**log_n, 10.0**log_nh, 10.0**log_nd
        with mp.workdps(40):
            R = mp.mpf(r)

            def nu(x):
                s, sd = x / mp.mpf(n_h), x / mp.mpf(n_d)
                return ((s - R) + mp.sqrt((s - R) ** 2 + 4 * (1 - R) * (1 + sd))) / (2 * (1 - R))

            ref = float(mp.diff(nu, mp.mpf(n)))
        assert rt_density_ratio_derivative(n, n_h, r, n_d) == pytest.approx(ref, rel=1e-12)

    @pytest.mark.parametrize("r", [0.0, 0.5, 0.99])
    def test_zero_power_slope(self, r):
        slope = rt_density_ratio_derivative(0.0, 2e3, r, 5e3)
        assert slope == pytest.approx((1 / 2e3 + 1 / 5e3) / (2 - r), rel=1e-14)

    def test_branch_stability_extremes(self):
        s = np.logspace(-8, 8, 161)[:, None]
        s_d = np.logspace(-8, 8, 161)[None, :]
        for r in (0.0, 0.999):
            nu = rt_density_ratio(1e2, 1e2 / s, r, 1e2 / s_d)
            terms = np.stack([(1 - r) * nu * nu, (r - s) * nu, -(1 + s_d) * np.ones_like(nu)])
            rel = np.abs(terms.sum(0)) / np.abs(terms).max(0)
            assert np.all(np.isfinite(nu)) and rel.max() < 1e-13

    def test_pass_through(self):
        n = np.logspace(0, 6, 20)
        nu = rt_density_ratio(n, 3e4, 0.4, 7e3)
        np.testing.assert_array_equal(qp_inverse_q(n, 2e-6, 3e4, 0.4, 7e3), nu * 2e-6)
        np.testing.assert_array_equal(
            qp_detuning(n, 2e-6, 3e4, 0.4, beta=2.0, n_d=7e3), (nu - 1.0) * 2e-6
        )

    @pytest.mark.parametrize("n_d", [0.0, -1.0, np.nan])
    def test_invalid_n_d(self, n_d):
        with pytest.raises(ValueError):
            rt_density_ratio(1.0, 1e3, 0.0, n_d)
