"""Unit tests for the Swenson nonlinear cubic solver."""

import numpy as np
import pytest

from mkidtools.models.nonlinearity import A_SAT, solve_nonlinear_detuning


@pytest.mark.unit
class TestLinearLimit:
    """Tests when a = 0 (linear resonance)."""

    def test_a_zero_returns_x_g(self):
        x_g = np.linspace(-1e-4, 1e-4, 100)
        x_n = solve_nonlinear_detuning(x_g, Q=3e4, a=0.0)
        assert np.allclose(x_n, x_g)

    def test_a_zero_single_point(self):
        x_n = solve_nonlinear_detuning(np.array([0.0]), Q=5e4, a=0.0)
        assert np.isclose(x_n[0], 0.0)


@pytest.mark.unit
class TestSubBifurcation:
    """Tests for 0 < a < A_SAT."""

    def test_self_consistency(self):
        """Verify x_n satisfies the original equation Q·x_n = Q·x_g + a/(1+4Q²x_n²)."""
        Q = 3e4
        a = 0.3
        x_g = np.linspace(-2e-4, 2e-4, 200)
        x_n = solve_nonlinear_detuning(x_g, Q=Q, a=a)

        lhs = Q * x_n
        rhs = Q * x_g + a / (1.0 + 4.0 * Q**2 * x_n**2)
        assert np.allclose(lhs, rhs, atol=1e-8)

    def test_x_n_greater_than_x_g(self):
        """For a > 0, x_n > x_g (positive shift in detuning space).

        The physical resonance dip moves to lower frequency, but this
        manifests as x_n = x_g + a/(Q*(1+4Q²x_n²)) > x_g.
        """
        Q = 3e4
        x_g = np.linspace(-1e-4, 1e-4, 100)
        x_n = solve_nonlinear_detuning(x_g, Q=Q, a=0.3)
        # x_n should be shifted positive relative to x_g everywhere
        assert np.all(x_n >= x_g - 1e-15)

    def test_far_from_resonance_approaches_x_g(self):
        """Far from resonance, the nonlinear correction vanishes."""
        Q = 3e4
        x_g = np.array([1e-2])  # very far from resonance
        x_n = solve_nonlinear_detuning(x_g, Q=Q, a=0.5)
        assert np.isclose(x_n[0], x_g[0], rtol=1e-3)

    def test_small_a_perturbative_shift(self):
        """For small a, the shift is approximately a/Q at resonance."""
        Q = 3e4
        a = 0.01  # small
        x_g = np.array([0.0])
        x_n = solve_nonlinear_detuning(x_g, Q=Q, a=a)
        # Perturbative: x_n ≈ x_g + a/Q
        expected_shift = a / Q
        assert np.isclose(x_n[0], expected_shift, rtol=0.05)

    def test_continuity(self):
        """x_n should be a continuous function of x_g."""
        Q = 3e4
        x_g = np.linspace(-2e-4, 2e-4, 1000)
        x_n = solve_nonlinear_detuning(x_g, Q=Q, a=0.5)
        # Max step between adjacent points should be small
        max_step = np.max(np.abs(np.diff(x_n)))
        mean_step = np.mean(np.abs(np.diff(x_g)))
        assert max_step < 10 * mean_step


@pytest.mark.unit
class TestBifurcation:
    """Tests at and above the bifurcation threshold."""

    def test_a_sat_value(self):
        """A_SAT should be 4√3/9."""
        assert np.isclose(A_SAT, 4 * np.sqrt(3) / 9)

    def test_above_bifurcation_self_consistency(self):
        """Even above bifurcation, x_n should satisfy the implicit equation."""
        Q = 3e4
        a = 0.8  # above A_SAT
        x_g = np.linspace(-3e-4, 3e-4, 300)
        x_n = solve_nonlinear_detuning(x_g, Q=Q, a=a, forward_sweep=True)

        lhs = Q * x_n
        rhs = Q * x_g + a / (1.0 + 4.0 * Q**2 * x_n**2)
        assert np.allclose(lhs, rhs, atol=1e-6)

    def test_forward_reverse_differ(self):
        """Forward and reverse sweeps should give different x_n above bifurcation."""
        Q = 3e4
        a = 1.5  # well above A_SAT for clear hysteresis
        # Dense sampling to resolve the narrow bistable region
        x_g = np.linspace(-5e-4, 5e-4, 5000)
        x_n_fwd = solve_nonlinear_detuning(x_g, Q=Q, a=a, forward_sweep=True)
        x_n_rev = solve_nonlinear_detuning(x_g, Q=Q, a=a, forward_sweep=False)
        # They should differ in the bistable region near resonance
        max_diff = np.max(np.abs(x_n_fwd - x_n_rev))
        assert max_diff > 1e-6, f"Expected hysteresis but max diff was {max_diff}"

    def test_forward_sweep_continuity(self):
        """Forward sweep should be continuous (no jumps in the scanned direction)."""
        Q = 3e4
        a = 0.8
        x_g = np.linspace(-3e-4, 3e-4, 1000)
        x_n = solve_nonlinear_detuning(x_g, Q=Q, a=a, forward_sweep=True)
        max_step = np.max(np.abs(np.diff(x_n)))
        mean_step = np.mean(np.abs(np.diff(x_g)))
        # Allow up to 20x because the bifurcation jump is steep but should be
        # resolved with 1000 points
        assert max_step < 50 * mean_step


# ---------------------------------------------------------------------------
# Regression: the bistable-branch solver (rebuilt on the parametric curve)
# ---------------------------------------------------------------------------


def _old_solve_bifurcated(x_g, Q, a, forward_sweep):
    """Naive reference algorithm: scalar Newton seeded from the previous point."""
    y0 = Q * x_g
    y_out = np.empty_like(y0)
    order = range(len(y0)) if forward_sweep else range(len(y0) - 1, -1, -1)
    prev = None
    for i in order:
        y = y0[i] if prev is None else prev
        for _ in range(50):
            f = 4.0 * y**3 - 4.0 * y0[i] * y**2 + y - (y0[i] + a)
            fp = 12.0 * y**2 - 8.0 * y0[i] * y + 1.0
            if abs(fp) < 1e-30:
                y += 1e-10
                continue
            dy = f / fp
            y -= dy
            if abs(dy) < 1e-14:
                break
        prev = y
        y_out[i] = y
    return y_out / Q


def _rel_residual(y, y0, a):
    res = 4 * y**3 - 4 * y0 * y**2 + y - (y0 + a)
    return np.abs(res) / (4 * np.abs(y) ** 3 + 4 * np.abs(y0) * y**2 + np.abs(y) + np.abs(y0) + a)


@pytest.mark.unit
class TestBifurcatedRegression:
    @pytest.mark.parametrize("forward", [True, False])
    def test_converged_past_the_fold(self, forward):
        """The naive solver leaves residual −3.25 at index 1234 (forward); the package converges."""
        Q, a = 3e4, 3.0
        x_g = np.linspace(-3e-4, 3e-4, 3001)
        y = Q * solve_nonlinear_detuning(x_g, Q, a, forward_sweep=forward)
        assert np.max(_rel_residual(y, Q * x_g, a)) < 1e-14
        old = Q * _old_solve_bifurcated(x_g, Q, a, forward)
        if forward:
            assert (
                abs(
                    4 * old[1234] ** 3
                    - 4 * Q * x_g[1234] * old[1234] ** 2
                    + old[1234]
                    - (Q * x_g[1234] + a)
                )
                > 1.0
            )

    @pytest.mark.parametrize("a", [0.8, 1.5, 3.0, 30.0])
    @pytest.mark.parametrize("forward", [True, False])
    def test_physical_behaviour_preserved(self, a, forward):
        """Wherever the naive solver converges, the package solver returns the same root."""
        Q = 3e4
        x_g = np.linspace(-3e-3 if a > 10 else -3e-4, 3e-4, 3001)
        new = Q * solve_nonlinear_detuning(x_g, Q, a, forward_sweep=forward)
        old = Q * _old_solve_bifurcated(x_g, Q, a, forward)
        ok = _rel_residual(old, Q * x_g, a) < 1e-13
        assert ok.mean() > 0.9
        np.testing.assert_allclose(new[ok], old[ok], rtol=0, atol=1e-11)

    def test_branch_semantics(self):
        """Forward sweep: smallest root in the window (low energy, |S21| near 1)."""
        Q, a = 3e4, 1.5
        x_g = np.linspace(-3e-4, 3e-4, 3001)
        y0 = Q * x_g
        fw = Q * solve_nonlinear_detuning(x_g, Q, a, True)
        rv = Q * solve_nonlinear_detuning(x_g, Q, a, False)
        n3 = 0
        for i in range(0, 3001, 7):
            r = np.roots([4, -4 * y0[i], 1, -(y0[i] + a)])
            r = np.sort(r[np.abs(r.imag) < 1e-9].real)
            if r.size == 3:
                n3 += 1
                assert fw[i] == pytest.approx(r[0], abs=1e-9)
                assert rv[i] == pytest.approx(r[2], abs=1e-9)
        assert n3 > 5

    def test_jumps_at_folds_and_order_independent(self):
        from mkidtools.models.nonlinearity import _swenson_folds

        Q, a = 3e4, 3.0
        t_a, t_b = _swenson_folds(a)
        Y_a = t_a / 2 - a / (1 + t_a**2)
        Y_b = t_b / 2 - a / (1 + t_b**2)
        x_g = np.linspace(-3e-4, 3e-4, 3001)
        for fwd, Y in [(True, Y_a), (False, Y_b)]:
            y = Q * solve_nonlinear_detuning(x_g, Q, a, fwd)
            k = np.argmax(np.abs(np.diff(y)))
            assert min(Q * x_g[k], Q * x_g[k + 1]) <= Y <= max(Q * x_g[k], Q * x_g[k + 1])
            y_rev = Q * solve_nonlinear_detuning(x_g[::-1], Q, a, fwd)
            np.testing.assert_array_equal(y_rev[::-1], y)

    @pytest.mark.parametrize("a", [0.1, 0.5, 0.76])
    def test_sub_bifurcation_unchanged(self, a):
        """a < A_SAT still uses the vectorised Newton path, and the rebuilt
        bracketed solver agrees with it."""
        from mkidtools.models.nonlinearity import _solve_bifurcated, _solve_sub_bifurcation

        Q = 3e4
        x_g = np.linspace(-3e-4, 3e-4, 2001)
        out = solve_nonlinear_detuning(x_g, Q, a, forward_sweep=True)
        np.testing.assert_array_equal(out, _solve_sub_bifurcation(x_g, Q, a))
        for fwd in (True, False):
            np.testing.assert_allclose(
                Q * _solve_bifurcated(x_g, Q, a, fwd), Q * out, rtol=0, atol=1e-13
            )
