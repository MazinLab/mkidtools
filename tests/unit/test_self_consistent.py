"""Unit tests for the self-consistent power-response solver.

Covers the KI-only (Swenson) and linear limits, energy conservation, closure
accuracy, completeness of the root enumeration against a brute-force scan,
stability (slaved 1-D relaxation and the full field + quasiparticle
Jacobian, including the D4 fast-instability counter-example), bifurcation
thresholds (Swenson a_sat, heating β > √3 at r = 0, lowered threshold at
r > 0, cusp formula), hysteresis, the attenuation degeneracy, and the
energy-peak solve next to the r → 1 runaway of ν.
"""

import platform

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from mkidtools.models import self_consistent as scm
from mkidtools.models.energy import swenson_a_from_ki_scale
from mkidtools.models.nonlinearity import A_SAT
from mkidtools.models.quasiparticle import qp_detuning, qp_inverse_q
from mkidtools.models.s21 import resonance, resonance_from_detuning
from mkidtools.models.self_consistent import (
    PowerResponseModel,
    bifurcation_onset_power,
    enumerate_roots,
    has_folds,
    s21_self_consistent,
    solve_self_consistent,
)
from mkidtools.models.tls import (
    HBAR,
    pc_dbm_from_photon_number,
    tls_inverse_q,
    tls_inverse_q_general,
)

F0 = 5e9
SQ3 = np.sqrt(3.0)


# ---------------------------------------------------------------------------
# helpers (independent of the solver's parametric path)
# ---------------------------------------------------------------------------


def _D(model, P):
    return 2.0 * P / (model.Q_c * HBAR * model.omega**2)


def _F(model, P, x_g, n):
    """F(n̄) = A(n̄) cos²θ(n̄; x_g) from the model's public methods."""
    L = 1.0 / model.Q_c + model.inverse_qi(n)
    x = x_g + model.detuning_shift(n)
    return _D(model, P) / (L * L + 4.0 * x * x)


def _brute_roots(model, P, x_g, n_max, N=1_000_000):
    """Roots of n̄ − F(n̄) by a dense log-n sign scan (interpolated in ln n̄)."""
    n = np.logspace(np.log10(n_max) - 14.0, np.log10(n_max * 1.000001), N)
    G = n - _F(model, P, x_g, n)
    s = np.sign(G)
    k = np.nonzero(s[:-1] != s[1:])[0]
    ln = np.log(n)
    return np.exp(ln[k] - G[k] * (ln[k + 1] - ln[k]) / (G[k + 1] - G[k]))


def _field_qp_eigs(model, P, x_g, n, nu, tau_s):
    """Eigenvalues of the 3×3 Jacobian of (Re a, Im a, ν) at a steady state.

    da/dτ = −(i x(|a|², ν) + L(|a|², ν)/2) a + √D/2 (τ = ω t, |a|² = n̄),
    τ_s dν/dτ = 1 + s_d + s ν − (1 − r)ν² − rν, s = n̄/n_h, s_d = n̄/n_d.  TLS and KI respond
    instantly through L and x.
    """
    F0amp = np.sqrt(_D(model, P)) / 2.0
    L_fix = 1.0 / model.Q_c + model.inv_Q_other

    def parts(nn, v):
        L = L_fix + float(model.tls_inverse_q(nn)) + model.inv_Q_qp0 * v
        x = x_g + nn / model.n_KI + 0.5 * model.beta_qp * model.inv_Q_qp0 * (v - 1.0)
        return L, x

    def rhs(z):
        a = z[0] + 1j * z[1]
        nn = abs(a) ** 2
        L, x = parts(nn, z[2])
        da = -(1j * x + 0.5 * L) * a + F0amp
        s, s_d = nn / model.n_h, nn / model.n_d
        dv = (1.0 + s_d + s * z[2] - (1.0 - model.r) * z[2] ** 2 - model.r * z[2]) / tau_s
        return np.array([da.real, da.imag, dv])

    L, x = parts(n, nu)
    a = F0amp / (1j * x + 0.5 * L)
    z0 = np.array([a.real, a.imag, nu])
    J = np.empty((3, 3))
    for k in range(3):
        h = 1e-6 * max(abs(z0[k]), 1e-3 * abs(a))
        e = np.zeros(3)
        e[k] = h
        J[:, k] = (rhs(z0 + e) - rhs(z0 - e)) / (2.0 * h)
    return np.linalg.eigvals(J), L


def _ki_model(Q_i=1e5, Q_c=5e4, n_KI=1e8):
    return PowerResponseModel(f_r0=F0, Q_c=Q_c, inv_Q_other=1.0 / Q_i, n_KI=n_KI)


def _power_for_a(model, a):
    Q_t = 1.0 / (1.0 / model.Q_c + model.inv_Q_other)
    a1 = swenson_a_from_ki_scale(1e-12, Q_t, model.Q_c, model.f_r0, model.n_KI)
    return 1e-12 * a / a1, Q_t


def _combined_model(**over):
    kw = dict(
        f_r0=F0,
        Q_c=5e4,
        inv_Q_other=5e-6,
        tls_A_eff=5e-6,
        tls_n_sat=30.0,
        tls_beta=0.6,
        inv_Q_qp0=4e-6,
        n_h=3e5,
        r=0.2,
        beta_qp=2.5,
        n_KI=3e7,
    )
    kw.update(over)
    return PowerResponseModel(**kw)


def _cubic_reference(y0, a, forward):
    """Sequential root tracking of 4y³ − 4y₀y² + y − (y₀ + a) with numpy roots.

    Walk in sweep order; take the only real root where there is one, else
    the stable (lowest/highest) root closest to the previous one.
    """
    order = np.argsort(y0) if forward else np.argsort(-y0)
    out = np.empty_like(y0)
    prev = None
    for i in order:
        r = np.roots([4.0, -4.0 * y0[i], 1.0, -(y0[i] + a)])
        r = np.sort(r[np.abs(r.imag) < 1e-7 * (1.0 + np.abs(r.real))].real)
        cand = r if r.size == 1 else r[[0, -1]]
        y = cand[0] if prev is None else cand[np.argmin(np.abs(cand - prev))]
        if prev is None and cand.size > 1:
            y = cand[np.argmax(np.abs(cand))]  # lowest energy at the start
        for _ in range(3):  # polish
            f = 4 * y**3 - 4 * y0[i] * y**2 + y - (y0[i] + a)
            y -= f / (12 * y**2 - 8 * y0[i] * y + 1)
        out[i] = y
        prev = y
    return out


# ---------------------------------------------------------------------------
# model construction and building-block consistency
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestModel:
    def test_crowley_tls_equals_tls_general(self):
        T, kw = 0.05, dict(A_ref=2e-5, n_sat_ref=12.0, T_ref=0.02, p=0.3, beta1=-0.4, beta2=0.7)
        m = PowerResponseModel.from_crowley_tls(F0, 3e4, T_bath=T, **kw)
        n = np.logspace(-3, 8, 200)
        ref = tls_inverse_q_general(F0, T, n, **kw)
        np.testing.assert_allclose(m.tls_inverse_q(n), ref, rtol=1e-14, atol=0)
        np.testing.assert_allclose(m.inverse_qi_components(n)["tls"], ref, rtol=1e-14)

    def test_stm_tls_equals_tls_inverse_q(self):
        T, Ftd, n_c = 0.03, 3e-5, 25.0
        th = np.tanh(6.62607015e-34 * F0 / (2 * 1.380649e-23 * T))
        m = PowerResponseModel(f_r0=F0, Q_c=3e4, tls_A_eff=Ftd * th, tls_n_sat=n_c, tls_beta=1.0)
        n = np.logspace(-2, 7, 100)
        P_int = pc_dbm_from_photon_number(n, F0)
        Pc = pc_dbm_from_photon_number(n_c, F0)
        np.testing.assert_allclose(m.tls_inverse_q(n), tls_inverse_q(F0, T, P_int, Ftd, Pc), 1e-12)

    def test_components_use_building_blocks(self):
        m = _combined_model()
        n = np.logspace(-2, 8, 50)
        c = m.inverse_qi_components(n)
        np.testing.assert_allclose(c["qp"], qp_inverse_q(n, m.inv_Q_qp0, m.n_h, m.r), 1e-15)
        dx = n / m.n_KI + qp_detuning(n, m.inv_Q_qp0, m.n_h, m.r, beta=m.beta_qp)
        np.testing.assert_allclose(m.detuning_shift(n), dx, 1e-15)
        np.testing.assert_allclose(m.inverse_qi(n), c["other"] + c["tls"] + c["qp"], 1e-15)

    def test_solution_fields_match_model_methods(self):
        m = _combined_model()
        P = np.logspace(-14, -10, 5)
        f = F0 * (1 + np.linspace(-6e-5, 3e-5, 301))
        sol = solve_self_consistent(f, m, P)
        n = sol.n_bar
        np.testing.assert_allclose(sol.inv_Qi_qp, qp_inverse_q(n, m.inv_Q_qp0, m.n_h, m.r), 1e-13)
        np.testing.assert_allclose(sol.inv_Qi_tls, m.tls_inverse_q(n), 1e-13)
        np.testing.assert_allclose(sol.delta_x, m.detuning_shift(n), rtol=1e-12, atol=1e-20)
        np.testing.assert_allclose(sol.x, sol.x_g + sol.delta_x, rtol=0, atol=1e-20)
        np.testing.assert_allclose(sol.energy_J, n * HBAR * m.omega, 1e-15)

    @pytest.mark.parametrize(
        "kw",
        [
            dict(Q_c=-1.0),
            dict(inv_Q_other=-1e-6),
            dict(r=1.0),
            dict(n_h=0.0),
            dict(n_KI=-5.0),
            dict(tls_beta=2.5, tls_A_eff=1e-6, tls_n_sat=10.0),
            dict(tls_beta=0.0, tls_A_eff=1e-6, tls_n_sat=10.0),
            dict(f_r0=np.nan),
        ],
    )
    def test_validation(self, kw):
        base = dict(f_r0=F0, Q_c=3e4)
        base.update(kw)
        with pytest.raises(ValueError):
            PowerResponseModel(**base)

    def test_tls_slope_bound(self):
        # beta <= 1: always accepted, however TLS-dominated.
        PowerResponseModel(f_r0=F0, Q_c=1e9, tls_A_eff=1e-3, tls_n_sat=1.0, tls_beta=1.0)
        # beta = 1.8 TLS-dominated: peak equation not unique -> rejected.
        with pytest.raises(ValueError, match="too steep"):
            PowerResponseModel(f_r0=F0, Q_c=1e9, tls_A_eff=1e-3, tls_n_sat=1.0, tls_beta=1.8)
        # beta = 1.8 with weak TLS: accepted, and the bound matches a numerical sup.
        m = PowerResponseModel(
            f_r0=F0, Q_c=2e4, inv_Q_other=2e-5, tls_A_eff=1e-5, tls_n_sat=3.0, tls_beta=1.8
        )
        ln = np.linspace(np.log(1e-4), np.log(1e8), 20001)
        L = 1.0 / m.Q_c + m.inverse_qi(np.exp(ln))
        slope = -2.0 * np.gradient(np.log(L), ln)
        assert m.tls_max_log_slope() == pytest.approx(slope.max(), rel=1e-5)
        assert m.tls_max_log_slope() < 1.0


# ---------------------------------------------------------------------------
# (a) KI-only limit and (b) linear limit
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestLimits:
    @pytest.mark.parametrize("a", [0.1, 0.5, 0.76, 0.8, 1.5, 3.0])
    @pytest.mark.parametrize("forward", [True, False])
    def test_ki_only_matches_cubic_reference(self, a, forward):
        m = _ki_model()
        P, Q_t = _power_for_a(m, a)
        y0 = np.linspace(-8.0, 5.0, 1001)
        f = F0 * (1 + y0 / Q_t)
        sol = solve_self_consistent(f, m, P, forward)
        ref = _cubic_reference(Q_t * sol.x_g, a, forward)
        np.testing.assert_allclose(Q_t * sol.x, ref, rtol=0, atol=1e-10)

    @pytest.mark.parametrize("a", [0.1, 0.5, 0.76, 0.8, 1.5, 3.0])
    @pytest.mark.parametrize("forward", [True, False])
    def test_ki_only_s21_matches_resonance(self, a, forward):
        m = _ki_model()
        P, Q_t = _power_for_a(m, a)
        f = F0 * (1 + np.linspace(-8.0, 5.0, 801) / Q_t)
        s21, _ = s21_self_consistent(f, m, P, forward)
        ref = resonance(f, F0, 1.0 / m.inv_Q_other, m.Q_c, a=a, forward_sweep=forward)
        np.testing.assert_allclose(s21, ref, rtol=0, atol=1e-12)

    def test_linear_limit_equals_resonance(self):
        m = PowerResponseModel(f_r0=F0, Q_c=4e4, x_a=3e-6, inv_Q_other=1e-5)
        f = F0 * (1 + np.linspace(-3e-4, 3e-4, 501))
        s21, sol = s21_self_consistent(f, m, 1e-10)
        ref = resonance(f, F0, 1e5, 4e4, x_a=3e-6)
        np.testing.assert_allclose(s21, ref, rtol=0, atol=1e-13)
        assert not sol.fast_unstable.any()

    def test_low_power_limit(self):
        m = _combined_model(tls_beta=1.0)
        f = F0 * (1 + np.linspace(-1e-4, 1e-4, 101))
        sol = solve_self_consistent(f, m, 1e-32)
        Qi0 = 1.0 / (m.inv_Q_other + m.tls_A_eff + m.inv_Q_qp0)
        np.testing.assert_allclose(sol.Q_i, Qi0, rtol=1e-9)
        np.testing.assert_allclose(sol.x, sol.x_g, rtol=0, atol=1e-20)

    def test_ki_fold_count_threshold(self):
        m = _ki_model()
        f = F0 * (1 + np.linspace(-3e-4, 3e-4, 11))
        for factor, n_expected in [(1 - 1e-4, 0), (1 + 1e-4, 2)]:
            P, _ = _power_for_a(m, A_SAT * factor)
            assert solve_self_consistent(f, m, P).fold_x_g.size == n_expected

    def test_ki_onset_power(self):
        m = _ki_model()
        P_sat, _ = _power_for_a(m, A_SAT)
        P_c = bifurcation_onset_power(m, 0.5 * P_sat, 2.0 * P_sat, rtol=1e-9)
        assert P_c / P_sat == pytest.approx(1.0, abs=1e-7)


# ---------------------------------------------------------------------------
# (c) energy balance, (d) closure and root membership
# ---------------------------------------------------------------------------


@st.composite
def _models(draw):
    kw = dict(
        f_r0=F0,
        Q_c=10 ** draw(st.floats(3.5, 6.0)),
        inv_Q_other=10 ** draw(st.floats(-7.0, -4.0)),
    )
    if draw(st.booleans()):
        kw.update(
            tls_A_eff=10 ** draw(st.floats(-7.0, -4.5)),
            tls_n_sat=10 ** draw(st.floats(-1.0, 4.0)),
            tls_beta=draw(st.floats(0.1, 1.0)),
        )
    if draw(st.booleans()):
        kw.update(
            inv_Q_qp0=10 ** draw(st.floats(-7.0, -4.5)),
            n_h=10 ** draw(st.floats(2.0, 7.0)),
            r=draw(st.sampled_from([0.0, 0.5, 0.9, 0.99, 0.999])),
            beta_qp=draw(st.floats(0.5, 3.5)),
        )
    if draw(st.booleans()):
        kw["n_KI"] = 10 ** draw(st.floats(4.0, 10.0))
    model = PowerResponseModel(**kw)
    P = 10 ** draw(st.floats(-16.0, -9.0))
    # Physical regime: peak pull below 200 linewidths.  Beyond that the
    # closure is conditioned at ~ε δx_pk/(1/Q_t) for any method, because
    # x = x_g + δx is formed from terms far larger than x.
    pk = scm._peak_params(model, np.array([P]))
    assume(abs(pk["dx_pk"][0]) < 200.0 * pk["L_pk"][0])
    return model, P, draw(st.booleans())


def _sweep(model, P, n=201):
    Pk = scm._peak_params(model, np.atleast_1d(P))
    L_pk, dx_pk = Pk["L_pk"][0], Pk["dx_pk"][0]
    L0 = 1.0 / model.Q_c + model.inverse_qi(0.0)
    return F0 * (1 + np.linspace(-dx_pk - 8 * L_pk - 4 * L0, 6 * L0 + 3 * L_pk, n))


@pytest.mark.unit
class TestConservation:
    @settings(max_examples=30, deadline=None)
    @given(_models())
    def test_energy_balance(self, case):
        m, P, forward = case
        f = _sweep(m, P)
        s21, sol = s21_self_consistent(f, m, P, forward)
        s11 = s21 - 1.0
        lhs = m.omega * sol.energy_J / sol.Q_i
        rhs = P * (1.0 - np.abs(s21) ** 2 - np.abs(s11) ** 2)
        np.testing.assert_allclose(lhs, rhs, rtol=1e-10, atol=1e-10 * lhs.max())

    @settings(max_examples=30, deadline=None)
    @given(_models())
    def test_closure_residual(self, case):
        m, P, forward = case
        sol = solve_self_consistent(_sweep(m, P), m, P, forward)
        F = _F(m, P, sol.x_g, sol.n_bar)
        assert np.max(np.abs(F - sol.n_bar) / sol.n_bar) < 1e-12

    @pytest.mark.parametrize("forward", [True, False])
    def test_chosen_root_is_enumerated_and_stable(self, forward):
        m = _combined_model()
        P = np.logspace(-14, -10, 9)
        f = F0 * (1 + np.linspace(-8e-5, 3e-5, 401))
        sol = solve_self_consistent(f, m, P, forward)
        R = enumerate_roots(f, m, P)
        assert sol.n_roots.max() == 3
        np.testing.assert_array_equal(sol.n_roots, R.n_roots)
        rel = np.abs(R.n_bar - sol.n_bar[..., None]) / sol.n_bar[..., None]
        k = np.nanargmin(rel, axis=-1)
        assert np.nanmin(rel, axis=-1).max() < 1e-12
        assert np.take_along_axis(R.stable, k[..., None], -1).all()
        assert not sol.fast_unstable.any()


# ---------------------------------------------------------------------------
# (e) completeness, stability rules
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestRootsAndStability:
    @pytest.mark.parametrize(
        "over, P",
        [({}, 3e-11), ({"r": 0.999, "n_h": 3e4, "beta_qp": 1.2}, 1e-10)],
    )
    def test_completeness_vs_brute_force(self, over, P):
        m = _combined_model(**over)
        f = _sweep(m, P, 61)
        R = enumerate_roots(f, m, P)
        n_max = scm._peak_params(m, np.array([P]))["n_pk"][0]
        assert R.n_roots.max() == 3
        for i in range(0, 61, 4):
            br = _brute_roots(m, P, R.x_g[i], n_max)
            mine = R.n_bar[i, : R.n_roots[i]]
            assert br.size == mine.size
            np.testing.assert_allclose(mine, br, rtol=1e-5)

    def test_slaved_relaxation_rule(self):
        """slow_stable <=> d(n̄ − F)/dn̄ > 0 (stability of dn̄/dt ∝ F − n̄)."""
        m = _combined_model()
        P = 3e-11
        f = _sweep(m, P, 81)
        R = enumerate_roots(f, m, P)
        checked = 0
        for i in range(81):
            for j in range(R.n_roots[i]):
                n = R.n_bar[i, j]
                h = 1e-6 * n
                dG = 1.0 - (_F(m, P, R.x_g[i], n + h) - _F(m, P, R.x_g[i], n - h)) / (2 * h)
                if abs(dG) < 1e-4:
                    continue
                assert R.slow_stable[i, j] == (dG > 0.0)
                checked += 1
        assert checked > 100

    @pytest.mark.parametrize(
        "over, P", [({}, 3e-11), ({"tls_beta": 1.0, "beta_qp": 1.2}, 1e-10), ({"n_KI": 3e6}, 1e-11)]
    )
    def test_stable_flag_vs_full_jacobian(self, over, P):
        """stable <=> all eigenvalues of the (field, ν) Jacobian have Re < 0 (slow qp)."""
        m = _combined_model(**over)
        f = _sweep(m, P, 41)
        R = enumerate_roots(f, m, P)
        L0 = 1.0 / m.Q_c + m.inverse_qi(0.0)
        tau_s = 300.0 * 2.0 / L0
        n_uns = 0
        for i in range(41):
            for j in range(R.n_roots[i]):
                n = R.n_bar[i, j]
                nu = float(m._nu(n))
                ev, L = _field_qp_eigs(m, P, R.x_g[i], n, nu, tau_s)
                growth = ev.real.max() / (0.5 * L)
                if abs(growth) < 1e-6:
                    continue  # marginal (at a fold)
                assert R.stable[i, j] == (growth < 0.0), (i, j, growth)
                n_uns += growth > 0
        assert n_uns > 0

    def test_d4_fast_instability_counterexample(self):
        """D4: single-valued curve whose steady state is unstable (KI + heating)."""
        p = {"q": 0.2773, "beta": 0.3184, "lam": 4.0826, "aK": 4.563, "r": 0.9}
        Q_c, L0, P = 2e4, 1e-4, 1e-12
        q0 = p["q"] * L0
        m0 = PowerResponseModel(f_r0=F0, Q_c=Q_c)
        n_star = _D(m0, P) / L0**2  # U_* in photons (on-resonance energy at Q_t0)
        m = PowerResponseModel(
            f_r0=F0,
            Q_c=Q_c,
            inv_Q_other=L0 - 1.0 / Q_c - q0,
            inv_Q_qp0=q0,
            n_h=n_star / p["lam"],
            r=p["r"],
            beta_qp=p["beta"],
            n_KI=n_star / (p["aK"] * L0),
        )
        y0 = np.linspace(-12.0, 6.0, 2001)
        sol = solve_self_consistent(F0 * (1 + y0 * L0), m, P)
        assert sol.fold_x_g.size == 0 and sol.n_roots.max() == 1
        bad = sol.fast_unstable
        # D4 reports the fast-unstable interval y0 ∈ [−1.8415, −1.7079].
        assert bad.sum() >= 10
        assert y0[bad].min() > -1.85 and y0[bad].max() < -1.70
        R = enumerate_roots(F0 * (1 + y0 * L0), m, P)
        assert R.slow_stable[bad, 0].all() and not R.stable[bad, 0].any()
        tau_s = 30.0 * 2.0 / L0
        i = np.flatnonzero(bad)[bad.sum() // 2]
        ev, _ = _field_qp_eigs(m, P, sol.x_g[i], sol.n_bar[i], sol.nu[i], tau_s)
        # Growth rate in D4's time unit 2Q_t0/ω (D4 finds ≈ 0.1 there).
        assert ev.real.max() * 2.0 / L0 > 0.05
        for k in np.flatnonzero(~bad)[::100]:
            ev, L = _field_qp_eigs(m, P, sol.x_g[k], sol.n_bar[k], sol.nu[k], tau_s)
            assert ev.real.max() < 0.0

    def test_landing_skips_fast_unstable_root(self):
        """Continuation passes over a fast-unstable root in the relaxation direction."""

        def piece(th, x, inc):
            th, x = np.asarray(th, float), np.asarray(x, float)
            return scm._Piece(th, x, inc, float(x.min()), float(x.max()))

        # Five pieces on the θ̃ < 0 side (n̄ = cos²θ̃ increases with θ̃), folds
        # at x = 2 (max), −2 (min), 3 (max), −3 (min).
        pieces = [
            piece([-1.5, -1.2], [-5.0, 2.0], True),
            piece([-1.2, -0.9], [2.0, -2.0], False),
            piece([-0.9, -0.6], [-2.0, 3.0], True),
            piece([-0.6, -0.3], [3.0, -3.0], False),
            piece([-0.3, -0.1], [-3.0, 5.0], True),
        ]
        n_pk = 1.0
        # Forward from piece 0: at the fold x = 2 all other roots lie above
        # n_f, so n̄ grows; the stable roots ahead are on pieces 2 then 4.
        th2 = scm._interp_theta(pieces[2], 2.0)

        def fast_ok(ths):
            return np.array([abs(t - th2) > 1e-12 for t in ths])

        path, jumps = scm._continuation(pieces, -4.0, 4.0, True, n_pk, fast_ok)
        assert path == [0, 4] and jumps == [2.0]
        path, jumps = scm._continuation(
            pieces, -4.0, 4.0, True, n_pk, lambda t: np.ones(len(t), bool)
        )
        assert path == [0, 2, 4] and jumps == [2.0, 3.0]


# ---------------------------------------------------------------------------
# (f) thresholds
# ---------------------------------------------------------------------------


def _heating_model(beta, r=0.0, q=0.9, L0=1e-4, Q_c=1e5, n_h=1e4, n_KI=np.inf):
    q0 = q * L0
    return PowerResponseModel(
        f_r0=F0,
        Q_c=Q_c,
        inv_Q_other=L0 - 1.0 / Q_c - q0,
        inv_Q_qp0=q0,
        n_h=n_h,
        r=r,
        beta_qp=beta,
        n_KI=n_KI,
    )


def _beta_threshold(r, q):
    """D6 exact heating-only criterion: β_c² = min_ν (z² + 2z)."""
    nu = np.logspace(np.log10(1.0001), 8, 200000)
    s = (1 - r) * nu + r - 1 / nu
    z = ((1 - r) + 1 / nu**2) * (1 + q * (nu - 1)) / (q * s)
    zz = z.min()
    return float(np.sqrt(zz**2 + 2 * zz))


def _cusp(k):
    t_c = (4 * k + SQ3 * (k * k + 1)) / (k * k - 3)
    s = 2 * (k * t_c - 1) / (3 * (k * k + 1))
    b_c = s * ((1 + s) ** 2 + (t_c - k * s) ** 2)
    return t_c, s, b_c


@pytest.mark.unit
class TestThresholds:
    def test_heating_below_sqrt3_never_bistable(self):
        m = _heating_model(1.5, r=0.0)
        assert not has_folds(m, np.logspace(-16, -3, 131)).any()

    def test_heating_above_sqrt3_bistable_at_high_drive(self):
        m = _heating_model(2.3, r=0.0)
        folded = has_folds(m, np.logspace(-14, -3, 111))
        assert folded.any() and not folded[0]

    def test_r_lowers_threshold(self):
        # beta = 1.5 < sqrt(3): not bistable at r = 0, bistable at r = 0.9.
        assert not has_folds(_heating_model(1.5, r=0.0), np.logspace(-16, -3, 131)).any()
        assert has_folds(_heating_model(1.5, r=0.9), np.logspace(-16, -3, 131)).any()

    @pytest.mark.parametrize("r, q", [(0.9, 0.9), (0.999, 0.8)])
    def test_threshold_matches_d6_criterion(self, r, q):
        bc = _beta_threshold(r, q)
        P = np.logspace(-14, -5, 181)
        assert not has_folds(_heating_model(0.97 * bc, r=r, q=q), P).any()
        assert has_folds(_heating_model(1.03 * bc, r=r, q=q), P).any()

    @pytest.mark.parametrize("beta, ki", [(2.3, False), (3.0, False), (1.5, True)])
    def test_cusp_formula(self, beta, ki):
        """Linear-in-energy regime (ν ≈ s ≫ 1): onset power and cusp detuning."""
        Q_c, iQo, n_h = 2e4, 3e-5, 1e3
        L_b = 1.0 / Q_c + iQo
        q0 = 1e-4 * L_b
        n_KI = 2 * n_h / q0 if ki else np.inf  # adds 1 to k = 2a/b
        m = PowerResponseModel(
            f_r0=F0, Q_c=Q_c, inv_Q_other=iQo, inv_Q_qp0=q0, n_h=n_h, beta_qp=beta, n_KI=n_KI
        )
        k = beta + (1.0 if ki else 0.0)
        t_c, s, b_c = _cusp(k)
        assert b_c == pytest.approx(8 * (1 + k * k) / (3 * SQ3 * (k - SQ3) ** 3), rel=1e-12)
        P_pred = b_c * L_b**3 * n_h / q0 * Q_c * HBAR * m.omega**2 / 2
        P_c = bifurcation_onset_power(m, 0.5 * P_pred, 2 * P_pred, rtol=1e-9)
        assert P_c / P_pred == pytest.approx(1.0, abs=1e-6)
        sol = solve_self_consistent(F0 * (1 + np.linspace(-1e-3, 1e-3, 5)), m, P_c * (1 + 1e-8))
        x_c = (-t_c / 2 + 0.5 * beta * q0 / L_b) * L_b
        np.testing.assert_allclose(sol.fold_x_g, x_c, rtol=1e-5)

    def test_r_close_to_one_resolved(self):
        m = _heating_model(1.0, r=0.999, q=0.8, n_KI=1e8)
        P = np.logspace(-11, -8, 7)
        assert has_folds(m, P).any()
        for Pi in P:
            f = _sweep(m, Pi, 301)
            sol = solve_self_consistent(f, m, Pi)
            F = _F(m, Pi, sol.x_g, sol.n_bar)
            assert np.max(np.abs(F - sol.n_bar) / sol.n_bar) < 1e-12


# ---------------------------------------------------------------------------
# (g) hysteresis and jumps, (h) attenuation invariance, API behaviour
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestSweeps:
    def test_hysteresis(self):
        m = _combined_model()
        P = 3e-11
        f = _sweep(m, P, 2001)
        fw = solve_self_consistent(f, m, P, True)
        rv = solve_self_consistent(f, m, P, False)
        lo, hi = fw.fold_x_g.min(), fw.fold_x_g.max()
        out = (fw.x_g < lo) | (fw.x_g > hi)
        np.testing.assert_allclose(fw.n_bar[out], rv.n_bar[out], rtol=1e-13)
        assert np.max(np.abs(fw.n_bar[~out] / rv.n_bar[~out] - 1)) > 0.5
        # Jumps sit exactly at folds: forward at the local-max fold, reverse at the min.
        assert fw.jump_x_g.size == 1 and rv.jump_x_g.size == 1
        assert fw.jump_x_g[0] == hi and rv.jump_x_g[0] == lo
        for sol, X in [(fw, hi), (rv, lo)]:
            ratio = np.abs(np.diff(np.log(sol.n_bar)))
            k = np.argmax(ratio)
            assert min(sol.x_g[k], sol.x_g[k + 1]) <= X <= max(sol.x_g[k], sol.x_g[k + 1])

    @pytest.mark.parametrize("forward", [True, False])
    def test_jump_lands_where_relaxation_goes(self, forward):
        """Integrate dn̄/dt = F(n̄) − n̄ from the fold just past it."""
        m = _combined_model()
        P = 3e-11
        f = _sweep(m, P, 2001)
        sol = solve_self_consistent(f, m, P, forward)
        X = sol.jump_x_g[0]
        after = sol.x_g > X if forward else sol.x_g < X
        i = np.flatnonzero(after)[0 if forward else -1]
        before = np.flatnonzero(~after)[-1 if forward else 0]

        def rhs(_t, y):
            n = np.exp(y[0])
            return [_F(m, P, sol.x_g[i], n) / n - 1.0]

        res = solve_ivp(rhs, [0, 200], [np.log(sol.n_bar[before])], rtol=1e-12, atol=1e-12)
        assert np.exp(res.y[0, -1]) == pytest.approx(sol.n_bar[i], rel=1e-6)

    def test_attenuation_invariance(self):
        m = _combined_model()
        P = np.logspace(-14, -10, 5)
        f = _sweep(m, 3e-11, 401)
        c = 10 ** (-7.3 / 10)
        m2 = PowerResponseModel(
            **{
                **m.__dict__,
                "n_h": m.n_h * c,
                "n_KI": m.n_KI * c,
                "tls_n_sat": m.tls_n_sat * c,
            }
        )
        for fwd in (True, False):
            s1, _ = s21_self_consistent(f, m, P, fwd)
            s2, sol2 = s21_self_consistent(f, m2, P * c, fwd)
            np.testing.assert_allclose(s2, s1, rtol=0, atol=1e-12)

    def test_order_independence_and_shapes(self):
        m = _combined_model()
        f = _sweep(m, 3e-11, 301)
        a = solve_self_consistent(f, m, 3e-11, True)
        b = solve_self_consistent(f[::-1], m, 3e-11, True)
        np.testing.assert_allclose(b.n_bar[::-1], a.n_bar, rtol=1e-14)
        assert a.n_bar.shape == (301,) and isinstance(a.fold_x_g, np.ndarray)
        c = solve_self_consistent(f, m, [1e-12, 3e-11], True)
        assert c.n_bar.shape == (2, 301) and len(c.fold_x_g) == 2
        np.testing.assert_allclose(c.n_bar[1], a.n_bar, rtol=1e-14)
        R = enumerate_roots(f, m, 3e-11)
        assert R.n_bar.shape[:1] == (301,) and R.n_roots.shape == (301,)

    def test_invalid_power(self):
        m = _combined_model()
        with pytest.raises(ValueError):
            solve_self_consistent([F0], m, -1.0)
        with pytest.raises(ValueError):
            bifurcation_onset_power(m, 1e-9, 1e-12)


# ---------------------------------------------------------------------------
# Direct (energy-proportional) quasiparticle generation, n_d
# ---------------------------------------------------------------------------

# Reference outputs of the combined KI + heating + TLS case (P = 3e-11 W row), recorded
# from the solver without the direct-generation term n_d; the default n_d = inf must
# reproduce them bit for bit.
_REF_IDX = [0, 50, 120, 150, 170, 180, 190, 200, 210, 230, 260, 300, 400]
_REF = {
    True: (
        [
            "0x1.90a2a25db8b01p-2",
            "0x1.05fe36071698ep-1",
            "0x1.9a78fdc293fffp-1",
            "0x1.01ddf22c8ea7bp+0",
            "0x1.3110c4401da55p+0",
            "0x1.4dade10991287p+0",
            "0x1.6e8414349c674p+0",
            "0x1.9473101f9c25fp+0",
            "0x1.c097873495cf4p+0",
            "0x1.18d62f6b7df25p+1",
            "0x1.a015ccc8eb31bp+1",
            "0x1.9c3f9dfc7a905p+2",
            "0x1.b77eaa070c898p+12",
        ],
        [
            "0x1.ffffff3acde2cp-1",
            "0x1.fffffefe4f3cep-1",
            "0x1.fffffe6cf6b40p-1",
            "0x1.fffffe0622fa4p-1",
            "0x1.fffffdaa0d911p-1",
            "0x1.fffffd72487acp-1",
            "0x1.fffffd3254971p-1",
            "0x1.fffffce88306ap-1",
            "0x1.fffffc92b0201p-1",
            "0x1.fffffbb72d93fp-1",
            "0x1.fffff9abd72b1p-1",
            "0x1.fffff38a7fc54p-1",
            "0x1.ffd005d65edfbp-1",
        ],
        [
            "-0x1.e8aa6a6e77ee0p-14",
            "-0x1.176d1a47d33d6p-13",
            "-0x1.5dc15cf5a6facp-13",
            "-0x1.880b54550a8d4p-13",
            "-0x1.aa6a90eaad301p-13",
            "-0x1.bdf74f49133f0p-13",
            "-0x1.d36501bc7c1fcp-13",
            "-0x1.eafc7c718a54dp-13",
            "-0x1.028b07fee669cp-12",
            "-0x1.214cea40b14b4p-12",
            "-0x1.6023696c87a72p-12",
            "-0x1.efb28a6c1c033p-12",
            "0x1.ffacfd487eea9p-7",
        ],
        "0x1.28aaf8c1b6daap+17",
        "0x1.90fe350875386p+9",
    ),
    False: (
        [
            "0x1.90a2a25db8b01p-2",
            "0x1.12c3304bb28a9p+21",
            "0x1.b7249fe8fb4b4p+20",
            "0x1.87d528c002e76p+20",
            "0x1.684ae9ad23f19p+20",
            "0x1.5885db7db33c8p+20",
            "0x1.48c0ded86b41cp+20",
            "0x1.38fbf8bae41cbp+20",
            "0x1.29372ebdaf44cp+20",
            "0x1.09ae09d5bf313p+20",
            "0x1.b4c3e0c0446d0p+19",
            "0x1.36aeec6440c51p+19",
            "0x1.b77eaa070c898p+12",
        ],
        [
            "0x1.ffffff3acde2cp-1",
            "0x1.8399f635ebadap-1",
            "0x1.a864a24c953edp-1",
            "0x1.b64fd02336368p-1",
            "0x1.bef971421e255p-1",
            "0x1.c31eed6efc30fp-1",
            "0x1.c724df83f807dp-1",
            "0x1.cb0b4b35fd676p-1",
            "0x1.ced2355af325ap-1",
            "0x1.d6019ff7c0c85p-1",
            "0x1.dfdd5bd8f22c4p-1",
            "0x1.eb4eb7f2e78b1p-1",
            "0x1.ffd005d65edfbp-1",
        ],
        [
            "-0x1.e8aa6a6e77ee0p-14",
            "0x1.1abbad52cc2eep-3",
            "0x1.74c173a992076p-3",
            "0x1.7ef9095fd4df6p-3",
            "0x1.7f879ebc60737p-3",
            "0x1.7e29bc2f2426ep-3",
            "0x1.7bc6197469944p-3",
            "0x1.7867f56edb9cdp-3",
            "0x1.74186df4b9cf4p-3",
            "0x1.68bfcdf449d7ap-3",
            "0x1.511b942a77582p-3",
            "0x1.24cfd3f3bce91p-3",
            "0x1.ffacfd487eea9p-7",
        ],
        "0x1.0670b1468aa1fp+29",
        "0x1.7058f5538e0dcp+9",
    ),
}


def _direct_model(beta=2.1, r=0.0, q=0.9, n_d=1e4, n_h=np.inf, **over):
    L0, Q_c = 1e-4, 1e5
    q0 = q * L0
    kw = dict(
        f_r0=F0,
        Q_c=Q_c,
        inv_Q_other=L0 - 1.0 / Q_c - q0,
        inv_Q_qp0=q0,
        n_h=n_h,
        n_d=n_d,
        r=r,
        beta_qp=beta,
    )
    kw.update(over)
    return PowerResponseModel(**kw)


def _beta_c_direct(r, q):
    """D6 criterion with the direct drive s_d(ν) = (1 − r)ν² + rν − 1."""
    nu = np.logspace(np.log10(1.00001), 9, 400000)
    sd = (1 - r) * nu**2 + r * nu - 1
    z = (2 * (1 - r) * nu + r) * (1 + q * (nu - 1)) / (q * sd)
    zz = z.min()
    return float(np.sqrt(zz * zz + 2 * zz))


@pytest.mark.unit
class TestDirectGeneration:
    @pytest.mark.parametrize("forward", [True, False])
    def test_default_reproduces_previous_outputs_bitwise(self, forward):
        m = _combined_model()
        assert np.isinf(m.n_d)
        P = np.array([3e-12, 3e-11])
        s21, sol = s21_self_consistent(f := _sweep(m, 3e-11, 401), m, P, forward)
        assert f.size == 401
        n_ref, re_ref, im_ref, nsum, ssum = _REF[forward]
        conv = np.vectorize(float.fromhex)
        # The references were recorded on Apple silicon (macOS arm64), where the check is
        # bitwise. Other platforms (e.g. x86-64 Linux with OpenBLAS) differ by roundoff
        # (amplified to ~4e-13 near the fold of the backward sweep), so they get a tight
        # relative tolerance instead.
        bitwise = platform.system() == "Darwin" and platform.machine() == "arm64"
        rtol = 0.0 if bitwise else 1e-10
        np.testing.assert_allclose(sol.n_bar[1, _REF_IDX], conv(n_ref), rtol=rtol, atol=0)
        np.testing.assert_allclose(s21[1, _REF_IDX].real, conv(re_ref), rtol=rtol, atol=0)
        np.testing.assert_allclose(s21[1, _REF_IDX].imag, conv(im_ref), rtol=rtol, atol=0)
        assert float(sol.n_bar.sum()) == pytest.approx(float.fromhex(nsum), rel=rtol, abs=0)
        assert float(np.abs(s21).sum()) == pytest.approx(float.fromhex(ssum), rel=rtol, abs=0)

    def test_validation(self):
        for bad in (0.0, -1.0, np.nan):
            with pytest.raises(ValueError):
                _direct_model(n_d=bad)

    def test_pure_direct_nu_is_sqrt(self):
        m = _direct_model(r=0.0, n_d=3e3)
        n = np.logspace(-3, 9, 200)
        np.testing.assert_allclose(m._nu(n), np.sqrt(1 + n / 3e3), rtol=1e-15)
        sol = solve_self_consistent(_sweep(m, 1e-11, 201), m, 1e-11)
        np.testing.assert_allclose(sol.nu, np.sqrt(1 + sol.n_bar / 3e3), rtol=1e-14)

    @pytest.mark.parametrize(
        "n_h, n_d, r", [(np.inf, 3e4, 0.0), (np.inf, 2e3, 0.99), (3e5, 1e5, 0.2), (1e4, 2e3, 0.9)]
    )
    def test_rho_identity(self, n_h, n_d, r):
        """Cancellation-free ρ equals (A − n̄)/(n_pk − n̄) formed directly."""
        m = _combined_model(n_h=n_h, n_d=n_d, r=r)
        P = scm._peak_params(m, np.array([3e-11]))
        t = np.tan(np.linspace(-1.5, 1.5, 301))
        t = t[np.abs(t) > 0.05]
        st_ = scm._evaluate(m, P, t, full=True)
        n = st_["n"]
        A = P["D"][0] / (1.0 / m.Q_c + m.inverse_qi(n)) ** 2
        np.testing.assert_allclose(st_["rho"], (A - n) / (P["n_pk"][0] - n), rtol=1e-11)

    @settings(max_examples=40, deadline=None)
    @given(
        st.floats(-1.0, 7.0),
        st.floats(-16.0, -9.0),
        st.sampled_from([0.0, 0.5, 0.9, 0.99]),
        st.floats(0.5, 3.5),
        st.booleans(),
        st.booleans(),
    )
    def test_closure_and_energy_balance(self, log_nd, log_P, r, beta, with_nh, forward):
        m = _direct_model(
            beta=beta,
            r=r,
            n_d=10**log_nd,
            n_h=3e4 if with_nh else np.inf,
            n_KI=3e8,
            tls_A_eff=5e-6,
            tls_n_sat=20.0,
            tls_beta=0.7,
            inv_Q_other=1e-4 - 1e-5 - 0.9e-4 + 5e-6,
        )
        P = 10**log_P
        pk = scm._peak_params(m, np.array([P]))
        assume(abs(pk["dx_pk"][0]) < 200.0 * pk["L_pk"][0])
        s21, sol = s21_self_consistent(_sweep(m, P), m, P, forward)
        F = _F(m, P, sol.x_g, sol.n_bar)
        assert np.max(np.abs(F - sol.n_bar) / sol.n_bar) < 1e-12
        lhs = m.omega * sol.energy_J / sol.Q_i
        rhs = P * (1.0 - np.abs(s21) ** 2 - np.abs(s21 - 1.0) ** 2)
        np.testing.assert_allclose(lhs, rhs, rtol=1e-10, atol=1e-10 * lhs.max())

    @pytest.mark.parametrize("n_h, r, P", [(np.inf, 0.99, 1e-9), (3e5, 0.2, 3e-11)])
    def test_completeness_vs_brute_force(self, n_h, r, P):
        m = (
            _direct_model(beta=2.1, r=r, n_h=n_h, n_KI=3e7)
            if np.isinf(n_h)
            else (_combined_model(n_d=1e5))
        )
        f = _sweep(m, P, 61)
        R = enumerate_roots(f, m, P)
        n_max = scm._peak_params(m, np.array([P]))["n_pk"][0]
        assert R.n_roots.max() == 3
        for i in range(0, 61, 4):
            br = _brute_roots(m, P, R.x_g[i], n_max)
            mine = R.n_bar[i, : R.n_roots[i]]
            assert br.size == mine.size
            np.testing.assert_allclose(mine, br, rtol=1e-5)

    @pytest.mark.parametrize(
        "over, P", [({"n_d": 1e5}, 3e-11), ({"n_d": 2e4, "n_h": np.inf}, 3e-10)]
    )
    def test_stable_flag_vs_full_jacobian(self, over, P):
        m = _combined_model(**over)
        f = _sweep(m, P, 41)
        R = enumerate_roots(f, m, P)
        L0 = 1.0 / m.Q_c + m.inverse_qi(0.0)
        n_checked = 0
        for i in range(41):
            for j in range(R.n_roots[i]):
                n = R.n_bar[i, j]
                ev, L = _field_qp_eigs(m, P, R.x_g[i], n, float(m._nu(n)), 300.0 * 2.0 / L0)
                growth = ev.real.max() / (0.5 * L)
                if abs(growth) < 1e-6:
                    continue
                assert R.stable[i, j] == (growth < 0.0)
                n_checked += 1
        assert n_checked > 40

    def test_pure_direct_bistability_thresholds(self):
        """Pure direct generation: β_c = 2√2 at r = 0 (ν ∝ √n̄), lowered by r."""
        P = np.logspace(-16, -2, 141)
        assert _beta_c_direct(0.0, 0.9) == pytest.approx(2 * np.sqrt(2), rel=1e-6)
        # beta = 2.1: never bistable at r = 0 or 0.9, bistable at r = 0.99.
        assert not has_folds(_direct_model(2.1, r=0.0), P).any()
        assert not has_folds(_direct_model(2.1, r=0.9), P).any()
        assert has_folds(_direct_model(2.1, r=0.99), P).any()
        for r in (0.0, 0.9, 0.99):
            bc = _beta_c_direct(r, 0.9)
            assert not has_folds(_direct_model(0.97 * bc, r=r), P).any()
            assert has_folds(_direct_model(1.03 * bc, r=r), P).any()

    def test_attenuation_invariance_with_n_d(self):
        m = _combined_model(n_d=1e5)
        P = np.logspace(-13, -10, 4)
        f = _sweep(m, 3e-11, 301)
        c = 10 ** (-4.1 / 10)
        m2 = PowerResponseModel(
            **{
                **m.__dict__,
                "n_h": m.n_h * c,
                "n_d": m.n_d * c,
                "n_KI": m.n_KI * c,
                "tls_n_sat": m.tls_n_sat * c,
            }
        )
        s1, _ = s21_self_consistent(f, m, P)
        s2, _ = s21_self_consistent(f, m2, P * c)
        np.testing.assert_allclose(s2, s1, rtol=0, atol=1e-12)


# ---------------------------------------------------------------------------
# energy-peak solve next to the runaway (regression)
# ---------------------------------------------------------------------------


def _runaway_model():
    """Heating + KI model next to the r → 1 runaway: Q_qp0 = 5e6, 1 − r = 1e-8.

    ν(n̄) runs away at n̄ ≈ n_h, and with 1/Q_qp0 this small the energy peak
    sits against that wall (s_pk ≈ 0.97, ν_pk ≈ 30).
    """
    return PowerResponseModel(
        f_r0=5.0e9,
        Q_c=1.7e4,
        x_a=2e-6,
        inv_Q_other=1.6e-5,
        inv_Q_qp0=2e-7,
        n_h=3000.0,
        r=0.99999999,
        beta_qp=2.3,
        n_KI=2.4e8,
    )


def _refined_root(model, P, x_g):
    """The single root of n̄ − F(n̄), from the brute-force scan refined by brentq."""
    L_floor = 1.0 / model.Q_c + model.inv_Q_other + model.inv_Q_qp0
    br = _brute_roots(model, P, x_g, _D(model, P) / L_floor**2)
    assert br.size == 1

    def G(n):
        return n - float(_F(model, P, x_g, n))

    return brentq(
        G, br[0] * (1 - 1e-4), br[0] * (1 + 1e-4), xtol=1e-12, rtol=4 * np.finfo(float).eps
    )


@pytest.mark.unit
class TestRunawayPeak:
    """Regression: an unsafeguarded secant peak solve fails here.

    Secant steps on ln(n̄ L²/D), flat below the runaway and nearly vertical
    above it, cycle (two short steps, one long) until ``max_iter``, and the
    last iterate leaves n_pk a few per cent low, and n̄ with it.  The package
    solve is safeguarded (Illinois bracketing) and must converge here.
    """

    P_LP = 1.7e-14  # W; s_pk ≈ 0.97, ν_pk ≈ 32 (a plain secant leaves n_pk 2 % low)
    P_HP = 1.8e-14  # W; s_pk ≈ 0.98, ν_pk ≈ 43
    F_TONE = 4.9998e9  # Hz

    def test_peak_closure(self):
        m = _runaway_model()
        P = np.array([self.P_LP, self.P_HP])
        pk = scm._peak_params(m, P)
        L = 1.0 / m.Q_c + m.inverse_qi(pk["n_pk"])
        np.testing.assert_allclose(pk["n_pk"] * L**2, _D(m, P), rtol=1e-13)

    @pytest.mark.parametrize("P", [P_LP, P_HP])
    def test_tone_steady_state_vs_brute_force(self, P):
        m = _runaway_model()
        x_g = (self.F_TONE - m.f_r0) / m.f_r0
        sol = solve_self_consistent(self.F_TONE, m, P)
        assert sol.n_bar[0] == pytest.approx(_refined_root(m, P, x_g), rel=1e-12)

    def test_sweep_vs_brute_force(self):
        """Across the ±40 kHz centering window, both sweep directions."""
        m = _runaway_model()
        f = self.F_TONE + np.linspace(-4e4, 4e4, 81)
        s_up, up = s21_self_consistent(f, m, self.P_LP, True)
        _, down = s21_self_consistent(f, m, self.P_LP, False)
        R = enumerate_roots(f, m, self.P_LP)
        assert R.n_roots.max() == 1
        np.testing.assert_allclose(down.n_bar, up.n_bar, rtol=1e-13)
        np.testing.assert_allclose(R.n_bar[:, 0], up.n_bar, rtol=1e-13)
        for i in range(0, 81, 8):
            assert up.n_bar[i] == pytest.approx(_refined_root(m, self.P_LP, up.x_g[i]), rel=1e-12)
        ref = resonance_from_detuning(up.x, up.Q_i, m.Q_c, x_a=m.x_a)
        np.testing.assert_allclose(s_up, ref, rtol=0, atol=1e-15)

    def test_peak_solve_converges_quickly(self):
        """The safeguarded solve needs tens of evaluations, not > 200."""
        m = _runaway_model()
        D = np.atleast_1d(_D(m, self.P_LP))
        calls = []

        def resid(lv, idx):
            calls.append(lv.size)
            n = np.exp(lv)
            L = 1.0 / m.Q_c + m.inverse_qi(n)
            return np.log(n * L * L / D), np.ones_like(lv)

        lo = np.log(D / (1.0 / m.Q_c + m.inverse_qi(1e5)) ** 2)
        hi = np.log(D / (1.0 / m.Q_c + m.inv_Q_other + m.inv_Q_qp0) ** 2)
        lv = scm._illinois(resid, lo, hi, resid(lo, None)[0], resid(hi, None)[0])
        assert abs(resid(lv, None)[0][0]) < 1e-14
        assert len(calls) < 50

    def test_nonconvergence_raises(self):
        def resid(x, idx):
            return x**3 - 0.3, np.ones_like(x)

        a, b = np.array([0.0]), np.array([1.0])
        with pytest.raises(RuntimeError, match="did not converge"):
            scm._illinois(resid, a, b, resid(a, None)[0], resid(b, None)[0], max_iter=3)
