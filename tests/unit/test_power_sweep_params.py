"""Unit tests for the power-sweep parameter map and guarded lmfit access."""

import math

import lmfit
import numpy as np
import pytest

from mkidtools.data import MultiPowerSweep
from mkidtools.fitting._power_sweep_params import (
    ModelSpec,
    build_parameters,
    checked_add,
    checked_set,
    derived_quantities,
    model_to_values,
    values_to_model,
)
from mkidtools.fitting._varpro import baseline_coordinates, n_linear_real
from mkidtools.fitting.power_sweep_fit import _stat, fit_power_sweep
from mkidtools.fitting.power_sweep_init import detect_jump
from mkidtools.models.quasiparticle import heating_scale_from_slope
from mkidtools.models.self_consistent import PowerResponseModel, s21_self_consistent

F0 = 4.25e9
FULL = ModelSpec("full", ki=True, heating=True, tls=True, fit_r=True, fit_beta=True)


def _values_full():
    return {
        "df_r0_ppm": 0.3,
        "log10_Qc": math.log10(3.6e4),
        "asym": 0.41,
        "log10_Qfloor": math.log10(2e5),
        "phi1": -1200.0,
        "log10_Atls": math.log10(4e-6),
        "log10_nsat": math.log10(20.0),
        "tls_beta": 0.8,
        "f_qp": 0.4,
        "log10_Kh": -10.0,
        "log10_one_minus_r": -1.5,
        "beta_qp": 2.07,
        "log10_nKI": math.log10(1.6e9),
    }


# ---------------------------------------------------------------------------
# Guarded add / set
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_lmfit_clips_silently_but_checked_add_raises():
    p = lmfit.Parameters()
    p.add("a", value=5.0, min=0.0, max=1.0)
    assert p["a"].value == 1.0  # the lmfit behaviour being guarded against
    q = lmfit.Parameters()
    with pytest.raises(ValueError, match="outside"):
        checked_add(q, "a", 5.0, min=0.0, max=1.0)
    with pytest.raises(ValueError, match="finite"):
        checked_add(q, "b", np.nan)
    with pytest.raises(ValueError, match="min"):
        checked_add(q, "c", 0.5, min=1.0, max=0.0)
    par = checked_add(q, "d", 0.25, min=0.0, max=1.0, vary=False)
    assert par.value == 0.25 and not par.vary


@pytest.mark.unit
def test_checked_set_raises_instead_of_clipping():
    q = lmfit.Parameters()
    checked_add(q, "a", 0.5, min=0.0, max=1.0)
    with pytest.raises(ValueError, match="outside"):
        checked_set(q["a"], 2.0)
    # Tightening the bounds past the current value would clip it too.
    with pytest.raises(ValueError, match="outside"):
        checked_set(q["a"], min=0.6)
    assert q["a"].value == 0.5 and q["a"].min == 0.0
    checked_set(q["a"], 0.9, vary=False, max=0.95)
    assert q["a"].value == 0.9 and q["a"].max == 0.95 and not q["a"].vary


# ---------------------------------------------------------------------------
# Specs and the parameter map
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_spec_validation_and_names():
    with pytest.raises(ValueError, match="heating"):
        ModelSpec("bad", fit_r=True)
    with pytest.raises(ValueError, match="tls"):
        ModelSpec("bad", tls=False, fit_tls_beta=True)
    names = ModelSpec("tls+ki", ki=True).parameter_names()
    assert names[:5] == ["df_r0_ppm", "log10_Qc", "asym", "log10_Qfloor", "phi1"]
    assert "log10_nKI" in names and "f_qp" not in names and "log10_Atls" in names
    assert set(FULL.parameter_names()) == set(_values_full())


@pytest.mark.unit
@pytest.mark.parametrize(
    "spec",
    [
        FULL,
        ModelSpec("tls+heating", heating=True),
        ModelSpec("ki", ki=True, tls=False),
        ModelSpec("tls", tls=True),
    ],
)
def test_parameter_map_round_trip(spec):
    v = {k: val for k, val in _values_full().items() if k in spec.parameter_names()}
    model = values_to_model(v, spec, F0)
    back = model_to_values(model, spec, F0, phi1=v["phi1"])
    assert set(back) == set(v)
    for k in v:
        # f_r0 is stored in Hz: its ulp (~5e-7 Hz) is ~1e-10 ppm.
        atol = 1e-9 if k == "df_r0_ppm" else 1e-12
        assert back[k] == pytest.approx(v[k], rel=1e-12, abs=atol), k
    # And model -> values -> model.
    model2 = values_to_model(back, spec, F0)
    for fld in ("f_r0", "Q_c", "x_a", "inv_Q_other", "tls_A_eff", "tls_n_sat", "inv_Q_qp0"):
        assert getattr(model2, fld) == pytest.approx(getattr(model, fld), rel=1e-12)
    assert model2.n_h == pytest.approx(model.n_h, rel=1e-12) or model.n_h == np.inf


@pytest.mark.unit
def test_derived_heating_quantities():
    v = _values_full()
    q = derived_quantities(v, FULL, F0)
    r = 1.0 - 10.0**-1.5
    assert q["r"] == pytest.approx(r, rel=1e-14)
    assert q["inv_Q_qp0"] == pytest.approx(0.4 / 2e5)
    assert q["inv_Q_other"] == pytest.approx(0.6 / 2e5)
    assert q["n_h"] == pytest.approx(heating_scale_from_slope(1e-10, 0.4 / 2e5, r), rel=1e-12)
    assert q["x_a"] == pytest.approx(0.41 / (2 * 3.6e4))
    assert q["f_r0"] == pytest.approx(F0 * (1 + 0.3e-6))
    assert q["Q_i0"] == pytest.approx(1.0 / (1 / 2e5 + 4e-6))
    # r = 0 exactly at log10(1 - r) = 0.
    v["log10_one_minus_r"] = 0.0
    assert derived_quantities(v, FULL, F0)["r"] == 0.0


@pytest.mark.unit
def test_build_parameters_vary_flags_and_defaults():
    spec = ModelSpec("tls+ki+heating", ki=True, heating=True)
    v = _values_full()
    p = build_parameters(spec, v, df_bounds_ppm=(-50, 50), beta_qp_default=2.06)
    assert not p["log10_one_minus_r"].vary and p["log10_one_minus_r"].value == 0.0
    assert not p["beta_qp"].vary and p["beta_qp"].value == 2.06
    assert not p["tls_beta"].vary and p["tls_beta"].value == 1.0
    assert all(p[n].vary for n in ("f_qp", "log10_Kh", "log10_nKI", "phi1"))
    assert (p["df_r0_ppm"].min, p["df_r0_ppm"].max) == (-50, 50)
    p2 = build_parameters(FULL, v, beta_qp_default=2.06, fixed={"f_qp": 0.3})
    assert p2["f_qp"].value == 0.3 and not p2["f_qp"].vary
    assert p2["log10_one_minus_r"].vary and p2["beta_qp"].value == v["beta_qp"]
    with pytest.raises(ValueError, match="outside"):
        build_parameters(spec, dict(v, f_qp=1.5), beta_qp_default=2.06)
    with pytest.raises(ValueError, match="no starting value"):
        build_parameters(spec, {k: x for k, x in v.items() if k != "log10_Kh"}, beta_qp_default=2)
    with pytest.raises(ValueError, match="not in spec"):
        build_parameters(ModelSpec("tls"), v, fixed={"log10_nKI": 9.0})
    with pytest.raises(ValueError, match="beta_qp_default"):
        build_parameters(spec, v)


# ---------------------------------------------------------------------------
# Degrees of freedom
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_stat_conventions():
    redchi, aic, bic = _stat(200.0, 100, 10)
    assert redchi == pytest.approx(200.0 / 90)
    assert aic == pytest.approx(100 * math.log(2.0) + 20)
    assert bic == pytest.approx(100 * math.log(2.0) + 10 * math.log(100))


@pytest.mark.unit
@pytest.mark.parametrize("baseline", ["linear", "scale_only"])
def test_dof_counts_projected_coefficients(baseline):
    """k = free nonlinear parameters + real projected baseline coefficients."""
    rng = np.random.default_rng(0)
    m = PowerResponseModel(f_r0=F0, Q_c=3e4, x_a=2e-6, inv_Q_other=1e-5, n_KI=1e9)
    f = np.linspace(F0 - 4e5, F0 + 4e5, 121)
    atten = 60.0
    P_vna = np.array([-60.0, -47.0])
    P = 10.0 ** ((P_vna - atten - 30.0) / 10.0)  # device power [W]
    R, _ = s21_self_consistent(f, m, P)
    x_m, x_hat, _, _ = baseline_coordinates(f)
    c1 = 0.02 if baseline == "linear" else 0.0
    data = {}
    for i, p_dbm in enumerate(P_vna):
        z = (1.3 + c1 * x_hat) * np.exp(1j * (0.3 - 1000.0 * x_m)) * R[i]
        data[p_dbm] = z + 1e-3 * (rng.normal(size=f.size) + 1j * rng.normal(size=f.size))
    ms = MultiPowerSweep(freqs=f, s21_by_power=data, temperature=0.015, input_attenuation_dB=atten)
    spec = ModelSpec("ki", ki=True, tls=False)
    r = fit_power_sweep(ms, spec, baseline=baseline)
    # phi1 is free only for the scale-only baseline (fit_phi1 default).
    assert r.nvarys == (5 if baseline == "linear" else 6)
    assert r.params["phi1"].vary == (baseline == "scale_only")
    assert r.n_linear == n_linear_real(2, baseline) == (8 if baseline == "linear" else 4)
    assert r.n_params == r.nvarys + r.n_linear
    assert r.ndata == 2 * 2 * f.size
    assert r.redchi == pytest.approx(r.chisqr / (r.ndata - r.n_params))
    # lmfit's own count ignores the projected coefficients.
    assert r.lmfit_result.nfree == r.ndata - r.nvarys


@pytest.mark.unit
def test_detect_jump():
    rng = np.random.default_rng(1)
    noise = rng.normal(size=400) + 1j * rng.normal(size=400)
    z = np.exp(1j * np.linspace(0, 1, 400)) + 0.01 * noise
    assert detect_jump(z) == (False, -1)
    z2 = z.copy()
    z2[250:] += 0.5
    assert detect_jump(z2) == (True, 249)
    # An underestimated sigma must not turn noise into jumps.
    assert not detect_jump(z, sigma=1e-4)[0]


# ---------------------------------------------------------------------------
# Direct generation channel
# ---------------------------------------------------------------------------

DIRECT = ModelSpec("tls+ki+direct", ki=True, direct=True)
BOTH = ModelSpec("tls+ki+heating+direct", ki=True, heating=True, direct=True)


@pytest.mark.unit
def test_direct_spec_names_and_vary():
    assert "f_direct" not in ModelSpec("tls+ki+heating", ki=True, heating=True).parameter_names()
    for spec in (DIRECT, BOTH):
        names = spec.parameter_names()
        assert spec.qp and "f_direct" in names and "log10_Kh" in names and "f_qp" in names
    assert not DIRECT.default_vary("f_direct") and BOTH.default_vary("f_direct")
    ModelSpec("d", direct=True, fit_r=True)  # r is allowed with the direct channel alone
    v = dict(_values_full(), f_direct=0.3)
    p = build_parameters(DIRECT, v, beta_qp_default=2.06)
    assert p["f_direct"].value == 1.0 and not p["f_direct"].vary
    p = build_parameters(BOTH, v, beta_qp_default=2.06)
    assert p["f_direct"].value == 0.3 and p["f_direct"].vary
    assert (p["f_direct"].min, p["f_direct"].max) == (0.0, 1.0)


@pytest.mark.unit
@pytest.mark.parametrize("f_direct", [0.0, 0.3, 1.0])
def test_direct_split_keeps_total_slope(f_direct):
    """K_h is the total small-signal slope; f_direct splits it between channels."""
    from mkidtools.models.quasiparticle import rt_density_ratio_derivative

    v = dict(_values_full(), f_direct=f_direct)
    q = derived_quantities(v, BOTH, F0)
    r = q["r"]
    assert 1.0 / q["n_h"] == pytest.approx((1 - f_direct) * (2 - r) * q["K_h"] * q["Q_qp0"])
    assert 1.0 / q["n_d"] == pytest.approx(f_direct * (2 - r) * q["K_h"] * q["Q_qp0"])
    model = values_to_model(v, BOTH, F0)
    slope = q["inv_Q_qp0"] * rt_density_ratio_derivative(0.0, model.n_h, model.r, model.n_d)
    assert slope == pytest.approx(q["K_h"], rel=1e-12)
    assert np.isinf(model.n_h) == (f_direct == 1.0)
    assert np.isinf(model.n_d) == (f_direct == 0.0)


@pytest.mark.unit
@pytest.mark.parametrize("spec", [DIRECT, BOTH])
def test_direct_round_trip(spec):
    v = {k: x for k, x in dict(_values_full(), f_direct=0.3).items() if k in spec.parameter_names()}
    if not spec.heating:
        v["f_direct"] = 1.0
    model = values_to_model(v, spec, F0)
    back = model_to_values(model, spec, F0, phi1=v["phi1"])
    assert set(back) == set(v)
    for k in v:
        atol = 1e-9 if k == "df_r0_ppm" else 1e-12
        assert back[k] == pytest.approx(v[k], rel=1e-12, abs=atol), k


@pytest.mark.unit
def test_nesting_f_direct_zero_is_heating_only():
    """f_direct = 0 reproduces the qp-absorption model and 1 the direct-only one."""
    f = np.linspace(F0 - 3e5, F0 + 3e5, 101)
    P = np.array([1e-16, 3e-14])
    heat = ModelSpec("tls+ki+heating", ki=True, heating=True)
    v = _values_full()
    s_heat, _ = s21_self_consistent(f, values_to_model(v, heat, F0), P)
    s_both, _ = s21_self_consistent(f, values_to_model(dict(v, f_direct=0.0), BOTH, F0), P)
    np.testing.assert_allclose(s_both, s_heat, rtol=0, atol=1e-13)
    s_dir, _ = s21_self_consistent(f, values_to_model(v, DIRECT, F0), P)
    s_both1, _ = s21_self_consistent(f, values_to_model(dict(v, f_direct=1.0), BOTH, F0), P)
    np.testing.assert_allclose(s_both1, s_dir, rtol=0, atol=1e-13)


# ---------------------------------------------------------------------------
# Ladder selection, r bound
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_select_best_ignores_covariance_failure_but_warns():
    from types import SimpleNamespace

    from mkidtools.fitting.power_sweep_fit import _select_best

    res = {
        "a": SimpleNamespace(bic=100.0, converged=True, covariance_ok=True),
        "b": SimpleNamespace(bic=-1e5, converged=True, covariance_ok=False),
        "c": SimpleNamespace(bic=-2e5, converged=False, covariance_ok=True),
    }
    with pytest.warns(UserWarning, match="singular covariance"):
        assert _select_best(res, ["a", "b", "c"]) == "b"  # c did not converge
    res["b"].covariance_ok = True
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _select_best(res, ["a", "b", "c"]) == "b"
    # No converged fit at all: fall back to every fit.
    none = {
        k: SimpleNamespace(bic=v.bic, converged=False, covariance_ok=True) for k, v in res.items()
    }
    assert _select_best(none, ["a", "b", "c"]) == "c"


@pytest.mark.unit
def test_r_bound_reaches_one_minus_r_1e_minus_8():
    """Default log10(1 - r) >= -8, and the solver is robust there."""
    from mkidtools.fitting._power_sweep_params import DEFAULT_BOUNDS
    from mkidtools.fitting.power_sweep_fit import _Problem
    from mkidtools.models.quasiparticle import rt_density_ratio

    assert DEFAULT_BOUNDS["log10_one_minus_r"] == (-8.0, 0.0)
    spec = ModelSpec("h+r", ki=True, heating=True, fit_r=True)
    v = dict(_values_full(), log10_one_minus_r=-8.0)
    p = build_parameters(spec, v, beta_qp_default=2.07)
    assert p["log10_one_minus_r"].value == -8.0 and p["log10_one_minus_r"].vary
    model = values_to_model(v, spec, F0)
    assert 1.0 - model.r == pytest.approx(1e-8, rel=1e-7)
    f = np.linspace(F0 - 4e5, F0 + 4e5, 201)
    # Up to drives far past the linear-loss runaway (s -> 1, nu ~ 1e4).
    P = np.logspace(-18, -7, 6)
    for forward in (True, False):
        R, sol = s21_self_consistent(f, model, P, forward)
        assert np.all(np.isfinite(R)) and np.all(np.isfinite(sol.nu))
        np.testing.assert_allclose(
            sol.nu, rt_density_ratio(sol.n_bar, model.n_h, model.r), rtol=1e-12
        )
    assert sol.nu.max() > 1e3
    # The projected residual and its Jacobian are finite there.
    x_m, x_hat, _, _ = baseline_coordinates(f)
    Z = 1.2 * np.exp(1j * (0.4 - 900.0 * x_m)) * R[:3]
    prob = _Problem(
        f,
        Z,
        P[:3],
        np.full(3, 1e-3),
        spec,
        F0,
        forward_sweep=True,
        baseline="linear",
        taper=True,
        n_grid=2049,
        fd_rel_step=1e-6,
    )
    J = prob.lmfit_jacobian(p)
    assert np.all(np.isfinite(J)) and prob.n_fail == 0
    col = list(n for n, q in p.items() if q.vary).index("log10_one_minus_r")
    assert np.any(J[:, col] != 0.0)
