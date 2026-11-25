"""Integration tests: joint power-sweep fits on synthetic S21.

Synthetic data use the self-consistent model itself with random per-power
complex baselines (c0 + c1 x̂), a shared cable delay and 1e-3 relative
noise; every fit starts from the automatic initialisation, not the truth.
"""

import dataclasses

import numpy as np
import pytest

from mkidtools.data import MultiPowerSweep
from mkidtools.fitting.power_sweep_fit import (
    ModelSpec,
    fit_power_sweep,
    fit_power_sweep_ladder,
    fit_s21_self_consistent,
    profile_parameter,
)
from mkidtools.models.energy import swenson_a_from_ki_scale
from mkidtools.models.gap import BCS_RATIO, K_B
from mkidtools.models.mb_response import qp_response_ratio
from mkidtools.models.self_consistent import PowerResponseModel, s21_self_consistent
from mkidtools.models.tls import watts_to_dbm

F0 = 4.25e9
T_BATH = 0.015
T_C = 0.35
BETA = qp_response_ratio(T_BATH, BCS_RATIO * K_B * T_C, F0)
ATTEN = 65.0

KI_SPEC = ModelSpec("ki", ki=True, tls=False)
FULL_SPEC = ModelSpec("tls+ki+heating", ki=True, heating=True, tls=True)
BASE = dict(f_r0=F0, Q_c=3.6e4, x_a=5.7e-6)


def make_sweep(
    model, P_dev_W, *, n_f=301, span=8e5, noise=1e-3, seed=0, phi1=-1200.0, forward=True
):
    """Synthetic MultiPowerSweep from the self-consistent model.

    Per-power baseline (c0 + c1 x̂) e^{iφ₁x_m}: random complex c0, a real
    gain slope c1/c0 ~ N(0, 0.05) with a small imaginary part N(0, 0.003)
    (a shared cable delay leaves little per-power phase slope).
    """
    rng = np.random.default_rng(seed)
    f = np.linspace(F0 - span / 2, F0 + span / 2, n_f)
    R, sol = s21_self_consistent(f, model, P_dev_W, forward)
    f_m = 0.5 * (f[0] + f[-1])
    x_m = (f - f_m) / f_m
    x_hat = x_m / np.abs(x_m).max()
    phase = np.exp(1j * phi1 * x_m)
    data = {}
    for i, P in enumerate(np.round(watts_to_dbm(P_dev_W) + ATTEN, 9)):
        amp = rng.uniform(0.5, 2.0)
        c0 = amp * np.exp(1j * rng.uniform(-np.pi, np.pi))
        c1 = c0 * (rng.normal(0, 0.05) + 1j * rng.normal(0, 0.003))
        z = (c0 + c1 * x_hat) * phase * R[i]
        data[float(P)] = z + noise * amp * (rng.normal(size=n_f) + 1j * rng.normal(size=n_f))
    sweep = MultiPowerSweep(
        freqs=f, s21_by_power=data, temperature=T_BATH, input_attenuation_dB=ATTEN
    )
    return sweep, sol


def ki_model():
    return PowerResponseModel(**BASE, inv_Q_other=1.0 / 1.5e5, n_KI=1.6e9)


def ki_powers(model, a_values):
    Q_t = 1.0 / (1.0 / model.Q_c + model.inv_Q_other)
    a1 = swenson_a_from_ki_scale(1e-15, Q_t, model.Q_c, F0, model.n_KI)
    return 1e-15 * np.asarray(a_values) / a1


def full_truth():
    return dict(
        **BASE,
        inv_Q_other=3e-6,
        tls_A_eff=4e-6,
        tls_n_sat=20.0,
        tls_beta=1.0,
        inv_Q_qp0=2e-6,
        n_h=1e4,
        r=0.0,
        beta_qp=BETA,
        n_KI=1.6e9,
    )


@pytest.fixture(scope="module")
def ki_case():
    model = ki_model()
    P = ki_powers(model, [0.01, 0.05, 0.15, 0.3, 0.5, 0.7, 1.2])
    sweep, sol = make_sweep(model, P, seed=0)
    return model, sweep, sol


@pytest.fixture(scope="module")
def full_case():
    model = PowerResponseModel(**full_truth())
    sweep, sol = make_sweep(model, np.logspace(-18, -13.1, 8), seed=1)
    return model, sweep, sol


@pytest.fixture(scope="module")
def full_fit(full_case):
    _, sweep, _ = full_case
    return fit_power_sweep(sweep, FULL_SPEC, T_c=T_C)


# ---------------------------------------------------------------------------
# (1) KI only, including one bifurcated power
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_ki_only_recovery_with_bifurcated_power(ki_case):
    model, sweep, sol = ki_case
    assert [len(j) for j in sol.jump_x_g] == [0] * 6 + [1]
    r = fit_power_sweep(sweep, KI_SPEC)
    assert r.success
    ps = r.param_summary()
    assert ps["n_KI"]["value"] == pytest.approx(model.n_KI, rel=0.02)
    assert ps["Q_c"]["value"] == pytest.approx(model.Q_c, rel=0.01)
    assert abs(ps["n_KI"]["value"] - model.n_KI) < 3 * ps["n_KI"]["stderr"]
    # The model jump is where the data jump, within two frequency steps.
    row = r.per_power_summary()[-1]
    step = sweep.freqs[1] - sweep.freqs[0]
    assert row["model_jump_f_Hz"].size == 1
    assert abs(row["model_jump_f_Hz"][0] - row["data_jump_f_Hz"]) < 2 * step
    assert r.n_tapered_per_power[-1] > 0 and r.n_tapered_per_power[:-1].sum() == 0
    assert r.runtime_s < 30.0


@pytest.mark.integration
def test_single_sweep_wrapper_and_soft_loss(ki_case):
    model, sweep, _ = ki_case
    P = sweep.vna_powers[4]
    r = fit_s21_self_consistent(sweep.at_power(P), loss="soft_l1")
    assert r.success and r.s21_data.shape == (1, sweep.freqs.size)
    assert r.param_summary()["n_KI"]["value"] == pytest.approx(model.n_KI, rel=0.05)


# ---------------------------------------------------------------------------
# (2) KI + heating + TLS
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_full_model_recovery_and_error_bars(full_case, full_fit):
    model, _, sol = full_case
    assert sol.n_peak[-1] / model.n_h > 3.0  # the data reach strong heating
    r = full_fit
    assert r.success and r.n_solver_failures == 0
    ps = r.param_summary()
    K_h_true = model.inv_Q_qp0 / ((2.0 - model.r) * model.n_h)
    truth = {
        "K_h": (K_h_true, 0.10),
        "n_KI": (model.n_KI, 0.10),
        "n_h": (model.n_h, 0.30),
        "tls_A_eff": (model.tls_A_eff, 0.20),
        "Q_c": (model.Q_c, 0.01),
        "Q_qp0": (1.0 / model.inv_Q_qp0, 0.30),
    }
    for name, (t, rel) in truth.items():
        v, e = ps[name]["value"], ps[name]["stderr"]
        assert v == pytest.approx(t, rel=rel), name
        assert e is not None and e > 0
        assert abs(v - t) / e < 3.0, f"{name}: pull {(v - t) / e:.2f}"
    f_qp_true = model.inv_Q_qp0 / (model.inv_Q_qp0 + model.inv_Q_other)
    assert abs(ps["f_qp"]["value"] - f_qp_true) < 3 * ps["f_qp"]["stderr"]
    assert ps["log10_one_minus_r"]["status"] == "fixed"
    # Physical-parameter map (notes §6): x_qp0 = (1/Q_qp0)/(α S1).
    phys = r.physical_parameters(volume_um3=100.0, N0_per_eV_um3=3.6e10, alpha=0.5, tau_qp_s=1e-4)
    S1 = phys["S1"][0]
    assert 0.7 < S1 < 0.95
    assert phys["x_qp0"][0] == pytest.approx(r.derived()["inv_Q_qp0"] / (0.5 * S1))
    assert phys["b_eta_2Delta"][0] > 0 and phys["b_eta_2Delta"][1] > 0


@pytest.mark.integration
def test_profile_walks_outward_and_is_above_best(full_fit):
    r = full_fit
    v0 = r.params["log10_nKI"].value
    s = r.params["log10_nKI"].stderr
    prof = profile_parameter(r, "log10_nKI", [v0 - 2 * s, v0 - s, v0 + s, v0 + 2 * s])
    assert not prof.below_best
    dchi = prof.delta_chisqr / r.redchi
    # Quadratic near the minimum: 1σ from the covariance gives Δχ² ≈ 1, 2σ ≈ 4.
    np.testing.assert_allclose(dchi, [4.0, 1.0, 1.0, 4.0], rtol=0.25)


@pytest.mark.integration
def test_profile_flags_a_best_fit_that_is_not_the_minimum(ki_case):
    _, sweep, _ = ki_case
    good = fit_power_sweep(sweep, KI_SPEC)
    start = dict(good.values, f_ref=good.f_ref)
    start["log10_nKI"] += 0.05
    stalled = fit_power_sweep(sweep, KI_SPEC, init=start, max_nfev=1)
    assert stalled.chisqr > 1.5 * good.chisqr and not stalled.success
    v = stalled.params["log10_Qfloor"].value
    s = good.params["log10_Qfloor"].stderr
    vals = [v - 2 * s, v - s, v, v + s, v + 2 * s]
    with pytest.warns(UserWarning, match="BELOW BEST"):
        prof = profile_parameter(stalled, "log10_Qfloor", vals, max_nfev=None)
    assert prof.below_best and prof.n_passes >= 2
    assert "BELOW BEST" in prof.summary().splitlines()[0]
    # Re-seeding from the lowest point leaves no point above its neighbours'
    # valley by more than the profile's own curvature, and the free refit
    # from there recovers the real minimum.
    assert prof.new_best is not None
    assert prof.new_best.chisqr == pytest.approx(good.chisqr, rel=1e-6)
    assert np.all(prof.delta_chisqr_vs_minimum >= -prof.tol)
    assert prof.min_chisqr <= prof.chisqr.min()


@pytest.mark.integration
def test_error_propagation_never_overflows_and_flags_unconstrained(full_fit):
    r = full_fit
    es = r.energy_scales()
    ps = r.param_summary()
    # Analytic check: n_sat = 10^v, so σ(n_sat) = ln10 · 10^v · σ(v).
    v, sv = r.params["log10_nsat"].value, r.params["log10_nsat"].stderr
    assert es["n_sat"][1] == pytest.approx(np.log(10) * 10**v * sv, rel=1e-6)
    assert not ps["tls_n_sat"]["unconstrained"] and not ps["log10_nsat"]["unconstrained"]
    # Make log10_nsat unconstrained (stderr 3e6 dex): a stderr-scaled step
    # would overflow 10**v; the natural step does not, and the quantities it
    # dominates are reported with an infinite error and a flag.
    j = r.var_names.index("log10_nsat")
    C = r.covariance.copy()
    C[j, :] = 0.0
    C[:, j] = 0.0
    C[j, j] = 3e6**2
    bad = dataclasses.replace(r, covariance=C)
    assert "log10_nsat" in bad.unconstrained_parameters()
    es_bad = bad.energy_scales()
    assert es_bad["n_sat"][0] == pytest.approx(es["n_sat"][0])
    assert es_bad["n_sat"][1] == np.inf and es_bad["U_sat_J"][1] == np.inf
    assert np.isfinite(es_bad["n_KI"][1]) and es_bad["n_KI"][1] == pytest.approx(es["n_KI"][1])
    ps_bad = bad.param_summary()
    assert ps_bad["log10_nsat"]["unconstrained"] and ps_bad["log10_nsat"]["stderr"] == np.inf
    assert ps_bad["log10_nsat"]["stderr_linear"] == pytest.approx(3e6)
    assert ps_bad["tls_n_sat"]["unconstrained"] and ps_bad["tls_n_sat"]["stderr"] == np.inf
    assert not ps_bad["n_KI"]["unconstrained"]
    bad.physical_parameters(volume_um3=100.0, N0_per_eV_um3=3.6e10, tau_qp_s=1e-4)

    # A quantity that overflows under any perturbation is flagged, not raised.
    def fn(vals):
        return {"q": 1.0 if vals["log10_nsat"] == v else 10.0**400}

    out = r._propagate_full(fn)
    assert out["q"][0] == 1.0 and out["q"][1] == np.inf and out["q"][2]


@pytest.mark.integration
def test_tls_reenters_from_a_railed_parent(ki_case):
    """A parent with TLS railed at its bounds does not hand the rails down."""
    from mkidtools.fitting.power_sweep_fit import _parent_seeds
    from mkidtools.fitting.power_sweep_init import initial_guess

    model = PowerResponseModel(**BASE, inv_Q_other=5e-6, tls_A_eff=4e-6, tls_n_sat=20.0, n_KI=1.6e9)
    sweep, _ = make_sweep(model, np.logspace(-18, -13.1, 7), seed=2)
    init = initial_guess(sweep)
    tls = ModelSpec("tls")
    start = dict(init.values(tls), log10_Atls=-12.0, log10_nsat=-8.0, f_ref=init.f_ref)
    parent = fit_power_sweep(sweep, tls, init=start, max_nfev=1)
    # lmfit's least_squares passes 2*max_nfev to scipy, so even max_nfev=1 takes one TRF
    # step off the bounds. Put the parent on its rails explicitly.
    for n in ("log10_Atls", "log10_nsat"):
        parent.params[n].value = parent.params[n].min
    assert {"log10_Atls", "log10_nsat"} <= set(pf_railed(parent))
    child = ModelSpec("tls+ki", ki=True)
    seeds = _parent_seeds(child, parent, init)
    label, sv = seeds[0]
    assert "unrailed" in label
    assert sv["log10_Atls"] == pytest.approx(init.values(child)["log10_Atls"])
    fits = [fit_power_sweep(sweep, child, init=v, homotopy=False) for _, v in seeds]
    best = min(fits, key=lambda x: x.chisqr)
    assert best.param_summary()["tls_A_eff"]["value"] == pytest.approx(4e-6, rel=0.2)


def pf_railed(result):
    from mkidtools.fitting.power_sweep_fit import _railed

    return _railed(result)


# ---------------------------------------------------------------------------
# (3) The ladder selects the true model
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_ladder_selects_heating_for_heating_truth():
    kw = dict(BASE, inv_Q_other=3e-6, tls_A_eff=4e-6, tls_n_sat=20.0)
    model = PowerResponseModel(**kw, inv_Q_qp0=2e-6, n_h=1e4, beta_qp=BETA)
    sweep, _ = make_sweep(model, np.logspace(-18, -13.1, 7), seed=2)
    lad = fit_power_sweep_ladder(sweep, T_c=T_C)
    assert lad.best == "tls+heating"
    assert lad["tls+ki"].bic - lad["tls+heating"].bic > 10.0
    rows = {row["name"]: row for row in lad.table}
    assert rows["tls+ki+heating"]["parent"] in ("tls+ki", "tls+heating")
    assert 0.0 <= rows["tls+ki+heating+r"]["p_value"] <= 0.5 + 1e-12
    assert np.isfinite(rows["tls+ki+heating+r+beta"]["p_value"])
    assert "tls+heating *" in lad.format_table()


@pytest.mark.integration
def test_ladder_selects_ki_for_ki_truth():
    kw = dict(BASE, inv_Q_other=5e-6, tls_A_eff=4e-6, tls_n_sat=20.0)
    model = PowerResponseModel(**kw, n_KI=1.6e9)
    sweep, _ = make_sweep(model, np.logspace(-18, -13.1, 7), seed=2)
    lad = fit_power_sweep_ladder(sweep, T_c=T_C)
    assert lad.best == "tls+ki"
    assert lad["tls+heating"].bic - lad["tls+ki"].bic > 10.0
    # Nested rungs can only lower chi2 relative to their parents.
    for row in lad.table:
        if row["parent"]:
            assert row["dchi2"] > -1e-6 * row["chisqr"], row["name"]


# ---------------------------------------------------------------------------
# (4) Attenuation invariance
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_attenuation_invariance(full_case, full_fit):
    _, sweep, _ = full_case
    r1 = full_fit
    sweep2 = dataclasses.replace(sweep, input_attenuation_dB=sweep.input_attenuation_dB + 5.0)
    r2 = fit_power_sweep(sweep2, FULL_SPEC, T_c=T_C)
    assert r2.chisqr == pytest.approx(r1.chisqr, rel=1e-6)
    e1, e2 = r1.energy_scales(), r2.energy_scales()
    assert e2["assumed_attenuation_dB"][0] == ATTEN + 5.0
    c = 10.0**-0.5
    for name in ("n_h", "U_h_J", "n_KI", "U_KI_J", "n_sat", "U_sat_J", "P_c_W"):
        assert e2[name][0] == pytest.approx(c * e1[name][0], rel=1e-4), name
    assert e2["K_h"][0] == pytest.approx(e1["K_h"][0] / c, rel=1e-4)
    # The exact conversion of the first fit agrees with the refit.
    r3 = r1.rescaled_to_attenuation(ATTEN + 5.0)
    e3 = r3.energy_scales()
    for name in ("n_h", "n_KI", "n_sat"):
        assert e3[name][0] == pytest.approx(c * e1[name][0], rel=1e-12)
        assert e3[name][1] == pytest.approx(c * e1[name][1], rel=1e-6)
    np.testing.assert_allclose(r3.s21_model, r1.s21_model, rtol=0, atol=1e-12)


# ---------------------------------------------------------------------------
# (5) Direct generation channel (generation ∝ stored energy)
# ---------------------------------------------------------------------------

DIRECT_SPEC = ModelSpec("tls+ki+direct", ki=True, direct=True, tls=True)
P_DIRECT = np.logspace(-18, -13.1, 8)  # top power: s = n̄/n_scale ≈ 4


@pytest.fixture(scope="module")
def direct_case():
    model = PowerResponseModel(**dict(full_truth(), n_h=np.inf, n_d=1e4))
    sweep, sol = make_sweep(model, P_DIRECT, seed=4)
    return model, sweep, sol


@pytest.mark.integration
def test_direct_only_recovery(direct_case):
    model, sweep, sol = direct_case
    assert sol.n_peak[-1] / model.n_d > 3.0
    r = fit_power_sweep(sweep, DIRECT_SPEC, T_c=T_C)
    assert r.success
    ps = r.param_summary()
    assert ps["f_direct"]["status"] == "fixed" and ps["f_direct"]["value"] == 1.0
    assert np.isinf(r.model.n_h)
    v, e = ps["n_d"]["value"], ps["n_d"]["stderr"]
    assert v == pytest.approx(model.n_d, rel=0.2)
    assert abs(v - model.n_d) < 3 * e
    assert ps["n_KI"]["value"] == pytest.approx(model.n_KI, rel=0.05)
    es = r.energy_scales()
    assert es["n_d"][0] == pytest.approx(v)
    # n_d rescales with the attenuation like every photon scale.
    es5 = r.rescaled_to_attenuation(ATTEN + 5.0).energy_scales()
    assert es5["n_d"][0] == pytest.approx(10**-0.5 * v, rel=1e-12)
    phys = r.physical_parameters(volume_um3=100.0, N0_per_eV_um3=3.6e10, tau_qp_s=1e-4)
    assert "b_eta_2Delta" not in phys
    expect = phys["N_qp0"][0] / ((2.0 - r.derived()["r"]) * 1e-4 * v)
    assert phys["direct_rate_per_photon_Hz"][0] == pytest.approx(expect)


@pytest.mark.integration
@pytest.mark.parametrize("truth", ["direct", "heating"])
def test_ladder_distinguishes_direct_from_qp_absorption(truth, direct_case):
    if truth == "direct":
        sweep = direct_case[1]
    else:
        sweep, _ = make_sweep(PowerResponseModel(**full_truth()), P_DIRECT, seed=4)
    lad = fit_power_sweep_ladder(
        sweep, T_c=T_C, direct=True, rungs=["tls+ki+heating", "tls+ki+direct"]
    )
    d_bic = lad["tls+ki+heating"].bic - lad["tls+ki+direct"].bic
    if truth == "direct":
        assert d_bic > 10.0 and lad.best == "tls+ki+direct"
    else:
        assert d_bic < -10.0 and lad.best == "tls+ki+heating"
    assert "tls+ki+heating+direct" not in lad.results  # only requested rungs + parents


@pytest.mark.integration
def test_default_ladder_has_no_direct_rungs(direct_case):
    lad = fit_power_sweep_ladder(direct_case[1], T_c=T_C, rungs=["tls+ki"])
    assert set(lad.results) == {"tls", "tls+ki"}
    with pytest.raises(ValueError, match="unknown rungs"):
        fit_power_sweep_ladder(direct_case[1], T_c=T_C, rungs=["tls+ki+direct"])
