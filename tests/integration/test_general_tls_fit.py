"""End-to-end fits with ``tls_form='general'``.

Covers the two things that can silently go wrong when a model gains parameters:
the new parameters not being recoverable, and the existing (ideal-form) code path
changing.
"""

from __future__ import annotations

import numpy as np
import pytest

from mkidtools import fit_resonator_sweep
from mkidtools.models.temperature_model import (
    predict_fr_qi,
    predict_fr_qi_general,
)
from mkidtools.models.tls import (
    internal_power_dbm,
    pc_dbm_from_photon_number,
    photon_number,
)

_F = 6.5e9
_T_C = 0.6
# Representative values for a low-T_c film resonator measured at 7-90 mK, so the
# test exercises a realistic parameter regime.
_TRUTH = dict(A_ref=5e-6, n_sat_ref=3.0, p=0.3, beta1=-0.4, beta2=0.9)
_BCS = 1.4
_GAMMA = 3e-4
_QOTHER_INV = 2e-7


def _grid():
    """A typical (T, P) grid of a temperature and power sweep (8 x 7 points)."""
    T_vals = np.array([0.0074, 0.030, 0.040, 0.050, 0.060, 0.070, 0.080, 0.090])
    P_vals = np.array([-80.0, -75.0, -70.0, -65.0, -60.0, -55.0, -50.0])
    T = np.repeat(T_vals, P_vals.size)
    P = np.tile(P_vals, T_vals.size)
    return T, P


def _synthesise(rng, noise_frac=0.0):
    """Build a self-consistent synthetic dataset.

    P_int depends on Q_i through Q_l, and Q_i is what we are generating, so the
    powers are iterated to convergence rather than assumed -- the same coupling
    the real pipeline has.
    """
    T, P_vna = _grid()
    Q_c = np.full(T.size, 3.45e5)
    Q_i = np.full(T.size, 5e5)
    for _ in range(60):
        P_int = internal_power_dbm(P_vna - 70.0, Q_i, Q_c)
        _, Q_i_new = predict_fr_qi_general(
            T, T_c=_T_C, bcs_ratio=_BCS, gamma_ratio=_GAMMA, f_probe=_F,
            f_r_base=_F, Q_i_floor_inv=_QOTHER_INV, alpha=1.0,
            powers_int_dbm=P_int, T_ref=float(T[0]), **_TRUTH,
        )
        if np.allclose(Q_i_new, Q_i, rtol=1e-12):
            Q_i = Q_i_new
            break
        Q_i = Q_i_new
    P_int = internal_power_dbm(P_vna - 70.0, Q_i, Q_c)
    f_r, Q_i = predict_fr_qi_general(
        T, T_c=_T_C, bcs_ratio=_BCS, gamma_ratio=_GAMMA, f_probe=_F,
        f_r_base=_F, Q_i_floor_inv=_QOTHER_INV, alpha=1.0,
        powers_int_dbm=P_int, T_ref=float(T[0]), **_TRUTH,
    )
    if noise_frac:
        Q_i = Q_i * (1.0 + noise_frac * rng.standard_normal(Q_i.size))
        f_r = f_r * (1.0 + 0.1e-6 * rng.standard_normal(f_r.size))
    return T, P_vna, f_r, Q_i, Q_c


def _fit(T, P_vna, f_r, Q_i, Q_c, **kw):
    opts = dict(
        temperatures=T, f_r=f_r, Q_i=Q_i, Q_c=Q_c, powers_vna_dbm=P_vna,
        input_attenuation_dB=70.0, T_c=_T_C, f_probe=_F,
        f_r_err=0.2e-6 * f_r, Q_i_err=0.05 / Q_i,
        fit_bcs_ratio=True, fit_tls=True, fit_Pc=True, fit_f_r_base=True,
        alpha_init=1.0, gamma_ratio_init=0.002,
        Pc_dbm_bounds=(
            float(pc_dbm_from_photon_number(1e-3, _F)),
            float(pc_dbm_from_photon_number(1e5, _F)),
        ),
    )
    opts.update(kw)
    return fit_resonator_sweep(**opts)


@pytest.mark.integration
def test_recovers_injected_general_tls_parameters():
    """Noiseless round trip: every generalised parameter must come back."""
    rng = np.random.default_rng(725)
    T, P_vna, f_r, Q_i, Q_c = _synthesise(rng)
    r = _fit(
        T, P_vna, f_r, Q_i, Q_c,
        tls_form="general", fit_p=True, fit_beta1=True, fit_beta2=True,
        F_tan_delta_init=3e-6,
        Pc_dbm_init=float(pc_dbm_from_photon_number(1.0, _F)),
        p_init=0.1, beta1_init=0.0, beta2_init=1.0,
    )
    assert r.p == pytest.approx(_TRUTH["p"], abs=0.03)
    assert r.beta1 == pytest.approx(_TRUTH["beta1"], abs=0.06)
    assert r.beta2 == pytest.approx(_TRUTH["beta2"], abs=0.03)
    assert r.F_tan_delta == pytest.approx(_TRUTH["A_ref"], rel=0.05)
    assert float(photon_number(r.Pc_dbm, _F)) == pytest.approx(
        _TRUTH["n_sat_ref"], rel=0.15
    )
    assert r.bcs_ratio == pytest.approx(_BCS, rel=0.02)


@pytest.mark.integration
def test_recovers_parameters_with_noise():
    """Same, with 2% loss noise -- looser tolerances, same conclusion."""
    rng = np.random.default_rng(7)
    T, P_vna, f_r, Q_i, Q_c = _synthesise(rng, noise_frac=0.02)
    r = _fit(
        T, P_vna, f_r, Q_i, Q_c,
        tls_form="general", fit_p=True, fit_beta1=True, fit_beta2=True,
        F_tan_delta_init=3e-6,
        Pc_dbm_init=float(pc_dbm_from_photon_number(1.0, _F)),
        p_init=0.1, beta1_init=0.0, beta2_init=1.0,
    )
    assert r.p == pytest.approx(_TRUTH["p"], abs=0.10)
    assert r.beta2 == pytest.approx(_TRUTH["beta2"], abs=0.10)
    assert r.F_tan_delta == pytest.approx(_TRUTH["A_ref"], rel=0.20)


@pytest.mark.integration
def test_p_zero_recovers_crowley_published_form():
    """With fit_p off, p must stay exactly 0 and beta2 must still be fitted."""
    rng = np.random.default_rng(11)
    T, P_vna, f_r, Q_i, Q_c = _synthesise(rng)
    r = _fit(
        T, P_vna, f_r, Q_i, Q_c,
        tls_form="general", fit_p=False, fit_beta1=True, fit_beta2=True,
        F_tan_delta_init=3e-6,
        Pc_dbm_init=float(pc_dbm_from_photon_number(1.0, _F)),
    )
    assert r.p == 0.0
    assert not r.params["p"].vary
    assert r.params["beta2"].vary


@pytest.mark.integration
def test_ideal_form_is_unchanged_and_ignores_the_new_exponents():
    """Regression guard: the default path must not see the new parameters.

    ``tls_form`` defaults to 'ideal', and in that mode p, beta1 and beta2 must be
    fixed at their neutral values however the fit_* flags are set, so existing
    analyses cannot silently change.
    """
    rng = np.random.default_rng(3)
    T, P_vna, f_r, Q_i, Q_c = _synthesise(rng)
    common = dict(F_tan_delta_init=3e-6,
                  Pc_dbm_init=float(pc_dbm_from_photon_number(1.0, _F)))
    a = _fit(T, P_vna, f_r, Q_i, Q_c, **common)
    b = _fit(T, P_vna, f_r, Q_i, Q_c, fit_p=True, fit_beta1=True,
             fit_beta2=True, **common)
    assert a.p == 0.0 and a.beta1 == 0.0 and a.beta2 == 1.0
    assert not any(a.params[k].vary for k in ("p", "beta1", "beta2"))
    assert not any(b.params[k].vary for k in ("p", "beta1", "beta2"))
    assert b.redchi == pytest.approx(a.redchi, rel=1e-9)
    assert b.F_tan_delta == pytest.approx(a.F_tan_delta, rel=1e-9)


@pytest.mark.integration
def test_general_form_beats_ideal_form_on_general_data():
    """Sanity: data generated with p != 0 must be fit better by the general form."""
    rng = np.random.default_rng(5)
    T, P_vna, f_r, Q_i, Q_c = _synthesise(rng)
    common = dict(F_tan_delta_init=3e-6,
                  Pc_dbm_init=float(pc_dbm_from_photon_number(1.0, _F)))
    ideal = _fit(T, P_vna, f_r, Q_i, Q_c, **common)
    general = _fit(
        T, P_vna, f_r, Q_i, Q_c, tls_form="general", fit_p=True,
        fit_beta1=True, fit_beta2=True, p_init=0.1, beta1_init=0.0,
        beta2_init=1.0, **common,
    )
    assert general.redchi < 0.5 * ideal.redchi


@pytest.mark.integration
def test_bad_tls_form_raises():
    rng = np.random.default_rng(1)
    T, P_vna, f_r, Q_i, Q_c = _synthesise(rng)
    with pytest.raises(ValueError, match="tls_form"):
        _fit(T, P_vna, f_r, Q_i, Q_c, tls_form="crowley")


@pytest.mark.integration
def test_predictors_agree_when_tls_disabled():
    """predict_fr_qi and predict_fr_qi_general share the MB helper, so with the
    TLS term switched off they must agree to machine precision."""
    T, P_vna = _grid()
    P_int = np.full(T.size, -140.0)
    kw = dict(T_c=_T_C, bcs_ratio=_BCS, gamma_ratio=_GAMMA, f_probe=_F,
              f_r_base=_F, Q_i_floor_inv=_QOTHER_INV, alpha=1.0,
              powers_int_dbm=P_int)
    f1, q1 = predict_fr_qi(T, F_tan_delta=0.0, **kw)
    f2, q2 = predict_fr_qi_general(T, A_ref=0.0, **kw)
    assert np.allclose(f1, f2, rtol=0, atol=0)
    assert np.allclose(q1, q2, rtol=0, atol=0)
