"""The ``point_weights`` and ``projector`` hooks of :func:`fit_power_sweep`.

Both default to None, which must leave the fit unchanged; a projector that
re-implements the default variable projection must reproduce the default fit
exactly, and per-point weights must enter the residual and the data count.
"""

from functools import partial

import numpy as np
import pytest

from mkidtools.data import MultiPowerSweep
from mkidtools.fitting._varpro import projected_residual
from mkidtools.fitting.power_sweep_fit import ModelSpec, fit_power_sweep
from mkidtools.models.energy import swenson_a_from_ki_scale
from mkidtools.models.self_consistent import PowerResponseModel, s21_self_consistent
from mkidtools.models.tls import watts_to_dbm

F0 = 4.5e9
ATTEN = 50.0
SPEC = ModelSpec("ki", ki=True, tls=False)


def _sweep(seed: int = 3) -> tuple[MultiPowerSweep, PowerResponseModel]:
    model = PowerResponseModel(f_r0=F0, Q_c=7.0e4, x_a=1.3e-6, inv_Q_other=1.0 / 6.0e5, n_KI=3e9)
    Q_t = 1.0 / (1.0 / model.Q_c + model.inv_Q_other)
    a1 = swenson_a_from_ki_scale(1e-15, Q_t, model.Q_c, F0, model.n_KI)
    P = 1e-15 * np.array([0.05, 0.25, 0.6]) / a1
    f = np.linspace(F0 - 2.5e5, F0 + 2.5e5, 201)
    R, _ = s21_self_consistent(f, model, P, True)
    rng = np.random.default_rng(seed)
    x_m = (f - 0.5 * (f[0] + f[-1])) / (0.5 * (f[0] + f[-1]))
    data = {}
    for i, p in enumerate(np.round(watts_to_dbm(P) + ATTEN, 9)):
        c0 = 0.03 * np.exp(1j * rng.uniform(-np.pi, np.pi))
        z = c0 * (1.0 + 0.01 * x_m / np.abs(x_m).max()) * np.exp(-2500j * x_m) * R[i]
        data[float(p)] = z + 2e-5 * (rng.normal(size=f.size) + 1j * rng.normal(size=f.size))
    return MultiPowerSweep(
        freqs=f, s21_by_power=data, temperature=0.01, input_attenuation_dB=ATTEN
    ), model


@pytest.fixture(scope="module")
def case():
    sweep, model = _sweep()
    ref = fit_power_sweep(sweep, SPEC, homotopy=False)
    return sweep, model, ref


@pytest.mark.integration
def test_default_projector_and_unit_weights_reproduce_the_default_fit(case):
    sweep, _, ref = case
    proj = partial(projected_residual, mode="linear")
    ones = {p: np.ones(sweep.freqs.size) for p in sweep.vna_powers}
    alt = fit_power_sweep(
        sweep,
        SPEC,
        homotopy=False,
        point_weights=ones,
        projector=proj,
        projector_n_linear=4,
    )
    assert alt.chisqr == pytest.approx(ref.chisqr, rel=1e-12)
    assert alt.ndata == ref.ndata and alt.n_params == ref.n_params
    for name in ref.var_names:
        assert alt.params[name].value == pytest.approx(ref.params[name].value, rel=1e-10, abs=1e-12)
    assert alt.fit_options["projector"] is proj


@pytest.mark.integration
def test_ki_scale_recovered_and_point_weights_enter_the_residual(case):
    sweep, model, ref = case
    n_KI = ref.param_summary()["n_KI"]
    assert abs(n_KI["value"] / model.n_KI - 1.0) < 5.0 * n_KI["stderr"] / model.n_KI + 1e-3
    # Zero weight on 21 points of one power: N drops by 2 x 21 and those residuals vanish.
    p0 = sweep.vna_powers[0]
    w = np.ones(sweep.freqs.size)
    w[90:111] = 0.0
    res = fit_power_sweep(sweep, SPEC, homotopy=False, point_weights={p0: w})
    assert res.ndata == ref.ndata - 42
    n_f = sweep.freqs.size
    resid = res.lmfit_result.residual
    assert np.all(resid[90:111] == 0.0) and np.all(resid[3 * n_f + 90 : 3 * n_f + 111] == 0.0)
    assert np.all(res.weights[0, 90:111] == 0.0)
    assert abs(res.param_summary()["n_KI"]["value"] / model.n_KI - 1.0) < 0.01


@pytest.mark.unit
def test_hook_argument_validation(case):
    sweep, _, _ = case
    proj = partial(projected_residual, mode="linear")
    with pytest.raises(ValueError, match="projector_n_linear"):
        fit_power_sweep(sweep, SPEC, homotopy=False, projector=proj, max_nfev=1)
    with pytest.raises(ValueError, match="point_weights"):
        fit_power_sweep(
            sweep, SPEC, homotopy=False, point_weights={sweep.vna_powers[0]: np.ones(3)}, max_nfev=1
        )
