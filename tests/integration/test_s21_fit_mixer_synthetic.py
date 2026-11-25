"""Round trip: synthetic IQ-mixer loop with known imbalance → fit_s21(mixer=True) recovers it."""

import numpy as np
import pytest

from mkidtools.data import SweepData
from mkidtools.fitting.s21_fit import fit_s21
from mkidtools.models.s21 import resonance, s21_model

TRUTH = dict(
    f_r=4.0e9,
    Q_i=7e5,
    Q_c=2.5e4,
    f_m=4.00006e9,
    g0=0.015,
    g1=3.2,
    g2=-700.0,
    phi0=-1.8,
    phi1=-2000.0,
    x_a=-1.3e-5,
)
OFFSET = complex(-0.009, -0.0045)


def _sweep(a, alpha, beta, noise=4e-6, seed=7):
    f = np.linspace(3.99955e9, 4.00055e9, 500)
    z = s21_model(f, **TRUTH, a=a, alpha=alpha, beta=beta, gamma=OFFSET.real, delta=OFFSET.imag)
    rng = np.random.default_rng(seed)
    z = z + noise * (rng.standard_normal(f.size) + 1j * rng.standard_normal(f.size))
    return SweepData(freqs=f, s21=z, temperature=0.01, power_vna_dbm=-60.0)


@pytest.mark.integration
@pytest.mark.parametrize(
    "a,alpha,beta",
    [(0.2, 1.7, 3.4), (0.55, 1.65, 3.35), (0.02, 1.4, 2.9)],
)
def test_mixer_fit_recovers_parameters(a, alpha, beta):
    sweep = _sweep(a, alpha, beta)
    res = fit_s21(sweep, nonlinear=True, quadratic_gain=True, mixer=True, iq_offset=OFFSET)
    p = res.params
    assert res.success
    truth = {**TRUTH, "a": a, "alpha": alpha, "beta": beta}
    for name in ("f_r", "Q_i", "Q_c", "a", "alpha", "beta", "x_a"):
        err = p[name].stderr
        assert err is not None and err > 0
        assert abs(p[name].value - truth[name]) < 5 * err, name
    assert p["gamma"].value == OFFSET.real and not p["gamma"].vary
    # reduced chi^2 ~ 1 for white noise with the per-component weights
    assert 0.8 < res.redchi < 1.25


@pytest.mark.integration
def test_calibrated_data_is_resonance_only():
    sweep = _sweep(0.2, 1.7, 3.4, noise=1e-7)
    res = fit_s21(sweep, nonlinear=True, quadratic_gain=True, mixer=True, iq_offset=OFFSET)
    ideal = resonance(sweep.freqs, TRUTH["f_r"], TRUTH["Q_i"], TRUTH["Q_c"], TRUTH["x_a"], 0.2)
    # noise 1e-7 on a gain of 0.015 → ~1e-5 relative
    assert np.max(np.abs(res.s21_calibrated - ideal)) < 1e-4
    assert np.allclose(res.calibrate_iq(sweep.s21, sweep.freqs), res.s21_calibrated)


@pytest.mark.integration
def test_without_mixer_cannot_fit_imbalanced_loop():
    """The VNA model (default) is clearly worse on mixer data — the mixer term is needed."""
    sweep = _sweep(0.2, 1.7, 3.4)
    with_mix = fit_s21(sweep, nonlinear=True, quadratic_gain=True, mixer=True, iq_offset=OFFSET)
    without = fit_s21(sweep, nonlinear=True, quadratic_gain=True, sigma=with_mix.sigma[0])
    assert without.lmfit_result.chisqr > 100 * with_mix.lmfit_result.chisqr
