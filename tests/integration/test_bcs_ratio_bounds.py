"""Regression: a sub-unity gap ratio is recovered, and a railed fit is not silent.

Some films (e.g. seeded Hf films) fit with Delta_0/(k_B T_c) well below 1.
Fixed bounds of (1.0, 2.5) make ``fit_resonator_sweep`` rail at 1.0 while
lmfit still reports success.  The ratio carries the assumed T_c, which is a
systematic, so values well below 1 are legitimate.

The synthetic sweep mimics such a film: T_c = 0.5 K, ratio 0.85, 4.9 GHz, alpha = 1, 10-45 mK
(0.02-0.09 T_c), 0.05 ppm and 1 % noise with matching error bars.  It is T-only
without TLS, which keeps each fit to about 1 s.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from mkidtools import ParameterAtBoundWarning, fit_resonator_sweep
from mkidtools.models.gap import BCS_RATIO
from mkidtools.models.temperature_model import predict_fr_qi

_T_C = 0.5
_F = 4.9e9
_ALPHA = 1.0
_RATIO = 0.85
_GAMMA = 0.002
_Q_I_FLOOR_INV = 1e-6
_FR_PPM, _QI_FRAC = 0.05, 0.01


def _sweep(seed: int = 0):
    T = np.linspace(0.010, 0.045, 8)
    f_r, Q_i = predict_fr_qi(
        T, T_c=_T_C, bcs_ratio=_RATIO, gamma_ratio=_GAMMA, f_probe=_F,
        f_r_base=_F, Q_i_floor_inv=_Q_I_FLOOR_INV, alpha=_ALPHA,
    )
    rng = np.random.default_rng(seed)
    f_r = f_r * (1 + _FR_PPM * 1e-6 * rng.standard_normal(T.size))
    Q_i = Q_i * (1 + _QI_FRAC * rng.standard_normal(T.size))
    return T, f_r, Q_i


def _fit(T, f_r, Q_i, **kw):
    return fit_resonator_sweep(
        T, f_r, Q_i, T_c=_T_C, f_probe=_F, alpha_init=_ALPHA,
        fit_bcs_ratio=True, fit_tls=False, fit_f_r_base=True,
        f_r_err=_FR_PPM * 1e-6 * f_r, Q_i_err=_QI_FRAC / Q_i, **kw,
    )


@pytest.mark.integration
def test_sub_unity_ratio_recovered_with_default_bounds():
    """Seeded at BCS, the default bounds let the fit reach 0.85 without warning."""
    T, f_r, Q_i = _sweep()
    with warnings.catch_warnings():
        warnings.simplefilter("error", ParameterAtBoundWarning)
        r = _fit(T, f_r, Q_i, bcs_ratio_init=BCS_RATIO)
    assert r.success
    assert r.params_at_bounds == ()
    assert r.params["bcs_ratio"].min < 0.5  # the pair-breaking floor, ~0.3 here
    assert r.bcs_ratio == pytest.approx(_RATIO, abs=0.003)
    err = r.params["bcs_ratio"].stderr
    assert err is not None and abs(r.bcs_ratio - _RATIO) < 5 * err
    assert r.gamma_ratio == pytest.approx(_GAMMA, rel=0.1)


@pytest.mark.integration
def test_narrow_bounds_rail_at_one_and_are_reported():
    """Bounds of (1.0, 2.5) reproduce the rail, which is flagged."""
    T, f_r, Q_i = _sweep()
    with pytest.warns(ParameterAtBoundWarning, match="bcs_ratio ended at its lower bound"):
        r = _fit(T, f_r, Q_i, bcs_ratio_init=1.45, bcs_ratio_bounds=(1.0, 2.5))
    # lmfit calls this fit converged; only the bound check catches it.
    assert r.params_at_bounds == ("bcs_ratio",)
    assert r.bcs_ratio == pytest.approx(1.0, abs=1e-3)


@pytest.mark.integration
def test_held_ratio_below_lower_bound_is_not_clipped():
    """A fixed ratio of 0.85 is evaluated at 0.85, not clipped to the lower bound 1.0."""
    T, f_r, Q_i = _sweep()
    r = fit_resonator_sweep(
        T, f_r, Q_i, T_c=_T_C, f_probe=_F, alpha_init=_ALPHA,
        fit_bcs_ratio=False, bcs_ratio_init=_RATIO, bcs_ratio_bounds=(1.0, 2.5),
        fit_tls=False, fit_f_r_base=True,
        f_r_err=_FR_PPM * 1e-6 * f_r, Q_i_err=_QI_FRAC / Q_i,
    )
    assert r.bcs_ratio == _RATIO
    assert r.redchi < 5.0  # the true model, so a good fit
