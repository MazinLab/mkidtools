"""Parameter bounds in fit_resonator_sweep: the pair-breaking floor and bound hits.

lmfit clips silently at bounds, and a clipped fit still reports success.  These
tests pin down the helpers that make that visible.  The end-to-end regression,
a synthetic sweep with gap ratio 0.85, is in
tests/integration/test_bcs_ratio_bounds.py.
"""

from __future__ import annotations

import lmfit
import numpy as np
import pytest

from mkidtools.fitting.sweep_fit import (
    PAIR_BREAKING_MARGIN,
    _add_bounded,
    _params_at_bounds,
    bcs_ratio_pair_breaking_floor,
    fit_resonator_sweep,
)
from mkidtools.models.conductivity import complex_conductivity
from mkidtools.models.gap import K_B, bcs_gap
from mkidtools.models.tls import H_PLANCK

# A low-T_c film: 4.9 GHz readout, DC T_c 0.5 K, data to 50 mK.
_F, _T_C, _T_MAX = 4.9e9, 0.5, 0.050


# ---------------------------------------------------------------------------
# Pair-breaking floor
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_floor_is_where_2delta_equals_margin_times_hf():
    floor = bcs_ratio_pair_breaking_floor(_F, _T_C, _T_MAX)
    need = PAIR_BREAKING_MARGIN * H_PLANCK * _F
    assert 2 * bcs_gap(_T_MAX, _T_C, floor) >= need
    # Rounded up to 1e-3, so one step lower violates the condition.
    assert 2 * bcs_gap(_T_MAX, _T_C, floor - 1e-3) < need


@pytest.mark.unit
def test_floor_marks_the_conductivity_models_validity_edge():
    """With margin 1 the floor is exactly where the MB integrals stop working."""
    floor = bcs_ratio_pair_breaking_floor(_F, _T_C, _T_MAX, margin=1.0)
    omega = 2 * np.pi * _F
    complex_conductivity(_T_MAX, float(bcs_gap(_T_MAX, _T_C, floor)), 0.0, omega)
    with pytest.raises(ValueError, match="pair-breaking"):
        complex_conductivity(
            _T_MAX, float(bcs_gap(_T_MAX, _T_C, floor - 2e-3)), 0.0, omega
        )


@pytest.mark.unit
def test_floor_zero_temperature_limit_is_half_photon_energy():
    """At T -> 0, Delta = Delta_0, so the floor is margin * h f / (2 k_B T_c)."""
    floor = bcs_ratio_pair_breaking_floor(_F, _T_C, 1e-4)
    expect = PAIR_BREAKING_MARGIN * H_PLANCK * _F / (2 * K_B * _T_C)
    assert expect <= floor < expect + 1.001e-3


@pytest.mark.unit
def test_floor_allows_the_w_seed_ratio_and_rises_toward_tc():
    """The default must admit ratios well below 1 at low reach."""
    assert bcs_ratio_pair_breaking_floor(_F, _T_C, _T_MAX) < 0.4
    # Data reaching well toward T_c need a gap that is still open there.
    low = bcs_ratio_pair_breaking_floor(_F, _T_C, 0.05)
    high = bcs_ratio_pair_breaking_floor(_F, _T_C, 0.25)
    assert high > low


# ---------------------------------------------------------------------------
# Initial values must not be clipped
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("value", [0.5, 1.0, 2.5, 3.0])
def test_free_parameter_init_outside_or_on_bound_raises(value):
    with pytest.raises(ValueError, match="not strictly inside"):
        _add_bounded(lmfit.Parameters(), "bcs_ratio", value, (1.0, 2.5), vary=True)


@pytest.mark.unit
def test_fixed_parameter_is_held_at_its_value_not_clipped():
    """A held bcs_ratio of 0.85 under (1.0, 2.5) bounds stays 0.85 (not clipped to 1.0)."""
    params = lmfit.Parameters()
    _add_bounded(params, "bcs_ratio", 0.85, (1.0, 2.5), vary=False)
    assert params["bcs_ratio"].value == 0.85


@pytest.mark.unit
def test_fit_rejects_ratio_init_outside_bounds_before_fitting():
    T = np.linspace(0.01, 0.05, 5)
    with pytest.raises(ValueError, match="bcs_ratio initial value"):
        fit_resonator_sweep(
            T, np.full(5, _F), np.full(5, 1e6), T_c=_T_C, f_probe=_F,
            fit_bcs_ratio=True, bcs_ratio_init=0.85, bcs_ratio_bounds=(1.0, 2.5),
        )


@pytest.mark.unit
@pytest.mark.parametrize("bounds", [(0.0, 2.0), (2.0, 1.0), (-1.0, 2.0)])
def test_fit_rejects_malformed_ratio_bounds(bounds):
    T = np.linspace(0.01, 0.05, 5)
    with pytest.raises(ValueError, match="bcs_ratio_bounds"):
        fit_resonator_sweep(
            T, np.full(5, _F), np.full(5, 1e6), T_c=_T_C, f_probe=_F,
            fit_bcs_ratio=True, bcs_ratio_init=1.5, bcs_ratio_bounds=bounds,
        )


# ---------------------------------------------------------------------------
# Bound-hit detection
# ---------------------------------------------------------------------------


def _params(**spec):
    p = lmfit.Parameters()
    for name, (value, lo, hi, vary) in spec.items():
        p.add(name, value=value, min=lo, max=hi, vary=vary)
    return p


@pytest.mark.unit
def test_railed_ratio_is_reported_at_either_edge():
    hits = _params_at_bounds(_params(bcs_ratio=(1.0, 1.0, 2.5, True)))
    assert [(h[0], h[1]) for h in hits] == [("bcs_ratio", "lower")]
    hits = _params_at_bounds(_params(bcs_ratio=(2.4999999, 1.0, 2.5, True)))
    assert [(h[0], h[1]) for h in hits] == [("bcs_ratio", "upper")]


@pytest.mark.unit
def test_interior_and_fixed_parameters_are_not_reported():
    p = _params(
        bcs_ratio=(0.85, 0.3, 3.0, True),
        T_c=(0.5, 0.4, 0.6, False),  # fixed on its bound: not a fit result
    )
    p["T_c"].set(value=0.4)
    assert _params_at_bounds(p) == []


@pytest.mark.unit
def test_physical_zero_floors_are_not_reported():
    """Gamma = 0, no Q_i floor and no TLS are nested models, not clipped estimates."""
    p = _params(
        gamma_sqrt=(0.0, 0.0, np.inf, True),
        Q_i_floor_inv=(0.0, 0.0, np.inf, True),
        F_tan_delta=(0.0, 0.0, 1e-2, True),
    )
    assert _params_at_bounds(p) == []


@pytest.mark.unit
def test_small_loss_amplitude_is_not_mistaken_for_zero():
    """A well-determined 1e-5 within (0, 1e-2) bounds is not a bound hit.

    A span-relative tolerance would flag it.  The adopted TLS model's A_ref
    was nearly discredited this way.
    """
    assert _params_at_bounds(_params(F_tan_delta=(1e-5, 0.0, 1e-2, True))) == []
    hits = _params_at_bounds(_params(F_tan_delta=(1e-2, 0.0, 1e-2, True)))
    assert [(h[0], h[1]) for h in hits] == [("F_tan_delta", "upper")]


@pytest.mark.unit
def test_zero_bound_on_other_parameters_uses_span_scale():
    """A zero edge on a parameter outside the physical-zero set is still reported."""
    hits = _params_at_bounds(_params(p=(1e-6, 0.0, 4.0, True)))
    assert [(h[0], h[1]) for h in hits] == [("p", "lower")]
    assert _params_at_bounds(_params(p=(0.1, 0.0, 4.0, True))) == []
