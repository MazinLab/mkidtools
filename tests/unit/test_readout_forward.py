"""Unit tests for the resonator-field forward model and the sampled dynamic inversion."""

import numpy as np
import pytest

from mkidtools.models.readout_forward import dynamic_inversion_central, ring_field, single_pole
from mkidtools.pulses.coordinates import ExactCoordinates

OM = 2 * np.pi * 4.5e9
QC = 7.0e4
ASYM = 0.2
IQC = complex(1.0, -ASYM) / QC


def _steady(w):
    return IQC / w


@pytest.mark.unit
def test_ring_field_constant_state_is_exact():
    """Constant w: exact exponential approach to zeta_inf = iqc/w."""
    w0 = 1 / 6e4 + 2j * 3e-6
    w1 = 1 / 5e4 + 2j * 8e-6
    h = 1e-7
    z = ring_field(np.full((1, 200), w1), h, OM, IQC, _steady(w0))[0]
    t = np.arange(201) * h
    ref = _steady(w1) + (_steady(w0) - _steady(w1)) * np.exp(-0.5 * OM * w1 * t)
    np.testing.assert_allclose(z, ref, rtol=1e-12, atol=1e-14)


@pytest.mark.unit
def test_dynamic_inversion_recovers_slow_state():
    """For a state that changes slowly on the ring time the central-difference inversion returns
    w(t)."""
    dt = 1.25e-6
    sub = 50
    n = 400
    t = np.arange(n * sub + 1) * dt / sub
    w0 = 1 / 6e4 + 2j * 3e-6
    dw = (2e-6 + 2j * 4e-6) * np.exp(-t / 200e-6)
    w = w0 + dw
    z = ring_field((0.5 * (w[1:] + w[:-1]))[None], dt / sub, OM, IQC, _steady(w0 + (2e-6 + 4e-6j)))[
        0
    ]
    zs = z[::sub]
    wd = dynamic_inversion_central(zs[None], dt, OM, IQC)[0]
    ws = w[::sub][1:-1]
    m = slice(40, None)  # after the initial ring transient
    np.testing.assert_allclose(wd[m], ws[m], rtol=0, atol=3e-4 * abs(dw[0]))


@pytest.mark.unit
def test_inversion_matches_engine_estimator():
    """Same estimator as ExactCoordinates (numpy.gradient interior) on arbitrary samples."""
    rng = np.random.default_rng(3)
    zop = 0.7 + 0.2j
    zeta = zop + 0.05 * (rng.standard_normal(64) + 1j * rng.standard_normal(64))
    ec = ExactCoordinates(QC, ASYM, OM / (2 * np.pi), 8e5, zop, 1e-5)
    out = ec(1.0 - zeta[None])
    w = dynamic_inversion_central(zeta[None], 1 / 8e5, OM, IQC)[0]
    dw = 1e6 * (w - IQC / zop)
    np.testing.assert_allclose(dw.real, out["Y_dyn"][0, 1:-1], rtol=1e-10, atol=1e-9)
    np.testing.assert_allclose(0.5 * dw.imag, out["X_dyn"][0, 1:-1], rtol=1e-10, atol=1e-9)


@pytest.mark.unit
def test_single_pole_step_and_identity():
    h, tau = 1e-8, 5e-7
    x = np.r_[np.zeros(10), np.ones(990)]
    y = single_pole(x, h, tau)
    k = np.arange(1000)[10:] - 10
    # trapezoidal input on a step: within half a step of the analytic response
    assert np.max(np.abs(y[10:] - (1 - np.exp(-(k + 0.5) * h / tau)))) < 0.02
    np.testing.assert_array_equal(single_pole(x, h, 0.0), x)


@pytest.mark.unit
def test_ki_pull_self_consistent_steady_state():
    """With the KI pull the steady state satisfies w = w0 + 2i x_KI(|zeta|^2/|zeta_ref|^2 - 1)."""
    w0 = 1 / 6e4 + 2j * 3e-6
    zref = _steady(w0)
    w1 = w0 + 3e-6
    xki = 5e-6
    z = ring_field(
        np.full((1, 4000), w1), 5e-8, OM, IQC, zref, ki_pull=xki, abs2_ref=abs(zref) ** 2
    )[0]
    zf = z[-1]
    wtot = w1 + 2j * xki * (abs(zf) ** 2 / abs(zref) ** 2 - 1)
    assert zf == pytest.approx(IQC / wtot, rel=1e-6)
