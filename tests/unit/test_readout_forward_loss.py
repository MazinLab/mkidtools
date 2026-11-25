"""Unit tests for the opt-in power-dependent state nonlinearity of ``ring_field``."""

import numpy as np
import pytest

from mkidtools.models.quasiparticle import rt_density_ratio
from mkidtools.models.readout_forward import power_dependent_loss, ring_field

OM = 2 * np.pi * 4.5e9
QC = 7.0e4
ASYM = 0.2
IQC = complex(1.0, -ASYM) / QC


def _ring_field_reference(w_mid, h, omega, iqc, zeta0, ki_pull=None, abs2_ref=None):
    """Verbatim reference copy of ``ring_field`` without the ``state_nl`` option."""
    w_mid = np.asarray(w_mid, complex)
    M, n = w_mid.shape
    om = np.broadcast_to(np.asarray(omega, float), (M,))
    q = np.broadcast_to(np.asarray(iqc, complex), (M,))
    z = np.array(np.broadcast_to(np.asarray(zeta0, complex), (M,)))
    out = np.empty((M, n + 1), complex)
    out[:, 0] = z
    ki = None if ki_pull is None else np.broadcast_to(np.asarray(ki_pull, float), (M,))
    a2 = None if abs2_ref is None else np.broadcast_to(np.asarray(abs2_ref, float), (M,))
    for k in range(n):
        w = w_mid[:, k]
        if ki is not None:
            wp = w + 2j * ki * (np.abs(z) ** 2 / a2 - 1.0)
            zi = q / wp
            zh = zi + (z - zi) * np.exp(-0.25 * om * wp * h)
            w = w + 2j * ki * (np.abs(zh) ** 2 / a2 - 1.0)
        zi = q / w
        z = zi + (z - zi) * np.exp(-0.5 * om * w * h)
        out[:, k + 1] = z
    return out


def _pulse_states(M=3, n=600, seed=1):
    rng = np.random.default_rng(seed)
    t = np.arange(n) * 2e-8
    w0 = (1 / 6e4 + 2j * rng.uniform(-4e-6, 4e-6, M))[:, None]
    dw = (rng.uniform(1, 4, M) * 1e-6 + 2j * rng.uniform(3, 9, M) * 1e-6)[:, None]
    return w0, w0 + dw * np.exp(-t / 3e-6)[None] * (t > 1e-7)[None]


@pytest.mark.unit
def test_default_is_bit_identical_to_reference_ring_field():
    """Without ``state_nl`` the output equals the reference copy bit for bit, with or without KI."""
    w0, w = _pulse_states()
    z0 = IQC / w0[:, 0]
    a2 = np.abs(z0) ** 2
    for ki in (None, np.array([2e-6, 7e-6, 1.5e-5])):
        kw = {} if ki is None else dict(ki_pull=ki, abs2_ref=a2)
        new = ring_field(w, 2e-8, OM, IQC, z0, **kw)
        ref = _ring_field_reference(w, 2e-8, OM, IQC, z0, **kw)
        np.testing.assert_array_equal(new, ref)


@pytest.mark.unit
def test_zero_nonlinearity_reproduces_ki_only_path():
    """A state_nl that returns zero gives the KI-only result (same predictor), to rounding."""
    w0, w = _pulse_states()
    z0 = IQC / w0[:, 0]
    a2 = np.abs(z0) ** 2
    ki = np.array([2e-6, 7e-6, 1.5e-5])
    a = ring_field(w, 2e-8, OM, IQC, z0, ki_pull=ki, abs2_ref=a2)
    b = ring_field(
        w, 2e-8, OM, IQC, z0, ki_pull=ki, abs2_ref=a2, state_nl=lambda u: np.zeros_like(u)
    )
    np.testing.assert_allclose(b, a, rtol=1e-13, atol=1e-15)


@pytest.mark.unit
def test_state_nl_self_consistent_steady_state():
    """With a loss nonlinearity the steady state satisfies w = w0 + 2i x_KI(u - 1) + dL(u)."""
    w0 = 1 / 6e4 + 2j * 3e-6
    zref = IQC / w0
    a2 = abs(zref) ** 2
    w1 = w0 + 3e-6 + 2j * 4e-6
    xki = 5e-6

    def nl(u):
        return power_dependent_loss(
            u, 2.0e4, tls_A=3.9e-7, tls_nsat=394.0, qp_invQ0=7.3e-9, n_d=120.0
        )

    z = ring_field(
        np.full((1, 6000), w1), 5e-8, OM, IQC, zref, ki_pull=xki, abs2_ref=a2, state_nl=nl
    )[0]
    zf = z[-1]
    u = abs(zf) ** 2 / a2
    wtot = w1 + 2j * xki * (u - 1) + nl(np.array([u]))[0]
    assert zf == pytest.approx(IQC / wtot, rel=1e-6)
    assert u < 0.9  # the state change reduced the stored energy, so the loss term is exercised


@pytest.mark.unit
def test_state_nl_requires_reference():
    with pytest.raises(ValueError):
        ring_field(np.full((1, 3), 1e-5 + 0j), 1e-8, OM, IQC, 0.5, state_nl=lambda u: 0 * u)


@pytest.mark.unit
def test_power_dependent_loss_limits():
    """Vanishes at the reference; TLS loss rises and drive-generated qp loss falls on collapse."""
    n_ref = 2.57e4
    kw = dict(tls_A=3.878e-7, tls_nsat=393.9, qp_invQ0=7.33e-9, n_d=120.3)
    assert power_dependent_loss(1.0, n_ref, **kw) == pytest.approx(0.0, abs=1e-20)
    tls = power_dependent_loss(0.14, n_ref, qp=False, **kw)
    qp = power_dependent_loss(0.14, n_ref, tls=False, **kw)
    both = power_dependent_loss(0.14, n_ref, **kw)
    assert tls > 0 > qp
    assert both == pytest.approx(tls + qp, rel=1e-12)
    # explicit forms: A/sqrt(1 + n/n_s) and (sqrt(1 + n/n_d) - 1)/Q_qp0 (direct channel, r = 0)
    n = 0.14 * n_ref
    assert tls == pytest.approx(
        3.878e-7 * (1 / np.sqrt(1 + n / 393.9) - 1 / np.sqrt(1 + n_ref / 393.9)), rel=1e-12
    )
    assert qp == pytest.approx(
        7.33e-9 * (np.sqrt(1 + n / 120.3) - np.sqrt(1 + n_ref / 120.3)), rel=1e-12
    )
    # heating channel through the package's RT root
    h = power_dependent_loss(0.5, 3.8e4, qp_invQ0=1.31e-6, n_h=1.614e5, tls=False)
    ref = 1.31e-6 * (rt_density_ratio(1.9e4, 1.614e5) - rt_density_ratio(3.8e4, 1.614e5))
    assert h == pytest.approx(ref, rel=1e-12)
