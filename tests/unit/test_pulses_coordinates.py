"""Unit tests for mkidtools.pulses.coordinates and .loop (coordinate transforms)."""

import numpy as np
import pytest

from mkidtools.models.iq_inversion import s21_from_state
from mkidtools.pulses.coordinates import AnalyticCoordinates, ExactCoordinates, zeta_reference
from mkidtools.pulses.loop import LoopParams, swenson_y_increasing
from mkidtools.pulses.synthetic import double_exponential, raw_from_s21, zeta_trajectory

MKC = {
    "f0": 4.0,
    "qi": 6e5,
    "qc": 2.5e4,
    "xa": -1.3e-5,
    "a_sqrt": 0.75,
    "gain0": 0.026,
    "gain1": 6.0,
    "gain2": -1500.0,
    "phase0": -1.4,
    "phase1": -2000.0,
    "phase2": 0.0,
    "gamma": -0.009,
    "delta": -0.0045,
    "alpha": 1.6,
    "beta": 3.4,
    "fm": 4.00005,
}
F_BIAS = 3.999885e9


@pytest.fixture
def loop():
    return LoopParams.from_mkc(MKC)


@pytest.mark.unit
def test_loop_from_mkc_units(loop):
    assert loop.f_r == pytest.approx(4.0e9, rel=1e-15)
    assert loop.f_m == pytest.approx(4.00005e9, rel=1e-15)
    assert loop.a == pytest.approx(MKC["a_sqrt"] ** 2, rel=1e-15)
    assert LoopParams.from_package(loop.to_dict()) == loop
    with pytest.raises(ValueError):
        LoopParams.from_mkc({**MKC, "phase2": 1.0})


@pytest.mark.unit
@pytest.mark.parametrize("y0", [-3.0, -0.6, -0.2, 0.0, 0.3, 2.0])
@pytest.mark.parametrize("a", [0.0, 0.1, 0.55, 0.9])
def test_swenson_root_is_smallest_real_root(y0, a):
    y = swenson_y_increasing(y0, a)
    r = np.roots([4, -4 * y0, 1, -(y0 + a)])
    expect = np.min(r[np.abs(r.imag) < 1e-9].real) if a else y0
    assert y == pytest.approx(expect, abs=1e-9)


@pytest.mark.unit
def test_x_bias_matches_mkidcalculator_reference(loop):
    # x(f_bias) from mkidcalculator's own Swenson solve (models/nonlinearity.py ``swenson``,
    # increasing branch) for the MKC parameters above
    assert loop.x_bias(F_BIAS) == pytest.approx(-8.995440329656976e-06, rel=1e-9)


def _mkc_phase_diss(z, P, x):
    """mkidcalculator S21.phase_and_dissipation(form='analytic') on calibrated z."""
    q0 = 1 / (1 / P["qi"] + 1 / P["qc"])
    qc, qi, xa = P["qc"], P["qi"], P["xa"]
    i, q = z.real, z.imag
    dx = (q + 2 * qc * xa * (i - 1)) / (2 * qc * np.abs(1 - z) ** 2) - x
    phase = -4 * q0 / (1 + 4 * q0**2 * x**2) * dx
    dqi = (i - np.abs(z) ** 2 + 2 * qc * xa * q) / (qc * np.abs(1 - z) ** 2) - qi**-1
    return phase, -2 * q0 / (1 + 4 * q0**2 * x**2) * dqi


@pytest.mark.unit
def test_analytic_coordinates_match_formula_and_exact_set(loop):
    rng = np.random.default_rng(0)
    inv_qi = 1 / loop.Q_i + rng.normal(0, 3e-6, (4, 300))
    y = loop.x_bias(F_BIAS) + rng.normal(0, 1e-5, (4, 300))
    s21 = s21_from_state(inv_qi, y, loop.Q_c, loop.asym)
    a = AnalyticCoordinates(loop, F_BIAS)(s21)
    p_ref, d_ref = _mkc_phase_diss(s21, MKC, loop.x_bias(F_BIAS))
    np.testing.assert_allclose(a["phase"], p_ref, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(a["dissipation"], d_ref, rtol=1e-12, atol=1e-14)
    # exact relation to set (b): phase = −4q0κ(y − x), dissipation = −2q0κ(1/Qi − 1/Qi_fit)
    x = loop.x_bias(F_BIAS)
    q0 = loop.Q_r
    kap = 1 / (1 + 4 * q0**2 * x**2)
    np.testing.assert_allclose(a["phase"], -4 * q0 * kap * (y - x), rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(
        a["dissipation"], -2 * q0 * kap * (inv_qi - 1 / loop.Q_i), rtol=1e-9, atol=1e-12
    )


@pytest.mark.unit
def test_calibration_round_trip(loop):
    rng = np.random.default_rng(1)
    s21 = 0.3 + 0.2j + rng.normal(0, 0.01, 50) + 1j * rng.normal(0, 0.01, 50)
    raw = raw_from_s21(s21, loop, F_BIAS)
    np.testing.assert_allclose(loop.calibrate(raw, F_BIAS), s21, rtol=1e-12)


def _ki_trajectory(inv_qi, y_qp, Q_c, asym, x_ki, w_op):
    """Self-consistent y = y_qp + x_KI n/n_op with n/n_op = |w_op|²/|w|² (static)."""
    y = y_qp + x_ki
    for _ in range(400):
        w = inv_qi + 1 / Q_c + 2j * y
        y_new = y_qp + x_ki * np.abs(w_op) ** 2 / np.abs(w) ** 2
        if np.max(np.abs(y_new - y)) < 1e-17:
            break
        y = 0.5 * (y + y_new)
    return y


@pytest.mark.unit
def test_exact_coordinates_round_trip_with_ki(loop):
    """Synthetic S21 with a KI shift slaved to the stored energy: Y and Xqp are recovered."""
    Q_c, asym = loop.Q_c, loop.asym
    q_r = loop.Q_r
    t = np.arange(800) * 1.25e-6
    s = double_exponential(t, 200e-6, 2e-6, 40e-6)
    inv_qi0, yqp0 = 1 / loop.Q_i, -0.4 / q_r
    x_ki = 0.15 / q_r
    w_op = complex(inv_qi0 + 1 / Q_c, 2 * (yqp0 + x_ki))
    w_op = complex(inv_qi0 + 1 / Q_c, 2 * _ki_trajectory(inv_qi0, yqp0, Q_c, asym, x_ki, w_op))
    for _ in range(50):  # operating point consistent with itself
        y_op = _ki_trajectory(inv_qi0, yqp0, Q_c, asym, x_ki, w_op)
        w_op = complex(inv_qi0 + 1 / Q_c, 2 * y_op)
    d_inv_qi = 4e-6 * s
    d_yqp = 6e-6 * s
    inv_qi = inv_qi0 + d_inv_qi
    y = _ki_trajectory(inv_qi, yqp0 + d_yqp, Q_c, asym, x_ki, w_op)
    s21 = s21_from_state(inv_qi, y, Q_c, asym)
    zeta_op = complex(1 - s21_from_state(inv_qi0, y_op, Q_c, asym))
    tr = ExactCoordinates(Q_c, asym, F_BIAS, 0.8e6, zeta_op, x_ki, dynamic=False)
    out = tr(s21)
    np.testing.assert_allclose(out["Y"], 1e6 * d_inv_qi, atol=1e-9)
    np.testing.assert_allclose(out["Xqp"], 1e6 * d_yqp, atol=1e-8)
    np.testing.assert_allclose(out["X"], 1e6 * (y - y_op), atol=1e-9)
    assert np.max(np.abs(out["dn"])) > 0.01  # the stored energy really changes
    assert zeta_reference(1 - np.full(10, zeta_op)) == pytest.approx(zeta_op)


@pytest.mark.unit
def test_dynamic_inversion_removes_ring_down_lag(loop):
    """Exact ring-down trajectory sampled at 0.8 MHz: dynamic ≪ static error after the rise."""
    Q_c, asym = loop.Q_c, loop.asym
    fs, sub = 0.8e6, 50
    h = 1 / fs / sub
    tf = np.arange(300 * sub) * h
    s = double_exponential(tf, 100.5 / fs, 0.0, 40e-6)
    w_op = (1 + 0.5j) / loop.Q_r
    w = w_op + 0.5 * abs(w_op) * s * (0.25 + 1j) / np.hypot(0.25, 1)
    zeta = zeta_trajectory(w, Q_c, asym, F_BIAS, h)[::sub]
    ws = w[::sub]
    ts = tf[::sub] - 100.5 / fs
    tr = ExactCoordinates(Q_c, asym, F_BIAS, fs, complex(zeta[0]), 0.0, dynamic=True)
    out = tr(1 - zeta)
    true_y = 1e6 * (ws - ws[0]).real
    peak = np.max(np.abs(true_y))
    for t0, t1, tol in ((4e-6, 60e-6, 0.06), (10e-6, 60e-6, 0.01)):
        sel = (ts > t0) & (ts < t1)
        err_s = np.max(np.abs(out["Y"][sel] - true_y[sel]))
        err_d = np.max(np.abs(out["Y_dyn"][sel] - true_y[sel]))
        assert err_d < 0.25 * err_s
        assert err_d < tol * peak


@pytest.mark.unit
def test_geometric_coordinates_circle_and_small_signal(loop):
    """Θ₁/D₁: zero Θ₁ at ζ_op, exact circle geometry, and Zobrist's Eq. 5 small-signal limit."""
    from mkidtools.pulses.coordinates import GeometricCoordinates

    x0 = loop.x_bias(F_BIAS)
    s21_op = s21_from_state(np.array([1 / loop.Q_i]), np.array([x0]), loop.Q_c, loop.asym)[0]
    zeta_op = 1 - s21_op
    g = GeometricCoordinates(loop, zeta_op, F_BIAS)
    q0 = loop.Q_r
    c = complex(q0 / (2 * loop.Q_c), -q0 * loop.x_a)
    assert g.c == pytest.approx(c, rel=1e-15) and g.r == pytest.approx(abs(c), rel=1e-15)
    op = g(np.array([s21_op]))
    assert op["theta1"][0] == pytest.approx(0.0, abs=1e-12)
    # on the loop (resonance at the static Q_i): D1 = 0 for any detuning
    ys = x0 + np.linspace(-3e-5, 3e-5, 7)
    on = g(s21_from_state(np.full(ys.size, 1 / loop.Q_i), ys, loop.Q_c, loop.asym))
    np.testing.assert_allclose(on["d1"], 0.0, atol=1e-10)
    # small-signal: Θ₁ ≈ −4Q κ δx, D₁ ≈ −2Q κ δ(1/Q_i), κ = 1/(1+4Q²x²)
    kap = 1 / (1 + 4 * q0**2 * x0**2)
    dx, dq = 1e-9, 1e-10
    sig = g(s21_from_state(np.array([1 / loop.Q_i + dq]), np.array([x0 + dx]), loop.Q_c, loop.asym))
    assert sig["theta1"][0] == pytest.approx(-4 * q0 * kap * dx, rel=2e-2)
    assert sig["d1"][0] == pytest.approx(-2 * q0 * kap * dq, rel=2e-2)
    # and it agrees with the analytic set (a) to first order
    a = AnalyticCoordinates(loop, F_BIAS)(
        s21_from_state(np.array([1 / loop.Q_i + dq]), np.array([x0 + dx]), loop.Q_c, loop.asym)
    )
    assert sig["theta1"][0] == pytest.approx(a["phase"][0], rel=2e-2)
    assert g.describe()["D1_at_op"] == pytest.approx(0.0, abs=1e-10)
