"""D8 -- Time scales, quasi-static validity, critical slowing down and sweep-rate shifts.

Results verified here
---------------------
1. Numbers for an example low-T_c resonator swept on a VNA (f = 4.5 GHz, IFBW 1 kHz,
   4-point averaging):
   energy ring-down tau_U = Q_t/w (~1.8-7.1 us for Q_t = 5e4-2e5); phonons ~ns;
   quasiparticle relaxation tau_qp ~ 0.1-10 ms (D2); VNA dwell per point t_d ~ N_avg/IFBW = 4 ms.
   The field is always slaved (t_d/tau_U > 500); the quasiparticles are quasi-static only if
   t_d >> tau_qp, which holds for tau_qp ~ 0.1 ms but fails for tau_qp ~ 10 ms.
2. Saddle-node normal form tau_0 d(delta)/dt = H_x mu + (H_nn/2) delta^2: the relaxation rate
   of the surviving stable root is sqrt(2 |H_x H_nn mu|)/tau_0 (critical slowing down, exponent
   1/2), verified on the physical heating model.
3. Ramp through a fold at dy0/dt = v: the jump is delayed by
       mu_delay = a1 (tau_0 v)^{2/3} (2/|H_x H_nn|)^{1/3},  a1 = |first zero of Ai| = 2.33811,
   verified (a) on the Riccati normal form and (b) on the physical slaved-field heating model
   (ratio -> 1 as v -> 0, deviation O(v^{1/3})).  For a stepped sweep v ~ step/t_d.
4. Noise-activated early switching: the 1-D potential barrier is
       Delta V = (4/3) |H_x mu|^{3/2}/(|H_nn|/2)^{1/2}  (~ mu^{3/2}),
   so switching occurs a distance mu_early ~ [ (3/4) (|H_nn|/2)^{1/2} D ln(t_d/tau) ]^{2/3}/|H_x|
   before the fold (D = noise intensity of nu); it competes with (and has the opposite sign to)
   the critical-slowing delay.
"""

from __future__ import annotations

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import ai_zeros

F_RES = 4.5e9
IFBW = 1e3
N_AVG = 4


def timescale_table():
    w = 2 * np.pi * F_RES
    out = {}
    for Qt in (5e4, 1e5, 2e5):
        out[f"tau_U(Q_t={Qt:.0e})_us"] = Qt / w * 1e6
    t_d = N_AVG / IFBW
    out["t_d_ms"] = t_d * 1e3
    for tq in (1e-4, 1e-3, 1e-2):
        out[f"t_d/tau_qp(tau_qp={tq * 1e3:g}ms)"] = t_d / tq
    # tau_s = tau_0 w/(2 Q_t0) with tau_0 = (2 - r) tau_qp
    out["tau_s(Q_t0=1e5,tau_qp=0.1ms,r=0.99)"] = (2 - 0.99) * 1e-4 * w / (2 * 1e5)
    return out


def check_timescales():
    tab = timescale_table()
    assert tab["t_d_ms"] == 4.0
    assert tab["tau_U(Q_t=2e+05)_us"] < 10
    assert tab["tau_s(Q_t0=1e5,tau_qp=0.1ms,r=0.99)"] > 3  # D4's time-scale-separation bound
    return {"timescales": tab}


def check_normal_form_symbolic():
    mu, Hx, Hnn, D, tau0 = sp.symbols("mu H_x H_nn D tau_0", positive=True)
    d = sp.Symbol("delta", real=True)
    # orientation with two roots: f = -Hx mu + (Hnn/2) d^2 (roots +-sqrt(2 Hx mu/Hnn))
    f = -Hx * mu + Hnn / 2 * d**2
    roots = sp.solve(sp.Eq(f, 0), d)
    fd = sp.diff(f, d)
    stable = [rt for rt in roots if sp.simplify(fd.subs(d, rt)).could_extract_minus_sign()]
    assert len(stable) == 1
    rate = sp.simplify(-sp.diff(f, d).subs(d, stable[0]) / tau0)
    assert sp.simplify(rate - sp.sqrt(2 * Hx * Hnn * mu) / tau0) == 0
    # potential barrier V = -Int f
    V = -sp.integrate(f, d)
    unstable = [rt for rt in roots if rt != stable[0]][0]
    dV = sp.simplify(V.subs(d, unstable) - V.subs(d, stable[0]))
    barrier = sp.Rational(4, 3) * (Hx * mu) ** sp.Rational(3, 2) / sp.sqrt(Hnn / 2)
    assert sp.simplify(dV - barrier) == 0
    # scaling of the ramp delay: tau0 d' = Hx v t + Hnn d^2/2 -> u' = s + u^2 with
    # t = B s, B = (2 tau0^2/(Hx Hnn v))^(1/3); mu_delay = a1 v B
    v = sp.Symbol("v", positive=True)
    B = (2 * tau0**2 / (Hx * Hnn * v)) ** sp.Rational(1, 3)
    A = 2 * tau0 / (Hnn * B)
    s_, uu = sp.symbols("s u")
    lhs = tau0 * A / B  # coefficient of u'
    assert sp.simplify(lhs - Hx * v * B) == 0 and sp.simplify(lhs - Hnn * A**2 / 2) == 0
    del D, s_, uu
    return {"normal_form": "rate ~ sqrt(mu), barrier ~ mu^(3/2), delay ~ v^(2/3)"}


def check_riccati_constant():
    """u' = s + u^2 from the adiabatic stable branch u = -sqrt(-s) blows up at s = 2.33811."""
    s0 = -12.0

    def blow(t, z):
        return z[0] - 1e6

    blow.terminal = True
    u0 = -np.sqrt(-s0) - 1 / (4 * s0)  # adiabatic branch incl. first correction
    sol = solve_ivp(
        lambda t, z: [t + z[0] ** 2], [s0, 5], [u0], events=blow, rtol=1e-11, atol=1e-12
    )
    s_star = sol.t_events[0][0]
    a1 = -ai_zeros(1)[0][0]
    assert abs(s_star - a1) < 2e-3
    return {"riccati_blowup": float(s_star), "airy_first_zero": float(a1)}


# --------------------------------------------------------------------------------------
# physical model: 1-D slaved-field heating dynamics tau_0 dnu/dt = H(nu; y0)
# --------------------------------------------------------------------------------------
P_DEMO = {"q": 1.0, "beta": 3.0, "lam": 20.0, "r": 0.0}


def H_slaved(nu, y0, p=P_DEMO):
    q, beta, lam, r = p["q"], p["beta"], p["lam"], p["r"]
    u = 1 + q * (nu - 1)
    y = y0 + 0.5 * beta * q * (nu - 1)
    eps = 1 / (u**2 + 4 * y**2)
    return 1 + lam * eps * nu - (1 - r) * nu**2 - r * nu


def _folds(p=P_DEMO):
    q, beta, lam, r = p["q"], p["beta"], p["lam"], p["r"]

    def A_of(e):
        s = lam * e
        nu = ((s - r) + np.sqrt((r - s) ** 2 + 4 * (1 - r))) / (2 * (1 - r))
        return 1 / (1 + q * (nu - 1)) ** 2

    eps_pk = brentq(lambda e: e - A_of(e), 1e-12, 1.0)
    th = np.linspace(-np.pi / 2 + 1e-4, np.pi / 2 - 1e-4, 200001)
    eps = eps_pk * np.cos(th) ** 2
    s = lam * eps
    nu = ((s - r) + np.sqrt((r - s) ** 2 + 4 * (1 - r))) / (2 * (1 - r))
    u = 1 + q * (nu - 1)
    tan = np.sign(th) * np.sqrt(np.maximum(1 / (u**2 * eps) - 1, 0))
    y0 = u * tan / 2 - 0.5 * beta * q * (nu - 1)
    d = np.diff(y0)
    idx = np.where(np.sign(d[1:]) != np.sign(d[:-1]))[0] + 1
    return [(float(nu[i]), float(y0[i])) for i in idx]


def _derivs(nf, yf, h=1e-5):
    Hx = (H_slaved(nf, yf + h) - H_slaved(nf, yf - h)) / (2 * h)
    Hnn = (H_slaved(nf + h, yf) - 2 * H_slaved(nf, yf) + H_slaved(nf - h, yf)) / h**2
    return Hx, Hnn


def check_critical_slowing_physical():
    folds = _folds()
    assert len(folds) == 2
    nf, yf = min(folds)  # lower-nu fold: end of the cold branch on the up-sweep
    Hx, Hnn = _derivs(nf, yf)
    assert Hx > 0 and Hnn > 0  # past the fold (y0 > y_f) H > 0: jump up in nu
    ratios = []
    for mu in (1e-3, 1e-4, 1e-5):
        Y = yf - mu
        # stable root just below nf (H' < 0)
        root = brentq(lambda z, Y=Y: H_slaved(z, Y), 1.0 + 1e-9, nf)
        h = 1e-7
        rate = -(H_slaved(root + h, Y) - H_slaved(root - h, Y)) / (2 * h)
        ratios.append(rate / np.sqrt(2 * Hx * Hnn * mu))
    assert all(abs(r_ - 1) < 0.05 for r_ in ratios)
    assert abs(ratios[-1] - 1) < abs(ratios[0] - 1)
    return {"critical_slowing_rate_ratio": [float(r_) for r_ in ratios]}


def check_ramp_delay_physical():
    folds = _folds()
    nf, yf = min(folds)
    Hx, Hnn = _derivs(nf, yf)
    a1 = -ai_zeros(1)[0][0]
    out = []
    for v in (1e-3, 1e-4, 1e-5):
        Ystart = yf - 0.05
        grid = np.linspace(1.0 + 1e-9, nf, 20001)
        Hv = H_slaved(grid, Ystart)
        k = np.where(np.sign(Hv[1:]) != np.sign(Hv[:-1]))[0][0]
        n0 = brentq(lambda z, Y=Ystart: H_slaved(z, Y), grid[k], grid[k + 1])

        def jumped(t, z):
            return z[0] - (nf + 0.3)

        jumped.terminal = True
        sol = solve_ivp(
            lambda t, z, v=v, Y=Ystart: [H_slaved(z[0], Y + v * t)],
            [0, 0.6 / v],
            [n0],
            events=jumped,
            rtol=1e-10,
            atol=1e-12,
        )
        yj = Ystart + v * sol.t_events[0][0]
        pred = a1 * v ** (2 / 3) * (2 / (Hx * Hnn)) ** (1 / 3)
        out.append(float((yj - yf) / pred))
    assert out[0] < out[1] < out[2] < 1.0 and out[2] > 0.93
    return {"ramp_delay_ratio_v=1e-3,1e-4,1e-5": out, "fold_Hx_Hnn": (float(Hx), float(Hnn))}


def check_stepped_sweep():
    """Step-and-dwell sweep (step dy, dwell t_d, tau_0 = 1): the observed jump lies within a
    step of the continuous-ramp prediction with v = dy/t_d when the delay spans several steps."""
    folds = _folds()
    nf, yf = min(folds)
    Hx, Hnn = _derivs(nf, yf)
    a1 = -ai_zeros(1)[0][0]
    dy, t_d = 2e-4, 2.0
    v = dy / t_d
    pred = a1 * v ** (2 / 3) * (2 / (Hx * Hnn)) ** (1 / 3)
    Y = yf - 0.02
    nu = brentq(lambda z: H_slaved(z, Y), 1.0 + 1e-9, nf)
    jump_at = None
    while Y - yf < 10 * pred:
        sol = solve_ivp(
            lambda t, z, Y=Y: [H_slaved(z[0], Y)], [0, t_d], [nu], rtol=1e-10, atol=1e-12
        )
        nu = sol.y[0, -1]
        if nu > nf + 0.3:
            jump_at = Y
            break
        Y += dy
    assert jump_at is not None
    shift = jump_at - yf
    assert abs(shift - pred) < max(2 * dy, 0.25 * pred)
    return {"stepped_shift": float(shift), "continuous_prediction": float(pred), "step": dy}


def run_all():
    out = {}
    out.update(check_timescales())
    out.update(check_normal_form_symbolic())
    out.update(check_riccati_constant())
    out.update(check_critical_slowing_physical())
    out.update(check_ramp_delay_physical())
    out.update(check_stepped_sweep())
    return out


if __name__ == "__main__":
    import pprint

    pprint.pprint(run_all(), width=110)
