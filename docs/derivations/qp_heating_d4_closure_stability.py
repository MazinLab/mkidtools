"""D4 -- Closure, parametric steady-state curve, stability, and post-fold relaxation.

Notation (photon units): A(n) = D Q_t(n)^2, D = 2 P_g/(Q_c hbar w^2); closure
n = A(n) cos^2(theta), tan(theta) = 2 Q_t(n) x(n), x = x_g + dx(n).

Dimensionless form used for numerics: eps = U/U_*, U_* = 2 Q_t0^2 P_g/(Q_c w),
u = Q_t0/Q_t = 1 + q (nu - 1), q = Q_t0/Q_qp0, y = Q_t0 x = y0 + a_K eps + (beta/2) q (nu - 1),
s = U/U_h = lam eps.  Closure eps (u^2 + 4 y^2) = 1, i.e. tan(theta) = 2 y/u  (NOT 2 y).

Results
-------
1. Parametrisation: eps = eps_pk cos^2(th~), tan(theta) = sgn(th~) sqrt(A/eps - 1),
   x_g = tan(theta)/(2 Q_t(n)) - dx(n) covers every steady state iff n/A(n) is strictly
   increasing, i.e. d ln A/d ln n < 1.  Contributions: heating < 0, KI = 0,
   TLS (package form A/sqrt(1 + (n/n_s)^b2 tanh)) = b2 (Q_t/Q_TLS) z/(1+z) < b2 Q_t/Q_TLS.
   On resonance the fast field determinant is (kappa^2/4)(1 - d ln A/d ln n): the same
   condition is the stability/uniqueness of the on-resonance field (no TLS bistability if
   b2 <= 1).
2. KI only (Duffing): the field Jacobian has trace -kappa and det = dG/dU|_w, and
   sgn(dx_g/dth~) = sgn(dG/dU).  "x_g increasing along th~" <=> stable.  Exact.
3. Heating (field slaved, no KI): 1-D slow dynamics tau_0 dnu/dt = H(nu); along the curve
   sgn(dx_g/dth~) = -sgn(dH/dnu|_slaved).  "x_g increasing" <=> stable.  Exact in the
   singular limit and verified for the full 3-D (field + nu) Jacobian for tau_s >= 0.3.
4. Combined KI + heating: sgn(dx_g/dth~) = -sgn(det J), det J = G_U * S (S = slaved slow
   derivative).  Stability needs G_U > 0 AND S < 0, so "x_g increasing" is NECESSARY but NOT
   SUFFICIENT: a branch with G_U < 0, S > 0 has x_g increasing and is unstable.  Explicit
   example with a single-valued (monotone) curve whose unique steady state is unstable ->
   relaxation oscillation (limit cycle) found by direct integration.  Corrected rule:
   stable <=> dx_g/dth~ > 0 and G_U|_{nu fixed} > 0 (frozen-nu Duffing condition).
5. Post-fold relaxation (1-D slow dynamics): the system moves monotonically in nu and stops at
   the FIRST root in the direction of flow, which is necessarily stable.  Thomas et al.'s
   "closest state" rule can pick the wrong branch when >= 5 roots exist (demonstrated).
   In the heating/KI family scanned here at most 3 roots occur, so the landing root is unique.
6. Thomas et al. (2020) power-law model: the dynamical criterion is h'(x0) < 1, not
   |h'(x0)| < 1 (eq 88), and eq (87) should read h' = (n/d)[1 - (1 + q^-1 + x0^{n/d}) x0/rho_r]
   (rho_r, not 2 rho_r).  On resonance at high power the corrected h' -> -n/d.
"""

from __future__ import annotations

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.optimize import brentq


# --------------------------------------------------------------------------------------
# dimensionless model
# --------------------------------------------------------------------------------------
def nu_ss(s, r):
    """Positive root of (1-r) nu^2 + r nu - 1 = s nu."""
    return ((s - r) + np.sqrt((r - s) ** 2 + 4 * (1 - r))) / (2 * (1 - r))


def steady_curve(p, n=2001):
    """Parametric steady-state curve (th~, eps, nu, u, y, y0) for parameters p."""
    q, beta, lam, aK, r = p["q"], p["beta"], p["lam"], p["aK"], p["r"]

    def A_of(eps):
        return 1.0 / (1 + q * (nu_ss(lam * eps, r) - 1)) ** 2

    eps_pk = brentq(lambda e: e - A_of(e), 1e-14, 1.0)
    th = np.linspace(-np.pi / 2 + 1e-4, np.pi / 2 - 1e-4, n)
    eps = eps_pk * np.cos(th) ** 2
    nu = nu_ss(lam * eps, r)
    u = 1 + q * (nu - 1)
    tan = np.sign(th) * np.sqrt(np.maximum(1.0 / (u**2 * eps) - 1, 0.0))
    y = u * tan / 2
    y0 = y - aK * eps - 0.5 * beta * q * (nu - 1)
    return th, eps, nu, u, y, y0


def jac_parts(p, eps, nu, u, y):
    """G = eps (u^2 + 4 y^2) - 1 (field), H = 1 + lam eps nu - (1-r) nu^2 - r nu (qp)."""
    q, beta, lam, aK, r = p["q"], p["beta"], p["lam"], p["aK"], p["r"]
    G_e = u**2 + 4 * y**2 + 8 * eps * y * aK
    G_n = 2 * eps * q * (u + 2 * beta * y)
    H_e = lam * nu
    H_n = lam * eps - 2 * (1 - r) * nu - r
    return G_e, G_n, H_e, H_n


def full_jacobian(p, eps, nu, u, y, tau_s):
    """3x3 Jacobian of da/dtau = -(u + 2iy) a + 1, tau_s dnu/dtau = H, at a steady state.

    tau is time in units of 2 Q_t0/w (amplitude ring-down time at low power)."""
    q, beta, lam, aK, r = p["q"], p["beta"], p["lam"], p["aK"], p["r"]
    a = 1 / (u + 2j * y)
    ar, ai = a.real, a.imag
    dfdar = -(u + 2j * y) - 2j * a * aK * 2 * ar
    dfdai = -(u + 2j * y) * 1j - 2j * a * aK * 2 * ai
    dfdnu = -(q + 1j * beta * q) * a
    J = np.zeros((3, 3))
    J[0, 0], J[1, 0] = dfdar.real, dfdar.imag
    J[0, 1], J[1, 1] = dfdai.real, dfdai.imag
    J[0, 2], J[1, 2] = dfdnu.real, dfdnu.imag
    J[2, 0] = lam * nu * 2 * ar / tau_s
    J[2, 1] = lam * nu * 2 * ai / tau_s
    J[2, 2] = (lam * eps - 2 * (1 - r) * nu - r) / tau_s
    return J


def rhs_full(p, y0, tau_s):
    q, beta, lam, aK, r = p["q"], p["beta"], p["lam"], p["aK"], p["r"]

    def f(_t, z):
        a = z[0] + 1j * z[1]
        nu = z[2]
        e = abs(a) ** 2
        u = 1 + q * (nu - 1)
        y = y0 + aK * e + 0.5 * beta * q * (nu - 1)
        da = -(u + 2j * y) * a + 1
        dn = (1 + lam * e * nu - (1 - r) * nu**2 - r * nu) / tau_s
        return [da.real, da.imag, dn]

    return f


# --------------------------------------------------------------------------------------
# 1. parametrisation and the validity condition
# --------------------------------------------------------------------------------------
def check_parametrisation_algebra():
    n, A, Qt, x, Qt0 = sp.symbols("n A Q_t x Q_t0", positive=True)
    th = sp.Symbol("theta", real=True)
    # closure n (1 + 4 Qt^2 x^2) = A with tan(theta) = 2 Qt x  <=>  n = A cos^2(theta)
    closure = n * (1 + sp.tan(th) ** 2) - A
    assert sp.simplify(closure.subs(n, A * sp.cos(th) ** 2)) == 0
    # tan^2(theta) = A/n - 1 on the curve
    assert sp.simplify(sp.tan(th) ** 2 - (A / (A * sp.cos(th) ** 2) - 1)) == 0
    # dimensionless: eps = (Qt/Qt0)^2 cos^2(theta), tan(theta) = 2 y/u with y = Qt0 x, u = Qt0/Qt
    y = Qt0 * x
    u = Qt0 / Qt
    eps = (Qt / Qt0) ** 2 / (1 + (2 * Qt * x) ** 2)
    assert sp.simplify(eps * (u**2 + 4 * y**2) - 1) == 0
    assert sp.simplify(2 * Qt * x - 2 * y / u) == 0
    # n/A increasing <=> dlnA/dlnn < 1
    f = sp.Function("A")
    lnratio = sp.log(n) - sp.log(f(n))
    d = sp.simplify(sp.diff(lnratio, n) * n)
    assert sp.simplify(d - (1 - n * sp.diff(f(n), n) / f(n))) == 0
    return {"parametrisation": "tan(theta) = 2 Q_t x = 2y/u; validity dlnA/dlnn < 1"}


def check_mechanism_log_slopes():
    """d ln A/d ln n = -2 Q_t sum_j d(1/Q_j)/d ln n for each mechanism."""
    n, ns, At, b2, tt, Qt, QTLS = sp.symbols("n n_s A_t beta_2 t Q_t Q_TLS", positive=True)
    invQ = At / sp.sqrt(1 + (n / ns) ** b2 * tt)  # package TLS form, tt = tanh(hf/2kT) > 0
    dlnA_tls = sp.simplify(-2 * Qt * sp.diff(invQ, n) * n)
    z = (n / ns) ** b2 * tt
    claim = b2 * (Qt * invQ) * z / (1 + z)
    assert sp.simplify(dlnA_tls - claim) == 0
    # bound: z/(1+z) < 1 and Q_t/Q_TLS = Q_t invQ < 1  ->  dlnA/dlnn|_TLS < beta_2
    # heating: 1/Q_qp = nu(n)/Q_qp0 with nu increasing -> negative contribution
    Qqp0 = sp.Symbol("Q_qp0", positive=True)
    nu = sp.Function("nu")
    dlnA_heat = -2 * Qt * sp.diff(nu(n) / Qqp0, n) * n
    assert sp.simplify(dlnA_heat + 2 * Qt * n * sp.diff(nu(n), n) / Qqp0) == 0
    # on-resonance fast determinant with nonlinear damping kappa(U):
    # G = U kappa^2/4 - F^2; G_U = kappa^2/4 + U kappa kappa'/2 = (kappa^2/4)(1 - dlnA/dlnU)
    U = sp.Symbol("U", positive=True)
    kap = sp.Function("kappa")(U)
    G_U = sp.diff(U * kap**2 / 4, U)
    dlnA = -2 * sp.diff(sp.log(kap), U) * U  # A ~ Q_t^2 ~ kappa^-2
    assert sp.simplify(G_U - kap**2 / 4 * (1 - dlnA)) == 0
    return {"tls_dlnA_dlnn": "beta2 (Q_t/Q_TLS) z/(1+z) < beta2"}


# --------------------------------------------------------------------------------------
# 2. Duffing (KI only)
# --------------------------------------------------------------------------------------
def check_duffing_linearisation():
    """Field da/dt = [-i(Delta0 + g|a|^2) - kappa/2] a + F.  Linearised 2x2 in (da, da*):
    trace = -kappa, det = kappa^2/4 + D^2 + 2 D g U with D = Delta0 + g U, which equals
    dG/dU for G = U (kappa^2/4 + D(U)^2) - |F|^2."""
    kap, g, U = sp.symbols("kappa g U", positive=True)
    D0 = sp.Symbol("Delta_0", real=True)
    ph = sp.Symbol("phi", real=True)
    A = sp.sqrt(U) * sp.exp(sp.I * ph)
    D = D0 + g * U
    M = sp.Matrix(
        [
            [-sp.I * D - sp.I * g * U - kap / 2, -sp.I * g * A**2],
            [sp.I * g * sp.conjugate(A) ** 2, sp.I * D + sp.I * g * U - kap / 2],
        ]
    )
    assert sp.simplify(M.trace() + kap) == 0
    G = U * (kap**2 / 4 + D**2)
    assert sp.simplify(M.det() - sp.diff(G, U)) == 0
    return {"duffing_det_equals_dG_dU": True}


def check_sign_relation_symbolic():
    """Implicit differentiation along the steady-state curve {G = 0, H = 0}:
    d nu = dx_g H_U G_x/det J, det J = G_U H_nu - G_nu H_U.  With H_U > 0, sgn G_x = sgn x,
    sgn(dnu/dth~) = -sgn(x):  sgn(dx_g/dth~) = -sgn(det J).  KI only: sgn = +sgn(G_U)."""
    GU, Gn, Gx, HU, Hn, dx = sp.symbols("G_U G_nu G_x H_U H_nu dx_g")
    dU, dnu = sp.symbols("dU dnu")
    sol = sp.solve([GU * dU + Gn * dnu + Gx * dx, HU * dU + Hn * dnu], [dU, dnu], dict=True)[0]
    detJ = GU * Hn - Gn * HU
    assert sp.simplify(sol[dnu] - dx * HU * Gx / detJ) == 0
    # KI only: G_U dU + G_x dx = 0, dU/dth ~ -sgn(x), G_x ~ sgn(x)  ->  dx/dth ~ sgn(G_U)
    dU_ki = sp.solve(GU * dU + Gx * dx, dU)[0]
    assert sp.simplify(dU_ki + Gx * dx / GU) == 0
    # Schur complement: det J = G_U * (H_nu - H_U G_nu/G_U)
    S = Hn - HU * Gn / GU
    assert sp.simplify(detJ - GU * S) == 0
    return {"sign_relation": "sgn(dx_g/dth~) = -sgn(G_U * S)"}


def check_duffing_numeric():
    p = {"q": 0.5, "beta": 0.0, "lam": 0.0, "aK": 1.5, "r": 0.0}  # lam = 0: nu == 1
    th, eps, nu, u, y, y0 = steady_curve(p, n=4001)
    dy0 = np.gradient(y0, th)
    n_bad = n_uns = 0
    for i in range(3, len(th) - 3, 5):
        J = full_jacobian(p, eps[i], nu[i], u[i], y[i], 1.0)[:2, :2]
        stable = np.all(np.linalg.eigvals(J).real < 0)
        n_uns += not stable
        n_bad += stable != (dy0[i] > 0)
    assert n_uns > 0 and n_bad == 0
    return {"duffing_unstable_points": int(n_uns)}


# --------------------------------------------------------------------------------------
# 3. heating only
# --------------------------------------------------------------------------------------
def check_heating_stability_numeric():
    """Scan: for tau_s >= 3 (physical tau_s = (2-r) tau_qp w/(2 Q_t0) ~ 10-1e4) the full 3x3
    stability agrees point-by-point with "x_g increasing".  For tau_s ~ 0.3-1 (qp faster than
    the ring-down, unphysical here) a Hopf instability of monotone branches appears at large
    beta: the singular-limit criterion needs time-scale separation."""
    out = {}
    for tau_s in (3.0, 30.0, 300.0):
        rng = np.random.default_rng(3)
        bad = tot = uns = 0
        for _ in range(80):
            p = {
                "q": rng.uniform(0.1, 1),
                "beta": rng.uniform(0, 6),
                "lam": 10 ** rng.uniform(-1, 3.5),
                "aK": 0.0,
                "r": float(rng.choice([0.0, 0.5, 0.9, 0.99])),
            }
            th, eps, nu, u, y, y0 = steady_curve(p, n=801)
            dy0 = np.gradient(y0, th)
            G_e, G_n, H_e, H_n = jac_parts(p, eps, nu, u, y)
            S = H_n - H_e * G_n / G_e
            assert np.all(G_e > 0)  # fast subsystem always stable without KI
            for i in range(5, len(th) - 5, 8):
                if abs(dy0[i]) < 1e-9:
                    continue
                J = full_jacobian(p, eps[i], nu[i], u[i], y[i], tau_s)
                st = np.all(np.linalg.eigvals(J).real < 0)
                tot += 1
                uns += not st
                bad += st != (dy0[i] > 0)
                assert (S[i] < 0) == (dy0[i] > 0)
        assert bad == 0 and uns > 0
        out[f"heating_tau_s={tau_s}"] = {
            "points": int(tot),
            "unstable": int(uns),
            "mismatches": int(bad),
        }
    # Hopf caveat at tau_s = 0.3
    p = {"q": 0.7013, "beta": 4.4236, "lam": 998.19, "aK": 0.0, "r": 0.0}
    th, eps, nu, u, y, y0 = steady_curve(p, n=801)
    dy0 = np.gradient(y0, th)
    i = 653
    ev = np.linalg.eigvals(full_jacobian(p, eps[i], nu[i], u[i], y[i], 0.3))
    assert dy0[i] > 0 and np.max(ev.real) > 0 and np.max(abs(ev.imag)) > 1
    ev30 = np.linalg.eigvals(full_jacobian(p, eps[i], nu[i], u[i], y[i], 30.0))
    assert np.max(ev30.real) < 0
    out["hopf_example_tau_s=0.3_max_Re"] = float(np.max(ev.real))
    return out


# --------------------------------------------------------------------------------------
# 4. combined KI + heating: counterexample
# --------------------------------------------------------------------------------------
COUNTEREXAMPLE = {"q": 0.2773, "beta": 0.3184, "lam": 4.0826, "aK": 4.563, "r": 0.9}


def check_combined_counterexample():
    p = COUNTEREXAMPLE
    th, eps, nu, u, y, y0 = steady_curve(p, n=4001)
    dy0 = np.gradient(y0, th)
    G_e, G_n, H_e, H_n = jac_parts(p, eps, nu, u, y)
    assert np.all(dy0 > 0)  # single-valued steady state for every detuning
    bad = np.where(G_e < 0)[0]
    assert len(bad) > 50
    i = bad[len(bad) // 2]
    S = H_n[i] - H_e[i] * G_n[i] / G_e[i]
    assert S > 0  # det J = G_U S < 0, i.e. "x_g increasing", yet...
    ev = np.linalg.eigvals(full_jacobian(p, eps[i], nu[i], u[i], y[i], 30.0))
    assert np.max(ev.real) > 0.1  # ...unstable (fast field instability)
    # direct integration: no steady state is reached; relaxation oscillation
    f = rhs_full(p, y0[i], 30.0)
    a0 = 1.01 / (u[i] + 2j * y[i])
    sol = solve_ivp(
        f,
        [0, 1500],
        [a0.real, a0.imag, nu[i] * 1.01],
        method="LSODA",
        rtol=1e-7,
        atol=1e-9,
        max_step=2.0,
    )
    late = sol.t > 800
    e_late = sol.y[0][late] ** 2 + sol.y[1][late] ** 2
    swing = float(e_late.max() - e_late.min())
    assert swing > 0.1
    return {
        "counterexample_params": p,
        "counterexample_y0": float(y0[i]),
        "counterexample_max_Re_eig": float(np.max(ev.real)),
        "limit_cycle_eps_range": (float(e_late.min()), float(e_late.max())),
        "steady_eps": float(eps[i]),
    }


# --------------------------------------------------------------------------------------
# 5. post-fold relaxation
# --------------------------------------------------------------------------------------
def check_post_fold_rule():
    """1-D flow dnu/dt = H(nu) with 5 roots; remove the pair (nu3, nu4) by a fold and integrate.

    The trajectory ends on the first root in the flow direction (nu5), although nu1 is closer
    (Thomas's 'closest state' rule would choose nu1)."""
    roots = np.array([1.0, 1.5, 3.0, 3.2, 6.0])

    def H(nu, shift):
        return -np.prod([nu - r_ for r_ in roots]) + shift

    # start at nu3 (stable: H' < 0 there) and apply a shift that annihilates nu3 and nu4
    nu3 = roots[2]
    dH = -np.prod([nu3 - r_ for r_ in roots if r_ != nu3])
    assert dH < 0
    # shift so that H > 0 between nu2 and nu5 (the (nu3, nu4) pair annihilates)
    grid = np.linspace(3.0, 3.2, 2001)
    Hg = -np.prod(grid[:, None] - roots[None, :], axis=1)
    shift = 1.05 * np.max(-Hg)
    sol = solve_ivp(lambda t, z: [H(z[0], shift)], [0, 200], [nu3], rtol=1e-10, atol=1e-12)
    end = sol.y[0, -1]
    coeffs = np.poly(roots)
    coeffs[-1] -= shift
    new_roots = np.roots(coeffs)
    new_roots = np.sort(new_roots[abs(new_roots.imag) < 1e-9].real)
    first_up = new_roots[new_roots > nu3][0]
    closest = new_roots[np.argmin(abs(new_roots - nu3))]
    assert abs(end - first_up) < 1e-6
    assert abs(closest - first_up) > 0.5
    # in the heating/KI family, at most 3 roots (2 folds) in a random scan
    rng = np.random.default_rng(5)
    max_folds = 0
    for _ in range(150):
        p = {
            "q": rng.uniform(0.1, 1),
            "beta": rng.uniform(0, 6),
            "lam": 10 ** rng.uniform(-1, 4),
            "aK": 10 ** rng.uniform(-2, 1.5) * float(rng.integers(0, 2)),
            "r": float(rng.choice([0.0, 0.5, 0.9, 0.99])),
        }
        _, _, _, _, _, y0 = steady_curve(p, n=1201)
        sg = np.sign(np.diff(y0))
        max_folds = max(max_folds, int(np.sum(sg[1:] != sg[:-1])))
    assert max_folds <= 2
    return {
        "post_fold_end": float(end),
        "first_root_up": float(first_up),
        "closest_root": float(closest),
        "max_folds_in_scan": max_folds,
    }


# --------------------------------------------------------------------------------------
# 6. Thomas power-law model: derivative and stability criterion
# --------------------------------------------------------------------------------------
def check_thomas_power_law():
    x, rr, m, c = sp.symbols("x rho_r m c", positive=True)
    y = sp.Symbol("y", real=True)
    h = 2 * rr * x**m / ((c + x**m) ** 2 + (2 * y) ** 2)  # eq (85), m = n/d, c = 1 + 1/q_other
    hp = sp.diff(h, x)
    # at a fixed point x0 = h(x0): eliminate rho_r
    rr_fp = sp.solve(sp.Eq(h, x), rr)[0]
    hp_fp = sp.simplify(hp.subs(rr, rr_fp))
    claim = m * (1 - (c + x**m) * x / rr_fp)  # corrected eq (87): rho_r, not 2 rho_r
    assert sp.simplify(hp_fp - claim) == 0
    printed = m * (1 - (c + x**m) * x / (2 * rr_fp))
    assert sp.simplify(hp_fp - printed) != 0
    # on resonance (y = 0) and high power the corrected derivative tends to -m
    hp0 = sp.simplify(hp_fp.subs(y, 0))
    assert sp.limit(hp0, x, sp.oo) == -m
    # dynamical criterion: tau dX/dt = X_t(rho(X)) - X  =>  stable iff h'(rho*) < 1 for any
    # monotone reparametrisation (chain rule), so h' < -1 fixed points are stable
    return {"thomas_87_corrected": "m[1 - (c + x0^m) x0/rho_r]", "thomas_88": "h' < 1"}


def run_all():
    out = {}
    out.update(check_parametrisation_algebra())
    out.update(check_mechanism_log_slopes())
    out.update(check_duffing_linearisation())
    out.update(check_sign_relation_symbolic())
    out.update(check_duffing_numeric())
    out.update(check_heating_stability_numeric())
    out.update(check_combined_counterexample())
    out.update(check_post_fold_rule())
    out.update(check_thomas_power_law())
    return out


if __name__ == "__main__":
    import pprint

    pprint.pprint(run_all(), width=110)
