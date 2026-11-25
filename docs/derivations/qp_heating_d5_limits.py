"""D5 -- Limits of the closure: Swenson's KI cubic, and heating without frequency feedback.

Results verified here
---------------------
1. KI only (dx = U/U_KI, Q_t fixed): with y = Q_t x, y0 = Q_t x_g the closure is exactly
       y = y0 + a/(1 + 4 y^2)   <=>   4 y^3 - 4 y0 y^2 + y - (y0 + a) = 0,
       a = 2 Q_t^3 P_g/(Q_c w U_KI),
   the parametric form y0 = tan(theta)/2 - a cos^2(theta) (y = tan(theta)/2), and the
   bifurcation at a_c = 4 sqrt(3)/9 (cos^2 theta = 3/4, y0_c = -sqrt(3)/2, triple root
   y = -1/(2 sqrt 3)), where the cubic discriminant vanishes.
2. No frequency feedback (beta = 0, no KI, TLS constant): for every r in [0, 1) the steady state
   is unique -- ((1-r) nu + r - 1/nu) * [u(nu)^2 + 4 y0^2] = lam is strictly increasing in nu.
3. For r = 0 the closure is exactly Sun et al. (2026b) eq. (8) / Thomas et al. (2020) eq. (73):
       u^4 + 2 a u^3 + (a^2 - u_th^2 + 4 w^2) u^2 - (2 a u_th^2 + gamma) u - (a^2 + 4w^2) u_th^2 = 0
   with u = u_th nu, u_th = Q_c/Q_qp0, a = 1 + Q_c/Q_other, w = Q_c x, gamma = P_g/P_c and
       P_c = Q_qp0 w U_h/(2 Q_c^2),
   which equals Sun's P_c = tau_pb R V Delta n*^2/(4 eta_S tau_l) when U_h is written
   microscopically and eta_S = eta_2D/2 (Sun define Gamma_r = eta_S P_qp/(V Delta), per Delta
   rather than per 2 Delta).  The quartic has exactly one positive root: h(u) = (u - u_th^2/u)
   [(u + a)^2 + 4 w^2] is increasing for u > u_th and negative below.
"""

from __future__ import annotations

import sympy as sp


def check_swenson_cubic():
    Qt, Qc, P, w, UKI, x0 = sp.symbols("Q_t Q_c P omega U_KI x_g", positive=True)
    y = sp.Symbol("y", real=True)
    y0 = Qt * x0
    x = y / Qt
    U = 2 * Qt**2 * P / (Qc * w * (1 + 4 * Qt**2 * x**2))
    closure = x - (x0 + U / UKI)  # x = x_g + U/U_KI
    a = 2 * Qt**3 * P / (Qc * w * UKI)
    cubic = 4 * y**3 - 4 * y0 * y**2 + y - (y0 + a)
    ratio = sp.simplify(sp.together(closure * Qt * (1 + 4 * y**2)) / cubic)
    assert ratio == 1
    return {"swenson_a": "2 Q_t^3 P_g/(Q_c w U_KI)"}


def check_swenson_parametric_and_bifurcation():
    th = sp.Symbol("theta", real=True)
    a, Y0 = sp.symbols("a y0", real=True)
    y = sp.tan(th) / 2
    y0 = sp.tan(th) / 2 - a * sp.cos(th) ** 2
    cubic = 4 * y**3 - 4 * y0 * y**2 + y - (y0 + a)
    assert sp.simplify(cubic) == 0
    # fold: dy0/dtheta = 0  <=>  a = -1/(4 cos^3 sin)
    dy0 = sp.diff(y0, th)
    a_fold = sp.solve(sp.Eq(dy0, 0), a)[0]
    assert sp.simplify(a_fold + 1 / (4 * sp.cos(th) ** 3 * sp.sin(th))) == 0
    c = sp.Symbol("c", positive=True)
    g = c**3 * sp.sqrt(1 - c**2)  # maximise cos^3 |sin|
    c_star = [s for s in sp.solve(sp.diff(g, c), c) if s.is_positive][0]
    assert sp.simplify(c_star**2 - sp.Rational(3, 4)) == 0
    a_c = sp.simplify(1 / (4 * g.subs(c, c_star)))
    assert sp.simplify(a_c - 4 * sp.sqrt(3) / 9) == 0
    # at the cusp the cubic is 4 (y - y_c)^3 with y_c = y0_c/3 = -1/(2 sqrt 3)
    yv = sp.Symbol("y", real=True)
    y0c = -sp.sqrt(3) / 2
    cub_c = 4 * yv**3 - 4 * y0c * yv**2 + yv - (y0c + a_c)
    assert sp.expand(cub_c - 4 * (yv + 1 / (2 * sp.sqrt(3))) ** 3) == 0
    disc = sp.discriminant(4 * yv**3 - 4 * Y0 * yv**2 + yv - (Y0 + a), yv)
    assert sp.simplify(disc.subs({a: a_c, Y0: y0c})) == 0
    return {"swenson_a_c": str(a_c), "swenson_y0_c": str(y0c)}


def check_uniqueness_without_feedback():
    nu, r, q, lam = sp.symbols("nu r q lambda", positive=True)
    y0 = sp.Symbol("y0", real=True)
    f1 = (1 - r) * nu + r - 1 / nu
    u = 1 + q * (nu - 1)
    L = u**2 + 4 * y0**2
    # f1 increasing, zero at nu = 1, negative below; L > 0 and increasing for nu > 0
    assert sp.simplify(sp.diff(f1, nu) - ((1 - r) + 1 / nu**2)) == 0
    assert sp.simplify(f1.subs(nu, 1)) == 0
    assert sp.simplify(sp.diff(L, nu) - 2 * q * u) == 0
    # closure equivalence: (1-r) nu^2 + r nu - 1 = lam eps nu, eps = 1/L
    eq = (1 - r) * nu**2 + r * nu - 1 - lam * nu / L
    assert sp.simplify(eq * L / nu - (f1 * L - lam)) == 0
    return {"no_feedback": "unique root nu > 1 for r in [0,1)"}


def check_sun_quartic_mapping():
    P, Qc, Qo, Qqp0, w, Uh, x = sp.symbols("P Q_c Q_other Q_qp0 omega U_h x", positive=True)
    nu = sp.Symbol("nu", positive=True)
    invQt = 1 / Qc + 1 / Qo + nu / Qqp0
    U = (2 * P / (Qc * w)) / (invQt**2 + 4 * x**2)
    ours = nu**2 - 1 - (U / Uh) * nu  # r = 0
    uth = Qc / Qqp0
    a = 1 + Qc / Qo
    ww = Qc * x
    Pc = Qqp0 * w * Uh / (2 * Qc**2)
    gam = P / Pc
    uu = uth * nu
    quartic = (
        uu**4
        + 2 * a * uu**3
        + (a**2 - uth**2 + 4 * ww**2) * uu**2
        - (2 * a * uth**2 + gam) * uu
        - (a**2 + 4 * ww**2) * uth**2
    )
    # quartic = uth^2 [(u+a)^2 + 4w^2] * ours
    factor = uth**2 * ((uu + a) ** 2 + 4 * ww**2)
    assert sp.simplify(quartic - factor * ours) == 0
    # P_c in microscopic variables
    D, V, R, tpb, tl, etaS, nstar, n0 = sp.symbols(
        "Delta V R tau_pb tau_l eta_S n_star n_0", positive=True
    )
    eta2D = 2 * etaS
    b = tl / (tl + tpb)
    Reff = R * tpb / (tpb + tl)
    Geff = Reff * n0**2  # r = 0
    Uh_micro = D * V * Qqp0 * Geff / (b * eta2D * w)
    Pc_micro = (Qqp0 * w * Uh_micro / (2 * Qc**2)).subs(Qqp0, Qc * nstar / n0)
    Pc_sun = tpb * R * V * D * nstar**2 / (4 * etaS * tl)
    assert sp.simplify(Pc_micro - Pc_sun) == 0
    # single positive root: h(u) = (u - uth^2/u)[(u+a)^2 + 4w^2]
    u_, ut, aa, w2 = sp.symbols("u u_th a w2", positive=True)
    h = (u_ - ut**2 / u_) * ((u_ + aa) ** 2 + 4 * w2)
    dh = sp.diff(h, u_)
    # dh = (1 + uth^2/u^2)[..] + (u - uth^2/u) 2(u+a) > 0 for u > uth
    rest = sp.simplify(dh - (1 + ut**2 / u_**2) * ((u_ + aa) ** 2 + 4 * w2))
    assert sp.simplify(rest - (u_ - ut**2 / u_) * 2 * (u_ + aa)) == 0
    return {"sun_Pc": "Q_qp0 w U_h/(2 Q_c^2)", "eta_S": "eta_2D/2"}


def run_all():
    out = {}
    out.update(check_swenson_cubic())
    out.update(check_swenson_parametric_and_bifurcation())
    out.update(check_uniqueness_without_feedback())
    out.update(check_sun_quartic_mapping())
    return out


if __name__ == "__main__":
    import pprint

    pprint.pprint(run_all(), width=110)
