"""D6 -- Bistability criterion for combined Kerr-like pull and nonlinear damping.

Linear model: eps [(1 + b eps)^2 + 4 (y0 + a eps)^2] = 1, eps = U/U_*, U_* = 2 Q_t0^2 P_g/(Q_c w),
y = Q_t0 x.  With k = 2a/b, u = 1 + b eps, t = 2 y0 - k the closure is
    g(u) = (u - 1)[(1 + k^2) u^2 + 2 t k u + t^2] = b.

Results verified here
---------------------
1. Cusp (g' = g'' = 0 at u > 1) exists iff k > sqrt(3):
       u_c - 1 = s_c = 2/[sqrt(3) (k - sqrt 3)],
       2 y0_c = -(1 + sqrt(3) k)/(k - sqrt 3) = -[4k + sqrt(3)(k^2+1)]/(k^2 - 3),
       b_c = 8 (1 + k^2)/[3 sqrt(3) (k - sqrt 3)^3],   a_c = k b_c/2.
   The alternative closed form (t_c = [4k + sqrt3 (k^2+1)]/(k^2-3), s = 2(k t_c - 1)/
   [3(k^2+1)], b_c = s[(1+s)^2 + (t_c - k s)^2], y_c = -t_c/2) is CORRECT and identical.
   k -> inf, b -> 0: a_c -> 4 sqrt(3)/9, y0_c -> -sqrt(3)/2 (Swenson).
   Q_t at the cusp: Q_t,c/Q_t0 = 1/u_c = (k - sqrt 3)/(k - 1/sqrt 3).
2. Heating: the pull and the damping are both proportional to (nu - 1):
   Q_t0/Q_t = 1 + w, 2 Q_t0 dx_qp = beta w, w = q (nu - 1), q = Q_t0/Q_qp0.  In the regime where
   nu is linear in U this is the linear model with k = beta (for any offset).
3. Exact heating-only criterion for arbitrary nu(s): bistability for some detuning and power iff
       beta^2 > z^2 + 2 z  for some nu > 1,   z = s'(nu) (1 + q(nu - 1)) / (q s(nu)),
   s(nu) = (1-r) nu + r - 1/nu (the inverse of the RT steady state).  For r = 0 and q <= 1,
   z > 1 for all finite nu, so the threshold is exactly beta_c = sqrt(3) (approached only in
   the linear, large-nu regime): the small-s crossover does NOT lower it.  For r > 0, z dips
   below 1 at large nu and beta_c(r, q) < sqrt(3); beta_c -> 0 as r -> 1.
   A pure power law eps ~ w^m has beta_c = sqrt(m^2 + 2m): a sqrt-regime (m = 2) would RAISE
   the threshold to 2 sqrt 2, not lower it; the RT form with P_qp ~ n_qp U has no such regime.
4. Full r = 0 RT cusp computed numerically vs beta and q (table); the hafnium example of D3
   (beta ~ 2.04-2.06 exact, 2.28 Gao) is above sqrt(3), but the cusp requires Q_t to fall to
   ~0.3-0.4 of Q_t0 (q = 1).
"""

from __future__ import annotations

import numpy as np
import sympy as sp

SQ3 = np.sqrt(3.0)


# --------------------------------------------------------------------------------------
# 1. closed-form cusp
# --------------------------------------------------------------------------------------
def check_cusp_closed_form():
    u, k, t, b = sp.symbols("u k t b", real=True)
    g = (u - 1) * ((1 + k**2) * u**2 + 2 * t * k * u + t**2)
    # equivalence with the eps form
    eps, y0, a = sp.symbols("epsilon y0 a", real=True)
    orig = eps * ((1 + b * eps) ** 2 + 4 * (y0 + a * eps) ** 2)
    sub = orig.subs({eps: (u - 1) / b, a: k * b / 2, y0: (t + k) / 2})
    assert sp.simplify(sub * b - g) == 0
    kk = sp.Symbol("k", positive=True)
    tc = -(1 + kk**2) / (kk - sp.sqrt(3))
    uc = (kk - 1 / sp.sqrt(3)) / (kk - sp.sqrt(3))
    gk = g.subs(k, kk)
    for der in (sp.diff(gk, u), sp.diff(gk, u, 2)):
        assert sp.simplify(der.subs({t: tc, u: uc})) == 0
    bc = sp.simplify(gk.subs({t: tc, u: uc}))
    bc_claim = 8 * (1 + kk**2) / (3 * sp.sqrt(3) * (kk - sp.sqrt(3)) ** 3)
    assert sp.simplify(bc - bc_claim) == 0
    y0c = sp.simplify((tc + kk) / 2)
    assert sp.simplify(y0c + (1 + sp.sqrt(3) * kk) / (2 * (kk - sp.sqrt(3)))) == 0
    # all cusp solutions of g' = g'' = 0: t = K/(sqrt3 - k) or t = -K/(sqrt3 + k)
    K = 1 + kk**2
    u_infl = (K - 2 * t * kk) / (3 * K)
    cond = sp.expand((3 - kk**2) * t**2 - 2 * K * kk * t - K**2)
    assert sp.simplify(sp.diff(gk, u).subs(u, u_infl) * 3 * K - cond) == 0
    t_roots = sp.solve(cond, t)
    for tr in t_roots:
        ucand = sp.simplify(u_infl.subs(t, tr))
        # u > 1 requires k > sqrt(3), and only for the root t_c above
        val_small_k = ucand.subs(kk, 1)  # k < sqrt 3: no root with u > 1
        assert val_small_k <= 1
    # the alternative closed form (via t_c and s) in the module docstring
    tco = (4 * kk + sp.sqrt(3) * (kk**2 + 1)) / (kk**2 - 3)
    so = 2 * (kk * tco - 1) / (3 * (kk**2 + 1))
    bco = so * ((1 + so) ** 2 + (tco - kk * so) ** 2)
    assert sp.simplify(tco + 2 * y0c) == 0
    assert sp.simplify(so - (uc - 1)) == 0
    assert sp.simplify(bco - bc_claim) == 0
    # Swenson limit
    ac = kk * bc_claim / 2
    assert sp.limit(ac, kk, sp.oo) == 4 * sp.sqrt(3) / 9
    assert sp.limit(y0c, kk, sp.oo) == -sp.sqrt(3) / 2
    # Q_t at the cusp
    assert sp.simplify(1 / uc - (kk - sp.sqrt(3)) / (kk - 1 / sp.sqrt(3))) == 0
    return {"cusp": "t_c=-(1+k^2)/(k-sqrt3), u_c=(k-1/sqrt3)/(k-sqrt3)", "alternative_form": "ok"}


def check_linear_threshold():
    """k <= sqrt 3: for the linear model z = (1+w)/w > 1 so beta^2 > z^2 + 2z > 3 is impossible."""
    z = sp.Symbol("z", positive=True)
    # (z+1)^2 - 1 - 3 = (z - 1)(z + 3): positive for z > 0 iff z > 1
    assert sp.expand((z + 1) ** 2 - 1 - 3 - (z - 1) * (z + 3)) == 0
    return {"linear_threshold": "k > sqrt(3)"}


# --------------------------------------------------------------------------------------
# 2-3. heating: map and exact threshold
# --------------------------------------------------------------------------------------
def check_heating_map_and_fold_condition():
    """Phi(w; t) = s(nu) [(1+w)^2 + (t + beta w)^2] = lam, w = q (nu-1).  Minimising
    Phi' over the detuning t gives the exact existence condition beta^2 > z^2 + 2 z."""
    w, t, beta, m = sp.symbols("w t beta m", positive=True)
    tt = sp.Symbol("t", real=True)
    L = (1 + w) ** 2 + (tt + beta * w) ** 2
    # Phi'/(eps/w): m L + w L_w, m = dln s/dln w
    expr = m * L + w * sp.diff(L, w)
    v = sp.Symbol("v", real=True)  # v = t + beta w
    expr_v = sp.expand(expr.subs(tt, v - beta * w))
    vmin = sp.solve(sp.diff(expr_v, v), v)[0]
    minval = sp.simplify(expr_v.subs(v, vmin))
    z = m * (1 + w) / w
    # minval < 0  <=>  beta^2 > z^2 + 2 z   (minval = (w^2/m)(z^2 + 2z - beta^2))
    assert sp.simplify(minval - (w**2 / m) * (z**2 + 2 * z - beta**2)) == 0
    # r = 0: z = (nu^2+1)(1 + q(nu-1))/(q nu (nu^2-1)) > 1 for q <= 1, nu > 1
    nu, q = sp.symbols("nu q", positive=True)
    s = nu - 1 / nu
    z0 = sp.diff(s, nu) * (1 + q * (nu - 1)) / (q * s)
    assert sp.simplify(z0 - (nu**2 + 1) * (1 + q * (nu - 1)) / (q * nu * (nu**2 - 1))) == 0
    # at q = 1: z0 - 1 = 2/(nu^2 - 1) > 0 ; z0 is decreasing in q
    assert sp.simplify(z0.subs(q, 1) - 1 - 2 / (nu**2 - 1)) == 0
    assert sp.simplify(sp.diff(z0, q) + 1 / q**2 * (nu**2 + 1) / (nu * (nu**2 - 1))) == 0
    # pure power law eps ~ w^m (no offset): z = m (1 + w)/w -> m, beta_c = sqrt(m^2 + 2m);
    # m = 1 (linear) gives sqrt(3); a sqrt-law nu - 1 ~ sqrt(s) (m = 2, e.g. generation
    # proportional to the total dissipated power rather than to P_qp) RAISES it to 2 sqrt(2)
    mm = sp.Symbol("m", positive=True)
    zlim = sp.limit(mm * (1 + w) / w, w, sp.oo)
    bc = sp.sqrt(zlim**2 + 2 * zlim)
    assert sp.simplify(bc.subs(mm, 1) - sp.sqrt(3)) == 0
    assert sp.simplify(bc.subs(mm, 2) - 2 * sp.sqrt(2)) == 0
    return {
        "heating_fold_condition": "beta^2 > z^2 + 2z, z = s'(1+q(nu-1))/(q s)",
        "power_law_threshold": "beta_c = sqrt(m^2 + 2m); m=2 (sqrt regime) -> 2 sqrt 2",
    }


def z_of_nu(nu, r, q):
    s = (1 - r) * nu + r - 1 / nu
    sp_ = (1 - r) + 1 / nu**2
    return sp_ * (1 + q * (nu - 1)) / (q * s)


def beta_threshold(r, q):
    nu = np.logspace(np.log10(1.0001), 7, 20000)
    z = z_of_nu(nu, r, q)
    zz = np.min(z)
    return float(np.sqrt(zz**2 + 2 * zz)), float(nu[np.argmin(z)])


def check_threshold_table():
    table = {}
    for r in (0.0, 0.5, 0.9, 0.99, 0.999):
        for q in (1.0, 0.3, 0.1):
            bc, nuc = beta_threshold(r, q)
            table[f"r={r},q={q}"] = {"beta_c": bc, "nu_at_min": nuc}
    assert all(abs(table[f"r=0.0,q={q}"]["beta_c"] - SQ3) < 1e-3 for q in (1.0, 0.3, 0.1))
    assert table["r=0.5,q=1.0"]["beta_c"] < SQ3 - 0.01
    assert table["r=0.99,q=1.0"]["beta_c"] < 0.7
    assert table["r=0.999,q=1.0"]["beta_c"] < 0.4
    return {"beta_c_table": table}


# --------------------------------------------------------------------------------------
# 4. numerical cusp for the full RT form
# --------------------------------------------------------------------------------------
def _fold_branches(beta, q, r, nu):
    """For each nu, the detunings t = 2 y0 at which Phi_nu = 0 (quadratic in v = t + beta w)."""
    w = q * (nu - 1)
    s = (1 - r) * nu + r - 1 / nu
    sd = (1 - r) + 1 / nu**2  # ds/dnu
    # Phi_nu = sd L + s L_nu, L_nu = 2 q (1+w) + 2 q beta v
    A = sd
    B = 2 * q * beta * s
    C = sd * (1 + w) ** 2 + 2 * q * s * (1 + w)
    disc = B**2 - 4 * A * C
    ok = disc >= 0
    sq = np.sqrt(np.where(ok, disc, np.nan))
    vp = (-B + sq) / (2 * A)
    vm = (-B - sq) / (2 * A)
    return vp - beta * w, vm - beta * w, s, w


def rt_cusp(beta, q, r=0.0):
    """Locate the cusp: extremum of the fold detuning t(nu) along a fold branch."""
    nu = np.logspace(np.log10(1.0 + 1e-6), 6, 400001)
    tp, tm, s, w = _fold_branches(beta, q, r, nu)
    best = None
    for t in (tp, tm):
        good = np.isfinite(t)
        if good.sum() < 5:
            continue
        idx = np.where(good)[0]
        tv = t[idx]
        dt = np.diff(tv)
        sgn = np.sign(dt)
        ch = np.where(sgn[1:] != sgn[:-1])[0]
        for c in ch:
            j = idx[c + 1]
            L = (1 + w[j]) ** 2 + (t[j] + beta * w[j]) ** 2
            lam = s[j] * L
            cand = {
                "nu_c": float(nu[j]),
                "t_c": float(t[j]),
                "lam_c": float(lam),
                "Qt_ratio": float(1 / (1 + w[j])),
                "y0_c": float(t[j] / 2),
            }
            if best is None or cand["lam_c"] < best["lam_c"]:
                best = cand
    return best


def _count_roots(beta, q, r, t, lam):
    nu = np.logspace(np.log10(1.0 + 1e-9), 7, 200001)
    w = q * (nu - 1)
    s = (1 - r) * nu + r - 1 / nu
    Phi = s * ((1 + w) ** 2 + (t + beta * w) ** 2) - lam
    return int(np.sum(np.sign(Phi[1:]) != np.sign(Phi[:-1])))


def check_rt_cusp_numeric():
    # validate the cusp finder on the linear model (s = w/q exactly): compare to closed form
    def lin_cusp(k, q):
        nu = np.logspace(np.log10(1.0 + 1e-6), 6, 400001)
        w = q * (nu - 1)
        s = nu - 1
        sd = np.ones_like(nu)
        A, B = sd, 2 * q * k * s
        C = sd * (1 + w) ** 2 + 2 * q * s * (1 + w)
        disc = B**2 - 4 * A * C
        sq = np.sqrt(np.where(disc >= 0, disc, np.nan))
        t = (-B + sq) / (2 * A) - k * w
        idx = np.where(np.isfinite(t))[0]
        tv = t[idx]
        j = idx[np.argmax(tv)]  # the cusp is the maximum of the '+' fold branch
        return 1 + w[j], t[j]

    for k in (2.0, 3.0):
        uc_num, tc_num = lin_cusp(k, 1.0)
        uc = (k - 1 / SQ3) / (k - SQ3)
        tc = -(1 + k * k) / (k - SQ3) + k
        assert abs(uc_num / uc - 1) < 1e-3 and abs(tc_num / tc - 1) < 1e-3
    rows = {}
    for q in (1.0, 0.3):
        for beta in (1.8, 2.04, 2.28, 3.0, 5.0):
            c = rt_cusp(beta, q, 0.0)
            assert c is not None
            lin = (beta - SQ3) / (beta - 1 / SQ3)
            c["Qt_ratio_linear_regime"] = float(lin)
            rows[f"q={q},beta={beta}"] = c
    # no bistability anywhere for beta <= sqrt(3) (r = 0): brute force count of roots
    for t in np.linspace(-60, 0, 25):
        for lam in np.logspace(-1, 6, 25):
            assert _count_roots(1.70, 1.0, 0.0, t, lam) <= 1
    # bistability with beta = 1.0 < sqrt(3) once r = 0.99 (runaway regime)
    c99 = rt_cusp(1.0, 1.0, 0.99)
    assert c99 is not None
    n_roots = max(
        _count_roots(1.0, 1.0, 0.99, t, lam)
        for t in c99["t_c"] + np.linspace(-0.3, 0.3, 13) * abs(c99["t_c"])
        for lam in c99["lam_c"] * np.linspace(1.0, 3.0, 9)
    )
    rows["q=1.0,beta=1.0,r=0.99"] = c99
    rows["q=1.0,beta=1.0,r=0.99"]["max_roots_near_cusp"] = n_roots
    assert n_roots == 3
    return {"rt_cusp_table": rows}


def run_all():
    out = {}
    out.update(check_cusp_closed_form())
    out.update(check_linear_threshold())
    out.update(check_heating_map_and_fold_condition())
    out.update(check_threshold_table())
    out.update(check_rt_cusp_numeric())
    return out


if __name__ == "__main__":
    import pprint

    pprint.pprint(run_all(), width=110)
