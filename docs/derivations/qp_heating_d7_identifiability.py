"""D7 -- Scaling symmetry and identifiability of the power-sweep model.

Results verified here
---------------------
1. Exact symmetry: the steady-state equations are invariant under
       P_g -> c P_g,  U -> c U,  U_h -> c U_h,  U_KI -> c U_KI,  n_sat -> c n_sat,
   with nu, x, Q_t (hence S21) unchanged.  An attenuation error of Delta dB (c = 10^{-Delta/10}),
   and the asymmetric-coupling factor c_U of D1, are therefore absorbed exactly into the energy
   scales: only P_g/U_h, P_g/U_KI, P_g/(hbar w n_sat) are measurable from S21.
2. Small-s expansion (nu - 1 = s/(2-r) + s^2/(2-r)^3 + r s^3/(2-r)^5 + ...):
       delta(1/Q_i) = C1 U + C2 U^2 + C3 U^3,
       C1 = 1/((2-r) U_h Q_qp0),  C2 = 1/((2-r)^3 U_h^2 Q_qp0),  C3 = r/((2-r)^5 U_h^3 Q_qp0),
   so C2/C1^2 = Q_qp0/(2-r) and C1 C3/C2^2 = r.  At first order only U_h Q_qp0 (2-r) is measured
   (r - U_h - Q_qp0 degeneracy); Q_qp0 (hence the Q_other/Q_qp0 split of the low-power loss) and
   r need the curvature, r only at third order.
       delta x = U/U_KI + (beta/2) delta(1/Q_qp):
   with delta(1/Q_qp) linear in U, beta and U_KI enter only as 1/U_KI + beta C1/2 (degenerate);
   the curvature of delta(1/Q) breaks it (beta = 2 C2^x/C2 from the second-order terms).
3. Numerical Fisher analysis (SVD of the noise-weighted Jacobian) for a sweep that stays at
   s <= 0.3 versus one reaching s ~ 30: the weakest direction is (Q_other, Q_qp0, U_h, r), the
   next is (beta, U_KI), and sampling the crossover raises the information in the weakest
   direction by more than two orders of magnitude.
"""

from __future__ import annotations

import numpy as np
import sympy as sp


def check_scaling_symmetry():
    P, U, Uh, UKI, ns, c = sp.symbols("P U U_h U_KI n_s c", positive=True)
    Qc, Qo, Qqp0, w, hb, At, b2, tt, r, beta, xg = sp.symbols(
        "Q_c Q_o Q_qp0 omega hbar A_t beta_2 t r beta x_g", positive=True
    )
    nu = sp.Symbol("nu", positive=True)

    def residuals(P, U, Uh, UKI, ns):
        n = U / (hb * w)
        invQtls = At / sp.sqrt(1 + (n / ns) ** b2 * tt)
        invQt = 1 / Qc + 1 / Qo + invQtls + nu / Qqp0
        x = xg + U / UKI + beta / 2 * (nu - 1) / Qqp0
        R1 = U * (invQt**2 + 4 * x**2) - 2 * P / (Qc * w)
        R2 = (1 - r) * nu**2 + r * nu - 1 - U * nu / Uh
        return R1, R2, invQt, x

    R1, R2, iq, x = residuals(P, U, Uh, UKI, ns)
    S1, S2, iqs, xs = residuals(c * P, c * U, c * Uh, c * UKI, c * ns)
    assert sp.simplify(S1 - c * R1) == 0
    assert sp.simplify(S2 - R2) == 0
    assert sp.simplify(iqs - iq) == 0 and sp.simplify(xs - x) == 0
    return {"scaling_symmetry": "exact"}


def check_series_identifiability():
    s, r, U, Uh, Qqp0, UKI, beta = sp.symbols("s r U U_h Q_qp0 U_KI beta", positive=True)
    c1, c2, c3 = sp.symbols("c1 c2 c3")
    trial = 1 + c1 * s + c2 * s**2 + c3 * s**3
    ex = sp.expand((1 - r) * trial**2 + r * trial - 1 - s * trial)
    sol = sp.solve([ex.coeff(s, 1), ex.coeff(s, 2), ex.coeff(s, 3)], [c1, c2, c3], dict=True)[0]
    assert sp.simplify(sol[c3] - r / (2 - r) ** 5) == 0
    dinvQ = sp.expand(((trial - 1) / Qqp0).subs(sol).subs(s, U / Uh))
    C1 = dinvQ.coeff(U, 1)
    C2 = dinvQ.coeff(U, 2)
    C3 = dinvQ.coeff(U, 3)
    assert sp.simplify(C1 - 1 / ((2 - r) * Uh * Qqp0)) == 0
    assert sp.simplify(C2 / C1**2 - Qqp0 / (2 - r)) == 0
    assert sp.simplify(C1 * C3 / C2**2 - r) == 0
    dx = U / UKI + beta / 2 * dinvQ
    X1 = sp.expand(dx).coeff(U, 1)
    X2 = sp.expand(dx).coeff(U, 2)
    assert sp.simplify(X1 - (1 / UKI + beta * C1 / 2)) == 0
    assert sp.simplify(2 * X2 / C2 - beta) == 0
    return {"C2/C1^2": "Q_qp0/(2-r)", "C1C3/C2^2": "r", "beta": "2 X2/C2"}


def _observables(theta, s_grid):
    """[1/Q_i(U), dx(U)] for theta = (ln Q_other, ln Q_qp0, ln U_h, r, beta, ln U_KI),
    energies in units where U_h(true) = 1, so U = s_grid."""
    lnQo, lnQqp0, lnUh, r, beta, lnUKI = theta
    Qo, Qqp0, Uh, UKI = np.exp(lnQo), np.exp(lnQqp0), np.exp(lnUh), np.exp(lnUKI)
    s = s_grid / Uh
    nu = ((s - r) + np.sqrt((r - s) ** 2 + 4 * (1 - r))) / (2 * (1 - r))
    invQi = 1 / Qo + nu / Qqp0
    dx = s_grid / UKI + beta / 2 * (nu - 1) / Qqp0
    return invQi, dx


def fisher_svd(s_max, n=60, rel_noise=1e-3):
    theta0 = np.array([np.log(3e5), np.log(1e5), 0.0, 0.5, 2.0, np.log(3e5)])
    s_grid = np.linspace(0, s_max, n)
    q0, x0 = _observables(theta0, s_grid)
    sig = rel_noise * q0[0]  # same absolute noise on 1/Q_i and on x (both ~ linewidth units)
    J = []
    for k in range(len(theta0)):
        h = 1e-6 * max(1.0, abs(theta0[k]))
        tp, tm = theta0.copy(), theta0.copy()
        tp[k] += h
        tm[k] -= h
        qp, xp = _observables(tp, s_grid)
        qm, xm = _observables(tm, s_grid)
        J.append(np.concatenate([(qp - qm) / (2 * h), (xp - xm) / (2 * h)]) / sig)
    J = np.array(J).T
    _, sv, Vt = np.linalg.svd(J, full_matrices=False)
    return sv, Vt


def check_fisher():
    """Weak directions of the noise-weighted Jacobian.  For a sweep confined to s <= 0.3 the
    weakest direction is the (Q_other, Q_qp0, U_h, r) combination (low-power loss split plus
    the first-order U_h Q_qp0 (2-r) degeneracy) and the next is (beta, U_KI); sampling the
    crossover (s ~ 30) raises the information in the weakest direction by > 100x."""
    names = ["lnQo", "lnQqp0", "lnUh", "r", "beta", "lnUKI"]
    out = {}
    smin = {}
    for s_max in (0.3, 30.0):
        sv, Vt = fisher_svd(s_max)
        smin[s_max] = float(sv[-1])
        out[f"s_max={s_max}"] = {
            "singular_values": [float(v) for v in sv],
            "weakest": dict(zip(names, np.round(Vt[-1], 3).tolist(), strict=True)),
            "second_weakest": dict(zip(names, np.round(Vt[-2], 3).tolist(), strict=True)),
        }
    assert smin[30.0] > 100 * smin[0.3]
    _, Vt = fisher_svd(0.3)
    w1 = Vt[-1] ** 2
    w2 = Vt[-2] ** 2
    assert w1[0] + w1[1] + w1[2] + w1[3] > 0.95  # Q_other, Q_qp0, U_h, r
    assert w2[4] + w2[5] > 0.8  # beta, U_KI
    return {"fisher": out}


def run_all():
    out = {}
    out.update(check_scaling_symmetry())
    out.update(check_series_identifiability())
    out.update(check_fisher())
    return out


if __name__ == "__main__":
    import pprint

    pprint.pprint(run_all(), width=110)
