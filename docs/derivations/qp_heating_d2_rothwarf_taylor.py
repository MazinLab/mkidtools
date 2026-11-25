"""D2 -- Rothwarf-Taylor steady state, small-signal lifetime, and the U_h / r / tau_qp map.

Model (per unit volume of the active inductor, Thomas et al. 2020 eqs 58-59, Sun et al. 2026
eqs 1-2, plus a residual source and a linear loss channel added here):

    dn/dt  = 2 n_w/tau_pb - R n^2 + G_q - n/tau_t
    dn_w/dt = -n_w/tau_pb + (R/2) n^2 - (n_w - n_w,th)/tau_l + Gamma_r + G_w
    Gamma_r = eta_2D P_qp/(2 Delta V),   P_qp = w U/Q_qp = w U nu/Q_qp0,   nu = n/n0.

Convention: dn/dt|_rec = -R n^2 (Sun, Thomas R0, de Visser), so a single quasiparticle
recombines at rate R n (Kaplan's thermal tau_r = 1/(R n_th)) and a small excess decays at 2 R n.
Chang-Scalapino-style "tau_r = 1/(2 R_CS n)" means R = 2 R_CS.

Results verified here
---------------------
* Steady state: with b = tau_l/(tau_l + tau_pb) (probability that a 2-Delta phonon breaks a pair
  before escaping) and R_eff = R (1 - b) = R tau_pb/(tau_pb + tau_l),
      R_eff n^2 + n/tau_t = G_eff + 2 b Gamma_r,
      G_eff = G_q + 2 b G_w + 2 b n_w,th/tau_l.
  Residual generation enters only through G_eff (placement changes its weight, 1 vs 2b, not the
  form).  In nu = n/n0 (n0 = density at U = 0) this is EXACTLY
      (1 - r) nu^2 + r nu - 1 = (U/U_h) nu,
      r = (n0/tau_t)/G_eff = 1/(1 + R_eff n0 tau_t),
      U_h = Delta V Q_qp0 G_eff/(b eta_2D w) = 2 N0 Delta^2 V R_eff n0/[(1-r) b eta_2D alpha S1 w]
          = 2 N0 Delta^2 V R n0 tau_pb/[(1-r) tau_l eta_2D alpha S1 w].
* Linearisation (U = 0): det J = (1/tau_pb + 1/tau_l) * lambda_ad with
      lambda_ad = 2 R_eff n0 + 1/tau_t = (2 - r) G_eff/n0 = 1/tau_qp,
  and the measured (slow) eigenvalue lambda_s = lambda_ad [1 + O(tau_pb/tau_qp)].
  Hence U_h = 2 N0 Delta^2 V/[(2 - r) alpha S1 w tau_qp (b eta_2D)], i.e.
      b eta_2D = 2 N0 Delta^2 V/[(2 - r) alpha S1 w tau_qp U_h]   (n0 drops out).
* Kaplan: R = 2 Delta^2/(N0 tau0 (k T_c)^3) from Kaplan's low-T tau_r and n_th (sympy), and
  from the full Kaplan recombination integral thermally averaged (numerics, O(kT/Delta)).
* Pure-recombination small-signal lifetime: tau_rec = 1/(2 R_eff n0)
      = F alpha S1 Q_qp0 tau0 (k T_c)^3/(8 Delta^3),  F = 1 + tau_l/tau_pb.
* On resonance at high power: d ln Q_i/d ln P = -w m/(1 + 2 w m Q_t/Q_i), m = d ln nu/d ln U,
  w = qp fraction of 1/Q_i -> -1/3 under-coupled, -1 over-coupled, for every r < 1.
* Thomas et al. (2020): eqs (75), (78), (79) should carry 4 eps_r (not 2 eps_r); eq (77) has
  eta for eps_r; eq (92) exponent is -n/(n+d); eq (66) needs (2 Q_t x)^2, not (2 Q_c x)^2;
  eq (80) as printed does not follow from (79) (slope in log P is -1/3 and log10(n* Q_c) missing).
"""

from __future__ import annotations

import math

import numpy as np
import sympy as sp
from scipy import integrate

# SI constants
K_B = 1.380649e-23
H_PLANCK = 6.62607015e-34


# --------------------------------------------------------------------------------------
def check_steady_state_reduction():
    R, tpb, tl, tt, Gq, Gw, nwth = sp.symbols("R tau_pb tau_l tau_t G_q G_w n_wth", positive=True)
    eta, D, V, w, Qqp0, U, n0, n = sp.symbols("eta Delta V omega Q_qp0 U n_0 n", positive=True)
    nw = sp.Symbol("n_w", positive=True)
    Gam = eta * w * U * (n / n0) / (Qqp0 * 2 * D * V)
    eq1 = 2 * nw / tpb - R * n**2 + Gq - n / tt
    eq2 = -nw / tpb + R / 2 * n**2 - (nw - nwth) / tl + Gam + Gw
    nw_sol = sp.solve(sp.Eq(eq1, 0), nw)[0]
    E = sp.simplify(eq2.subs(nw, nw_sol))
    b = tl / (tl + tpb)
    Reff = R * (1 - b)
    Geff = Gq + 2 * b * Gw + 2 * b * nwth / tl
    expected = Reff * n**2 + n / tt - Geff - 2 * b * Gam
    ratio = sp.simplify(E / expected)
    assert ratio.free_symbols <= {tl, tpb}  # n-, U-, source-independent constant
    assert sp.simplify(ratio + (tl + tpb) / (2 * tl)) == 0
    # residual generation: both placements enter only via G_eff, with weights 1 and 2b
    assert sp.simplify(sp.diff(expected, Gw) / sp.diff(expected, Gq) - 2 * b) == 0
    # dimensionless form: parametrise by n0 and r (tau_t, R_eff eliminated)
    r, nu, Ge = sp.symbols("r nu G_eff", positive=True)
    sub = {tt: n0 / (r * Ge)}
    expr = (Reff * n**2 + n / tt - Ge - 2 * b * Gam).subs(sub)
    expr = expr.subs(R, (1 - r) * Ge / (n0**2 * (1 - b))).subs(n, n0 * nu)
    Uh = D * V * Qqp0 * Ge / (b * eta * w)
    target = Ge * ((1 - r) * nu**2 + r * nu - 1 - (U / Uh) * nu)
    assert sp.simplify(expr - target) == 0
    # U_h in microscopic variables: Q_qp0 = 2 N0 Delta/(alpha S1 n0), G_eff = R_eff n0^2/(1-r)
    N0, alpha, S1 = sp.symbols("N_0 alpha S_1", positive=True)
    Uh_micro = Uh.subs(Ge, Reff * n0**2 / (1 - r)).subs(Qqp0, 2 * N0 * D / (alpha * S1 * n0))
    Uh_claim = 2 * N0 * D**2 * V * R * n0 * tpb / ((1 - r) * tl * eta * alpha * S1 * w)
    assert sp.simplify(Uh_micro - Uh_claim) == 0
    # r in microscopic variables
    r_micro = (n0 / tt) / (Reff * n0**2 + n0 / tt)
    assert sp.simplify(r_micro - 1 / (1 + Reff * n0 * tt)) == 0
    return {"steady_state": "(1-r) nu^2 + r nu - 1 = (U/U_h) nu  [exact]"}


def check_solutions_and_limits():
    nu, s, r = sp.symbols("nu s r", positive=True)
    nu0 = (s + sp.sqrt(s**2 + 4)) / 2
    assert sp.simplify(nu0**2 - 1 - s * nu0) == 0
    root = ((s - r) + sp.sqrt((r - s) ** 2 + 4 * (1 - r))) / (2 * (1 - r))
    assert sp.simplify((1 - r) * root**2 + r * root - 1 - s * root) == 0
    lim = sp.limit(root.subs(s, sp.Rational(1, 3)), r, 1, "-")
    assert sp.simplify(lim - 1 / (1 - sp.Rational(1, 3))) == 0
    # product of the two roots is -1/(1-r) < 0: exactly one positive root for every s >= 0
    poly = sp.Poly((1 - r) * nu**2 + (r - s) * nu - 1, nu)
    c = poly.all_coeffs()
    assert sp.simplify(c[2] / c[0] + 1 / (1 - r)) == 0
    # small-s expansion, order by order: nu = 1 + s/(2-r) + s^2/(2-r)^3 + c3 s^3
    c1, c2, c3 = sp.symbols("c1 c2 c3")
    trial = 1 + c1 * s + c2 * s**2 + c3 * s**3
    ex = sp.expand((1 - r) * trial**2 + r * trial - 1 - s * trial)
    sol = sp.solve([ex.coeff(s, 1), ex.coeff(s, 2), ex.coeff(s, 3)], [c1, c2, c3], dict=True)[0]
    assert sp.simplify(sol[c1] - 1 / (2 - r)) == 0
    assert sp.simplify(sol[c2] - 1 / (2 - r) ** 3) == 0
    c3_val = sp.factor(sol[c3])
    return {"nu_small_s": "1 + s/(2-r) + s^2/(2-r)^3 + c3 s^3", "c3": str(c3_val)}


def check_linearisation_and_tau():
    R, tpb, tl, tt, n0 = sp.symbols("R tau_pb tau_l tau_t n_0", positive=True)
    a = 2 * R * n0 + 1 / tt
    c = 1 / tpb + 1 / tl
    J = sp.Matrix([[-a, 2 / tpb], [R * n0, -c]])
    b = tl / (tl + tpb)
    Reff = R * (1 - b)
    lam_ad = 2 * Reff * n0 + 1 / tt
    assert sp.simplify(J.det() - c * lam_ad) == 0
    assert sp.simplify(J.trace() + a + c) == 0
    # with r and G_eff: lam_ad = (2 - r) G_eff/n0
    Geff = Reff * n0**2 + n0 / tt
    r = (n0 / tt) / Geff
    assert sp.simplify(lam_ad - (2 - r) * Geff / n0) == 0
    # slow eigenvalue vs adiabatic value: numbers for a thin film (tau ~ ns phonons, 100 us qp)
    vals = {tpb: 1e-9, tl: 2e-9, tt: 1.2e-4, R: 1.0, n0: 1.0}
    Rn = 1 / (2 * 1e-3) / (1 - 2 / 3)  # choose R n0 so that tau_rec(eff) ~ 1 ms
    vals[R] = Rn
    Jn = np.array(J.subs(vals).evalf(), dtype=float)
    ev = np.linalg.eigvals(Jn)
    lam_s = -max(ev.real)
    lad = float(lam_ad.subs(vals))
    rel = float(abs(lam_s / lad - 1))
    assert rel < 1e-4
    # U_h via tau_qp (n0 cancels)
    N0, D, V, alpha, S1, w, eta, tau, rr, nn0, UH = sp.symbols(
        "N_0 Delta V alpha S_1 omega eta tau_qp r n0 U_h", positive=True
    )
    Qqp0 = 2 * N0 * D / (alpha * S1 * nn0)
    Ge = nn0 / ((2 - rr) * tau)
    bb = sp.Symbol("b", positive=True)
    Uh = D * V * Qqp0 * Ge / (bb * eta * w)
    claim = 2 * N0 * D**2 * V / ((2 - rr) * alpha * S1 * w * tau * bb * eta)
    assert sp.simplify(Uh - claim) == 0
    eta_from_Uh = sp.solve(sp.Eq(UH, claim), eta)[0]
    return {
        "slow_vs_adiabatic_rel_diff": rel,
        "b_eta_from_Uh": str(sp.simplify(eta_from_Uh * bb)),
    }


def check_kaplan_symbolic():
    D, kT, kTc, N0, tau0 = sp.symbols("Delta kT kT_c N_0 tau_0", positive=True)
    inv_tau_r = (1 / tau0) * sp.sqrt(sp.pi) * (2 * D / kTc) ** sp.Rational(5, 2)
    inv_tau_r *= sp.sqrt(kT / kTc) * sp.exp(-D / kT)
    n_th = 2 * N0 * sp.sqrt(2 * sp.pi * kT * D) * sp.exp(-D / kT)
    R = sp.simplify(inv_tau_r / n_th)
    assert sp.simplify(R - 2 * D**2 / (N0 * tau0 * kTc**3)) == 0
    # n_th from 4 N0 Int rho e^{-E/kT} dE = 4 N0 Delta K1(Delta/kT) -> asymptotic form
    z = sp.Symbol("z", positive=True)
    k1_asym = sp.sqrt(sp.pi / (2 * z)) * sp.exp(-z)
    nth_asym = sp.simplify((4 * N0 * D * k1_asym).subs(z, D / kT))
    assert sp.simplify(nth_asym - n_th) == 0
    # pure-recombination small-signal lifetime with phonon trapping
    alpha, S1, Qqp0, F = sp.symbols("alpha S_1 Q_qp0 F", positive=True)
    n0 = 2 * N0 * D / (alpha * S1 * Qqp0)
    tau_rec = F / (2 * R * n0)
    claim = F * alpha * S1 * Qqp0 * tau0 * kTc**3 / (8 * D**3)
    assert sp.simplify(tau_rec - claim) == 0
    return {"kaplan_R": "2 Delta^2/(N0 tau0 (kTc)^3)", "tau_rec": str(claim)}


def _kaplan_R_numeric(t, bcs=1.764):
    """Thermal average of Kaplan's recombination rate, Delta = 1, N0 = 1, tau0 = 1.

    1/tau_r(E) = 1/((kTc)^3 (1-f(E))) Int_{E+1}^inf W^2 rho(W-E) (1 + 1/(E(W-E))) (n(W)+1)
                 f(W-E) dW;   R = [Int 4 rho f / tau_r dE] / n^2.
    Substitutions E = 1 + v^2, W - E = 1 + q^2 remove the gap-edge roots; the common factor
    e^{-2/t} is removed analytically."""
    kTc = 1 / bcs
    qmax = math.sqrt(80 * t)  # Boltzmann factors e^{-q^2/t} < e^{-80} beyond

    def inner(E):
        def g(q):
            e2 = 1 + q * q
            W = E + e2
            rho2_jac = 2 * e2 / math.sqrt(2 + q * q)  # rho(e2) de2 = rho 2 q dq
            nW_plus_1 = 1 / (-math.expm1(-W / t))
            f2 = math.exp(-(q * q) / t) / (1 + math.exp(-e2 / t))  # e^{1/t} f(e2)
            return W * W * rho2_jac * (1 + 1 / (E * e2)) * nW_plus_1 * f2

        val, _ = integrate.quad(g, 0, qmax, limit=200)
        one_minus_f = 1 / (1 + math.exp(-E / t))
        return val / (kTc**3 * one_minus_f)

    def outer(v):
        E = 1 + v * v
        rho_jac = 2 * E / math.sqrt(2 + v * v)
        fE_scaled = math.exp(-(v * v) / t) / (1 + math.exp(-E / t))  # e^{1/t} f(E)
        return 4 * rho_jac * fE_scaled * inner(E)

    rate, _ = integrate.quad(outer, 0, qmax, limit=200)
    n_scaled, _ = integrate.quad(
        lambda v: (
            4
            * 2
            * (1 + v * v)
            / math.sqrt(2 + v * v)
            * math.exp(-(v * v) / t)
            / (1 + math.exp(-(1 + v * v) / t))
        ),
        0,
        qmax,
    )
    return rate / n_scaled**2


def check_kaplan_numeric():
    R_K = 2 / (1 / 1.764) ** 3
    errs = []
    for tr in (0.12, 0.06, 0.03):  # T/Tc
        t = tr / 1.764
        errs.append(abs(_kaplan_R_numeric(t) / R_K - 1))
    assert errs[0] > errs[1] > errs[2]
    assert errs[-1] < 0.05
    return {"kaplan_R_numeric_rel_err_T/Tc=0.12,0.06,0.03": errs}


def check_power_law_slopes():
    """Local slope d ln Q_i/d ln P on resonance for a local power law nu ~ U^m.

    Implicit differentiation of 1/Q_i = 1/Q_o + nu(U)/Q_qp0 with U = k Q_t^2 P, Q_t = (1/Q_i +
    1/Q_c)^{-1}; the claim is -w m/(1 + 2 w m Q_t/Q_i) with w = Q_i nu/Q_qp0."""
    P, Q, Qc, Qo, Qqp0, k, m, c = sp.symbols("P Q Q_c Q_o Q_qp0 k m c", positive=True)
    Qt = 1 / (1 / Q + 1 / Qc)
    nu = c * (k * Qt**2 * P) ** m  # local power law (c absorbs the prefactor)
    Fimp = 1 / Q - 1 / Qo - nu / Qqp0
    dQdP = sp.idiff(Fimp, Q, P)
    slope = sp.simplify(dQdP * P / Q)
    wq = Q * nu / Qqp0
    claim = -wq * m / (1 + 2 * wq * m * Qt / Q)
    # sympy cannot canonicalise the symbolic powers; check the identity at random points
    rng = np.random.default_rng(1)
    for _ in range(20):
        vals = dict(zip((P, Q, Qc, Qo, Qqp0, k, m, c), rng.uniform(0.2, 3.0, 8), strict=True))
        a_, b_ = float(slope.subs(vals)), float(claim.subs(vals))
        assert abs(a_ - b_) < 1e-12 * max(1.0, abs(b_))
    # and derive it by logarithmic differentiation: -dq = w m (dp + 2 tau dq)
    dq, dp = sp.symbols("dq dp")
    wq_l, tau_l = sp.symbols("w_l tau_l", positive=True)
    dq_sol = sp.solve(sp.Eq(-dq, wq_l * m * (dp + 2 * tau_l * dq)), dq)[0]
    assert sp.simplify(dq_sol / dp + wq_l * m / (1 + 2 * wq_l * m * tau_l)) == 0
    wq_s, tau = sp.symbols("w_q tau", positive=True)  # tau = Q_t/Q_i
    gen = -wq_s * m / (1 + 2 * wq_s * m * tau)
    under = gen.subs({wq_s: 1, m: 1, tau: 1})
    over = gen.subs({wq_s: 1, m: 1, tau: 0})
    assert under == sp.Rational(-1, 3) and over == -1
    # general exponent for nu ~ U^m, qp-dominated: -m/(1+2m) under, -m over
    assert sp.simplify(gen.subs({wq_s: 1, tau: 1}) + m / (1 + 2 * m)) == 0
    return {"slope_general": "-w m/(1 + 2 w m Q_t/Q_i)", "slope_under": "-1/3", "slope_over": "-1"}


def _qi_on_resonance(P, Qc, Qo, Qqp0, Uh, r, omega=1.0):
    """Solve the r-model on resonance (no detuning) by bisection in nu."""

    def resid(nu):
        Qi = 1 / (1 / Qo + nu / Qqp0)
        Qt = 1 / (1 / Qi + 1 / Qc)
        U = 2 * Qt**2 * P / (Qc * omega)
        return (1 - r) * nu**2 + r * nu - 1 - U / Uh * nu

    lo, hi = 1.0, 2.0
    while resid(hi) < 0:
        hi *= 2
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if resid(mid) < 0:
            lo = mid
        else:
            hi = mid
    nu = 0.5 * (lo + hi)
    return 1 / (1 / Qo + nu / Qqp0)


def check_power_law_slopes_numeric():
    out = {}
    for r in (0.0, 0.9):
        # under-coupled: Q_c >> Q_i, qp-dominated, s >> 1
        P1, P2 = 1e14, 1e16
        q1 = _qi_on_resonance(P1, 1e15, 1e15, 1e5, 1.0, r)
        q2 = _qi_on_resonance(P2, 1e15, 1e15, 1e5, 1.0, r)
        su = math.log(q2 / q1) / math.log(P2 / P1)
        # over-coupled: Q_c << Q_i, qp-dominated, s >> 1
        P1, P2 = 1e3, 1e4
        q1 = _qi_on_resonance(P1, 1.0, 1e15, 1e9, 1.0, r)
        q2 = _qi_on_resonance(P2, 1.0, 1e15, 1e9, 1.0, r)
        so = math.log(q2 / q1) / math.log(P2 / P1)
        assert abs(su + 1 / 3) < 2e-3 and abs(so + 1) < 2e-3
        out[f"slopes_r{r}"] = (su, so)
    return out


def check_thomas_equations():
    """Rebuild Thomas eq (68) from (61), (63)-(67), (56) and take its limits."""
    R0, tl, tpb, er, P, V, ns, n, nth, Qc, Qo = sp.symbols(
        "R_0 tau_l tau_pb epsilon_r P_r V n_star n nth Q_c Q_other", positive=True
    )
    Qqp = ns * Qc / n  # (56)
    Qi = 1 / (1 / Qqp + 1 / Qo)  # (64)
    Pd = 2 * Qi * Qc / (Qi + Qc) ** 2 * P  # (66) at x = 0
    Pqp = Qi / Qqp * Pd  # (65)
    Gr = er * Pqp / V  # (63)
    rhs61 = 2 * tl / tpb * Gr  # (61): R0 (n^2 - nth^2) = (2 tau_l/tau_pb) Gamma_r
    rhs68 = 4 * er * tl * P / (tpb * V) * ns * n / (ns * (1 + Qc / Qo) + n) ** 2
    assert sp.simplify(rhs61 - rhs68) == 0  # (68) as printed is correct
    # over-coupled limit (n << n*, Q_c/Q_other -> 0): coefficient 4, not 2  [eq 75]
    over = sp.limit(sp.limit(rhs68 / (er * tl * P * n / (tpb * V * ns)), Qo, sp.oo), n, 0)
    assert over == 4
    # under-coupled limit (n >> n*): coefficient 4  [eq 78]
    under = sp.limit(rhs68 / (er * tl * P * ns / (tpb * V * n)), n, sp.oo)
    assert under == 4
    # eq (79): n^3 = 4 eps tau_l n* P/(tau_pb R0 V)
    n79 = (4 * er * tl * ns * P / (tpb * R0 * V)) ** sp.Rational(1, 3)
    assert sp.simplify(R0 * n79**2 - 4 * er * tl * P * ns / (tpb * V * n79)) == 0
    # eq (80): log10 Qi = log10(n* Qc) - (1/3) log10(4 eps tau_l n* G 1mW/(tau_pb R0 V)) - P/30
    Qi79 = ns * Qc / n79
    dlog = sp.simplify(sp.diff(sp.log(Qi79), P) * P)
    assert dlog == sp.Rational(-1, 3)
    # eq (92): depth ~ rho^{-n/d} with rho = (2 rho_r)^{d/(n+d)}  ->  exponent -n/(n+d)
    nn, dd, rr = sp.symbols("n_exp d_exp rho_r", positive=True)
    rho = (2 * rr) ** (dd / (nn + dd))
    depth = rho ** (-nn / dd)
    expo = sp.simplify(sp.diff(sp.log(depth), rr) * rr)
    assert sp.simplify(expo + nn / (nn + dd)) == 0
    # eq (66) with detuning: P_d/P_r must equal 2 eta/((1+eta)^2 + 4y^2), y = Q_c x (eq 17)
    x = sp.Symbol("x", real=True)
    eta = Qc / Qi
    Qt = 1 / (1 / Qi + 1 / Qc)
    p17 = 2 * eta / ((1 + eta) ** 2 + 4 * (Qc * x) ** 2)
    p66_fixed = 2 * Qi * Qc / (Qi + Qc) ** 2 / (1 + (2 * Qt * x) ** 2)
    assert sp.simplify(p17 - p66_fixed) == 0
    return {
        "thomas_75_78_coefficient": 4,
        "thomas_92_exponent": "-n/(n+d)",
        "thomas_66": "(2 Q_t x)^2",
        "thomas_80_slope": "-1/3 per decade of P (i.e. -P_dBm/30)",
    }


def film_tau_rec_numbers(Qqp0=1e5, alpha=1.0, S1=0.86, F_trap=1.0, tau_qp=100e-6):
    """Kaplan-scaled recombination time and the r implied by a measured tau_qp.

    Evaluated for the example low-T_c film of D3 (T_c = 0.40 K, f = 4.5 GHz), whose exact
    S1 is 0.86 at 10-20 mK.
    """
    out = {}
    for tau0 in (2e-6, 17e-6):
        tau_rec = F_trap * alpha * S1 * Qqp0 * tau0 / (8 * 1.764**3)
        r = (tau_rec - tau_qp) / (tau_rec - tau_qp / 2) if tau_rec > tau_qp else 0.0
        out[f"tau0={tau0 * 1e6:.0f}us"] = {"tau_rec_ms": tau_rec * 1e3, "r_if_tau_qp_100us": r}
    return out


def check_r_from_tau():
    """r = (tau_rec - tau_qp)/(tau_rec - tau_qp/2), from 1/tau_qp = 1/tau_rec + 1/tau_t and
    r = (1/tau_t)/(1/(2 tau_rec) + 1/tau_t)."""
    trec, tqp = sp.symbols("tau_rec tau_qp", positive=True)
    inv_tt = 1 / tqp - 1 / trec
    r = inv_tt / (1 / (2 * trec) + inv_tt)
    assert sp.simplify(r - (trec - tqp) / (trec - tqp / 2)) == 0
    nums = film_tau_rec_numbers()
    return {"film_tau_rec": nums}


def run_all():
    out = {}
    out.update(check_steady_state_reduction())
    out.update(check_solutions_and_limits())
    out.update(check_linearisation_and_tau())
    out.update(check_kaplan_symbolic())
    out.update(check_kaplan_numeric())
    out.update(check_power_law_slopes())
    out.update(check_power_law_slopes_numeric())
    out.update(check_thomas_equations())
    out.update(check_r_from_tau())
    return out


if __name__ == "__main__":
    import pprint

    pprint.pprint(run_all(), width=110)
