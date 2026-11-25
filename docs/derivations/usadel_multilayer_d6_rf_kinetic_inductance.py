"""D6 -- From the quasistatic L_k(J) to the resonator's power-dependent frequency shift.

Setting.  A thin film (d << lambda) carries a uniform sheet current J = K(u) Q, u = Q^2, Q the
pair-phase gradient; the flux per square is Phi = (hbar/2e) Q.  K = K0 + K' u + ... with
K' < 0 (depairing).  A lumped resonator drives J(t) = J_p cos(omega t).

Results verified here
---------------------
1. Inverse series.  Q(J) = J/K0 - (K'/K0^4) J^3 + O(J^5), so
   L_sec/L0 - 1 = -(K'/K0^3) J^2 = C_sec (J/J_dep)^2 with C_sec = -K' J_dep^2/K0^3, and
   dJ/dQ = K + 2 u K' gives L_diff/L0 - 1 = 3 C_sec (J/J_dep)^2 (Clem-Kogan 0.409 = 3 x 0.136).
2. Fundamental harmonic.  For Phi(I) = L0 I (1 + b I^2 + c I^4) and I = I_p cos phi,
   Phi_1 = (1/pi) int Phi cos phi = L0 I_p (1 + (3/4) b I_p^2 + (5/8) c I_p^4).  Exactly,
   L_rf(I_p) = Phi_1/I_p = (2/pi) int_0^pi L_sec(I_p cos phi) cos^2 phi dphi
                         = (1/pi) int_0^{2 pi} L_diff(I_p cos phi) sin^2 phi dphi.
   Hence C_rf = (3/4) C_sec = (1/4) C_diff.
3. Duffing check (Lindstedt-Poincare).  C Phi'' + I(Phi) = 0 with I(Phi) = Phi/L - g Phi^3 gives
   (omega/omega_0)^2 = 1 - (3/4) g L Phi_p^2 at first order; with I(Phi) the inverse of
   Phi = L I (1 + b I^2) (g = b/L^3) this is L0/L_rf, i.e. omega^2 L_rf C = 1.
4. Frozen pairing.  If Delta cannot follow 2 omega it sits at its time average, so
   K(t) = K0 + K'_rigid u(t) + (K'_sc - K'_rigid) <u>, <u> = Q_p^2/2, and
   C_rf = C_sec/2 + C_sec,rigid/4; with all pairing frozen (n_s(<u>)), C_rf = C_sec/2.
5. Energy and photon number.  Peak current, capacitor empty: U = int_0^{I_p} I dPhi
   = (1/2) L0 I_p^2 (1 + (3/2) b I_p^2); to the order of the shift U = L_tot I_p^2/2.
   With L_tot = L_s N_sq/alpha_k, I_p = J_p w, A = N_sq w^2 and U = n hbar omega:
   J_p^2 = 2 n hbar omega alpha_k/(L_s A),
   delta x = -(1/2) alpha_k C_rf (J_p/J_dep)^2 = -n/n_KI,
   n_KI = L_s A J_dep^2/(hbar omega alpha_k^2 C_rf) = 4 L_s A K0^3/(3 hbar omega alpha_k^2 (-K')).
6. Swenson.  y = Q_t x, y = y_0 + a/(1 + 4 y^2) with x = x_g + n/n_KI and
   n = n_peak/(1 + 4 Q_t^2 x^2) gives a = Q_t n_peak/n_KI
   (mkidtools.models.energy.swenson_a_from_ki_scale).
7. Distributed lambda/4 line with the same film everywhere, I(x) = I_0 cos(pi x/2l):
   the shift weights <I^4>/<I^2> = (3/4) I_0^2 and U = L' l I_0^2/4, so at equal stored energy
   and with L_tot = L' l the shift is 3/2 times the lumped one (n_KI 2/3 of the lumped value).
"""

from __future__ import annotations

import sympy as sp


def check_inverse_series():
    J, K0, Kp, Q = sp.symbols("J K0 K_p Q", real=True)
    K0 = sp.Symbol("K0", positive=True)
    Jq = (K0 + Kp * Q**2) * Q
    # invert to O(J^3): Q = a1 J + a3 J^3
    a1, a3 = sp.symbols("a1 a3")
    Qs = a1 * J + a3 * J**3
    ser = sp.expand(sp.series(Jq.subs(Q, Qs) - J, J, 0, 4).removeO())
    sol = sp.solve([ser.coeff(J, 1), ser.coeff(J, 3)], [a1, a3], dict=True)[0]
    assert sp.simplify(sol[a1] - 1 / K0) == 0
    assert sp.simplify(sol[a3] + Kp / K0**4) == 0
    Qj = sol[a1] * J + sol[a3] * J**3
    L_sec = sp.series(Qj / J * K0, J, 0, 3).removeO()  # L_sec/L0 = K0 Q/J
    assert sp.simplify(L_sec - (1 - Kp / K0**3 * J**2)) == 0
    dJdQ = sp.diff(Jq, Q)
    assert sp.simplify(dJdQ - (K0 + 3 * Kp * Q**2)) == 0  # = K + 2 u K'
    L_diff = sp.series((K0 / dJdQ).subs(Q, Qj), J, 0, 3).removeO()
    assert sp.simplify(L_diff - (1 - 3 * Kp / K0**3 * J**2)) == 0
    return {"L_sec/L0 - 1": "-(K'/K0^3) J^2", "L_diff/L0 - 1": "-3 (K'/K0^3) J^2"}


def check_fundamental_harmonic():
    Ip, b, c, L0, phi = sp.symbols("I_p b c L0 phi", positive=True)
    cur = Ip * sp.cos(phi)
    Phi = L0 * cur * (1 + b * cur**2 + c * cur**4)
    Phi1 = sp.integrate(Phi * sp.cos(phi), (phi, 0, 2 * sp.pi)) / sp.pi
    assert sp.simplify(Phi1 - L0 * Ip * (1 + sp.Rational(3, 4) * b * Ip**2
                                         + sp.Rational(5, 8) * c * Ip**4)) == 0
    # the two exact integral forms
    x = sp.Symbol("x", real=True)
    Lsec = L0 * (1 + b * x**2 + c * x**4)
    Ldiff = sp.diff(L0 * x * (1 + b * x**2 + c * x**4), x)
    f_sec = 2 / sp.pi * sp.integrate(Lsec.subs(x, cur) * sp.cos(phi) ** 2, (phi, 0, sp.pi))
    f_diff = sp.integrate(Ldiff.subs(x, cur) * sp.sin(phi) ** 2, (phi, 0, 2 * sp.pi)) / sp.pi
    assert sp.simplify(f_sec - Phi1 / Ip) == 0
    assert sp.simplify(f_diff - Phi1 / Ip) == 0
    return {"C_rf": "3/4 C_sec = 1/4 C_diff", "c I^4 term": "5/8"}


def check_duffing():
    eps, s, A, gp, tau = sp.symbols("epsilon s A g' tau")
    # (1 + eps s) Phi'' + Phi - eps g' Phi^3 = 0, Phi = A cos tau + eps Phi1
    Phi1 = sp.Function("Phi1")(tau)
    Phi = A * sp.cos(tau) + eps * Phi1
    eq = sp.expand((1 + eps * s) * sp.diff(Phi, tau, 2) + Phi - eps * gp * Phi**3)
    first = eq.coeff(eps, 1)
    # remove the forcing of Phi1 at cos(tau) (secular term)
    forcing = sp.expand(first - (sp.diff(Phi1, tau, 2) + Phi1))
    secular = sp.integrate(sp.expand(sp.expand_trig(forcing)) * sp.cos(tau), (tau, 0, 2 * sp.pi))
    s_sol = sp.solve(sp.simplify(secular), s)[0]
    assert sp.simplify(s_sol + sp.Rational(3, 4) * gp * A**2) == 0
    # with I(Phi) = Phi/L - g Phi^3, g = b/L^3, Phi_p = L I_p: (omega/omega0)^2 = 1 - (3/4) b I_p^2
    b, L, Ip = sp.symbols("b L I_p", positive=True)
    shift = (-sp.Rational(3, 4) * (b / L**3) * L * (L * Ip) ** 2)
    assert sp.simplify(shift + sp.Rational(3, 4) * b * Ip**2) == 0
    return {"(omega/omega0)^2": "1 - (3/4) g L Phi_p^2 = L0/L_rf"}


def check_frozen_variants():
    Jp, K0, Kr, Ks, phi = sp.symbols("J_p K0 K_r K_s phi", real=True)
    K0 = sp.Symbol("K0", positive=True)
    eps = sp.Symbol("epsilon")
    J = Jp * sp.cos(phi)
    u = (J / K0) ** 2
    u_avg = Jp**2 / (2 * K0**2)
    results = {}
    for name, Keff in (("adiabatic", K0 + eps * Ks * u),
                       ("frozen_gap", K0 + eps * (Kr * u + (Ks - Kr) * u_avg)),
                       ("frozen_all", K0 + eps * Ks * u_avg)):
        Qt = sp.series(J / Keff, eps, 0, 2).removeO()
        Q1 = sp.integrate(sp.expand(Qt * sp.cos(phi)), (phi, 0, 2 * sp.pi)) / sp.pi
        Lrf = sp.simplify(sp.expand(Q1 * K0 / Jp))  # L_rf/L0
        coeff = sp.simplify((Lrf - 1) / eps * K0**3 / Jp**2)  # times -1/K' -> C/C_sec form
        results[name] = coeff
    assert sp.simplify(results["adiabatic"] + sp.Rational(3, 4) * Ks) == 0
    assert sp.simplify(results["frozen_gap"] + (Ks / 2 + Kr / 4)) == 0
    assert sp.simplify(results["frozen_all"] + Ks / 2) == 0
    return {"C_rf": "adiabatic 3/4 C_sec; Delta frozen C_sec/2 + C_sec,rigid/4; all frozen C_sec/2"}


def check_energy_and_photons():
    Ip, b, L0, x = sp.symbols("I_p b L0 x", positive=True)
    Ldiff = sp.diff(L0 * x * (1 + b * x**2), x)
    U = sp.integrate(x * Ldiff, (x, 0, Ip))
    assert sp.simplify(U - L0 * Ip**2 / 2 * (1 + sp.Rational(3, 2) * b * Ip**2)) == 0
    n, hw, ak, Ls, A, Nsq, w, Jdep, C = sp.symbols(
        "n hbar_omega alpha_k L_s A N_sq w J_dep C_rf", positive=True)
    Ltot = Ls * Nsq / ak
    Ip2 = 2 * n * hw / Ltot
    Jp2 = (Ip2 / w**2).subs(Nsq, A / w**2)
    assert sp.simplify(Jp2 - 2 * n * hw * ak / (Ls * A)) == 0
    dx = -sp.Rational(1, 2) * ak * C * Jp2 / Jdep**2
    nKI = sp.simplify(-n / dx)
    assert sp.simplify(nKI - Ls * A * Jdep**2 / (hw * ak**2 * C)) == 0
    K0, Kp = sp.symbols("K0 K_p", positive=True)  # here K_p = -K' > 0
    C_rf = sp.Rational(3, 4) * Kp * Jdep**2 / K0**3
    assert sp.simplify(nKI.subs(C, C_rf) - 4 * Ls * A * K0**3 / (3 * hw * ak**2 * Kp)) == 0
    return {"n_KI": "L_s A J_dep^2/(hbar omega alpha_k^2 C_rf)"}


def check_swenson():
    Qt, x, xg, n_pk, nKI = sp.symbols("Q_t x x_g n_peak n_KI", positive=True)
    n = n_pk / (1 + 4 * Qt**2 * x**2)
    # package model: x = x_g + n/n_KI (resonance pulled down by n/n_KI)
    lhs = Qt * x - Qt * (x - n / nKI)  # Q_t x - Q_t x_g on the model's solution
    a = Qt * n_pk / nKI
    assert sp.simplify(lhs - a / (1 + 4 * Qt**2 * x**2)) == 0  # Swenson: y = y_0 + a/(1 + 4y^2)
    return {"a": "Q_t n_peak/n_KI"}


def check_distributed_quarter_wave():
    x, ell, I0 = sp.symbols("x ell I_0", positive=True)
    cur = I0 * sp.cos(sp.pi * x / (2 * ell))
    ratio = sp.integrate(cur**4, (x, 0, ell)) / sp.integrate(cur**2, (x, 0, ell))
    assert sp.simplify(ratio - sp.Rational(3, 4) * I0**2) == 0
    Lp, U = sp.symbols("Lprime U", positive=True)
    U_line = Lp * sp.integrate(cur**2, (x, 0, ell)) / 2  # all magnetic at the current peak
    I0_sq = sp.solve(sp.Eq(U_line.subs(I0, sp.sqrt(sp.Symbol("s", positive=True))), U),
                     sp.Symbol("s", positive=True))[0]
    lumped_Ip2 = 2 * U / (Lp * ell)
    assert sp.simplify(sp.Rational(3, 4) * I0_sq / lumped_Ip2 - sp.Rational(3, 2)) == 0
    return {"<I^4>/<I^2>": "3/4 I_0^2", "shift vs lumped at equal U": "3/2"}


def run_all():
    out = {}
    for fn in (check_inverse_series, check_fundamental_harmonic, check_duffing,
               check_frozen_variants, check_energy_and_photons, check_swenson,
               check_distributed_quarter_wave):
        out[fn.__name__] = fn()
    return out


if __name__ == "__main__":
    for k, v in run_all().items():
        print(k, v)
