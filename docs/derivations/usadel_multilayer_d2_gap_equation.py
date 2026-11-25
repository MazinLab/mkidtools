"""D2 -- Gap equation forms, the closed-form update, and the Matsubara-sum machinery.

Notation: h = 2 pi k_B T, eps_n = (n + 1/2) h, s_n = sin theta_n, eps_D = k_B Theta_D
(the Debye energy), smooth cutoff P = lim_M [h sum_{n<M} s_n - int_{eps_D}^{Mh} s d eps].

Results verified here
---------------------
1. L(T) = lim_N [h sum_{n<N} 1/eps_n - int_{eps_D}^{Nh} d eps/eps] = ln(2 e^gamma eps_D/(pi k_B T)).
2. With 1/lambda = ln(2 e^gamma eps_D/(pi k_B T_c)) the BCS-coupling form Delta = lambda P is
   *identical* to usadel.py's  Delta ln(T/T_c) = h sum (s_n - Delta/eps_n)
   - int_{eps_D}^inf (s - Delta/eps); at fixed theta the update Delta = lambda P is closed
   form (no root finding).
3. The cutoff-free form has the sign  Delta ln(T_c/T) = h sum (Delta/eps_n - s_n): it has a
   positive solution below T_c.  (The "+" form Delta ln(T_c/T) + h sum (Delta/eps_n - s_n) = 0
   has none: it swaps T and T_c.)
   Truncated smoothly at eps_c it is the BCS form with eps_D -> eps_c.
4. Closed-form linear sum: h sum_n 1/(eps_n + mu) - int_cut^inf d eps/(eps + mu)
   = ln((cut + mu)/h) - psi(1/2 + mu/h)   (stack T_c eigenproblem).
5. Midpoint Euler-Maclaurin: h sum_{n>=0} f(a + (n+1/2)h) = int_a^inf f + h^2/24 f'(a)
   - 7 h^4/5760 f'''(a) + 31 h^6/967680 f^(5)(a) - ...  (B_2k(1/2)/(2k)!).
6. T = 0, smooth cutoff: 1/lambda = asinh(eps_D/Delta_0), so
   Delta_0 = (pi/e^gamma) k_B T_c / [1 - (pi k_B T_c/(2 e^gamma eps_D))^2]: BCS 1.764 up to
   O((Delta/eps_D)^2) ~ 1e-6.
"""

from __future__ import annotations

import mpmath as mp
import sympy as sp


def check_log_constant():
    mp.mp.dps = 30
    for epsD_over_h in (mp.mpf(37.3), mp.mpf(1234.5)):
        N = mp.mpf(10) ** 8
        val = (mp.digamma(N + mp.mpf(1) / 2) - mp.digamma(mp.mpf(1) / 2)
               - mp.log(N / epsD_over_h))
        # ln(2 e^gamma eps_D/(pi k T)) = ln(4 e^gamma eps_D/h)
        claim = mp.log(4 * mp.e**mp.euler * epsD_over_h)
        assert abs(val - claim) < 1e-14
    return {"L(T)": "ln(2 e^gamma eps_D/(pi k_B T))"}


def check_bcs_form_equals_usadel_form():
    D, lam, T, Tc, epsD, R, kB = sp.symbols("Delta lambda T T_c epsilon_D R k_B", positive=True)
    L = lambda t: sp.log(2 * sp.exp(sp.EulerGamma) * epsD / (sp.pi * kB * t))  # noqa: E731
    # P = Delta L(T) + R where R = h sum (s - Delta/eps) - int_{eps_D}^inf (s - Delta/eps)
    P = D * L(T) + R
    bcs = D - P / L(Tc)  # Delta = lambda P with 1/lambda = L(T_c)
    usadel = R - D * sp.log(T / Tc)  # usadel.py residual
    assert sp.simplify(sp.expand_log(bcs * L(Tc) + usadel, force=True)) == 0
    return {"bcs_form": "Delta = lambda P  <=>  Delta ln(T/T_c) = R"}


def check_cutoff_free_sign():
    """BCS near T_c: only Delta ln(T_c/T) = h sum (Delta/eps - s) has a positive root."""
    mp.mp.dps = 25
    T, Tc = mp.mpf("0.9"), mp.mpf(1)
    h = 2 * mp.pi * T  # k_B = 1

    def S(D):  # h sum (D/eps - s), BCS s = D/sqrt(eps^2 + D^2)
        return h * mp.nsum(lambda n: D / ((n + 0.5) * h) - D / mp.sqrt(((n + 0.5) * h) ** 2
                                                                         + D**2), [0, mp.inf])

    def correct(D):
        return D * mp.log(Tc / T) - S(D)

    # the "+" form, i.e. the correct one with T and T_c swapped
    def task_text(D):
        return D * mp.log(Tc / T) + S(D)

    Dsol = mp.findroot(correct, 1.0)
    # GL: Delta ~ 3.06 sqrt(1 - T/T_c) k T_c = 0.97 at T = 0.9
    assert 0.9 < Dsol < 1.1
    for D in (0.1, 0.5, 1.0, 2.0):
        assert task_text(D) > 0
    return {"cutoff_free": f"Delta(0.9 Tc) = {float(Dsol):.4f} k Tc; '+' form has no root"}


def check_linear_closed_form():
    mp.mp.dps = 30
    h, cut = mp.mpf(1), mp.mpf(300)
    for mu in (mp.mpf(0), mp.mpf("0.3"), mp.mpf(7), mp.mpf(1000)):
        M = 20000
        s = mp.fsum(h / ((n + mp.mpf(1) / 2) * h + mu) for n in range(M))
        val = s - mp.log((M * h + mu) / (cut + mu))
        # midpoint EM end correction at M h: + h^2/24 f'(Mh), f' = -1/(Mh + mu)^2
        val += -h**2 / 24 / (M * h + mu) ** 2
        claim = mp.log((cut + mu) / h) - mp.digamma(0.5 + mu / h)
        assert abs(val - claim) < 1e-12
    return {"c(mu)": "ln((cut + mu)/h) - psi(1/2 + mu/h)"}


def check_euler_maclaurin_coefficients():
    x = sp.Symbol("x")
    coeffs = [sp.bernoulli(2 * k, x).subs(x, sp.Rational(1, 2)) / sp.factorial(2 * k)
              for k in (1, 2, 3)]
    assert coeffs == [sp.Rational(-1, 24), sp.Rational(7, 5760), sp.Rational(-31, 967680)]
    # numerical check on f = 1/(eps + mu)^2
    mp.mp.dps = 30
    h, a, mu = mp.mpf(1), mp.mpf(20), mp.mpf("0.7")
    f = lambda e: 1 / (e + mu) ** 2  # noqa: E731
    exact = mp.nsum(lambda n: h * f(a + (n + 0.5) * h), [0, mp.inf])
    d1 = -2 / (a + mu) ** 3
    d3 = -24 / (a + mu) ** 5
    d5 = -720 / (a + mu) ** 7
    approx = 1 / (a + mu) + h**2 / 24 * d1 - 7 * h**4 / 5760 * d3 + 31 * h**6 / 967680 * d5
    assert abs(exact - approx) < 1e-12 * exact
    return {"EM": [str(c) for c in coeffs]}


def check_zero_temperature_gap():
    epsD, Tc, kB = sp.symbols("epsilon_D T_c k_B", positive=True)
    X = 2 * sp.exp(sp.EulerGamma) * epsD / (sp.pi * kB * Tc)  # = exp(1/lambda)
    D0 = epsD / ((X - 1 / X) / 2)  # 1/lambda = asinh(eps_D/Delta_0) -> Delta_0 = eps_D/sinh
    claim = sp.pi * sp.exp(-sp.EulerGamma) * kB * Tc / (
        1 - (sp.pi * kB * Tc / (2 * sp.exp(sp.EulerGamma) * epsD)) ** 2)
    assert sp.simplify(sp.together(D0 - claim)) == 0
    # T = 0 limit of the smooth-cutoff pair sum: int_0^eps_D D/sqrt(e^2 + D^2) = D asinh(eps_D/D)
    mp.mp.dps = 25
    Dn, eD = mp.mpf("0.3"), mp.mpf(400)
    assert abs(mp.quad(lambda e: Dn / mp.sqrt(e**2 + Dn**2), [0, 1, eD])
               - Dn * mp.asinh(eD / Dn)) < 1e-20
    return {"Delta_0": "pi e^-gamma k T_c [1 + O((Delta/eps_D)^2)]"}


def run_all():
    out = {}
    for f in (check_log_constant, check_bcs_form_equals_usadel_form, check_cutoff_free_sign,
              check_linear_closed_form, check_euler_maclaurin_coefficients,
              check_zero_temperature_gap):
        out[f.__name__] = f()
    return out


if __name__ == "__main__":
    for k, v in run_all().items():
        print(k, v)
