"""D5 -- Retarded symmetry, the Dynes continuation, and the square-root fold at the minigap.

Results verified here
---------------------
1. If theta(z) solves the real-energy Usadel equation at E (Delta, alpha, Gamma_dep real), then
   theta(z)^* solves it at -E: theta(-E) = theta(E)^*.  Hence N(-E) = N(E) (Re cos even),
   n(-E) = n(E)^*, p(-E) = -p(E)^* with n = cos theta, p = -i sin theta -- exactly the
   symmetry of the Dynes factors n = sgn(e)(e + ig)/sqrt((e+ig)^2 - 1), p = sgn(e)/sqrt(...)
   (principal branch) in conductivity.py.  Setting theta(-E) = theta(E), as some bilayer
   solvers do, is wrong.
2. Dynes: E -> E + i Gamma on the real axis is eps -> eps + Gamma on the Matsubara axis
   (E = i eps for eps > 0), so the same Gamma enters the gap equation.
3. Below the gap theta = pi/2 + i psi, psi real, and the equation is real:
   (hbar D/2) psi'' + E cosh psi - Delta sinh psi + a sinh psi cosh psi = 0.
   For a uniform layer its branch from psi = 0 folds at
       E_g = Delta (1 - (a/Delta)^{2/3})^{3/2}   (Abrikosov-Gor'kov spectral gap),
   and near the fold psi = psi_g + c v sqrt(E - E_g), c^2 = -2 w.F_E/(w.F_pp[v, v]) < 0, so
   theta is analytic in u = sqrt(E - E_g): the grid E = E_g + u^2 has no singular step.
   The BCS case a = 0 is degenerate (psi -> inf, log edge), which is why the solver flags it.
"""

from __future__ import annotations

import mpmath as mp
import sympy as sp


def check_conjugation_symmetry():
    th = sp.Symbol("theta")
    thpp = sp.Symbol("theta_zz")
    E, D, a, c = sp.symbols("E Delta a c", real=True)

    def usadel(t, tpp, En):
        return c * tpp + sp.I * En * sp.sin(t) + D * sp.cos(t) - a * sp.sin(t) * sp.cos(t)

    lhs = sp.conjugate(usadel(th, thpp, E))
    rhs = usadel(sp.conjugate(th), sp.conjugate(thpp), -E)
    assert sp.simplify(lhs - rhs) == 0
    # coherence factors of the Dynes form obey n(-e) = n(e)*, p(-e) = -p(e)*
    mp.mp.dps = 20
    g = mp.mpf("0.01")
    for e in (mp.mpf("0.5"), mp.mpf("1.3"), mp.mpf("3.0")):
        def nf(x):
            z = (x + 1j * g) ** 2 - 1
            return mp.sign(x) * (x + 1j * g) / mp.sqrt(z)

        def pf(x):
            z = (x + 1j * g) ** 2 - 1
            return mp.sign(x) / mp.sqrt(z)

        assert abs(nf(-e) - mp.conj(nf(e))) < 1e-15
        assert abs(pf(-e) + mp.conj(pf(e))) < 1e-15
    return {"symmetry": "theta(-E) = theta(E)^*"}


def check_dynes_matsubara():
    eps, G, D = sp.symbols("epsilon Gamma Delta", positive=True)
    E = sp.Symbol("E")
    sinR = D / sp.sqrt(D**2 - (E + sp.I * G) ** 2)  # retarded Dynes sin theta
    at_mats = sp.simplify(sinR.subs(E, sp.I * eps))
    assert sp.simplify(at_mats - D / sp.sqrt(D**2 + (eps + G) ** 2)) == 0
    return {"dynes": "eps -> eps + Gamma"}


def check_uniform_fold():
    mp.mp.dps = 30
    D = mp.mpf(1)
    for a in (mp.mpf("0.01"), mp.mpf("0.1"), mp.mpf("0.3")):

        def F(p, E, a=a):
            return E * mp.cosh(p) - D * mp.sinh(p) + a * mp.sinh(p) * mp.cosh(p)

        def Fp(p, E, a=a):
            return E * mp.sinh(p) - D * mp.cosh(p) + a * mp.cosh(2 * p)

        def Eof(p, a=a):  # E from F = 0
            return (D * mp.sinh(p) - a * mp.sinh(p) * mp.cosh(p)) / mp.cosh(p)

        pg = mp.findroot(lambda p, Fp=Fp, Eof=Eof: Fp(p, Eof(p)), mp.mpf(1))
        Eg = Eof(pg)
        assert abs(Eg - D * (1 - (a / D) ** (mp.mpf(2) / 3)) ** mp.mpf(1.5)) < 1e-25
        # fold coefficient: psi(E) - psi_g ~ c sqrt(E - E_g), c^2 = -2 F_E / F_pp
        FE = mp.cosh(pg)
        Fpp = Eg * mp.cosh(pg) - D * mp.sinh(pg) + 2 * a * mp.sinh(2 * pg)
        c2 = -2 * FE / Fpp
        assert c2 < 0
        # compare with the exact real branch just below the fold
        dE = mp.mpf("1e-12")
        Elo = Eg - dE
        p_lo = mp.findroot(lambda p, F=F, Elo=Elo: F(p, Elo), pg - mp.sqrt(-c2 * dE))
        assert abs((p_lo - pg) ** 2 / dE - (-c2)) < 1e-4 * abs(c2)
    return {"Omega_g": "Delta (1 - a^(2/3))^(3/2)", "c2": "negative (regular fold)"}


def run_all():
    out = {}
    for f in (check_conjugation_symmetry, check_dynes_matsubara, check_uniform_fold):
        out[f.__name__] = f()
    return out


if __name__ == "__main__":
    for k, v in run_all().items():
        print(k, v)
