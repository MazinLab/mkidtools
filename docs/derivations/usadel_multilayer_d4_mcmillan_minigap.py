"""D4 -- McMillan thin-layer reduction and the minigap of a normal layer on a rigid superconductor.

Results verified here
---------------------
1. Integrating the Usadel equation of a thin layer i (free surface on one side, KL interface
   on the other) gives the McMillan coupling
       Gamma_i = hbar D_i/(2 d_i R_B sigma_i) = hbar/(4 e^2 N0_i d_i R_B)   (N0 single-spin)
                = hbar/(2 e^2 nu_i d_i R_B)                                (nu = 2 N0 two-spin).
   The expression  hbar/(2 e^2 N0_i d_i R_B)  is therefore the TWO-spin form; with the
   single-spin N0 used everywhere in this package it is a factor 2 too large.  The solver
   reproduces the McMillan fold with the single-spin form (tests/unit/test_usadel_multilayer.py).
2. Uniform thin layers:  i E sin th_N + Gamma_N sin(th_S - th_N) = 0 (N), and with a rigid
   S (Gamma_S -> 0) the N-layer edge, tanh psi_N -> 1, is
       E_g (sqrt(Delta^2 - E_g^2) + Gamma_N) = Gamma_N Delta.
   The two-sided model (Gamma_S > 0) tends to it as Gamma_S -> 0.
3. Thick normal layer, transparent interface, rigid S (theta(0) = pi/2 for E_g << Delta):
   (1/2) psi'' + e cosh psi = 0, psi(0) = 0, psi'(1) = 0 in units x = z/d, e = E d^2/(hbar D).
   First integral: sqrt(e) = (1/2) int_0^psi_d d psi/sqrt(sinh psi_d - sinh psi); the fold is
   the maximum over psi_d:
       E_g = c hbar D/d^2,   c = 0.780404784...  at psi_d = 1.42079...
   = 3.12162/4: Zhou et al. (JLTP 110, 841 (1998)) quote 3.122 E_Th for an SNS junction of
   length L = 2 d (E_Th = hbar D/L^2).
"""

from __future__ import annotations

import mpmath as mp
import sympy as sp


def check_mcmillan_gamma():
    hbar, e, N0, d, RB, rho = sp.symbols("hbar e N0 d R_B rho", positive=True)
    D = 1 / (2 * e**2 * N0 * rho)  # single-spin Einstein relation
    sigma = 1 / rho
    # (hbar D/2)[theta'(d) - theta'(0)]/d with theta'(0) = sin(th_N - th_S)/(R_B sigma)
    # (N above S, KL with L = S, R = N), theta'(d) = 0:
    thS, thN = sp.symbols("theta_S theta_N")
    avg = hbar * D / 2 * (0 - sp.sin(thN - thS) / (RB * sigma)) / d
    Gamma = sp.simplify(avg / sp.sin(thS - thN))
    assert sp.simplify(Gamma - hbar / (4 * e**2 * N0 * d * RB)) == 0
    assert sp.simplify(Gamma - hbar * D / (2 * d * RB * sigma)) == 0
    nu = 2 * N0
    assert sp.simplify(Gamma - hbar / (2 * e**2 * nu * d * RB)) == 0
    return {"Gamma": "hbar/(4 e^2 N0 d R_B) (single spin) = hbar/(2 e^2 nu d R_B) (two spin)"}


def check_mcmillan_edge():
    E, D, G = sp.symbols("E Delta Gamma_N", positive=True)
    # sub-gap: th = pi/2 + i psi; S rigid uniform BCS: tanh psi_S = E/Delta
    cS, sS = D / sp.sqrt(D**2 - E**2), E / sp.sqrt(D**2 - E**2)  # cosh, sinh psi_S
    # N: E cosh psi_N + G sinh(psi_S - psi_N) = 0
    #    ->  tanh psi_N = (E + G sinh psi_S)/(G cosh psi_S)
    tanhN = (E + G * sS) / (G * cS)
    # the edge (tanh psi_N = 1) is the McMillan equation
    mm = E * (sp.sqrt(D**2 - E**2) + G) - G * D
    assert sp.simplify((tanhN - 1) * G * cS * sp.sqrt(D**2 - E**2) - mm) == 0
    return {"edge": "E_g (sqrt(Delta^2 - E_g^2) + Gamma_N) = Gamma_N Delta"}


def _two_sided_fold(gS, gN):
    mp.mp.dps = 30

    def E_of(pN):
        def G(e):
            pS = pN - mp.asinh(e * mp.cosh(pN) / gN)
            return e * mp.cosh(pS) - mp.sinh(pS) + gS * mp.sinh(pN - pS)

        return mp.findroot(G, (mp.mpf("1e-30"), mp.mpf(1) - mp.mpf("1e-20")), solver="anderson")

    # maximise E over psi_N
    lo, hi = mp.mpf("0.5"), mp.mpf(40)
    for _ in range(200):
        m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if E_of(m1) < E_of(m2):
            lo = m1
        else:
            hi = m2
    return E_of((lo + hi) / 2)


def check_two_sided_tends_to_one_sided():
    mp.mp.dps = 30
    gN = mp.mpf("0.05")
    e1 = mp.findroot(lambda x: x * (mp.sqrt(1 - x * x) + gN) - gN, mp.mpf("0.04"))
    errs = []
    for gS in (mp.mpf("1e-4"), mp.mpf("1e-5")):
        errs.append(abs(_two_sided_fold(gS, gN) / e1 - 1))
    assert errs[1] < errs[0] and errs[1] < 2e-3
    return {"one_sided": float(e1), "rel_dev(gS=1e-4,1e-5)": [float(x) for x in errs]}


def minigap_constant():
    mp.mp.dps = 30

    def first_integral(pd):
        def f(s):  # psi = pd (1 - s^2) removes the endpoint singularity
            x = pd * s**2
            q = pd / 2 if s == 0 else mp.sinh(x / 2) / s**2
            return 2 * pd / mp.sqrt(2 * mp.cosh(pd - x / 2) * q)

        return mp.quad(f, [0, 1]) / 2

    pd = mp.findroot(lambda p: mp.diff(first_integral, p), mp.mpf(1))
    return first_integral(pd) ** 2, pd


def check_minigap_constant():
    c, pd = minigap_constant()
    assert abs(c - mp.mpf("0.780404784402719")) < 1e-14
    assert abs(4 * c - mp.mpf("3.122")) < 1e-3
    # cross-check by shooting the ODE (1/2) psi'' + c cosh psi = 0 from psi(0) = 0 with the
    # slope that lands psi'(1) = 0: at e = c the two branches merge (dE/d psi_d = 0)
    slope0 = 2 * mp.sqrt(c * mp.sinh(pd))
    sol = mp.odefun(lambda x, y: [y[1], -2 * c * mp.cosh(y[0])], 0, [0, slope0])
    assert abs(sol(1)[1]) < 1e-12 and abs(sol(1)[0] - pd) < 1e-12
    return {"c": float(c), "psi_d": float(pd), "4c": float(4 * c)}


def run_all():
    out = {}
    for f in (check_mcmillan_gamma, check_mcmillan_edge, check_two_sided_tends_to_one_sided,
              check_minigap_constant):
        out[f.__name__] = f()
    return out


if __name__ == "__main__":
    for k, v in run_all().items():
        print(k, v)
