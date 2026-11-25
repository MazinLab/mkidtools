"""D3 -- Supercurrent prefactor, London limit and the depairing energy hbar D Q^2/2.

Q is the gauge-invariant gradient of the PAIR-potential phase (Delta ~ e^{i phi},
Q = d phi/dx - 2 e A_x/hbar), uniform through the thickness.  N0 single-spin,
sigma_n = 2 e^2 N0 D.

Results verified here
---------------------
1. Gradient invariance: with G = cos(theta) tau3 + sin(theta)(tau1 cos chi - tau2 sin chi),
   chi = Q x, theta = theta(z):  Tr[(grad G)^2]/2 = theta'^2 + Q^2 sin^2 theta.  The
   in-plane phase gradient therefore enters the Usadel functional with the SAME coefficient
   as theta'^2, (hbar D/4)(theta'^2 + Q^2 sin^2 theta) per Matsubara term.
2. Stationarity of that functional gives the depairing term -Gamma_dep sin theta cos theta
   with Gamma_dep = hbar D Q^2/2.  This is Anthore, Pothier & Esteve, PRL 90, 127001 (2003),
   Eq. (1): (hbar D/2) grad^2 theta + [iE - (hbar D/2)(grad phi - 2eA/hbar)^2 cos theta]
   sin theta + Delta cos theta = 0 (their Eq. (4), j = (sigma/e) int tanh Im sin^2 theta
   (grad phi - 2eA/hbar), is item 4 below; their Einstein relation sigma = N(0) e^2 D uses
   the two-spin N(0) = 2 N0).  And J = (2e/hbar) dOmega/dQ gives
       j(z) = (sigma_n Q/e) h_T sum_{n>=0} sin^2 theta_n(z),   h_T = 2 pi k_B T.
3. London/BCS limit: h_T sum_n Delta^2/(eps_n^2 + Delta^2) = (pi/2) Delta tanh(Delta/2kT), so
   L_k = (hbar/2e)/(dJ/dQ) = hbar R_sq/(pi Delta tanh(Delta/2 k_B T)).
   (With Q the single-electron phase gradient the prefactor would be hbar/e; we use the pair
   phase throughout.)
4. Real-axis form (used to cross-check the retarded solver):
       h_T sum_{n>=0} F(i eps_n) = int_0^inf tanh(E/2kT) Im F^R(E) dE
   for F = sin^2 theta, checked on the Dynes function F(w) = Delta^2/(Delta^2 - w^2),
   w = E + i Gamma (Matsubara: eps -> eps + Gamma).
"""

from __future__ import annotations

import mpmath as mp
import sympy as sp

tau1 = sp.Matrix([[0, 1], [1, 0]])
tau2 = sp.Matrix([[0, -sp.I], [sp.I, 0]])
tau3 = sp.Matrix([[1, 0], [0, -1]])


def check_gradient_invariance():
    x, z, Q = sp.symbols("x z Q", real=True)
    th = sp.Function("theta")(z)
    chi = Q * x
    G = sp.cos(th) * tau3 + sp.sin(th) * (tau1 * sp.cos(chi) - tau2 * sp.sin(chi))
    assert sp.simplify(G * G - sp.eye(2)) == sp.zeros(2)
    gz = G.diff(z)
    gx = G.diff(x)
    grad2 = sp.simplify(((gz * gz).trace() + (gx * gx).trace()) / 2)
    assert sp.simplify(grad2 - (th.diff(z) ** 2 + Q**2 * sp.sin(th) ** 2)) == 0
    return {"grad^2": "theta'^2 + Q^2 sin^2 theta"}


def check_functional_depairing_and_current():
    eps, Delta, Q, hbar, D, N0, e, lam, h = sp.symbols(
        "epsilon Delta Q hbar D N0 e lambda h_T", positive=True)
    th, thp, thpp = sp.symbols("theta theta_z theta_zz")
    # one Matsubara term (n >= 0, factor 2 for +-n absorbed in the normalisation)
    omega_n = -2 * N0 * h * (eps * sp.cos(th) + Delta * sp.sin(th)
                             - hbar * D / 4 * (thp**2 + Q**2 * sp.sin(th) ** 2))
    density = N0 * Delta**2 / lam + omega_n
    # gap equation from d/dDelta
    gap = sp.solve(sp.diff(density, Delta), Delta)[0]
    assert sp.simplify(gap - lam * h * sp.sin(th)) == 0
    # Euler-Lagrange in theta: d/dz(dF/dtheta') - dF/dtheta = 0
    EL = sp.diff(sp.diff(omega_n, thp), thp) * thpp - sp.diff(omega_n, th)
    usadel = (hbar * D / 2 * thpp - eps * sp.sin(th) + Delta * sp.cos(th)
              - (hbar * D * Q**2 / 2) * sp.sin(th) * sp.cos(th))
    ratio = sp.simplify(EL / usadel)
    assert sp.simplify(ratio - 2 * N0 * h) == 0
    # current j = (2e/hbar) dF/dQ, with sigma = 2 e^2 N0 D
    j = 2 * e / hbar * sp.diff(omega_n, Q)
    sigma = 2 * e**2 * N0 * D
    assert sp.simplify(j - sigma * Q / e * h * sp.sin(th) ** 2) == 0
    return {"Gamma_dep": "hbar D Q^2/2", "j": "(sigma Q/e) h_T sum sin^2 theta_n"}


def check_london_limit():
    mp.mp.dps = 30
    for D, kT in ((mp.mpf(1), mp.mpf("0.05")), (mp.mpf(1), mp.mpf("0.4")),
                  (mp.mpf(1), mp.mpf(2))):
        h = 2 * mp.pi * kT
        s = h * mp.nsum(lambda n, D=D, h=h: D**2 / (((n + 0.5) * h) ** 2 + D**2), [0, mp.inf])
        assert abs(s - mp.pi / 2 * D * mp.tanh(D / (2 * kT))) < 1e-25
    Dl, T, kB, hbar, e, sig, d, Q = sp.symbols("Delta T k_B hbar e sigma d Q", positive=True)
    S = sp.pi / 2 * Dl * sp.tanh(Dl / (2 * kB * T))
    J = sig * d * Q / e * S  # sheet current of a uniform film
    Lk = (hbar / (2 * e)) / sp.diff(J, Q)
    Rsq = 1 / (sig * d)
    assert sp.simplify(Lk - hbar * Rsq / (sp.pi * Dl * sp.tanh(Dl / (2 * kB * T)))) == 0
    return {"L_k": "hbar R_sq/(pi Delta tanh(Delta/2kT))"}


def check_real_axis_identity():
    mp.mp.dps = 25
    D, G, kT = mp.mpf(1), mp.mpf("0.02"), mp.mpf("0.15")
    h = 2 * mp.pi * kT
    mats = h * mp.nsum(lambda n: D**2 / (((n + 0.5) * h + G) ** 2 + D**2), [0, mp.inf])

    def f(E):
        w = E + 1j * G
        return mp.tanh(E / (2 * kT)) * mp.im(D**2 / (D**2 - w**2))

    real = mp.quad(f, [0, 0.9, 1.0, 1.1, 5, 50, mp.inf])
    assert abs(real - mats) < 1e-12
    return {"real_axis": float(real), "matsubara": float(mats)}


def run_all():
    out = {}
    for fn in (check_gradient_invariance, check_functional_depairing_and_current,
               check_london_limit, check_real_axis_identity):
        out[fn.__name__] = fn()
    return out


if __name__ == "__main__":
    for k, v in run_all().items():
        print(k, v)
