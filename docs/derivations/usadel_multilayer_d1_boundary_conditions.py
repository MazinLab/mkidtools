"""D1 -- Kupriyanov-Lukichev interface, free surfaces and flux symmetry (multilayer Usadel).

Conventions (``mkidtools.models.usadel_multilayer``): z increases from layer L (below) to
layer R (above); G = tau3 cos(theta) + tau1 sin(theta) (no phase difference across the
interface); N0 single-spin, D = 1/(2 e^2 N0 rho), sigma = 1/rho.

Results verified here
---------------------
1. Nambu algebra: G dG/dz = i tau2 theta', [G_L, G_R] = 2 i tau2 sin(theta_R - theta_L).
   KL with outward normals n_L = +z, n_R = -z,  sigma n.(G dG) = (1/2R_B)[G, G_other]:
       sigma_L theta'_L = sin(theta_R - theta_L)/R_B = sigma_R theta'_R.
   So current conservation and the barrier law follow from the same matrix condition; the
   form gamma theta'_L = sin(theta_R - theta_L) used in some bilayer solvers has
   gamma = R_B/rho_L, a LENGTH.
2. The same conditions are the natural boundary conditions of the functional
       Omega = sum_i N0_i int [ (hbar D_i/4) theta'^2 - eps cos theta - Delta sin theta
                                - (a/4) cos 2 theta ] dz
               + (hbar/4e^2 R_B)(1 - cos(theta_R - theta_L)),
   whose bulk Euler-Lagrange equation is the Matsubara Usadel equation
       (hbar D/2) theta'' - eps sin theta + Delta cos theta - a sin theta cos theta = 0,
   because N0 (hbar D/2) = hbar sigma/(4 e^2).  Free surface: theta' = 0.
3. Flux symmetry: the linearised operator -(hbar D/2) d^2 + ... with these BCs is
   self-adjoint in the N0-weighted inner product (the Green boundary term vanishes), so its
   spectrum (used for T_c) is real.
4. Limits: R_B -> 0 gives theta continuous; R_B -> inf gives theta'_L = theta'_R = 0.
"""

from __future__ import annotations

import sympy as sp

tau1 = sp.Matrix([[0, 1], [1, 0]])
tau2 = sp.Matrix([[0, -sp.I], [sp.I, 0]])
tau3 = sp.Matrix([[1, 0], [0, -1]])


def check_nambu_algebra():
    z = sp.Symbol("z", real=True)
    th = sp.Function("theta")(z)
    G = tau3 * sp.cos(th) + tau1 * sp.sin(th)
    assert sp.simplify(G * G - sp.eye(2)) == sp.zeros(2)
    GdG = sp.simplify(G * G.diff(z))
    assert sp.simplify(GdG - sp.I * tau2 * th.diff(z)) == sp.zeros(2)
    tL, tR = sp.symbols("theta_L theta_R")
    GL = tau3 * sp.cos(tL) + tau1 * sp.sin(tL)
    GR = tau3 * sp.cos(tR) + tau1 * sp.sin(tR)
    comm = sp.simplify(GL * GR - GR * GL)
    assert sp.simplify(comm - 2 * sp.I * tau2 * sp.sin(tR - tL)) == sp.zeros(2)
    # KL, outward normals: L side (n = +z):  sigma_L (i tau2 theta'_L) = [G_L, G_R]/(2 R_B)
    sL, sR, RB, dL, dR = sp.symbols("sigma_L sigma_R R_B dtheta_L dtheta_R", positive=True)
    eqL = sL * sp.I * tau2 * dL - comm / (2 * RB)
    solL = sp.solve(eqL[0, 1], dL)[0]
    assert sp.simplify(solL - sp.sin(tR - tL) / (RB * sL)) == 0
    # R side (n = -z):  -sigma_R (i tau2 theta'_R) = [G_R, G_L]/(2 R_B)
    eqR = -sR * sp.I * tau2 * dR - (GR * GL - GL * GR) / (2 * RB)
    solR = sp.solve(sp.simplify(eqR[0, 1]), dR)[0]
    assert sp.simplify(solR - sp.sin(tR - tL) / (RB * sR)) == 0
    # flux conservation follows
    assert sp.simplify(sL * solL - sR * solR) == 0
    return {"KL": "sigma_L theta'_L = sin(theta_R - theta_L)/R_B = sigma_R theta'_R"}


def check_variational_bcs():
    eps, Delta, a = sp.symbols("epsilon Delta a", real=True)
    e, hbar, N0L, N0R, rhoL, rhoR, RB = sp.symbols("e hbar N0_L N0_R rho_L rho_R R_B",
                                                   positive=True)
    th = sp.Symbol("theta")
    dth = sp.Symbol("theta_z")
    D = sp.Symbol("D", positive=True)
    N0 = sp.Symbol("N0", positive=True)
    lag = N0 * (hbar * D / 4 * dth**2 - eps * sp.cos(th) - Delta * sp.sin(th)
                - a / 4 * sp.cos(2 * th))
    # Euler-Lagrange: d/dz (dL/dtheta') - dL/dtheta = 0 with dL/dtheta' = N0 hbar D theta'/2
    dL_ddth = sp.diff(lag, dth)
    assert sp.simplify(dL_ddth - N0 * hbar * D * dth / 2) == 0
    thpp = sp.Symbol("theta_zz")
    EL = N0 * hbar * D / 2 * thpp - sp.diff(lag, th)
    usadel = (hbar * D / 2 * thpp - eps * sp.sin(th) + Delta * sp.cos(th)
              - a * sp.sin(th) * sp.cos(th))
    assert sp.simplify(EL - N0 * usadel) == 0
    # N0 hbar D / 2 with D = 1/(2 e^2 N0 rho) is hbar sigma/(4 e^2)
    flux_coef = (N0 * hbar * D / 2).subs(D, 1 / (2 * e**2 * N0 * rhoL))
    assert sp.simplify(flux_coef - hbar / (4 * e**2 * rhoL)) == 0
    # interface energy and natural BCs
    tL, tR, dL, dR = sp.symbols("theta_L theta_R dtheta_L dtheta_R")
    U = hbar / (4 * e**2 * RB) * (1 - sp.cos(tR - tL))
    # boundary terms of the bulk variation: +coef_L theta'_L dthL (upper end of L),
    # -coef_R theta'_R dthR (lower end of R); stationarity: coef theta' +- dU/dtheta = 0
    bcL = hbar / (4 * e**2 * rhoL) * dL + sp.diff(U, tL)
    bcR = -hbar / (4 * e**2 * rhoR) * dR + sp.diff(U, tR)
    solL = sp.solve(bcL, dL)[0]
    solR = sp.solve(bcR, dR)[0]
    assert sp.simplify(solL - rhoL * sp.sin(tR - tL) / RB) == 0
    assert sp.simplify(solR - rhoR * sp.sin(tR - tL) / RB) == 0
    return {"natural_bc": "theta'_i / rho_i = sin(theta_R - theta_L)/R_B"}


def check_flux_symmetry():
    """Green's identity on two layers; the boundary term vanishes with linearised KL BCs."""
    sL, sR, RB = sp.symbols("sigma_L sigma_R R_B", positive=True)
    uL, uR, wL, wR = sp.symbols("u_L u_R w_L w_R")
    # derivatives at the interface fixed by the linearised BCs
    upL = (uR - uL) / (RB * sL)
    upR = (uR - uL) / (RB * sR)
    wpL = (wR - wL) / (RB * sL)
    wpR = (wR - wL) / (RB * sR)
    # <u, L w> - <L u, w> = (hbar/4e^2) [sigma (u w' - w u')]_{interface, L side upper end}
    #                        - (same on R side lower end); free surfaces contribute 0
    B = sL * (uL * wpL - wL * upL) - sR * (uR * wpR - wR * upR)
    assert sp.simplify(B) == 0
    return {"flux_symmetric": True}


def check_limits():
    sL, RB = sp.symbols("sigma_L R_B", positive=True)
    tL, tR, dL = sp.symbols("theta_L theta_R dtheta_L")
    row = RB * sL * dL - sp.sin(tR - tL)
    # R_B -> 0: sin(theta_R - theta_L) = 0 -> continuity
    assert sp.simplify(row.subs(RB, 0) + sp.sin(tR - tL)) == 0
    # R_B -> inf (row / R_B): sigma_L theta'_L = 0
    assert sp.limit(row / RB, RB, sp.oo) == sL * dL
    return {"limits": "R_B=0 continuity, R_B=inf decoupled"}


def run_all():
    out = {}
    for f in (check_nambu_algebra, check_variational_bcs, check_flux_symmetry, check_limits):
        out[f.__name__] = f()
    return out


if __name__ == "__main__":
    for k, v in run_all().items():
        print(k, v)
