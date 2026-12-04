"""D2 -- Magnetic energy of the charging (longitudinal) sheet current on a dielectric half-space.

A sheet current K e^{j(omega t + k x)} in the plane z = 0, between vacuum (z > 0) and a substrate of
relative permittivity eps_r (z < 0), splits into a transverse part K_T (along y, divergence-free)
and a longitudinal part K_L (along x), fixed by the charge through continuity:
k K_L = -omega rho. To leading order beyond quasi-statics the magnetic field is sourced by the
total current, sheet plus displacement, J_tot = K delta(z) + j omega D, with D from the
quasi-static potential.

Results verified here (time-averaged energy per unit area, amplitudes K, rho)
-----------------------------------------------------------------------------
1. Potential of the sheet charge: Phi(z) = rho e^{-k|z|} / (eps0 (1 + eps_r) k).
2. Transverse current: W_T = mu0 |K_T|^2 / (8 k).
3. Longitudinal current: only the displacement current makes a field, H_y = omega eps0 eps(z)
   sgn(z) Phi(z), and
       W_L = gamma mu0 |K_L|^2 / (8 k) = gamma mu0 omega^2 |rho|^2 / (8 k^3),
       gamma = (1 + eps_r^2) / (1 + eps_r)^2,
   which is 1/2 in vacuum and about 0.85 on silicon or sapphire.
4. Vacuum cross-check from the 3-D transverse projection of K_L delta(z): the ratio
   int q^2/(k^2+q^2)^2 dq / int 1/(k^2+q^2) dq = 1/2.
This is the term that a solver keeping only the solenoidal (stream-function) part of the current
misses; it is of the same order, (k0 a)^2 ~ L_geo/L_k, as the geometric inductance itself.
See docs/background/em-solver.md.
"""

from __future__ import annotations

import sympy as sp


def _symbols():
    z = sp.symbols("z", real=True)
    k, w, eps0, mu0, er, rho = sp.symbols("k omega epsilon_0 mu_0 epsilon_r rho", positive=True)
    return z, k, w, eps0, mu0, er, rho


def check_potential():
    z, k, w, eps0, mu0, er, rho = _symbols()
    Phi0 = rho / (eps0 * (1 + er) * k)
    Phi_up = Phi0 * sp.exp(-k * z)
    Phi_dn = Phi0 * sp.exp(k * z)
    # Laplace in each half-space with e^{jkx}: Phi'' - k^2 Phi = 0
    assert sp.simplify(sp.diff(Phi_up, z, 2) - k**2 * Phi_up) == 0
    # Gauss: D_z(0+) - D_z(0-) = rho
    Dz_up = -eps0 * sp.diff(Phi_up, z)
    Dz_dn = -eps0 * er * sp.diff(Phi_dn, z)
    assert sp.simplify((Dz_up - Dz_dn).subs(z, 0) - rho) == 0
    return {"Phi(0)": Phi0}


def check_transverse_energy():
    z, k, w, eps0, mu0, er, rho = _symbols()
    K = sp.symbols("K_T", positive=True)
    A = mu0 * K / (2 * k) * sp.exp(-k * sp.Abs(z))    # A_y of a sheet current K_T along y
    Bx2 = sp.diff(mu0 * K / (2 * k) * sp.exp(-k * z), z) ** 2   # same for z < 0 by symmetry
    Bz2 = (k * mu0 * K / (2 * k) * sp.exp(-k * z)) ** 2
    W = 2 * sp.integrate((Bx2 + Bz2) / (4 * mu0), (z, 0, sp.oo))
    assert sp.simplify(W - mu0 * K**2 / (8 * k)) == 0
    W_from_KA = K * A.subs(z, 0) / 4
    assert sp.simplify(W_from_KA - mu0 * K**2 / (8 * k)) == 0
    return {"W_T": "mu0 K_T^2/(8k)"}


def check_longitudinal_energy():
    z, k, w, eps0, mu0, er, rho = _symbols()
    Phi0 = rho / (eps0 * (1 + er) * k)
    # J_dz = j omega eps0 eps(z) E_z; (curl H)_z = j k H_y  =>  H_y = J_dz/(j k)
    Ez_up = k * Phi0 * sp.exp(-k * z)            # -dPhi/dz for z > 0
    Ez_dn = -k * Phi0 * sp.exp(k * z)            # for z < 0
    Hy_up = sp.I * w * eps0 * Ez_up / (sp.I * k)
    Hy_dn = sp.I * w * eps0 * er * Ez_dn / (sp.I * k)
    # x component of Ampere's law away from the sheet: -dH_y/dz = J_dx = j omega eps0 eps (-j k Phi)
    Jdx_up = sp.I * w * eps0 * (-sp.I * k * Phi0 * sp.exp(-k * z))
    assert sp.simplify(-sp.diff(Hy_up, z) - Jdx_up) == 0
    # jump of H_y across the sheet equals the sheet current K_L = -omega rho/k (up to sign)
    KL = -w * rho / k
    jump = sp.simplify((Hy_up - Hy_dn).subs(z, 0))
    assert sp.simplify(sp.Abs(jump) - sp.Abs(KL)) == 0
    W = mu0 / 4 * (
        sp.integrate(sp.Abs(Hy_up) ** 2, (z, 0, sp.oo))
        + sp.integrate(sp.Abs(Hy_dn) ** 2, (z, -sp.oo, 0))
    )
    gamma = (1 + er**2) / (1 + er) ** 2
    assert sp.simplify(W - gamma * mu0 * KL**2 / (8 * k)) == 0
    assert sp.simplify(W - gamma * mu0 * w**2 * rho**2 / (8 * k**3)) == 0
    vac = sp.simplify(gamma.subs(er, 1))
    assert vac == sp.Rational(1, 2)
    return {"gamma": gamma, "gamma(vacuum)": vac, "gamma(eps_r=11.7)": float(gamma.subs(er, 11.7))}


def check_vacuum_transverse_projection():
    k = sp.symbols("k", positive=True)
    q = sp.symbols("q", real=True)
    num = sp.integrate(q**2 / (k**2 + q**2) ** 2, (q, -sp.oo, sp.oo))
    den = sp.integrate(1 / (k**2 + q**2), (q, -sp.oo, sp.oo))
    assert sp.simplify(num / den) == sp.Rational(1, 2)
    return {"ratio": "1/2"}


def run_all() -> dict:
    out = {}
    for fn in (
        check_potential,
        check_transverse_energy,
        check_longitudinal_energy,
        check_vacuum_transverse_projection,
    ):
        out[fn.__name__] = fn()
    return out


if __name__ == "__main__":
    for name, res in run_all().items():
        print(f"{name}: {res}")
