"""D3 -- Finite-volume face conductance between materials, and alpha from Hellmann-Feynman.

The kinetic sheet current is discretised on cell faces. Between cell centres a and b the current
crosses half of each cell in series: lengths d_a/2 and d_b/2 along the current, face length l,
sheet inductances L_a and L_b.

Results verified here
---------------------
1. Face inductance L_f = (L_a d_a/2 + L_b d_b/2)/l, conductance G = 1/L_f, and the kinetic energy of
   a face current I splits between the materials as L_a d_a/(L_a d_a + L_b d_b); this split equals
   -d ln G / d ln L_a.
2. Hellmann-Feynman for the generalized symmetric eigenproblem K(p) x = lambda C x:
   d lambda/dp = x^T (dK/dp) x / x^T C x.
3. Kinetic-inductance fraction of material m. With branch currents I = (L_k + M)^{-1} B^T phi,
   inductive energy U_L = I^T (L_k + M) I and kinetic energy of material m E_m = I^T L_k,m I,
       -2 d ln f / d ln L_s,m = E_m / U_L = alpha_m,
   for the full inductance (kinetic plus magnetic), checked with mpmath on a random network.
   With M = 0 the alpha_m sum to 1 (all inductance kinetic).
See docs/background/em-solver.md, "Kinetic-inductance fractions".
"""

from __future__ import annotations

import mpmath as mp
import sympy as sp


def check_face_conductance():
    La, Lb, da, db, ell, Jf = sp.symbols("L_a L_b d_a d_b ell I_f", positive=True)
    Lf = (La * da / 2 + Lb * db / 2) / ell
    G = 1 / Lf
    Ea = Jf**2 * La * da / (2 * ell)
    E = Jf**2 * Lf
    split = sp.simplify(Ea / E)
    assert sp.simplify(split - La * da / (La * da + Lb * db)) == 0
    assert sp.simplify(-sp.diff(sp.log(G), La) * La - split) == 0
    return {"G": G, "energy split a": split}


def check_hellmann_feynman_symbolic():
    p = sp.symbols("p", real=True)
    k11, k12, k22, c11, c12, c22 = sp.symbols("k11 k12 k22 c11 c12 c22", real=True)
    # a 2x2 generalized symmetric problem with a parameter-dependent K
    K = sp.Matrix([[k11 + p, k12], [k12, k22]])
    C = sp.Matrix([[c11, c12], [c12, c22]])
    lam = sp.symbols("lambda")
    char = sp.expand((K - lam * C).det())
    # implicit derivative of the root
    dlam_dp = -sp.diff(char, p) / sp.diff(char, lam)
    # eigenvector of (K - lam C): x = (K12 - lam C12, -(K11 - lam C11)) transposed
    x = sp.Matrix([k12 - lam * c12, -(k11 + p - lam * c11)])
    hf = (x.T * K.diff(p) * x)[0] / (x.T * C * x)[0]
    diff = sp.simplify((dlam_dp - hf).subs(lam, sp.solve(char, lam)[0]))
    assert diff == 0
    return {"d lambda/dp": "x^T K' x / x^T C x"}


def _network(n_nodes=5, seed=3):
    """A small pseudo-random network: incidence B (nodes x branches), C and M (SPD), materials."""
    # a ring with two chords, plus one branch from node 0 to the ground (b = None), so that the
    # network is not floating and B L^-1 B^T has no zero eigenvalue
    branches = [(i, (i + 1) % n_nodes) for i in range(n_nodes)] + [(0, 2), (1, 3), (0, None)]
    nb = len(branches)
    B = mp.zeros(n_nodes, nb)
    for e, (a, b) in enumerate(branches):
        B[a, e] = 1
        if b is not None:
            B[b, e] = -1
    state = seed

    def r():
        nonlocal state
        state = (1103515245 * state + 12345) % 2**31
        return mp.mpf(state) / 2**31

    A = mp.matrix([[r() for _ in range(n_nodes)] for _ in range(n_nodes)])
    C = A * A.T + n_nodes * mp.eye(n_nodes)          # SPD capacitance (grounded nodes)
    R = mp.matrix([[r() for _ in range(nb)] for _ in range(nb)])
    M = (R * R.T) * mp.mpf("0.05")                    # SPD magnetic partial inductances
    material = [e % 2 for e in range(nb)]             # two materials
    return B, C, M, material


def _omega2(B, C, M, material, Ls):
    nb = B.cols
    Lk = mp.diag([Ls[material[e]] for e in range(nb)])
    Kmat = B * mp.inverse(Lk + M) * B.T
    # smallest eigenvalue of C^{-1} K
    ev, vec = mp.eig(mp.inverse(C) * Kmat)
    idx = min(range(len(ev)), key=lambda i: mp.re(ev[i]))
    lam = mp.re(ev[idx])
    phi = mp.matrix([mp.re(vec[i, idx]) for i in range(vec.rows)])
    return lam, phi, Lk


def check_alpha_from_energies():
    mp.mp.dps = 30
    B, C, M, material = _network()
    Ls = [mp.mpf("1.0"), mp.mpf("0.3")]
    lam, phi, Lk = _omega2(B, C, M, material, Ls)
    cur = mp.inverse(Lk + M) * B.T * phi
    U = (cur.T * (Lk + M) * cur)[0]
    out = {}
    total_kin = 0
    for m in (0, 1):
        Em = sum(Lk[e, e] * cur[e] ** 2 for e in range(B.cols) if material[e] == m)
        total_kin += Em
        h = mp.mpf("1e-12")
        Lp, Lm = list(Ls), list(Ls)
        Lp[m] *= 1 + h
        Lm[m] *= 1 - h
        lp = _omega2(B, C, M, material, Lp)[0]
        lm = _omega2(B, C, M, material, Lm)[0]
        dlnlam = (mp.log(lp) - mp.log(lm)) / (mp.log(1 + h) - mp.log(1 - h))
        alpha_fd = -dlnlam            # -2 d ln f / d ln L = -d ln omega^2 / d ln L
        alpha_en = Em / U
        assert abs(alpha_fd - alpha_en) < mp.mpf("1e-15"), (alpha_fd, alpha_en)
        out[f"alpha_{m}"] = float(alpha_en)
    out["alpha_geo"] = float(1 - total_kin / U)
    # without magnetic inductance the kinetic fractions sum to one
    lam0, phi0, Lk0 = _omega2(B, C, 0 * M, material, Ls)
    I0 = mp.inverse(Lk0) * B.T * phi0
    U0 = (I0.T * Lk0 * I0)[0]
    s = sum(Lk0[e, e] * I0[e] ** 2 for e in range(B.cols)) / U0
    assert abs(s - 1) < mp.mpf("1e-25")
    return out


def run_all() -> dict:
    out = {}
    for fn in (check_face_conductance, check_hellmann_feynman_symbolic, check_alpha_from_energies):
        out[fn.__name__] = fn()
    return out


if __name__ == "__main__":
    for name, res in run_all().items():
        print(f"{name}: {res}")
