"""D1 -- Coupling quality factor of a quasi-static resonator mode on a matched feedline.

The resonator couples to a feedline of impedance Z0 (matched in both directions) in two ways:
the charge q_fl that its mode induces on the grounded feedline centre conductor, which injects a
shunt current I_s = j omega q_fl, and the magnetic flux Phi_fl that its current links into the
feedline circuit, which adds a series EMF V_s = j omega Phi_fl. Mode normalisation: phi is the
potential pattern with c = phi^T C phi (twice the peak electric energy); q_fl and Phi_fl are for
that same amplitude.

Results verified here
---------------------
1. Shunt source I_s and series source V_s at one point of a matched line launch voltage waves
   V_minus = (Z0 I_s - V_s)/2 (towards port 1) and V_plus = (Z0 I_s + V_s)/2 (towards port 2).
   The radiated power P = (|V_plus|^2 + |V_minus|^2)/(2 Z0) = Z0|I_s|^2/4 + |V_s|^2/(4 Z0) for ANY
   relative phase, so the capacitive and inductive coupling rates add.
2. The emission is symmetric (|V_plus| = |V_minus|, no directivity) exactly when
   Re(Z0 I_s V_s*) = 0.
   In a resonator mode the induced feedline charge follows the voltage and the flux follows the
   current, which lags it by 90 degrees: I_s ~ j omega q and V_s ~ -omega^2 q, in quadrature.
3. Q_c from energy balance, Q_c = omega W / P with W = c/2:
       1/Q_c = (omega / (2c)) (Z0 q_fl^2 + Phi_fl^2 / Z0).
4. Lumped checks. (a) A parallel LC coupled through C_c to the line (which sees Z0/2): the exact
   coupling-branch conductance gives Q_c = 2(C + C_c)/(omega C_c^2 Z0) to leading order in C_c,
   equal to item 3 with c = (C + C_c)V^2 and q_fl = -C_c V. (b) A series LC loop with mutual
   inductance M to the line: the reflected resistance is (omega M)^2/(2 Z0), so
   Q_c = 2 L Z0/(omega M^2), equal to item 3 with Phi_fl = M I and c = L I^2 (equal peak
   electric and magnetic energies).
See docs/background/em-solver.md, "Coupling quality factor".
"""

from __future__ import annotations

import sympy as sp


def check_two_source_launch():
    Z0 = sp.symbols("Z_0", positive=True)
    Is, Vs, V1, V2, I12 = sp.symbols("I_s V_s V_1 V_2 I_12")
    # node 1: shunt source I_s, line to port 1 (Z0), series source to node 2; node 2: line to port 2
    sol = sp.solve(
        [sp.Eq(Is, V1 / Z0 + I12), sp.Eq(I12, V2 / Z0), sp.Eq(V2, V1 + Vs)],
        [V1, V2, I12],
        dict=True,
    )[0]
    assert sp.simplify(sol[V1] - (Z0 * Is - Vs) / 2) == 0
    assert sp.simplify(sol[V2] - (Z0 * Is + Vs) / 2) == 0
    # power for arbitrary complex amplitudes
    a, b, c, d = sp.symbols("a b c d", real=True)
    I_c, V_c = a + sp.I * b, c + sp.I * d
    Vm = (Z0 * I_c - V_c) / 2
    Vp = (Z0 * I_c + V_c) / 2
    P = (sp.Abs(Vp) ** 2 + sp.Abs(Vm) ** 2) / (2 * Z0)
    target = Z0 * sp.Abs(I_c) ** 2 / 4 + sp.Abs(V_c) ** 2 / (4 * Z0)
    assert sp.simplify(sp.expand(P - target, complex=True)) == 0
    # directivity
    asym = sp.expand(sp.Abs(Vp) ** 2 - sp.Abs(Vm) ** 2, complex=True)
    assert sp.simplify(asym - Z0 * sp.re(I_c * sp.conjugate(V_c))) == 0
    return {"P": "Z0|I_s|^2/4 + |V_s|^2/(4 Z0)", "|V+|^2-|V-|^2": "Z0 Re(I_s V_s*)"}


def check_mode_quadrature():
    w, q, Phi_per_I, Cc, C = sp.symbols("omega q k_Phi C_c C", positive=True)
    V = q / C                              # resonator voltage (real amplitude)
    I_res = sp.I * w * q                   # resonator current leads its charge by 90 degrees
    Is = sp.I * w * (Cc * V)               # induced feedline charge follows the voltage
    Vs = sp.I * w * (Phi_per_I * I_res)    # linked flux follows the current
    assert sp.simplify(sp.re(Is * sp.conjugate(Vs))) == 0
    return {"Re(I_s V_s*)": 0}


def check_qc_energy_balance():
    w, c, q, Phi, Z0 = sp.symbols("omega c q_fl Phi_fl Z_0", positive=True)
    P = Z0 * (w * q) ** 2 / 4 + (w * Phi) ** 2 / (4 * Z0)
    Qc = w * (c / 2) / P
    assert sp.simplify(1 / Qc - w / (2 * c) * (Z0 * q**2 + Phi**2 / Z0)) == 0
    return {"1/Q_c": "(omega/2c)(Z0 q_fl^2 + Phi_fl^2/Z0)"}


def check_lumped_capacitive():
    w, C, Cc, Z0, eps = sp.symbols("omega C C_c Z_0 epsilon", positive=True)
    Yc = 1 / (1 / (sp.I * w * eps * Cc) + Z0 / 2)
    G = sp.series(sp.re(sp.expand_complex(Yc)), eps, 0, 3).removeO()
    B_over_w = sp.series(sp.im(sp.expand_complex(Yc)) / w, eps, 0, 2).removeO()
    Qc = w * (C + B_over_w) / G
    lead = sp.limit(Qc * eps**2, eps, 0)
    expected = 2 * C / (w * Cc**2 * Z0)
    assert sp.simplify(lead - expected) == 0
    # the MoM form 2c/(omega q_fl^2 Z0) with c = (C + C_c)V^2, q_fl = -C_c V, to the same order
    V = sp.symbols("V", positive=True)
    mom = 2 * ((C + eps * Cc) * V**2) / (w * (eps * Cc * V) ** 2 * Z0)
    assert sp.simplify(sp.limit(mom * eps**2, eps, 0) - expected) == 0
    return {"Q_c (capacitive)": "2(C + C_c)/(omega C_c^2 Z0)"}


def check_lumped_inductive():
    w, L, M, Z0, Ir = sp.symbols("omega L M Z_0 I_r", positive=True)
    I_line = sp.I * w * M * Ir / (2 * Z0)      # EMF j omega M I_r drives 2 Z0 in series
    back_emf = sp.I * w * M * I_line
    R_refl = sp.simplify(-back_emf / Ir)
    assert sp.simplify(R_refl - (w * M) ** 2 / (2 * Z0)) == 0
    Qc = w * L / R_refl
    assert sp.simplify(Qc - 2 * L * Z0 / (w * M**2)) == 0
    c = L * Ir**2
    Phi = M * Ir
    assert sp.simplify(1 / Qc - w * Phi**2 / (2 * c * Z0)) == 0
    return {"Q_c (inductive)": "2 L Z0/(omega M^2)"}


def run_all() -> dict:
    out = {}
    for fn in (
        check_two_source_launch,
        check_mode_quadrature,
        check_qc_energy_balance,
        check_lumped_capacitive,
        check_lumped_inductive,
    ):
        out[fn.__name__] = fn()
    return out


if __name__ == "__main__":
    for name, res in run_all().items():
        print(f"{name}: {res}")
