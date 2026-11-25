"""D1 -- Stored energy, dissipated power, and which coupling Q enters U.

What is derived and verified
----------------------------
1. Symmetric notch, temporal coupled-mode theory (e^{+i w t}):

       da/dt = (i w_r - kappa/2) a + sqrt(kappa_c/2) s_in,   s_out = s_in - sqrt(kappa_c/2) a,
       s_refl = -sqrt(kappa_c/2) a,   |a|^2 = U,  |s|^2 = power,
       kappa = kappa_i + kappa_c,  kappa_i = w_r/Q_i,  kappa_c = w_r/Q_c.

   Gives exactly S21 = 1 - (Q_t/Q_c)/(1 + 2 i Q_t x), S11 = S21 - 1,
   U = 2 Q_t^2 P_g / [Q_c w_r (1 + 4 Q_t^2 x^2)], and P_g (1 - |S21|^2 - |S11|^2) = w_r U/Q_i.
   The instantaneous power balance dU/dt = P_in - P_out - kappa_i U holds for any a(t), s(t).

2. The same from a lumped circuit: series R-L-C shunt to ground on a Z0 through line.
   Q_i = w0 L/R, Q_c = 2 w0 L/Z0 (the resonator sees the two line halves in parallel), and the
   circuit U = (L|I|^2/4)(1 + w0^2/w^2) equals the CMT U up to O(x) (i.e. O(1/Q)).

3. Asymmetric (Khalil) case.  General lossless reciprocal background C (2x2, unitary, symmetric)
   and coupling vector d with C d* = -d (time reversal), |d1|^2 + |d2|^2 = kappa_c:
       S21/C21 = 1 - (w/(2 Qhat_c)) / (i Delta + kappa/2),   1/Qhat_c = -2 d1 d2 /(w C21).
   Then EXACTLY  Re(1/Qhat_c) = kappa_c/w  -- the package's Q_c = 1/Re(1/Qhat_c) is the true
   total external rate, so Q_t = (1/Q_i + 1/Q_c)^{-1} in the closure is right.
   But U = 4 kappa_1 Q_t^2 P_g/[w^2 (1 + 4 y^2)] = c_U * [symmetric formula],
       c_U = 2 kappa_1/kappa_c = 2|d1|^2/kappa_c,
   and c_U is NOT fixed by S21.  It obeys the exact identity
       (c_U - 1)^2 cos^2(phi) + sin^2(phi) = |C11|^2,
   so |c_U - 1| = sqrt(|C11|^2 - sin^2 phi)/cos(phi) (first order in the unmeasured background
   reflection), and requires |C11| >= |sin phi|.  Replacing Q_c by |Qhat_c| is the special case
   c_U = 1/cos(phi) (second order in phi); it is not singled out by the physics.  The minimal-
   reflection configuration |C11| = |sin phi| gives c_U = 1, i.e. Q_c = 1/Re(1/Qhat_c).
   c_U is a frequency- and power-independent constant: it multiplies P_g and is absorbed by the
   attenuation calibration (see D7).

4. Explicit circuit with the mismatch on the output side (node admittance Y0 + Y_L): verify the
   Khalil form, kappa_1/kappa_c = G0/(G0 + G_L), U, and the identity above (sympy + mpmath).
"""

from __future__ import annotations

import mpmath as mp
import sympy as sp

mp.mp.dps = 30


def _abs2(z):
    return sp.expand(z * sp.conjugate(z))


# --------------------------------------------------------------------------------------
# 1. symmetric coupled-mode theory
# --------------------------------------------------------------------------------------
def check_cmt_symmetric():
    wr, Qi, Qc, s = sp.symbols("omega_r Q_i Q_c s", positive=True)
    x = sp.Symbol("x", real=True)
    ki, kc = wr / Qi, wr / Qc
    kap = ki + kc
    delta = wr * x  # omega - omega_r with x = (omega - omega_r)/omega_r
    a = sp.sqrt(kc / 2) * s / (sp.I * delta + kap / 2)
    S21 = 1 - sp.sqrt(kc / 2) * a / s
    S11 = -sp.sqrt(kc / 2) * a / s
    Qt = 1 / (1 / Qi + 1 / Qc)
    khalil = 1 - (Qt / Qc) / (1 + 2 * sp.I * Qt * x)
    assert sp.simplify(S21 - khalil) == 0
    assert sp.simplify(S11 - (S21 - 1)) == 0
    U = sp.simplify(_abs2(a))
    U_formula = 2 * Qt**2 * s**2 / (Qc * wr * (1 + 4 * Qt**2 * x**2))
    assert sp.simplify(U - U_formula) == 0
    P = s**2
    balance = P * (1 - _abs2(S21) - _abs2(S11)) - wr * U / Qi
    assert sp.simplify(balance) == 0
    return {"cmt_symmetric": "S21, U, and P(1-|S21|^2-|S11|^2) = w U/Q_i verified"}


def check_cmt_dynamic_power_balance():
    """d|a|^2/dt = |s|^2 - |s_out|^2 - |s_refl|^2 - kappa_i |a|^2 for arbitrary complex a, s."""
    ar, ai, sr, si, wr = sp.symbols("a_r a_i s_r s_i omega_r", real=True)
    ki, kc = sp.symbols("kappa_i kappa_c", positive=True)
    a = ar + sp.I * ai
    s = sr + sp.I * si
    g = sp.sqrt(kc / 2)
    dadt = (sp.I * wr - (ki + kc) / 2) * a + g * s
    dU = sp.expand(sp.conjugate(a) * dadt + a * sp.conjugate(dadt))
    s_out = s - g * a
    s_ref = -g * a
    rhs = _abs2(s) - _abs2(s_out) - _abs2(s_ref) - ki * _abs2(a)
    assert sp.simplify(dU - rhs) == 0
    return {"cmt_dynamic_balance": "ok"}


# --------------------------------------------------------------------------------------
# 2. lumped circuit
# --------------------------------------------------------------------------------------
def check_lumped_series_rlc():
    R, L, Z0, V, w0 = sp.symbols("R L Z_0 V_p omega_0", positive=True)
    X = sp.Symbol("X", real=True)  # reactance of the series LC, X = 2 w0 L x_c near resonance
    Zsh = R + sp.I * X
    S21 = 2 * Zsh / (2 * Zsh + Z0)
    S11 = -Z0 / (2 * Zsh + Z0)
    assert sp.simplify(S11 - (S21 - 1)) == 0
    Qi = w0 * L / R
    Qc = 2 * w0 * L / Z0
    Qt = 1 / (1 / Qi + 1 / Qc)
    xc = X / (2 * w0 * L)
    khalil = 1 - (Qt / Qc) / (1 + 2 * sp.I * Qt * xc)
    assert sp.simplify(S21 - khalil) == 0
    # node voltage = V_p (1 + S11), current I = node voltage / Zsh
    Ires = V * (1 + S11) / Zsh
    P = V**2 / (2 * Z0)
    Pdiss = sp.simplify(R * _abs2(Ires) / 2)
    assert sp.simplify(P * (1 - _abs2(S21) - _abs2(S11)) - Pdiss) == 0
    # stored energy of the series LC at frequency w: (L|I|^2/4)(1 + w0^2/w^2); at w = w0 it is
    # L|I|^2/2.  Compare with the CMT formula (same leading order).
    U_res = L * _abs2(Ires) / 2
    U_cmt = 2 * Qt**2 * P / (Qc * w0 * (1 + 4 * Qt**2 * xc**2))
    assert sp.simplify(U_res - U_cmt) == 0
    # finite-detuning correction factor (1 + w0^2/w^2)/2 = 1 - x + O(x^2)
    x = sp.Symbol("x", real=True)
    corr = sp.series((1 + 1 / (1 + x) ** 2) / 2, x, 0, 2).removeO()
    assert sp.simplify(corr - (1 - x)) == 0
    return {"lumped_rlc": "Q_c = 2 w0 L/Z0, U matches CMT to O(x)"}


# --------------------------------------------------------------------------------------
# 3. general background: Khalil Q_c and the partial input rate
# --------------------------------------------------------------------------------------
def _background(psi, rho, chi):
    """Symmetric unitary 2x2 (general up to the reciprocal/lossless constraints)."""
    t = mp.sqrt(1 - rho**2)
    e = mp.expj(psi)
    return [[e * rho * mp.expj(chi), e * 1j * t], [e * 1j * t, e * rho * mp.expj(-chi)]]


def check_general_background_identities(n_samples: int = 400):
    """Random (C, d) with C d* = -d: Re(-2 d1 d2/C21) = |d|^2 and the c_U identity."""
    rng = mp.rand
    worst_re = mp.mpf(0)
    worst_cu = mp.mpf(0)
    for _ in range(n_samples):
        psi = 2 * mp.pi * rng()
        chi = 2 * mp.pi * rng()
        rho = mp.mpf("0.95") * rng()
        C = _background(psi, rho, chi)
        w = [rng() - 0.5 + 1j * (rng() - 0.5), rng() - 0.5 + 1j * (rng() - 0.5)]
        # d = w - C w*  solves C d* = -d because C C* = 1 for symmetric unitary C
        d = [
            w[0] - (C[0][0] * mp.conj(w[0]) + C[0][1] * mp.conj(w[1])),
            w[1] - (C[1][0] * mp.conj(w[0]) + C[1][1] * mp.conj(w[1])),
        ]
        # time-reversal constraint holds
        for i in range(2):
            lhs = C[i][0] * mp.conj(d[0]) + C[i][1] * mp.conj(d[1])
            assert abs(lhs + d[i]) < mp.mpf("1e-25")
        kc = abs(d[0]) ** 2 + abs(d[1]) ** 2
        inv_qhat = -2 * d[0] * d[1] / C[0][1]  # times omega; omega drops out of the identities
        worst_re = max(worst_re, abs(mp.re(inv_qhat) - kc) / kc)
        cphi = mp.re(inv_qhat) / abs(inv_qhat)
        sphi2 = 1 - cphi**2
        cU = 2 * abs(d[0]) ** 2 / kc
        lhs = (cU - 1) ** 2 * cphi**2 + sphi2
        worst_cu = max(worst_cu, abs(lhs - abs(C[0][0]) ** 2))
        # bound |C21| <= cos(phi)
        assert abs(C[0][1]) <= cphi + mp.mpf("1e-20")
    assert worst_re < mp.mpf("1e-25")
    assert worst_cu < mp.mpf("1e-25")
    return {
        "Re_invQc_equals_kappa_c_maxerr": float(worst_re),
        "cU_identity_maxerr": float(worst_cu),
    }


def check_general_background_symbolic():
    """Symbolic proof of 2 d1 d2/C21 = -kappa_c - 2 i Im[(C11/C21) d1* d2] from C d* = -d."""
    d1r, d1i, d2r, d2i = sp.symbols("d1r d1i d2r d2i", real=True)
    c11, c21 = sp.symbols("c11 c21")  # complex entries
    d1 = d1r + sp.I * d1i
    d2 = d2r + sp.I * d2i
    # Unitarity of symmetric C: C22 = -conj(C11) C21/conj(C21)
    c22 = -sp.conjugate(c11) * c21 / sp.conjugate(c21)
    # the two constraint equations, solved for d1, d2 in terms of conjugates:
    e1 = -(c11 * sp.conjugate(d1) + c21 * sp.conjugate(d2))
    e2 = -(c21 * sp.conjugate(d1) + c22 * sp.conjugate(d2))
    # multiply constraint 1 by d2, constraint 2 by d1 and add (using d_i = e_i):
    lhs = 2 * d1 * d2 / c21
    via = (e1 * d2 + d1 * e2) / c21
    kappa = d1 * sp.conjugate(d1) + d2 * sp.conjugate(d2)
    im_term = (c11 / c21) * sp.conjugate(d1) * d2
    claim = -kappa - (im_term - sp.conjugate(im_term))
    assert sp.simplify(sp.expand(via - claim)) == 0
    del lhs
    return {"general_background_symbolic": "2 d1 d2/C21 = -kappa_c - 2i Im[(C11/C21) d1* d2]"}


def check_output_side_mismatch_symbolic():
    """Node admittance Y_env = G0 + G_L + i B_L (matched input, lossless mismatched output).

    For a series resonator, 1/Qhat_c = Z_env/(w L) with Z_env = 1/Y_env, kappa_1/kappa_c =
    G0/(G0+G_L); background reflection C11 = (Y0 - Y_L)/(Y0 + Y_L).  Verify the c_U identity."""
    G0, GL = sp.symbols("G_0 G_L", positive=True)
    BL = sp.Symbol("B_L", real=True)
    Yenv = G0 + GL + sp.I * BL
    Zenv = 1 / Yenv
    cphi2 = sp.re(Zenv) ** 2 / (sp.re(Zenv) ** 2 + sp.im(Zenv) ** 2)
    sphi2 = 1 - cphi2
    cU = 2 * G0 / (G0 + GL)
    C11 = (G0 - (GL + sp.I * BL)) / (G0 + GL + sp.I * BL)
    lhs = (cU - 1) ** 2 * cphi2 + sphi2
    assert sp.simplify(lhs - _abs2(C11)) == 0
    return {"output_mismatch_identity": "(c_U-1)^2 cos^2 phi + sin^2 phi = |C11|^2"}


def check_output_side_mismatch_circuit():
    """Full circuit: series RLC shunt at the node, output line of electrical length theta to a
    shunt susceptance b (normalised), then a matched line.  Exact transfer functions.

    Verify that S21/S21_bg is the Khalil form with 1/Qhat_c = Z_env/(w_r L) to O(1/Q), that
    Re(1/Qhat_c) is the true external rate, and that U = c_U x (symmetric formula)."""
    Z0 = mp.mpf(50)
    Y0 = 1 / Z0
    w0 = 2 * mp.pi * mp.mpf("4.5e9")
    Qi_true = mp.mpf("2e5")
    L = mp.mpf("1e-5")  # Q_c = 2 w0 L/Z0 ~ 1.1e4
    C = 1 / (w0**2 * L)
    R = w0 * L / Qi_true
    b, theta = mp.mpf("0.3"), mp.mpf("0.4")  # |Gamma_d| = b/2 ~ 0.15
    yd = 1 + 1j * b

    def YL(w):
        th = theta * w / w0
        return Y0 * (yd + 1j * mp.tan(th)) / (1 + 1j * yd * mp.tan(th))

    def response(w, with_res=True):
        Ysh = 1 / (R + 1j * w * L + 1 / (1j * w * C)) if with_res else 0
        V = 2 * Y0 / (Y0 + YL(w) + Ysh)  # node voltage per unit incident V+
        th = theta * w / w0
        S21 = V / (mp.cos(th) + 1j * yd * mp.sin(th))
        S11 = V - 1
        Ires = V * Ysh
        return S21, S11, Ires

    # resonance of the loaded circuit: Im(Z_sh + Z_env) = 0
    def imag_total(w):
        return mp.im(R + 1j * w * L + 1 / (1j * w * C) + 1 / (Y0 + YL(w)))

    wr = mp.findroot(imag_total, w0)
    Zenv = 1 / (Y0 + YL(wr))
    invQhat = Zenv / (wr * L)
    Qc = 1 / mp.re(invQhat)
    Qi = wr * L / R
    Qt = 1 / (1 / Qi + 1 / Qc)
    GL = mp.re(YL(wr))
    kc = mp.re(Zenv) / L
    k1 = kc * Y0 / (Y0 + GL)
    cU = 2 * k1 / kc
    worst_s = mp.mpf(0)
    worst_u = mp.mpf(0)
    P = mp.mpf(1) / (2 * Z0)  # |V+| = 1
    for y in (-2, -0.5, 0, 0.3, 1.5):
        x = mp.mpf(y) / Qt
        w = wr * (1 + x)
        S21, S11, Ires = response(w)
        S21bg, _, _ = response(w, with_res=False)
        khal = 1 - Qt * invQhat / (1 + 2j * Qt * x)
        worst_s = max(worst_s, abs(S21 / S21bg - khal))
        U = (L * abs(Ires) ** 2 / 4) * (1 + (1 / (w * mp.sqrt(L * C))) ** 2)
        U_sym = 2 * Qt**2 * P / (Qc * wr * (1 + 4 * Qt**2 * x**2))
        worst_u = max(worst_u, abs(U / (cU * U_sym) - 1))
        # power balance: dissipated power equals the resonator's ohmic loss exactly
        Pd = P * (1 - abs(S21) ** 2 - abs(S11) ** 2)
        assert abs(Pd - R * abs(Ires) ** 2 / 2) / Pd < mp.mpf("1e-20")
    tol = 20 / Qt
    assert worst_s < tol
    assert worst_u < tol
    phi = mp.arg(invQhat)
    S11bg = response(wr, with_res=False)[1]
    ident = (cU - 1) ** 2 * mp.cos(phi) ** 2 + mp.sin(phi) ** 2
    assert abs(ident - abs(S11bg) ** 2) < 1e-20
    return {
        "mismatch_phi_rad": float(phi),
        "mismatch_c_U": float(cU),
        "mismatch_1_over_cosphi": float(1 / mp.cos(phi)),
        "mismatch_bg_reflection": float(abs(S11bg)),
        "mismatch_khalil_maxdev": float(worst_s),
        "mismatch_U_maxdev": float(worst_u),
    }


def check_weak_discontinuity_expansion():
    """Small shunt susceptance b at electrical distance theta on the output line:
    phi = -(b/2) cos(2 theta), c_U - 1 = -(b/2) sin(2 theta) to first order in b, so
    (c_U-1)^2 + phi^2 = |Gamma_d|^2 = b^2/4: the U correction is first order in b, cos(phi) is
    second order."""
    b, th = sp.symbols("b theta", real=True)
    yd = 1 + sp.I * b
    tn = sp.tan(th)
    yL = (yd + sp.I * tn) / (1 + sp.I * yd * tn)
    GL = sp.re(sp.expand_complex(yL))
    BL = sp.im(sp.expand_complex(yL))
    GL1 = sp.simplify(sp.series(GL, b, 0, 2).removeO())
    BL1 = sp.simplify(sp.series(BL, b, 0, 2).removeO())
    # phi = arg(Z_env) = -atan(BL/(1+GL)) ~ -BL/2 ; c_U = 2/(1+GL) ~ 1 - (GL-1)/2
    phi1 = sp.simplify(-BL1 / 2)
    cU1 = sp.simplify(-(GL1 - 1) / 2)
    assert sp.simplify(sp.expand_trig(phi1 + (b / 2) * sp.cos(2 * th))) == 0
    assert sp.simplify(sp.expand_trig(cU1 + (b / 2) * sp.sin(2 * th))) == 0
    return {"weak_discontinuity": "phi = -(b/2)cos 2th, c_U-1 = -(b/2) sin 2th"}


def run_all():
    out = {}
    out.update(check_cmt_symmetric())
    out.update(check_cmt_dynamic_power_balance())
    out.update(check_lumped_series_rlc())
    out.update(check_general_background_symbolic())
    out.update(check_general_background_identities())
    out.update(check_output_side_mismatch_symbolic())
    out.update(check_output_side_mismatch_circuit())
    out.update(check_weak_discontinuity_expansion())
    return out


if __name__ == "__main__":
    import pprint

    pprint.pprint(run_all(), width=110)
