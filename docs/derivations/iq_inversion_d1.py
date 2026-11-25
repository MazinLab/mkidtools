"""IQ-inversion D1: exact inversion, stored energy, ring-down, noise, calibration errors.

Supports ``docs/background/iq-inversion.md``.  Package code:
``mkidtools/models/iq_inversion.py``.

What is derived and verified
----------------------------
1. Inversion identity (sympy).  With the package S21 (Khalil form,
   ``resonance_from_detuning``), 1/Qhat_c = (1 - i asym)/Q_c, asym = 2 Q_c x_a and
   zeta = 1 - S21/g:
       1/(Qhat_c zeta) = 1/Q_r + 2 i y        exactly.
   The Zobrist et al. (2021) Theta_2/D_2 brackets (arXiv:2012.05192v1 Eqs. 10a/10b) are
   Im/2 and Re - 1/Q_c of the same expression.  Their Theta_1/D_1 loop centre is
   Q_r/(2 Qhat_c) in the zeta plane.

2. Stored energy from coupled-mode theory (CMT) with an asymmetric port (sympy + mpmath).
   The output is s2 = C21 s1 + d2 a, so zeta = -d2 a/(C21 s1) at every instant, for any
   a(t).  Hence U = |a|^2 = (|C21|^2/|d2|^2) P_g |zeta|^2 = c_U 2 P_g Q_c |zeta|^2 /
   (omega_r (1 + asym^2)), with c_U = 2|d1|^2/kappa_c (``qp_heating_d1_energy.py``).
   Checked on random lossless reciprocal backgrounds to 1e-25.  The Swenson KI term
   (a/Q)/(1 + 4Q^2x^2) with a ∝ Q^3 equals x_KI,op |zeta|^2/|zeta_op|^2 identically.
   The KI correction is the inverse of the KI feedback loop: its Jacobian
   1 + 4 Q x_KI u/(1 + u^2) is the Swenson fold factor.

3. Ring-down (sympy + mpmath).  At constant drive, d zeta/dt = -(i Delta + kappa/2) zeta +
   eps/2, with eps = -2 d1 d2/C21 constant.  Hence the exact dynamic inversion
   kappa + 2 i Delta = (eps - 2 zeta')/zeta.  To first order in the slow time,
   w_qs = w - tau_c w' with complex tau_c = 2/(omega_r w).  The small-signal transfer
   function is 1/(1 + s tau_c), identical to Zobrist (2022, thesis) Eq. 2.26.  The
   expansion is checked on an exact quadrature solution: the residual scales as T^-2.

4. Noise.  For additive noise nu, E|zeta + nu|^2 = |zeta|^2 + E|nu|^2.  For circular
   Gaussian nu, E[1/(zeta + nu)] = (1/zeta)(1 - exp(-|zeta|^2/sigma^2)) exactly (residues;
   mpmath).  For non-circular noise the bias is (1/zeta) sum (2k-1)!! (rho/zeta^2)^k,
   with rho = E[nu^2].  Linearised: circular noise in zeta maps to circular noise in w
   (conformal map).  The KI-subtraction variance factor for y is
   1 + 16 (x_KI^2 + x_KI y)/|w|^2.

5. Calibration errors (sympy).  A baseline error g -> g(1 + eta) gives the exact Mobius
   map w_est = (1 + eta) w/(1 + eta Qhat_c w).  Its small-signal responsivity is
   1 + eta(1 - 2/zeta) and its secant (large-pulse) responsivity is
   (1 + eta)/((1 + eta/zeta)(1 + eta/zeta_op)).  A Qhat_c error
   1/Qhat_c -> (1 + mu)/Qhat_c gives w_est = (1 + mu) w: a pure rotation and scale of the
   pulse response.  With mu_i = -d asym/(1 + asym^2), a beta = 2dy/d(1/Q_i) error follows,
   d beta = (1 + beta^2) mu_i.

6. Geometric coordinates (sympy).  Theta_1 and D_1 about the operating loop centre are
   orthogonal to first order at any detuning.  At second order,
       Theta_1 = -4Q dy/(1+u^2) - 4Q^3 y0 (da^2 - 4 dy^2)/(1+u^2)^2,
       D_1     = -2Q da/(1+u^2) + 2Q^2 da (da + 8 Q y0 dy)/(1+u^2)^2,
   with u = 2 Q y0 and da = d(1/Q_r).  On resonance D_1 is non-monotonic in the loss:
   1/Q_r -> (1+e)/Q_r and -> (1+1/e)/Q_r give the same D_1 (minimum -1 at e = 1, where the
   state crosses the loop centre and Theta_1 jumps by pi).

7. Small-signal linearised coordinates: dw_lin = -dzeta/(Qhat_c zeta_op^2) =
   dw/(1 + dw/w_op) exactly.
"""

from __future__ import annotations

import mpmath as mp
import sympy as sp

mp.mp.dps = 30

IU = sp.I  # imaginary unit


def _abs2(z):
    return sp.expand(z * sp.conjugate(z))


# --------------------------------------------------------------------------------------
# 1. inversion identity and equivalence with Zobrist (2021)
# --------------------------------------------------------------------------------------
def check_inversion_identity():
    Qi, Qc = sp.symbols("Q_i Q_c", positive=True)
    y, xa = sp.symbols("y x_a", real=True)
    g = sp.Symbol("g")  # complex baseline
    asym = 2 * Qc * xa
    inv_qch = (1 - IU * asym) / Qc
    # package form (resonance_from_detuning)
    s21 = (Qc + 2 * IU * Qi * Qc * (y + xa)) / (Qi + Qc + 2 * IU * Qi * Qc * y)
    zeta = 1 - (g * s21) / g
    w = 1 / Qi + 1 / Qc + 2 * IU * y
    assert sp.simplify(inv_qch / zeta - w) == 0
    # the forward map is the Khalil form 1 - (1/Qhat_c)/w
    assert sp.simplify(s21 - (1 - inv_qch / w)) == 0
    # Mobius: S21/g = (w - q)/w, matrix [[1, -q], [1, 0]] with determinant q != 0, so the
    # inverse is again Mobius: w = q/(1 - S21/g)
    W, S = sp.symbols("w S")
    assert sp.simplify(((W - inv_qch) / W).subs(W, inv_qch / (1 - S)) - S) == 0
    return {"inversion_identity": "1/(Qhat_c zeta) = 1/Q_r + 2iy exactly (package S21 form)"}


def check_zobrist_equivalence():
    """Zobrist et al. (2021) Eqs. (10a)/(10b) brackets == Im/2 and Re - 1/Q_c of 1/(Qhat_c zeta)."""
    Qc = sp.Symbol("Q_c", positive=True)
    xa, Iz, Qz = sp.symbols("x_a I Q", real=True)
    Z = Iz + IU * Qz
    asym = 2 * Qc * xa
    w = (1 - IU * asym) / (Qc * (1 - Z))
    abs1mZ2 = (1 - Iz) ** 2 + Qz**2
    x_zob = (Qz + 2 * Qc * xa * (Iz - 1)) / (2 * Qc * abs1mZ2)
    invqi_zob = (Iz - (Iz**2 + Qz**2) + 2 * Qc * xa * Qz) / (Qc * abs1mZ2)
    w_re = sp.simplify(sp.re(sp.expand_complex(w)))
    w_im = sp.simplify(sp.im(sp.expand_complex(w)))
    assert sp.simplify(w_im / 2 - x_zob) == 0
    assert sp.simplify(w_re - 1 / Qc - invqi_zob) == 0
    # Theta_1/D_1 centre: 1 - Z - Q/(2Q_c) + i Q x_a = zeta - Q/(2 Qhat_c)
    Q = sp.Symbol("Q", positive=True)
    centre_zob = Q / (2 * Qc) - IU * Q * xa
    assert sp.simplify(centre_zob - Q * (1 - IU * asym) / (2 * Qc)) == 0
    return {"zobrist_equivalence": "Theta_2/D_2 brackets = y and 1/Q_i of 1/(Qhat_c zeta)"}


# --------------------------------------------------------------------------------------
# 2. stored energy: CMT with an asymmetric port
# --------------------------------------------------------------------------------------
def check_cmt_instantaneous_field_relation():
    """zeta = 1 - s2/(C21 s1) = -d2 a/(C21 s1) for ARBITRARY a (not only steady state)."""
    a, s1, d1, d2, c21 = sp.symbols("a s_1 d_1 d_2 C_21")
    s2 = c21 * s1 + d2 * a
    zeta = 1 - s2 / (c21 * s1)
    assert sp.simplify(zeta - (-d2 * a / (c21 * s1))) == 0
    # |a|^2 = |C21|^2 |s1|^2 |zeta|^2 / |d2|^2
    lhs = _abs2(a)
    rhs = _abs2(c21) * _abs2(s1) * _abs2(zeta) / _abs2(d2)
    assert sp.simplify(lhs - rhs) == 0
    # steady state: a = d1 s1/(i Delta + kappa/2) gives zeta = (eps/2)/(i Delta + kappa/2)
    Delta = sp.Symbol("Delta", real=True)
    kappa = sp.Symbol("kappa", positive=True)
    a_ss = d1 * s1 / (IU * Delta + kappa / 2)
    eps = -2 * d1 * d2 / c21
    assert sp.simplify(zeta.subs(a, a_ss) - (eps / 2) / (IU * Delta + kappa / 2)) == 0
    # dimensionless: Q_r = w_r/kappa, y = Delta/w_r, 1/Qhat_c = eps/w_r -> Khalil zeta
    wr = sp.Symbol("omega_r", positive=True)
    Qr, yy = wr / kappa, Delta / wr
    assert sp.simplify(zeta.subs(a, a_ss) - (eps / wr) / (1 / Qr + 2 * IU * yy)) == 0
    return {"cmt_field_relation": "zeta = -d2 a/(C21 s1) instantaneous; U = |C21/d2|^2 P |zeta|^2"}


def _background(psi, rho, chi):
    """Symmetric unitary 2x2 (as in qp_heating_d1_energy.py)."""
    t = mp.sqrt(1 - rho**2)
    e = mp.expj(psi)
    return [[e * rho * mp.expj(chi), e * 1j * t], [e * 1j * t, e * rho * mp.expj(-chi)]]


def check_cmt_stored_energy_numeric(n_samples: int = 300):
    """Random lossless reciprocal (C, d), random resonator state, time-reversal-consistent.

    Check U = |a|^2 = c_U 2 P Q_c |zeta|^2/(w_r (1 + asym^2)) with Q_c = w_r/kappa_c and
    asym = -Im(eps)/Re(eps), and that the ratio between two states is |zeta|^2/|zeta'|^2.
    """
    rng = mp.rand
    worst = mp.mpf(0)
    worst_ratio = mp.mpf(0)
    wr = mp.mpf(1)  # omega_r units
    for _ in range(n_samples):
        C = _background(2 * mp.pi * rng(), mp.mpf("0.9") * rng(), 2 * mp.pi * rng())
        v = [rng() - 0.5 + 1j * (rng() - 0.5), rng() - 0.5 + 1j * (rng() - 0.5)]
        d = [
            v[0] - (C[0][0] * mp.conj(v[0]) + C[0][1] * mp.conj(v[1])),
            v[1] - (C[1][0] * mp.conj(v[0]) + C[1][1] * mp.conj(v[1])),
        ]
        scale = mp.mpf("1e-4") / (abs(d[0]) ** 2 + abs(d[1]) ** 2)  # kappa_c ~ 1e-4 w_r
        d = [di * mp.sqrt(scale) for di in d]
        kc = abs(d[0]) ** 2 + abs(d[1]) ** 2
        eps = -2 * d[0] * d[1] / C[0][1]
        assert abs(mp.re(eps) - kc) < mp.mpf("1e-25") * kc  # D1: Re(eps) = kappa_c
        Qc = wr / kc
        asym = -mp.im(eps) / mp.re(eps)
        cU = 2 * abs(d[0]) ** 2 / kc
        s1 = mp.mpc(rng() + 0.1, rng())
        P = abs(s1) ** 2
        states = []
        for _k in range(2):
            ki = kc * (mp.mpf("0.05") + 3 * rng())
            Delta = kc * (rng() - 0.5) * 6
            a = d[0] * s1 / (1j * Delta + (ki + kc) / 2)
            s2 = C[1][0] * s1 + d[1] * a
            zeta = 1 - s2 / (C[1][0] * s1)
            U_formula = cU * 2 * P * Qc * abs(zeta) ** 2 / (wr * (1 + asym**2))
            worst = max(worst, abs(abs(a) ** 2 - U_formula) / abs(a) ** 2)
            # Khalil form with 1/Qhat_c = eps/w_r = (1 - i asym)/Q_c
            w = (ki + kc) / wr + 2j * Delta / wr
            khalil = ((1 - 1j * asym) / Qc) / w
            assert abs(zeta - khalil) < mp.mpf("1e-25") * abs(zeta)
            states.append((abs(a) ** 2, abs(zeta) ** 2))
        r_true = states[0][0] / states[1][0]
        r_zeta = states[0][1] / states[1][1]
        worst_ratio = max(worst_ratio, abs(r_true - r_zeta) / r_true)
    assert worst < mp.mpf("1e-24")
    assert worst_ratio < mp.mpf("1e-24")
    return {"U_from_zeta_maxrelerr": float(worst), "ratio_maxrelerr": float(worst_ratio)}


def check_constant_is_cU_form():
    """|C21|^2/|d2|^2 = c_U 2 Q_c/(w (1 + asym^2)) given |1/Qhat_c|^2 = 4|d1 d2|^2/(w^2|C21|^2)."""
    d1a, d2a, c21a, w, kc = sp.symbols("d1a d2a c21a omega kappa_c", positive=True)  # moduli
    asym = sp.Symbol("asym", real=True)
    Qc = w / kc
    # |1/Qhat_c|^2 = (1 + asym^2)/Q_c^2 = |eps|^2/w^2 = 4 d1a^2 d2a^2/(w^2 c21a^2)
    constraint = sp.Eq((1 + asym**2) / Qc**2, 4 * d1a**2 * d2a**2 / (w**2 * c21a**2))
    c21a_sol = sp.solve(constraint, c21a)
    c21a_pos = [s for s in c21a_sol if s.is_positive is not False][0]
    cU = 2 * d1a**2 / kc
    lhs = (c21a_pos**2) / d2a**2
    rhs = cU * 2 * Qc / (w * (1 + asym**2))
    assert sp.simplify(lhs - rhs) == 0
    return {"constant": "|C21/d2|^2 = c_U 2Q_c/(omega(1+asym^2))"}


def check_swenson_equivalence():
    """(a/Q)/(1+4Q^2x^2), a = Q n_peak/n_KI, n_peak = D Q^2, equals x_KI,op |zeta/zeta_op|^2."""
    Q, Q0, D, nKI, Qc = sp.symbols("Q Q_0 D n_KI Q_c", positive=True)
    x, x0, asym = sp.symbols("x x_0 asym", real=True)

    def a_sw(q):
        return q * (D * q**2) / nKI  # energy.swenson_a_from_ki_scale

    def x_ki(q, xx):
        return (a_sw(q) / q) / (1 + 4 * q**2 * xx**2)

    def abs_zeta2(q, xx):
        # |zeta|^2 = |1/Qhat_c|^2 / |1/Q + 2ix|^2
        return ((1 + asym**2) / Qc**2) * q**2 / (1 + 4 * q**2 * xx**2)

    assert sp.simplify(x_ki(Q, x) - x_ki(Q0, x0) * abs_zeta2(Q, x) / abs_zeta2(Q0, x0)) == 0
    # and x_KI = n/n_KI with n = D Q^2/(1+4Q^2x^2) = D Q_c^2 |zeta|^2/(1+asym^2)
    n = D * Qc**2 * abs_zeta2(Q, x) / (1 + asym**2)
    assert sp.simplify(x_ki(Q, x) - n / nKI) == 0
    return {
        "swenson_equivalence": "Swenson term at instantaneous (Q,x) = x_KI,op |zeta|^2/|zeta_op|^2"
    }


def check_ki_jacobian_is_fold_factor():
    """d y_qp/d y at fixed 1/Q_r equals the Swenson d(Qx_g)/d(Qx) fold factor."""
    Q, xki = sp.symbols("Q x_KI", positive=True)
    y, da, dy, a_sw = sp.symbols("y da dy a", real=True)
    a = 1 / Q
    w2 = a**2 + 4 * y**2
    dlnn = -2 * (a * da + 4 * y * dy) / w2  # d ln|zeta|^2 = -2 Re(dw/w)
    dyqp = dy - xki * dlnn
    jac = sp.diff(dyqp, dy)
    u = 2 * Q * y
    assert sp.simplify(jac - (1 + 4 * Q * xki * u / (1 + u**2))) == 0
    # Swenson: Q x_g = Q x - a/(1+4Q^2x^2); d(Qx_g)/d(Qx) with a/(1+4Q^2x^2) = Q x_KI
    X = sp.Symbol("X", real=True)  # X = Q x
    sw = sp.diff(X - a_sw / (1 + 4 * X**2), X)
    sw = sw.subs(a_sw, Q * xki * (1 + 4 * X**2)).subs(X, Q * y)
    assert sp.simplify(sw - jac) == 0
    return {"ki_jacobian": "1 + 4 Q x_KI u/(1+u^2) = Swenson fold factor"}


# --------------------------------------------------------------------------------------
# 3. ring-down
# --------------------------------------------------------------------------------------
def check_zeta_ode():
    """CMT in the tone frame, constant drive S: A' = -(i Delta + kappa/2) A + d1 S.

    Substituting A = -C21 S zeta/d2 gives the zeta equation."""
    t = sp.Symbol("t", real=True)
    S, d1, d2, c21 = sp.symbols("S d_1 d_2 C_21")
    Dl = sp.Function("Delta", real=True)(t)
    kp = sp.Function("kappa", positive=True)(t)
    z = sp.Function("zeta")(t)
    A = -c21 * S * z / d2
    residual = sp.diff(A, t) - (-(IU * Dl + kp / 2) * A + d1 * S)
    eps = -2 * d1 * d2 / c21
    zdot = -(IU * Dl + kp / 2) * z + eps / 2
    assert sp.simplify(residual.subs(sp.Derivative(z, t), zdot)) == 0
    # exact dynamic inversion
    assert sp.simplify((eps - 2 * zdot) / z - (kp + 2 * IU * Dl)) == 0
    return {"zeta_ode": "dzeta/dt = -(i Delta + kappa/2) zeta + eps/2; exact inversion"}


def check_first_order_lag():
    """Adiabatic expansion zeta = zeta0 + lam zeta1: w_qs = w - lam (2/w_r) w'/w + O(lam^2)."""
    t = sp.Symbol("t", real=True)
    lam = sp.Symbol("lambda", positive=True)  # slowness: d/dt -> lam d/dt
    wr = sp.Symbol("omega_r", positive=True)
    q = sp.Symbol("q")  # 1/Qhat_c
    w = sp.Function("w")(t)
    # dimensionless: lam dzeta/dt = -(w_r/2)(w zeta - q)
    z0 = q / w
    z1 = sp.Function("z1")(t)
    z = z0 + lam * z1
    ode = lam * sp.diff(z, t) + (wr / 2) * (w * z - q)
    # order lam: z0' + (w_r/2) w z1 = 0
    o1 = sp.expand(ode).coeff(lam, 1)
    z1_sol = sp.solve(o1, z1)[0]
    w_qs = q / (z0 + lam * z1_sol)
    ser = sp.series(w_qs, lam, 0, 2).removeO()
    target = w - lam * (2 / wr) * sp.diff(w, t) / w
    assert sp.simplify(sp.expand(ser - target)) == 0
    return {"first_order_lag": "w_qs = w - tau_c dw/dt, tau_c = 2/(omega_r w)"}


def check_transfer_function():
    """Linearised: dw_qs(s) = dw(s)/(1 + s tau_c); equals Zobrist thesis Eq. 2.26."""
    s = sp.Symbol("s")
    wr = sp.Symbol("omega_r", positive=True)
    q, w0 = sp.symbols("q w_0")
    z0 = q / w0
    dw = sp.Symbol("dw")
    # (s + w_r w0/2) dzeta = -(w_r/2) z0 dw
    dz = -(wr / 2) * z0 * dw / (s + wr * w0 / 2)
    dw_qs = -w0 * dz / z0  # linearised quasi-static inversion
    tau_c = 2 / (wr * w0)
    assert sp.simplify(dw_qs - dw / (1 + s * tau_c)) == 0
    # Zobrist (2022) Eq. 2.26: dZ(f) = [1 - S21(f_g + f)]/[1 - S21(f_g)] dS21(f)
    f, fr = sp.symbols("f f_r", positive=True)
    zeta_of = q / (w0 + 2 * IU * f / fr)  # tone offset f shifts y by f/f_r
    ratio = zeta_of / z0
    assert sp.simplify(ratio - 1 / (1 + (2 * IU * sp.pi * f) * 2 / (2 * sp.pi * fr * w0))) == 0
    return {"transfer_function": "1/(1 + s tau_c) = Zobrist thesis Eq. 2.26"}


def check_lag_numeric():
    """Exact quadrature solution of the zeta ODE for a smooth step of width T in w.

    Dimensionless time tau = t w_r/2 (so the field decay rate is Re w).  With
    W(tau) = w0 + dw (1 + tanh(tau/T))/2 the solution is
    zeta(tau) = exp(-Phi(tau)) [q int_{-inf}^tau exp(Phi(s)) ds]  (starting in steady
    state), Phi = int W.  Check that the quasi-static error q/zeta - W minus the first-order
    lag -W'/W scales as T^-2.
    """
    mp.mp.dps = 25
    q = mp.mpc(1, -0.06) / 17000
    w0 = mp.mpc(1 / mp.mpf(13300), 2 * (-0.42 / mp.mpf(13300)))
    dw = mp.mpc(0.3 / mp.mpf(13300), 0.8 / mp.mpf(13300))

    def run(T):
        # rescale time by 1/|w0| so the field time is O(1)
        def W(tt):
            return w0 + dw * (1 + mp.tanh(tt / T)) / 2

        def Phi(tt):  # antiderivative of W, Phi(0) = 0
            return w0 * tt + dw * (tt + T * mp.log(mp.cosh(tt / T))) / 2

        t_eval = mp.mpf(0)
        t_start = -40 * max(T, 1 / abs(w0))
        # start in steady state at t_start: zeta = q/W(t_start); add the driven integral
        z_start = q / W(t_start)
        tf = 1 / mp.re(w0)  # field decay time in these units
        pts = [t_start, -60 * tf, -20 * tf, -5 * tf, -tf, 0]
        integral = mp.quad(lambda s: mp.exp(Phi(s) - Phi(t_eval)), pts)
        zeta = z_start * mp.exp(Phi(t_start) - Phi(t_eval)) + q * integral
        Wt = W(t_eval)
        Wdot = dw / (2 * T)  # d/dtau of (1 + tanh(tau/T))/2 at 0 is 1/(2T)
        err = q / zeta - Wt
        first = -Wdot / Wt  # dimensionless-time first-order lag
        return err, first

    Ts = [mp.mpf(2e5), mp.mpf(4e5), mp.mpf(8e5)]  # >> field time 1/|w0| ~ 1e4
    res = []
    for T in Ts:
        err, first = run(T)
        res.append(abs(err - first) / abs(first))
    # relative residual of the first-order formula ~ 1/(T |w0|): halves when T doubles
    r1, r2 = res[0] / res[1], res[1] / res[2]
    assert 1.8 < r1 < 2.2 and 1.8 < r2 < 2.2, (res, r1, r2)
    mp.mp.dps = 30
    return {"lag_residual_rel": [float(x) for x in res]}


# --------------------------------------------------------------------------------------
# 4. noise
# --------------------------------------------------------------------------------------
def check_circular_inverse_mean():
    """E[1/(z + nu)] = (1/z)(1 - exp(-|z|^2/sigma^2)) for circular Gaussian nu, E|nu|^2 = sigma^2.

    Proof: with nu = rho e^{i theta}, the angular average is (1/2 pi i) oint du/(u (z + rho u))
    over |u| = 1: residue 1/z at u = 0, and -1/z at u = -z/rho, which is inside only for
    rho > |z|.  So it is (1/z) 1[rho < |z|] (checked below by quadrature), and the radial
    average is (1/z) P(|nu| < |z|) = (1/z)(1 - exp(-|z|^2/sigma^2)).  The Monte Carlo test
    in tests/unit/test_iq_inversion.py checks the full statement.
    """
    mp.mp.dps = 20
    z = mp.mpc("1.3", "0.4")
    # angular average: (1/2pi) int dtheta 1/(z + rho e^{i theta}) = 1/z (rho<|z|), 0 (rho>|z|)
    for rho, expect in (
        (mp.mpf("0.7"), 1 / z),
        (mp.mpf("1.3"), 1 / z),
        (mp.mpf("1.45"), mp.mpc(0)),
        (mp.mpf("2.1"), mp.mpc(0)),
    ):
        avg = mp.quad(lambda th, r=rho: 1 / (z + r * mp.expj(th)), [0, mp.pi, 2 * mp.pi])
        avg /= 2 * mp.pi
        assert abs(avg - expect) < mp.mpf("1e-15")
    # radial mass inside |z| for density (1/(pi s^2)) exp(-r^2/s^2): 1 - exp(-|z|^2/s^2)
    r, s, R = sp.symbols("r s R", positive=True)
    mass = sp.integrate(2 * r / s**2 * sp.exp(-(r**2) / s**2), (r, 0, R))
    assert sp.simplify(mass - (1 - sp.exp(-(R**2) / s**2))) == 0
    mp.mp.dps = 30
    return {"circular_inverse_mean": "E[1/(z+nu)] = (1/z)(1-exp(-|z|^2/s^2))"}


def check_noncircular_bias_series():
    """Isserlis: E[nu^(2k)] = (2k-1)!! rho^k for zero-mean complex Gaussian with E[nu^2] = rho.

    Hence E[1/(z+nu)] ~ (1/z) sum_k (2k-1)!! (rho/z^2)^k (asymptotic); leading bias rho/z^3.
    """
    # rank-1 example nu = e^{i alpha} n, n ~ N(0, s^2): E[nu^2k] = e^{2ik alpha} (2k-1)!! s^2k
    n, s = sp.symbols("n s", positive=True)
    alpha = sp.Symbol("alpha", real=True)
    pdf = sp.exp(-(n**2) / (2 * s**2)) / sp.sqrt(2 * sp.pi * s**2)
    rho = sp.exp(2 * IU * alpha) * s**2
    for k in (1, 2, 3):
        mom = sp.integrate((n ** (2 * k)) * pdf, (n, -sp.oo, sp.oo)) * sp.exp(2 * IU * k * alpha)
        assert sp.simplify(mom - sp.factorial2(2 * k - 1) * rho**k) == 0
    # series of 1/(z+nu) through second order in nu: 1/z - nu/z^2 + nu^2/z^3
    z, nu = sp.symbols("z nu")
    ser = sp.series(1 / (z + nu), nu, 0, 3).removeO()
    assert sp.simplify(ser - (1 / z - nu / z**2 + nu**2 / z**3)) == 0
    return {"noncircular_bias": "E[1/(z+nu)] = 1/z + rho/z^3 + 3 rho^2/z^5 + ..."}


def check_linearised_noise_is_circular():
    """dw = -nu/(Qhat_c zeta^2): E[dw^2] = rho/(Qhat_c^2 zeta^4) -> 0 for circular nu."""
    q, z, rho, sig2 = sp.symbols("q zeta rho sigma2")
    # E[nu] = 0, E[nu^2] = rho, E[|nu|^2] = sig2;  dw = c nu with c = -q/z^2 ... (w = q/zeta)
    c = -q / z**2
    E_dw2 = c**2 * rho  # pseudo-variance of dw
    # Var(Re dw) - Var(Im dw) = Re E[dw^2], 2 Cov(Re, Im) = Im E[dw^2]; both vanish for rho = 0,
    # so Var(1/Q_r) = Var(2y) = E|dw|^2/2 = sigma^2/(2|Qhat_c|^2|zeta|^4), uncorrelated.
    assert E_dw2.subs(rho, 0) == 0
    E_absdw2 = c * sp.conjugate(c) * sig2
    assert sp.simplify(E_absdw2 - sig2 * q * sp.conjugate(q) / (z * sp.conjugate(z)) ** 2) == 0
    return {"linearised_noise": "circular in zeta -> circular in w (conformal map)"}


def check_ki_noise_factor():
    """Var(dy - x_KI d ln n)/Var(dy) = 1 + 16 (x_KI^2 + x_KI y)/|w|^2 for circular noise."""
    a, y, xki = sp.symbols("a y x_KI", real=True)
    xr, xi = sp.symbols("xi_r xi_i", real=True)  # xi = nu/zeta, circular: E xr^2 = E xi^2 = v
    v = sp.Symbol("v", positive=True)
    w = a + 2 * IU * y
    xi_c = xr + IU * xi
    dy = -sp.im(sp.expand_complex(w * xi_c)) / 2  # dw = -w xi
    dlnn = 2 * xr  # d ln|zeta|^2 = 2 Re(xi)
    dyqp = dy - xki * dlnn

    def E(expr):
        p = sp.Poly(sp.expand(expr), xr, xi)
        out = 0
        for (i, j), cf in p.terms():
            if (i, j) == (2, 0) or (i, j) == (0, 2):
                out += cf * v
            elif (i, j) == (0, 0):
                out += cf
            # odd and mixed second moments vanish
        return out

    ratio = sp.simplify(E(dyqp**2) / E(dy**2))
    target = 1 + 16 * (xki**2 + xki * y) / (a**2 + 4 * y**2)
    assert sp.simplify(ratio - target) == 0
    return {"ki_noise_factor": "1 + 16 (x_KI^2 + x_KI y)/|w|^2"}


# --------------------------------------------------------------------------------------
# 5. calibration errors
# --------------------------------------------------------------------------------------
def check_baseline_error():
    q, w, eta, zop = sp.symbols("q w eta zeta_op")
    zeta = q / w
    zeta_est = 1 - (1 - zeta) / (1 + eta)
    w_est = q / zeta_est
    assert sp.simplify(w_est - (1 + eta) * w / (1 + eta * w / q)) == 0
    # small-signal responsivity dw_est/dw to first order in eta
    resp = sp.diff(w_est, w)
    resp1 = sp.series(resp, eta, 0, 2).removeO()
    assert sp.simplify(resp1 - (1 + eta * (1 - 2 / zeta))) == 0
    # first-order offset
    off1 = sp.series(w_est - w, eta, 0, 2).removeO()
    assert sp.simplify(off1 - eta * w * (1 - 1 / zeta)) == 0
    # secant responsivity between zeta and zeta_op (exact)
    w_op = q / zop
    zop_est = 1 - (1 - zop) / (1 + eta)
    sec = (w_est - q / zop_est) / (w - w_op)
    sec_target = (1 + eta) / ((1 + eta / zeta) * (1 + eta / zop))
    assert sp.simplify(sec - sec_target) == 0
    return {"baseline_error": "w_est = (1+eta) w/(1+eta w Qhat_c); resp 1+eta(1-2/zeta)"}


def check_qc_hat_error():
    Qc = sp.Symbol("Q_c", positive=True)
    Qi = sp.Symbol("Q_i", positive=True)
    asym, y, mur, mui, dasym, dQc = sp.symbols("asym y mu_r mu_i dasym dQc", real=True)
    q = (1 - IU * asym) / Qc
    w = 1 / Qi + 1 / Qc + 2 * IU * y
    zeta = q / w
    mu = mur + IU * mui
    w_est = (1 + mu) * q / zeta
    assert sp.simplify(w_est - (1 + mu) * w) == 0
    # 1/Q_i estimate uses Re of the estimated 1/Qhat_c
    invqi_est = sp.re(sp.expand_complex(w_est)) - sp.re(sp.expand_complex((1 + mu) * q))
    v = w - q  # = 1/Q_i + 2i(y + x_a)
    assert sp.simplify(invqi_est - sp.re(sp.expand_complex((1 + mu) * v))) == 0
    # mu from (dQ_c, d asym) at first order
    q_est = (1 - IU * (asym + dasym)) / (Qc + dQc)
    t = sp.Symbol("t")
    mu_series = sp.series((q_est / q).subs({dasym: t * dasym, dQc: t * dQc}) - 1, t, 0, 2)
    mu1 = sp.expand_complex(mu_series.removeO().subs(t, 1))
    assert sp.simplify(sp.im(mu1) + dasym / (1 + asym**2)) == 0
    assert sp.simplify(sp.re(mu1) - (-dQc / Qc + asym * dasym / (1 + asym**2))) == 0
    # beta = 2 dy/d(1/Q_i): a rotation by mu_i changes it by (1 + beta^2) mu_i
    beta, e = sp.symbols("beta e", real=True)
    rot = (1 + IU * e * mui) * (1 + IU * beta)  # response direction, first order in mu_i
    beta_new = sp.im(sp.expand_complex(rot)) / sp.re(sp.expand_complex(rot))
    dbeta = sp.series(beta_new, e, 0, 2).removeO().subs(e, 1) - beta
    assert sp.simplify(dbeta - (1 + beta**2) * mui) == 0
    return {"qc_hat_error": "w_est = (1+mu) w; mu_i = -dasym/(1+asym^2); dbeta=(1+beta^2)mu_i"}


# --------------------------------------------------------------------------------------
# 6. geometric coordinates
# --------------------------------------------------------------------------------------
def check_geometric_circle():
    """zeta - c = (Q/(2 Qhat_c)) exp(-2i arctan(2 Q y)) on the fixed-Q loop."""
    Q = sp.Symbol("Q", positive=True)
    y = sp.Symbol("y", real=True)
    q = sp.Symbol("q")
    zeta = q / (1 / Q + 2 * IU * y)
    c = Q * q / 2
    u = 2 * Q * y
    lhs = (zeta - c) / c
    # exp(-2i arctan u) = (1 - iu)/(1 + iu)
    assert sp.simplify(lhs - (1 - IU * u) / (1 + IU * u)) == 0
    return {"geometric_circle": "Theta_1 = -2[arctan(2Qy) - arctan(2Qy0)] for pure frequency"}


def check_geometric_expansion():
    Q = sp.Symbol("Q", positive=True)
    A = sp.Symbol("asym", real=True)
    Qc = sp.Symbol("Q_c", positive=True)
    y0, da, dy = sp.symbols("y0 da dy", real=True)
    e = sp.Symbol("e", positive=True)
    q = (1 - IU * A) / Qc
    w0 = 1 / Q + 2 * IU * y0
    w = w0 + e * da + 2 * IU * e * dy
    c = Q * q / 2
    L = sp.log((q / w - c) / (q / w0 - c))
    ser = sp.expand(sp.series(L, e, 0, 3).removeO())
    L1, L2 = ser.coeff(e, 1), ser.coeff(e, 2)
    th1 = sp.im(sp.expand_complex(L1))
    th2 = sp.im(sp.expand_complex(L2))
    re1 = sp.re(sp.expand_complex(L1))
    re2 = sp.re(sp.expand_complex(L2))
    u2 = 1 + 4 * Q**2 * y0**2
    assert sp.simplify(th1 - (-4 * Q * dy / u2)) == 0
    assert sp.simplify(th2 - (-4 * Q**3 * y0 * (da**2 - 4 * dy**2) / u2**2)) == 0
    # D_1 = |ratio| - 1 = exp(Re L) - 1
    assert sp.simplify(re1 - (-2 * Q * da / u2)) == 0
    d1_2 = re2 + re1**2 / 2
    assert sp.simplify(d1_2 - 2 * Q**2 * da * (da + 8 * Q * y0 * dy) / u2**2) == 0
    return {
        "Theta1_2nd": "-4Q^3 y0 (da^2 - 4dy^2)/(1+u^2)^2",
        "D1_2nd": "2Q^2 da (da + 8 Q y0 dy)/(1+u^2)^2",
    }


def check_geometric_saturation():
    """On resonance, pure loss 1/Q_r -> (1+e)/Q_r: D_1 = |2/(1+e) - 1| - 1 (min -1 at e = 1).

    Loss factors (1+e) and (1 + 1/e)... explicitly e = 1/2 and e = 2 give the same D_1."""
    e = sp.Symbol("e", positive=True)
    Q = sp.Symbol("Q", positive=True)
    q = sp.Symbol("q")
    zeta = q * Q / (1 + e)
    c = Q * q / 2
    ratio = sp.simplify((zeta - c) / c)
    assert sp.simplify(ratio - (2 / (1 + e) - 1)) == 0
    D1 = lambda ee: abs(2 / (1 + ee) - 1) - 1  # noqa: E731
    assert D1(sp.Rational(1, 2)) == D1(sp.Integer(2)) == sp.Rational(-2, 3)
    return {"geometric_saturation": "D_1(e=1/2) = D_1(e=2) = -2/3; phase flips by pi at e = 1"}


# --------------------------------------------------------------------------------------
# 7. small-signal linearised coordinates
# --------------------------------------------------------------------------------------
def check_linearised_coordinates():
    q, w, w0 = sp.symbols("q w w_0")
    z, z0 = q / w, q / w0
    dw_lin = -q * (z - z0) / z0**2  # -dzeta/(Qhat_c zeta0^2) with q = 1/Qhat_c
    assert sp.simplify(dw_lin - (w - w0) / (1 + (w - w0) / w0)) == 0
    return {"linearised": "dw_lin = dw/(1 + dw/w_op) exactly"}


def run_all() -> dict:
    results = {}
    for fn in (
        check_inversion_identity,
        check_zobrist_equivalence,
        check_cmt_instantaneous_field_relation,
        check_cmt_stored_energy_numeric,
        check_constant_is_cU_form,
        check_swenson_equivalence,
        check_ki_jacobian_is_fold_factor,
        check_zeta_ode,
        check_first_order_lag,
        check_transfer_function,
        check_lag_numeric,
        check_circular_inverse_mean,
        check_noncircular_bias_series,
        check_linearised_noise_is_circular,
        check_ki_noise_factor,
        check_baseline_error,
        check_qc_hat_error,
        check_geometric_circle,
        check_geometric_expansion,
        check_geometric_saturation,
        check_linearised_coordinates,
    ):
        results.update(fn())
    return results


if __name__ == "__main__":
    import json

    print(json.dumps(run_all(), indent=1))
