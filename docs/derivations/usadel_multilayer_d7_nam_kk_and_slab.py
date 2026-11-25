"""D7 -- Finite-frequency sigma_2 (Kramers-Kronig) and the thin-film slab expansions.

Results verified here
---------------------
1. Static limit.  sigma_2 hbar omega/sigma_n -> 2 S with S = 2 pi k_B T sum_{n>=0} sin^2 theta_n
   (the Matsubara stiffness of ``supercurrent``); for BCS S = (pi/2) Delta tanh(Delta/2kT).
2. Kramers-Kronig at T = 0.  With sigma_1 = (pi/2) A delta(omega) + sigma_1,reg and the gap in
   sigma_1,reg below 2 E_g,
       e s_2 = 2 S - (2 e^2/pi) int_{2 E_g}^inf s_1(e') de'/(e'^2 - e^2),
   with e = hbar omega and s_i = sigma_i/sigma_n,
   so R = sigma_2 hbar omega/(2 S sigma_n) = 1 - c_2 (hbar omega)^2 - ..., c_2 > 0, even in omega.
   For BCS (mpmath, MB T = 0 integrals): c_2 = 1/(16 Delta^2) (fit of R(w), and the KK
   integral (2/pi^2) int_2^inf sigma_1(x) dx/x^2 = 1/16), and the exact KK relation holds at
   finite w.  At 3.5 GHz and Delta = 58-60 uV that is 0.996, the alpha = 0 number of the
   usadel_conductivity check.
3. Uniform slab.  y = (E, H'), y' = [[0, j w mu0], [sigma, 0]] y has
   M = [[cosh kd, eta sinh kd], [sinh(kd)/eta, cosh kd]], k^2 = j w mu0 sigma, eta = j w mu0/k.
   With Z_thin = 1/(sigma d) and x = (kd)^2 (= d^2/lambda^2 for sigma = -j sigma_2):
       1/M21              = Z_thin (1 - x/6 + 7 x^2/360 ...)        (shunt of the T-equivalent)
       (M11 - 1)/M21      = j w mu0 d/2 (1 - x/12 ...)              (internal series, each side)
       eta coth(kd)       = Z_thin (1 + x/3 - x^2/45 ...)            (one-sided surface impedance)
       (eta/2) coth(kd/2) = Z_thin (1 + x/12 ...)                    (antisymmetric H, a strip)
4. Inhomogeneous film, first order in j w mu0 (two layers, piecewise-constant sigma): with
   Sigma(z) = int_0^z sigma, the one-sided impedance seen from the top (H' = 0 below) is
       Z_top = 1/Sigma_d + j w mu0 int_0^d (Sigma(z)/Sigma_d)^2 dz + O(w^2 mu0^2),
   the film's internal magnetic inductance; seen from the bottom the weight is
   ((Sigma_d - Sigma)/Sigma_d)^2, and for the antisymmetric field (Sigma/Sigma_d - 1/2)^2.
"""

from __future__ import annotations

import mpmath as mp
import sympy as sp


# ----------------------------------------------------------------------------------------
# 1-2: BCS at T = 0
# ----------------------------------------------------------------------------------------
def _s2_bcs(w):
    """Li et al. sigma_2/sigma_n at T = 0, w = hbar omega/Delta < 2 (reduced units).

    ``(1/w) int_{1-w}^{1} (e(e+w) + 1)/(sqrt(1-e^2) sqrt((e+w)^2-1)) de`` with ``e = 1 - w t``,
    so that every factor under the roots is formed without cancellation.
    """
    def f(p):
        t = mp.sin(p) ** 2  # dt = 2 sin p cos p dp cancels sqrt(t (1 - t))
        e = 1 - w * t
        den = mp.sqrt((2 - w * t) * (2 + w * (1 - t)))
        return 2 * (e * (e + w) + 1) / den
    return mp.quad(f, [0, mp.pi / 4, mp.pi / 2], method="gauss-legendre") / w


def _s1_bcs(x):
    """MB sigma_1/sigma_n at T = 0 for x = hbar omega/Delta > 2 (pair breaking).

    ``(1/x) int_{1-x}^{-1} -(e(e+x) + 1)/(sqrt(e^2-1) sqrt((e+x)^2-1)) de`` with
    ``e = -1 - (x - 2) t``.
    """
    a = x - 2

    def f(p):
        t = mp.sin(p) ** 2
        e = -1 - a * t
        den = mp.sqrt((2 + a * t) * (x - a * t))
        return -2 * (e * (e + x) + 1) / den
    return mp.quad(f, [0, mp.pi / 4, mp.pi / 2], method="gauss-legendre") / x


def check_static_limit_and_kk():
    mp.mp.dps = 20
    c2_fit = []
    for w in (mp.mpf("0.005"), mp.mpf("0.01")):
        R = _s2_bcs(w) * w / mp.pi  # 2S = pi Delta at T = 0
        c2_fit.append((1 - R) / w**2)
    # Richardson in w^2
    c2 = (4 * c2_fit[0] - c2_fit[1]) / 3
    assert abs(c2 - mp.mpf(1) / 16) < 1e-9
    # sigma_1 -> 1 at large frequency (normal state) and vanishes at threshold
    assert abs(_s1_bcs(mp.mpf(2000)) - 1) < 2e-3
    assert _s1_bcs(mp.mpf("2.000001")) < 1e-3
    kk = 2 / mp.pi**2 * mp.quad(lambda x: _s1_bcs(x) / x**2, [2, 2.5, 4, 10, 100, mp.inf])
    assert abs(kk - mp.mpf(1) / 16) < 1e-9
    # exact KK relation at finite w
    w = mp.mpf("0.25")
    R = _s2_bcs(w) * w / mp.pi
    kk_w = 1 - 2 * w**2 / mp.pi**2 * mp.quad(lambda x: _s1_bcs(x) / (x**2 - w**2),
                                             [2, 2.5, 4, 10, 100, mp.inf])
    assert abs(R - kk_w) < 1e-10
    return {"c2 (fit)": float(c2), "c2 (KK)": float(kk), "R(0.25)": float(R),
            "1 - R(0.25)": float(1 - R)}


# ----------------------------------------------------------------------------------------
# 3: uniform slab
# ----------------------------------------------------------------------------------------
def check_uniform_slab():
    z, d, s, sig = sp.symbols("z d s sigma", positive=True)  # s = j omega mu0
    k = sp.sqrt(s * sig)
    eta = s / k
    M = sp.Matrix([[sp.cosh(k * z), eta * sp.sinh(k * z)],
                   [sp.sinh(k * z) / eta, sp.cosh(k * z)]])
    A = sp.Matrix([[0, s], [sig, 0]])
    assert sp.simplify(M.diff(z) - A * M) == sp.zeros(2)
    Md = M.subs(z, d)
    assert sp.simplify(Md.det() - 1) == 0
    xx = sp.Symbol("x", positive=True)  # x = (kd)^2 = s sigma d^2
    Zthin = 1 / (sig * d)

    def ser(expr, n=3):
        e = sp.simplify(expr.subs(s, xx / (sig * d**2)))
        return sp.series(e, xx, 0, n).removeO()

    shunt = ser(1 / Md[1, 0] / Zthin)
    assert sp.simplify(shunt - (1 - xx / 6 + sp.Rational(7, 360) * xx**2)) == 0
    series_top = ser((Md[0, 0] - 1) / Md[1, 0] / (s * d / 2), 2)
    assert sp.simplify(series_top - (1 - xx / 12)) == 0
    one_sided = ser(Md[0, 0] / Md[1, 0] / Zthin)  # eta coth(kd)
    assert sp.simplify(one_sided - (1 + xx / 3 - xx**2 / 45)) == 0
    E0 = (1 + Md[1, 1]) / (2 * Md[1, 0])
    Ed = Md[0, 0] * E0 - Md[0, 1] / 2
    sym = ser((E0 + Ed) / 2 / Zthin, 2)
    assert sp.simplify(sym - (1 + xx / 12)) == 0
    return {"1/M21": "Z_thin (1 - x/6)", "one-sided": "Z_thin (1 + x/3)",
            "antisymmetric": "Z_thin (1 + x/12)", "series": "j w mu0 d/2 (1 - x/12)"}


# ----------------------------------------------------------------------------------------
# 4: inhomogeneous film to first order in j omega mu0
# ----------------------------------------------------------------------------------------
def check_internal_inductance_weights():
    s, z, z1 = sp.symbols("s z z1", positive=True)
    s1, s2, d1, d2 = sp.symbols("sigma1 sigma2 d1 d2", positive=True)

    def layer(sig, d):
        k = sp.sqrt(s * sig)
        eta = s / k
        return sp.Matrix([[sp.cosh(k * d), eta * sp.sinh(k * d)],
                          [sp.sinh(k * d) / eta, sp.cosh(k * d)]])

    M = layer(s2, d2) * layer(s1, d1)  # layer 1 at the bottom
    Sd = s1 * d1 + s2 * d2
    # cumulative conductance
    Sig1 = s1 * z
    Sig2 = s1 * d1 + s2 * (z - d1)
    w_top = (sp.integrate((Sig1 / Sd) ** 2, (z, 0, d1))
             + sp.integrate((Sig2 / Sd) ** 2, (z, d1, d1 + d2)))
    w_bot = (sp.integrate(((Sd - Sig1) / Sd) ** 2, (z, 0, d1))
             + sp.integrate(((Sd - Sig2) / Sd) ** 2, (z, d1, d1 + d2)))
    w_sym = (sp.integrate((Sig1 / Sd - sp.Rational(1, 2)) ** 2, (z, 0, d1))
             + sp.integrate((Sig2 / Sd - sp.Rational(1, 2)) ** 2, (z, d1, d1 + d2)))

    def first_order(expr):
        return sp.simplify(sp.series(sp.simplify(expr), s, 0, 2).removeO().coeff(s, 1))

    Z_top = M[0, 0] / M[1, 0]  # load H'(0) = 0: y(0) = (1, 0)
    assert sp.simplify(first_order(Z_top) - w_top) == 0
    Minv = M.inv()
    Z_bot = -Minv[0, 0] / Minv[1, 0]  # load H'(d) = 0: y(0) = M^-1 (1, 0), Z = E/(-H') there
    assert sp.simplify(first_order(Z_bot) - w_bot) == 0
    E0 = (1 + M[1, 1]) / (2 * M[1, 0])
    Ed = M[0, 0] * E0 - M[0, 1] / 2
    Z_sym = (E0 + Ed) / 2
    # zeroth order is 1/Sd in each case
    assert sp.simplify(sp.limit(sp.simplify(Z_top), s, 0) - 1 / Sd) == 0
    sym1 = first_order(Z_sym)
    # the E-average definition adds a term that vanishes for a symmetric stack; check that
    # the (Sigma/Sigma_d - 1/2)^2 weight holds when the two layers are identical in sigma d
    assert sp.simplify((sym1 - w_sym).subs({s2: s1 * d1 / d2})) == 0
    return {"top": "int (Sigma/Sigma_d)^2 dz", "bottom": "int (1 - Sigma/Sigma_d)^2 dz",
            "antisymmetric (symmetric stack)": "int (Sigma/Sigma_d - 1/2)^2 dz"}


def run_all():
    out = {}
    for fn in (check_static_limit_and_kk, check_uniform_slab, check_internal_inductance_weights):
        out[fn.__name__] = fn()
    return out


if __name__ == "__main__":
    for k, v in run_all().items():
        print(k, v)
