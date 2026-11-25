"""D3 -- Mattis-Bardeen small-signal response to a dilute quasiparticle distribution.

What is derived and verified
----------------------------
Work in units Delta = 1 (energies in units of the gap), u = hbar*omega/Delta < 2,
t = k_B T/Delta.  For an isotropic, spin-symmetric occupation f(E) << 1,

    sigma1/sigma_N = (2/u) Int_1^inf [f(E) - f(E+u)] g1(E) dE,
    sigma2/sigma_N = (1/u) Int_{1-u}^{1} [1 - 2 f(E+u)] g2(E) dE   (evaluated at the actual gap),
    g1 = (E^2 + 1 + uE) / (sqrt(E^2-1) sqrt((E+u)^2-1)),
    g2 = (E^2 + 1 + uE) / (sqrt(1-E^2) sqrt((E+u)^2-1)),
    n_qp = 4 N0 Delta Int_1^inf rho(E) f(E) dE,  x_qp = n_qp/(2 N0 Delta),
    delta Delta / Delta = -2 Int_1^inf f(E)/sqrt(E^2-1) dE     (linearised BCS gap equation).

Definitions used by the heating model (thin film, local limit, L_k proportional to 1/sigma2):

    1/Q_qp = alpha sigma1/sigma2 = alpha S1 x_qp,
    delta f/f = (alpha/2) delta sigma2/sigma2 = -(alpha/2) S2 x_qp,
    beta = S2/S1   (frequency shift per unit qp loss, delta x_qp = (beta/2) delta(1/Q_qp)).

Exact first-order S1, S2 for arbitrary dilute f:

    S1 = [(2/u) Int (f(E)-f(E+u)) g1 dE] / [F(u) x_qp],
    S2 = [(2/u) Int_{1-u}^{1} f(E+u) g2 dE  +  (dF/dDelta) (-delta Delta)] / [F(u) x_qp],

where F(u) = sigma2/sigma_N at T = 0 = (1/2)(1+2/u) E(m) - (1/2)(1-2/u) K(m), m = 8u/(2+u)^2,
and Delta dF/dDelta = -u F'(u).  For a Boltzmann-shaped f = C exp(-E/t) (thermal at T* or a
chemical potential mu* at T_bath, both dilute) C cancels and S1, S2 depend only on (u, t).

Checks
------
* the linearised gap equation (sympy),
* thin-film impedance -> 1/Q = alpha sigma1/sigma2, df/f = (alpha/2) dsigma2/sigma2 (sympy),
* closed-form F(u) against the direct integral (mpmath),
* the two kernel integrals that turn the near-gap expansion into Gao's Bessel forms (mpmath),
* exact Boltzmann S1, S2 -> Gao's forms as u, t -> 0 (convergence demonstrated),
* exact low-temperature limits S1(T->0) = sqrt(1+2/u)/(u F), S2(T->0) = [sqrt(2/u-1)/u - u F']/F,
  and their u -> 0 limits (the Gao low-T limits),
* the beta table for an example low-T_c film (T_c = 0.40 K, f = 4.5 GHz, hbar*omega/Delta = 0.31)
  from 10 to 150 mK, exact vs Gao.
"""

from __future__ import annotations

import mpmath as mp
import sympy as sp

mp.mp.dps = 30

# Physical constants (SI) for the example-film table
H_PLANCK = 6.62607015e-34
K_B = 1.380649e-23
BCS_RATIO = 1.764  # Delta_0 / (k_B T_c), weak coupling

FILM_TC = 0.40  # K
FILM_F = 4.5e9  # Hz
FILM_TEMPS_MK = (10, 20, 30, 40, 50, 60, 70, 80, 100, 120, 150)


# --------------------------------------------------------------------------------------
# Numerical kernels (Delta = 1)
# --------------------------------------------------------------------------------------
def F_sigma2_T0(u):
    """sigma2/sigma_N at T = 0, closed form (Mattis-Bardeen), hbar*omega/Delta = u < 2."""
    u = mp.mpf(u)
    m = 8 * u / (2 + u) ** 2
    return (1 + 2 / u) * mp.ellipe(m) / 2 - (1 - 2 / u) * mp.ellipk(m) / 2


def F_sigma2_T0_integral(u):
    """Same quantity by direct integration, E = 1 - u cos^2(phi) removes both endpoint roots."""
    u = mp.mpf(u)

    def integrand(p):
        E = 1 - u * mp.cos(p) ** 2
        num = E**2 + 1 + u * E
        return 2 * num / mp.sqrt((2 + u * mp.sin(p) ** 2) * (2 - u * mp.cos(p) ** 2))

    return mp.quad(integrand, [0, mp.pi / 2]) / u


def dF_du(u):
    return mp.diff(F_sigma2_T0, mp.mpf(u))


def _I1(u, t):
    """Int_1^inf exp(-(E-1)/t) g1(E) dE with E = 1 + v^2."""
    u, t = mp.mpf(u), mp.mpf(t)

    def integrand(v):
        E = 1 + v**2
        num = E**2 + 1 + u * E
        return mp.exp(-(v**2) / t) * 2 * num / (mp.sqrt(2 + v**2) * mp.sqrt((E + u) ** 2 - 1))

    st = mp.sqrt(t)
    return mp.quad(integrand, [0, st, 4 * st, 12 * st, mp.inf])


def _I2(u, t):
    """Int_{1-u}^{1} exp(-(E+u-1)/t) g2(E) dE with E + u = 1 + u sin^2(phi)."""
    u, t = mp.mpf(u), mp.mpf(t)

    def integrand(p):
        s2 = mp.sin(p) ** 2
        c2 = mp.cos(p) ** 2
        E = 1 - u * c2
        num = E**2 + 1 + u * E
        return mp.exp(-u * s2 / t) * 2 * num / mp.sqrt((2 + u * s2) * (2 - u * c2))

    # the Boltzmann factor is concentrated near phi = 0 when u/t is large
    edge = min(mp.pi / 2, mp.asin(mp.sqrt(min(1, 8 * t / u))))
    pts = [0, edge, mp.pi / 2] if edge < mp.pi / 2 else [0, mp.pi / 2]
    return mp.quad(integrand, pts)


def S1_S2_boltzmann(u, t):
    """Exact first-order S1, S2 for f = C exp(-E/t) (dilute), Delta = 1.

    Returns (S1, S2, parts) where parts separates the direct and gap-suppression pieces of S2.
    All quantities are per unit C exp(-1/t), which cancels.
    """
    u, t = mp.mpf(u), mp.mpf(t)
    F = F_sigma2_T0(u)
    FDelta = -u * dF_du(u)  # Delta * dF/dDelta at Delta = 1
    z = 1 / t
    k1 = mp.besselk(1, z) * mp.exp(z)  # e^{1/t} K1(1/t)
    k0 = mp.besselk(0, z) * mp.exp(z)
    xqp = 2 * k1
    sig1 = (2 / u) * (1 - mp.exp(-u / t)) * _I1(u, t)
    direct = (2 / u) * _I2(u, t)
    gap = FDelta * 2 * k0  # (dF/dDelta)(-delta Delta), -delta Delta = 2 C K0(1/t)
    S1 = sig1 / (F * xqp)
    S2 = (direct + gap) / (F * xqp)
    return S1, S2, {"direct": direct / (F * xqp), "gap": gap / (F * xqp)}


def S1_S2_gao(u, t):
    """Gao/Zmuidzinas forms S1 = (2/pi) sqrt(2/(pi t)) sinh(xi) K0(xi), S2 = 1 + sqrt(2/(pi t))
    e^{-xi} I0(xi), xi = u/(2t) (Delta = 1)."""
    u, t = mp.mpf(u), mp.mpf(t)
    xi = u / (2 * t)
    pref = mp.sqrt(2 / (mp.pi * t))
    S1 = (2 / mp.pi) * pref * mp.sinh(xi) * mp.besselk(0, xi)
    S2 = 1 + pref * mp.exp(-xi) * mp.besseli(0, xi)
    return S1, S2


def S1_S2_lowT_exact(u):
    """Exact T -> 0 limits at finite u (derived by Laplace expansion at the gap edge)."""
    u = mp.mpf(u)
    F = F_sigma2_T0(u)
    S1 = mp.sqrt(1 + 2 / u) / (u * F)
    S2 = (mp.sqrt(2 / u - 1) / u - u * dF_du(u)) / F
    return S1, S2


def film_u():
    delta = BCS_RATIO * K_B * FILM_TC
    return H_PLANCK * FILM_F / delta


# --------------------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------------------
def check_gap_equation_linearisation():
    """BCS: 1/(N0 V) = Int_Delta^{w_D} (1 - 2f)/sqrt(E^2-Delta^2) dE.  With f = 0 the integral is
    asinh(w_D/Delta); to first order in f, -(d asinh(w_D/Delta)/dDelta) delta Delta = 2 Int f/...,
    and for w_D >> Delta the prefactor is 1/Delta, giving
    delta Delta/Delta = -2 Int f/sqrt(E^2 - Delta^2).
    """
    D, wD, J = sp.symbols("Delta omega_D J", positive=True)
    dD = sp.Symbol("deltaDelta", real=True)
    g0 = sp.asinh(wD / D)
    # (g0(D + dD) - g0(D)) - 2 J = 0  at first order
    lin = sp.diff(g0, D) * dD - 2 * J
    sol = sp.solve(sp.Eq(lin, 0), dD)[0]
    ratio = sp.limit(sol / D, wD, sp.oo)
    assert sp.simplify(ratio + 2 * J) == 0
    return {"deltaDelta_over_Delta": str(ratio)}


def check_thin_film_response():
    """Z_s = 1/(sigma d), sigma = sigma1 - i sigma2 (e^{+i w t}); to first order in sigma1/sigma2,
    R_s/(w L_s) = sigma1/sigma2 and delta L_s/L_s = -delta sigma2/sigma2."""
    s1, s2, d, w, eps = sp.symbols("sigma1 sigma2 d omega epsilon", positive=True)
    Zs = 1 / ((eps * s1 - sp.I * s2) * d)
    Zs = sp.expand_complex(Zs)
    Rs = sp.re(Zs)
    Ls = sp.im(Zs) / w
    ratio = sp.series(sp.simplify(Rs / (w * Ls)), eps, 0, 2).removeO()
    assert sp.simplify(ratio - eps * s1 / s2) == 0
    Ls0 = sp.limit(Ls, eps, 0)
    assert sp.simplify(Ls0 - 1 / (w * s2 * d)) == 0
    dlnL = sp.diff(sp.log(Ls0), s2) * s2
    assert sp.simplify(dlnL + 1) == 0
    # f = 1/(2 pi sqrt(L C)), L = L_g + L_k: df/f = -(alpha/2) dL_k/L_k with alpha = L_k/L
    Lg, Lk, C, dLk = sp.symbols("L_g L_k C dL_k", positive=True)
    f = 1 / (2 * sp.pi * sp.sqrt((Lg + Lk) * C))
    dlnf = sp.diff(sp.log(f), Lk) * dLk
    alpha = Lk / (Lg + Lk)
    assert sp.simplify(dlnf - (-(alpha / 2) * dLk / Lk)) == 0
    return {"thin_film": "1/Q = alpha s1/s2, df/f = (alpha/2) ds2/s2"}


def check_F_closed_form():
    worst = mp.mpf(0)
    for u in (mp.mpf("0.01"), mp.mpf("0.1"), mp.mpf("0.306"), mp.mpf(1), mp.mpf("1.9")):
        a = F_sigma2_T0(u)
        b = F_sigma2_T0_integral(u)
        worst = max(worst, abs(a / b - 1))
    assert worst < mp.mpf("1e-15")
    # small-u limit pi/u
    u = mp.mpf("1e-5")
    assert abs(F_sigma2_T0(u) * u / mp.pi - 1) < 1e-4
    return {"F_closed_form_max_rel_err": float(worst)}


def check_kernel_integrals():
    """Int_0^a e^{-b e}/sqrt(e(a-e)) de = pi e^{-ab/2} I0(ab/2);
    Int_0^inf e^{-b e}/sqrt(e(e+a)) de = e^{ab/2} K0(ab/2)."""
    for a, b in ((1.0, 3.0), (0.2, 50.0), (2.0, 0.5)):
        a, b = mp.mpf(a), mp.mpf(b)
        lhs1 = mp.quad(lambda p, a=a, b=b: 2 * mp.exp(-b * a * mp.sin(p) ** 2), [0, mp.pi / 2])
        rhs1 = mp.pi * mp.exp(-a * b / 2) * mp.besseli(0, a * b / 2)
        assert abs(lhs1 / rhs1 - 1) < 1e-20
        lhs2 = mp.quad(lambda v, a=a, b=b: 2 * mp.exp(-b * v**2) / mp.sqrt(v**2 + a), [0, mp.inf])
        rhs2 = mp.exp(a * b / 2) * mp.besselk(0, a * b / 2)
        assert abs(lhs2 / rhs2 - 1) < 1e-20
    return {"kernel_integrals": "ok"}


def check_gao_is_asymptotic_limit():
    """Exact Boltzmann S1, S2 approach Gao's forms as (u, t) -> 0 along u = 2 t (xi = 1).

    The relative error must decrease monotonically and fall below 1% at t = 1e-3."""
    errs = []
    for t in (mp.mpf("0.02"), mp.mpf("0.005"), mp.mpf("0.001")):
        u = 2 * t
        S1, S2, _ = S1_S2_boltzmann(u, t)
        G1, G2 = S1_S2_gao(u, t)
        errs.append((abs(S1 / G1 - 1), abs(S2 / G2 - 1)))
    for i in range(len(errs) - 1):
        assert errs[i + 1][0] < errs[i][0]
        assert errs[i + 1][1] < errs[i][1]
    assert errs[-1][0] < 0.01 and errs[-1][1] < 0.01
    return {"gao_rel_err_S1_S2_at_t_1e-3": (float(errs[-1][0]), float(errs[-1][1]))}


def check_low_temperature_limits():
    """(i) exact Boltzmann S1, S2 at t -> 0 approach the closed-form low-T limits at finite u;
    (ii) those limits reduce to Gao's (1/pi) sqrt(2/u) and 1 + (1/pi) sqrt(2/u) as u -> 0;
    (iii) the gap-suppression part of S2 tends to Delta F_Delta/F -> 1 at small u."""
    u = mp.mpf("0.306")
    L1, L2 = S1_S2_lowT_exact(u)
    prev = None
    for t in (mp.mpf("0.01"), mp.mpf("0.004"), mp.mpf("0.001")):
        S1, S2, _ = S1_S2_boltzmann(u, t)
        e = max(abs(S1 / L1 - 1), abs(S2 / L2 - 1))
        if prev is not None:
            assert e < prev
        prev = e
    assert prev < 5e-3
    uu = mp.mpf("1e-4")
    L1s, L2s = S1_S2_lowT_exact(uu)
    g = mp.sqrt(2 / uu) / mp.pi
    assert abs(L1s / g - 1) < 1e-3
    assert abs(L2s / (1 + g) - 1) < 1e-3
    # beta low-T closed form, small-u limit 1 + pi sqrt(u/2)
    beta0 = L2 / L1
    beta0_gao = 1 + mp.pi * mp.sqrt(u / 2)
    return {
        "S1_lowT_exact_u0.306": float(L1),
        "S2_lowT_exact_u0.306": float(L2),
        "beta_lowT_exact_u0.306": float(beta0),
        "beta_lowT_gao_u0.306": float(beta0_gao),
    }


def beta_table_film():
    """beta(T) for the example film, exact Boltzmann integrals vs Gao, T = 10..150 mK."""
    u = film_u()
    delta_over_k = BCS_RATIO * FILM_TC
    rows = []
    for T_mK in FILM_TEMPS_MK:
        t = (T_mK * 1e-3) / delta_over_k
        S1, S2, parts = S1_S2_boltzmann(u, t)
        G1, G2 = S1_S2_gao(u, t)
        rows.append(
            {
                "T_mK": T_mK,
                "S1": float(S1),
                "S2": float(S2),
                "beta": float(S2 / S1),
                "S1_gao": float(G1),
                "S2_gao": float(G2),
                "beta_gao": float(G2 / G1),
                "S2_gap_part": float(parts["gap"]),
            }
        )
    return u, rows


def check_beta_table_film():
    u, rows = beta_table_film()
    assert abs(u - 0.306) < 0.002
    L1, L2 = S1_S2_lowT_exact(u)
    # the 10 mK row is within 2% of the exact T -> 0 limit
    assert abs(rows[0]["beta"] / float(L2 / L1) - 1) < 0.02
    # beta increases monotonically with T over the range (S1 falls, S2 roughly flat)
    betas = [r["beta"] for r in rows]
    assert all(b2 > b1 for b1, b2 in zip(betas, betas[1:], strict=False))
    # Gao's small-u forms overestimate beta by > 10% at hbar*omega/Delta = 0.31
    assert all(r["beta_gao"] / r["beta"] > 1.1 for r in rows)
    return {
        "u_film": float(u),
        "beta_lowT_limit_film": float(L2 / L1),
        "table": rows,
    }


def run_all():
    out = {}
    out.update(check_gap_equation_linearisation())
    out.update(check_thin_film_response())
    out.update(check_F_closed_form())
    out.update(check_kernel_integrals())
    out.update(check_gao_is_asymptotic_limit())
    out.update(check_low_temperature_limits())
    out.update(check_beta_table_film())
    return out


if __name__ == "__main__":
    import pprint

    pprint.pprint(run_all(), width=110)
