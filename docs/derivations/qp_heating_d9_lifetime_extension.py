"""D9: small-signal quasiparticle lifetime under readout heating (lifetime extension).

Rate balance (inductor-averaged, stored energy U held fixed):

    dn/dt = G0 + c U n - R n^2 - n/tau_t,

normalised with nu = n/n0, G0 = R n0^2 + n0/tau_t, r = (n0/tau_t)/G0 and
s = c U n0/G0 = nbar/n_h:

    dnu/dt = (G0/n0) F(nu),   F = 1 + s nu - (1 - r) nu^2 - r nu.

F(nu) = 0 is the steady state used by ``rt_density_ratio`` (with n_d = inf).
Linearising about it gives the small-signal decay rate lambda = -(G0/n0) F'(nu_ss).
The checks establish:

1. lambda = (G0/n0) D with D = sqrt((s - r)^2 + 4(1 - r)), the same D as in the
   closed-form root, so tau(s)/tau(0) = (2 - r)/D(s).
2. The lifetime extends (tau(s) > tau(0)) iff 0 < s < 2r. The maximum is at s = r, with
   value (2 - r)/(2 sqrt(1 - r)).
3. For pure recombination (r = 0), tau(s)/tau(0) = 2/sqrt(s^2 + 4) <= 1: never extended.
4. For r -> 1, tau(s)/tau(0) -> 1/|1 - s|: critical slowing at the runaway s = 1.
5. With resonator feedback, s depends on nu through the stored energy. The rate becomes
   (G0/n0)(D - nu ds/dnu), checked symbolically.

Physical reading. With linear loss (trapping, or diffusion into the capacitor), readout
generation proportional to U n acts as a gain that partly cancels the loss, so a
perturbation relaxes more slowly. With recombination the heated state has more qps and
relaxes faster. Near a fold of the resonator response, ds/dnu makes the rate go to zero
for any r; see ``docs/background/readout-heating.md``.
"""

from __future__ import annotations

import sympy as sp

nu, s, r = sp.symbols("nu s r", positive=True)
D = sp.sqrt((s - r) ** 2 + 4 * (1 - r))
F = 1 + s * nu - (1 - r) * nu**2 - r * nu
NU_SS = (s - r + D) / (2 * (1 - r))


def check_steady_state_root() -> None:
    assert sp.simplify(F.subs(nu, NU_SS)) == 0


def check_decay_rate_equals_D() -> None:
    lam = -sp.diff(F, nu).subs(nu, NU_SS)
    assert sp.simplify(lam - D) == 0


def check_extension_window() -> None:
    # tau(s) > tau(0)  <=>  D(s)^2 < D(0)^2 = (2 - r)^2  <=>  s (s - 2 r) < 0
    diff = sp.expand(D**2 - (2 - r) ** 2)
    assert sp.simplify(diff - s * (s - 2 * r)) == 0
    s_star = sp.solve(sp.diff(D**2, s), s)
    assert s_star == [r]
    ratio_max = sp.simplify(((2 - r) / D).subs(s, r))
    assert sp.simplify(ratio_max - (2 - r) / (2 * sp.sqrt(1 - r))) == 0


def check_pure_recombination_never_extends() -> None:
    ratio = sp.simplify(((2 - r) / D).subs(r, 0))
    assert sp.simplify(ratio - 2 / sp.sqrt(s**2 + 4)) == 0


def check_linear_loss_limit() -> None:
    ratio = (2 - r) / D
    lim = sp.limit(ratio.subs(s, sp.Rational(1, 2)), r, 1, dir="-")
    assert lim == 2  # 1/|1 - s| at s = 1/2


def check_resonator_feedback_form() -> None:
    g = sp.Function("s_of_nu")(nu)
    Fg = 1 + g * nu - (1 - r) * nu**2 - r * nu
    lam = -sp.diff(Fg, nu)
    # at a point where g = s: lambda = 2(1-r)nu + r - s - nu s'(nu)
    expected = 2 * (1 - r) * nu + r - g - nu * sp.diff(g, nu)
    assert sp.simplify(lam - expected) == 0


def run_all() -> dict[str, object]:
    check_steady_state_root()
    check_decay_rate_equals_D()
    check_extension_window()
    check_pure_recombination_never_extends()
    check_linear_loss_limit()
    check_resonator_feedback_form()
    table = {
        float(rv): float((2 - rv) / (2 * (1 - rv) ** 0.5))
        for rv in (0.0, 0.5, 0.9, 0.99, 0.999)
    }
    return {"max_extension_vs_r": table, "tau_ratio": "(2-r)/sqrt((s-r)^2+4(1-r))"}


if __name__ == "__main__":
    print(run_all())
