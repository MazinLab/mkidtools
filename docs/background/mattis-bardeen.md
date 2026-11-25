# Mattis–Bardeen conductivity

This page explains how `mkidtools` turns temperature into a resonance-frequency shift and a change in internal
loss. It covers the superconducting gap, the Dynes-broadened Mattis–Bardeen conductivity, the thin-film relation
to f_r and Q_i, the temperature-sweep fit model, and the response per quasiparticle. Read it before fitting a
temperature sweep ([tutorial 3](../tutorials/03_temperature_sweep_gap.ipynb)) or using the readout-heating models.

## Why the conductivity matters

An MKID is a superconducting resonator whose inductance is partly *kinetic*: the inertia of the Cooper pairs
carrying the current (see the [MKID primer](mkid-primer.md)). A microwave field drives two populations:

- **Cooper pairs** move without dissipation. Their inertia gives the inductive (reactive) response.
- **Quasiparticles**, the broken pairs, scatter and dissipate energy. They give the resistive response.

Both are captured by the complex conductivity

$$
\sigma(\omega, T) = \sigma_1(\omega, T) - i\,\sigma_2(\omega, T),
$$

where $\omega = 2\pi f$ is the angular readout frequency. $\sigma_1$ is the dissipative part and $\sigma_2$ the
reactive (inductive) part. Raising the temperature (or absorbing a photon) breaks pairs. $\sigma_2$ then falls, so
the kinetic inductance rises and f_r drops, and $\sigma_1$ rises, so Q_i drops.

!!! note "Sign convention"
    `mkidtools` writes $\sigma = \sigma_1 - i\sigma_2$ with $\sigma_2 > 0$. This is the engineering time
    dependence $e^{+i\omega t}$, in which an inductor has impedance $+i\omega L$. Physics papers that use
    $e^{-i\omega t}$ write $\sigma_1 + i\sigma_2$. The magnitudes are the same. The functions return
    $\sigma_1/\sigma_\mathrm{n}$ and $\sigma_2/\sigma_\mathrm{n}$, both positive, where $\sigma_\mathrm{n}$ is the
    normal-state conductivity just above $T_\mathrm{c}$. Every observable uses ratios of $\sigma_1$ and $\sigma_2$, so
    $\sigma_\mathrm{n}$ never has to be known.

## The superconducting gap

### Δ₀ and `bcs_ratio`

Breaking a Cooper pair costs at least $2\Delta$, where $\Delta$ is the superconducting energy gap. Its value at zero
temperature, $\Delta_0$, is the single most important material parameter on this page. The code parameterises it as

$$
\Delta_0 = \texttt{bcs_ratio}\cdot k_\mathrm{B} T_\mathrm{c}.
$$

Weak-coupling BCS theory gives $\Delta_0/(k_\mathrm{B}T_\mathrm{c}) = \pi/e^{\gamma_\mathrm{E}} \approx 1.764$
(`mkidtools.models.gap.BCS_RATIO`), with $\gamma_\mathrm{E}$ Euler's constant. For aluminum ($T_\mathrm{c} \approx
1.2$ K) this is $\Delta_0 \approx 180\ \mu\mathrm{eV}$, and $2\Delta_0/h \approx 90$ GHz. Real films can differ: strong
coupling raises the ratio, and disorder or proximity to a normal metal lowers the effective gap. That is why
`bcs_ratio` is a fit parameter.

### Temperature dependence Δ(T)

The gap shrinks as the temperature rises, because thermally excited quasiparticles block the states pairs would
otherwise use. `bcs_gap(T, T_c, bcs_ratio)` solves the BCS self-consistency equation, written in reduced units
$d = \Delta(T)/\Delta_0$ and $t = k_\mathrm{B}T/\Delta_0$:

$$
\int_0^{100} \frac{\tanh\!\left(\sqrt{x^2 + d^2}\,/\,2t\right)}{\sqrt{x^2 + d^2}}\,dx
= \operatorname{arcsinh}(100).
$$

The upper limit is a Debye cutoff $\hbar\omega_\mathrm{c} = 100\,\Delta_0$. The right-hand side is the left-hand side
at $T = 0$, $d = 1$, so $\Delta(0) = \Delta_0$ by construction. The solution is tabulated once (2000 points, cubic
spline), so a lookup takes microseconds. Below $t = 0.005$ the code returns $\Delta_0$ exactly.

The gap is flat at low temperature and only starts to fall near $T_\mathrm{c}/3$: $\Delta/\Delta_0 = 0.9999$ at
$T/T_\mathrm{c} = 0.2$, 0.997 at 0.3, 0.96 at 0.5 and 0.53 at 0.9. The Dynes parameter $\Gamma$ (below) does not
enter the gap equation.

!!! warning "Only Δ₀ enters the model, not T_c and `bcs_ratio` separately"
    $\Delta(T)/\Delta_0$ is the universal BCS curve as a function of $k_\mathrm{B}T/\Delta_0$. The model gap
    therefore closes at $T = \Delta_0/(1.764\,k_\mathrm{B}) = (\texttt{bcs_ratio}/1.764)\,T_\mathrm{c}$, which equals
    the supplied `T_c` only when `bcs_ratio` is the BCS value. Everywhere in the conductivity, `T_c` and `bcs_ratio`
    appear only through their product $\Delta_0$ (and $\Gamma = \texttt{gamma_ratio}\cdot\Delta_0$). Two
    consequences:

    - A fitted `bcs_ratio` is really a fitted $\Delta_0$, quoted relative to the `T_c` you assumed. If that `T_c` is
      off (for example a DC $T_\mathrm{c}$ from another chip), the ratio is off by the same factor.
    - Freeing both `T_c` and `bcs_ratio` in one fit is fully degenerate. Free one of them.

## Thermal quasiparticles

In equilibrium the quasiparticle number density is

$$
n_\mathrm{qp} = 4N_0 \int_\Delta^\infty \rho(E)\, f(E)\, dE,
\qquad \rho(E) = \frac{E}{\sqrt{E^2 - \Delta^2}},
\qquad f(E) = \frac{1}{1 + e^{E/k_\mathrm{B}T}},
$$

with $N_0$ the single-spin density of states at the Fermi level (about
$1.7\times10^{10}\ \mathrm{eV^{-1}\,\mu m^{-3}}$ for aluminum) and $\rho$ the BCS density of states normalised to
$N_0$. It is convenient to use the dimensionless density $x_\mathrm{qp} = n_\mathrm{qp}/(2N_0\Delta_0)$, the
fraction of electrons within $\Delta_0$ of the Fermi level that are excited. For $k_\mathrm{B}T \ll \Delta_0$,
`thermal_qp_density_reduced` and `thermal_qp_density` use

$$
x_\mathrm{qp} = \sqrt{\frac{2\pi k_\mathrm{B}T}{\Delta_0}}\; e^{-\Delta_0/k_\mathrm{B}T},
\qquad
n_\mathrm{qp} = 2N_0\sqrt{2\pi k_\mathrm{B}T\,\Delta_0}\; e^{-\Delta_0/k_\mathrm{B}T}.
$$

This replaces $f$ by its Boltzmann tail and $\Delta(T)$ by $\Delta_0$. The exact Boltzmann-tail integral is larger by
$1 + 3k_\mathrm{B}T/(8\Delta_0) + \dots$. The exponential is what makes MKIDs work at $T \lesssim T_\mathrm{c}/8$:
in aluminum $x_\mathrm{qp} \approx 5\times10^{-7}$ ($n_\mathrm{qp} \approx 3\ \mu\mathrm{m}^{-3}$) at 150 mK, and
about 40 times less at 120 mK. Measured films usually stop following this curve at low temperature and level off
at a residual density well above the thermal value.

## Mattis–Bardeen with Dynes broadening

### Dynes broadening Γ

Ideal BCS theory has no states inside the gap and a divergent density of states at its edge. Real films, especially
disordered ones, show a rounded edge and a small density of sub-gap states. The Dynes model captures this by giving
the quasiparticles a finite lifetime: the energy $E$ in the BCS formulas becomes $E + i\Gamma$, so

$$
n(E) = \mathrm{sgn}(E)\,\frac{E + i\Gamma}{\sqrt{(E + i\Gamma)^2 - \Delta^2}},
\qquad
p(E) = \mathrm{sgn}(E)\,\frac{\Delta}{\sqrt{(E + i\Gamma)^2 - \Delta^2}},
$$

with the square root on the principal branch ($\mathrm{Re}\sqrt{z} \ge 0$). $\mathrm{Re}\,n(E)$ is the
quasiparticle density of states in units of $N_0$, and $p(E)$ is the corresponding pair amplitude. As
$\Gamma \to 0$, $\mathrm{Re}\,n$ becomes the BCS $\rho(E)$. For $\Gamma > 0$ the edge is rounded over an energy
$\sim\Gamma$ and the sub-gap density of states is about $\Gamma/\Delta$.

The code takes $\Gamma$ as `gamma_ratio` $= \Gamma/\Delta_0$, a fixed energy that does not change with temperature.
Values of $10^{-4}$ to $10^{-2}$ are common. `complex_conductivity` replaces $\Gamma = 0$ by a floor
$\Gamma/\Delta = 10^{-8}$, which is indistinguishable from clean BCS but keeps the integrands finite.

### The conductivity integrals

Mattis and Bardeen derived $\sigma(\omega, T)$ for a BCS superconductor in the local (dirty) limit, where the
electron mean free path is much shorter than the coherence length. Nam generalised the result to an arbitrary
complex density of states, which is what allows the Dynes form. In the notation above, with $\Delta = \Delta(T)$:

$$
\frac{\sigma_1}{\sigma_\mathrm{n}} = \frac{1}{\hbar\omega} \int_{-\infty}^{\infty}
\big[f(E) - f(E + \hbar\omega)\big]
\big[\mathrm{Re}\,n(E)\,\mathrm{Re}\,n(E + \hbar\omega) + \mathrm{Re}\,p(E)\,\mathrm{Re}\,p(E + \hbar\omega)\big]\,dE,
$$

$$
\frac{\sigma_2}{\sigma_\mathrm{n}} = -\frac{1}{\hbar\omega} \int_{-\infty}^{\infty}
\big[1 - 2f(E + \hbar\omega)\big]
\big[\mathrm{Im}\,n(E)\,\mathrm{Re}\,n(E + \hbar\omega) + \mathrm{Im}\,p(E)\,\mathrm{Re}\,p(E + \hbar\omega)\big]\,dE.
$$

The integral in the second line is negative in this convention. The leading minus sign is the one
`complex_conductivity` applies before returning a positive $\sigma_2/\sigma_\mathrm{n}$.

How to read them:

- **$\sigma_1$** counts photon absorption by quasiparticles: a quasiparticle at $E$ absorbs $\hbar\omega$ and lands at
  $E + \hbar\omega$. The thermal factor $f(E) - f(E+\hbar\omega)$ is the net occupation difference, and the bracket is
  the product of densities of states with the BCS coherence factor. With $\Gamma = 0$ and $\hbar\omega < 2\Delta$ it is
  exponentially small at low temperature. With $\Gamma > 0$ the sub-gap states give a residual
  $\sigma_1 \propto (\Gamma/\Delta)^2$ even at $T = 0$.
- **$\sigma_2$** is the superfluid response. For $\Gamma = 0$, $\mathrm{Im}\,n$ is nonzero only inside the gap, and the
  integrand is concentrated in $\Delta - \hbar\omega < E < \Delta$. Thermal occupation of states near the gap edge
  reduces it through the factor $1 - 2f$.

The model requires $\hbar\omega < 2\Delta(T)$, so that readout photons cannot break pairs directly.
`complex_conductivity` raises `ValueError` otherwise.

### Limits worth knowing

For $\Gamma = 0$, $k_\mathrm{B}T \ll \Delta$ and $\hbar\omega \ll \Delta$, the integrals reduce to the classic
closed forms (Mattis & Bardeen; Gao 2008 thesis), with $\xi = \hbar\omega/(2k_\mathrm{B}T)$ and $I_0$, $K_0$ modified
Bessel functions:

$$
\frac{\sigma_1}{\sigma_\mathrm{n}} \approx \frac{4\Delta}{\hbar\omega}\, e^{-\Delta/k_\mathrm{B}T} \sinh\xi\, K_0(\xi),
\qquad
\frac{\sigma_2}{\sigma_\mathrm{n}} \approx \frac{\pi\Delta}{\hbar\omega}
\left[1 - 2\,e^{-\Delta/k_\mathrm{B}T}\, e^{-\xi} I_0(\xi)\right].
$$

So $\sigma_2/\sigma_\mathrm{n} \approx \pi\Delta/\hbar\omega$ is large (about 28 for aluminum at 5 GHz) and
$\sigma_1/\sigma_2$ is tiny at low temperature. `mkidtools` does not use these approximations. It always evaluates
the full integrals, which differ from them by a few per cent already at $\hbar\omega/\Delta \approx 0.1$.

With $\Gamma > 0$ the sub-gap states are thermally populated at any temperature. $\sigma_2$ then falls roughly as
$(\Gamma/\Delta)(k_\mathrm{B}T/\Delta)^2$ at low temperature, well before the exponential thermal term turns on.
The frequency starts to shift at temperatures where Q_i hardly changes, which is the signature that lets a
temperature sweep measure $\Gamma$.

## From conductivity to f_r and Q_i

### Kinetic inductance fraction α

A resonator's inductance is the sum of a geometric (magnetic) part $L_\mathrm{g}$ and the kinetic part
$L_\mathrm{k}$. The kinetic inductance fraction

$$
\alpha = \frac{L_\mathrm{k}}{L_\mathrm{g} + L_\mathrm{k}}
$$

sets how strongly a change in the superconductor shows up in the resonance. It ranges from a few per cent (thick
aluminum coplanar waveguides) to nearly 1 (thin, high-resistivity films). It is usually taken from an
electromagnetic simulation. Code name: `alpha`.

### Thin film, local limit

`mkidtools` assumes a **thin film** (thickness $d \ll$ penetration depth, so the current is uniform through the
film) in the **local limit** (the Mattis–Bardeen expression above applies at each point). The surface impedance is
then $Z_\mathrm{s} = 1/(\sigma d)$. For $\sigma_1 \ll \sigma_2$ this gives a surface resistance and a kinetic sheet
inductance

$$
R_\mathrm{s} \approx \frac{\sigma_1}{\sigma_2^2\, d},
\qquad
L_{\mathrm{k},\square} = \frac{1}{\omega\sigma_2 d} \approx \frac{\hbar R_\square}{\pi\Delta},
$$

where the last step uses $\sigma_2 \approx \pi\Delta\sigma_\mathrm{n}/\hbar\omega$ and
$R_\square = 1/(\sigma_\mathrm{n} d)$ is the normal-state sheet resistance. A 1 Ω/□ aluminum film has
$L_{\mathrm{k},\square} \approx 1.2$ pH/□.

Since $f_\mathrm{r} \propto (L_\mathrm{g} + L_\mathrm{k})^{-1/2}$, $L_\mathrm{k} \propto 1/\sigma_2$ and
$1/Q_\mathrm{i} = R/(\omega L_\mathrm{tot})$, small changes give

$$
\frac{\delta f_\mathrm{r}}{f_\mathrm{r}} = -\frac{\alpha}{2}\frac{\delta L_\mathrm{k}}{L_\mathrm{k}}
= \frac{\alpha\gamma}{2}\,\frac{\delta\sigma_2}{\sigma_2},
\qquad
\frac{1}{Q_\mathrm{i}} = \alpha\gamma\,\frac{\sigma_1}{\sigma_2}.
$$

Here $\gamma$ (code name `gamma_geom`) is the geometry factor: $\gamma = 1$ for a thin film, $1/2$ for a thick
film in the local limit and $1/3$ in the extreme anomalous limit (Gao 2008 thesis). Some references define it as
the exponent in $Z_\mathrm{s} \propto \sigma^{\gamma}$, which makes it negative ($-1$, $-1/2$, $-1/3$); the code
uses its magnitude. The code only ever uses the product $\alpha\gamma$, so the data cannot separate the two.
Leave `gamma_geom = 1` unless you know your film is thick.

A frequency *decrease* ($\delta\sigma_2 < 0$) and a loss *increase* go together. That pairing is how an MKID
detects photons.

## The temperature-sweep model

`predict_fr_qi` (`mkidtools.models.temperature_model`) predicts f_r and Q_i at each data point from

$$
f_\mathrm{r}(T) = f_\mathrm{r,base}\left\{1 + \frac{\alpha\gamma}{2}\left[\frac{\sigma_2(T)}{\sigma_2(T_0)} - 1\right]
+ \frac{\delta f_\mathrm{TLS}(T, P) - \delta f_\mathrm{TLS}(T_0, P_0)}{f}\right\},
$$

$$
\frac{1}{Q_\mathrm{i}(T)} = \frac{1}{Q_\mathrm{i,floor}}
+ \alpha\gamma\left[\frac{\sigma_1(T)}{\sigma_2(T)} - \frac{\sigma_1(T_0)}{\sigma_2(T_0)}\right]
+ \frac{1}{Q_\mathrm{TLS}(T, P)}.
$$

$\sigma_{1,2}(T)$ are evaluated at a single probe frequency `f_probe`. The two-level-system (TLS) terms are
described on the [TLS page](tls.md) and vanish when `F_tan_delta = 0`. Three details matter when you read a fit:

- **Reference point, not T = 0.** $(T_0, P_0)$ is the data point at `ref_index` (default 0). Both frequency terms
  vanish there, so $f_\mathrm{r,base}$ is the resonance frequency at that point. `fit_resonator_sweep` sorts the
  data by (T, P), so the reference is the coldest, lowest-power point.
- **The floor absorbs constants.** The Mattis–Bardeen loss is also referenced to $T_0$. Whatever loss is present
  there (residual Dynes loss, radiation, dielectric loss not described by TLS) ends up in
  $1/Q_\mathrm{i,floor}$ (`Q_i_floor_inv`). The TLS loss is *not* reference-subtracted.
- **First order in the shift.** The frequency term is linear in $u = \sigma_2(T)/\sigma_2(T_0) - 1$. The neglected
  terms are of order $(\alpha/2)\,u^2$. For a clean BCS film $\vert u\vert$ is about $3\times10^{-4}$ at
  $T_\mathrm{c}/5$ and $2\times10^{-3}$ at $T_\mathrm{c}/4$, so the approximation is excellent where MKIDs operate.
  Near and above $T_\mathrm{c}/4$ the neglected term reaches $\sim10^{-6}\,\alpha$ in fractional frequency, which can
  exceed a typical f_r uncertainty. Keep this in mind when the hottest points dominate a fit.

### Fit parameters

`fit_resonator_sweep` (`mkidtools.fitting.sweep_fit`) wraps this model in a weighted least-squares fit of f_r and
1/Q_i together. For a temperature sweep the parameters are:

| Symbol | Code name | Meaning | Typical value | Default in the fit |
|---|---|---|---|---|
| $T_\mathrm{c}$ | `T_c` | Critical temperature; sets $\Delta_0$ with `bcs_ratio` | 1.2 K (Al) | required; fixed (`fit_T_c` frees it within ±20 %) |
| $\Delta_0/k_\mathrm{B}T_\mathrm{c}$ | `bcs_ratio` | Gap ratio, i.e. $\Delta_0$ | 1.764 | fixed at 1.764 (`fit_bcs_ratio`) |
| $\Gamma/\Delta_0$ | `gamma_ratio` | Dynes broadening | $10^{-4}$–$10^{-2}$ | free, start 0.01 |
| $\alpha$ | `alpha` | Kinetic inductance fraction | 0.01–1 | fixed at `alpha_init` = 0.5 (`fit_alpha`) |
| $\gamma$ | `gamma_geom` | Geometry factor | 1 | 1 |
| $f_\mathrm{r,base}$ | `f_r_base` | f_r at the reference point | 4–8 GHz | fixed at the reference datum (`fit_f_r_base`) |
| $1/Q_\mathrm{i,floor}$ | `Q_i_floor_inv` | Temperature-independent loss | $10^{-6}$–$10^{-5}$ | free, ≥ 0 |

!!! warning "Set `alpha_init` to your simulated α"
    α is held fixed unless you pass `fit_alpha=True`, and its default, 0.5, is only a placeholder. Because α
    multiplies every Mattis–Bardeen term, a wrong α biases $\Delta_0$ and $\Gamma$.

Some details of the parameterisation, which follows mkidcalculator's `Fr`/`Qi` temperature fits:

- $\Gamma$ is fitted as `gamma_sqrt` with `gamma_ratio = gamma_sqrt**2`, which keeps $\Gamma \ge 0$ and lets the fit
  approach the clean limit smoothly.
- A free α is fitted as `scaled_alpha` $= \tan[\pi(\alpha - 1/2)]$, which keeps $0 < \alpha < 1$.
- A free `bcs_ratio` is bounded below by `bcs_ratio_pair_breaking_floor`, the smallest gap for which
  $2\Delta(T_\mathrm{max}) \ge 1.1\,h f_\mathrm{probe}$ at the hottest data point, and above by 3.0.
- Default uncertainties are $10^{-7} f_\mathrm{r}$ on f_r and 5 % on 1/Q_i. Pass `f_r_err` and `Q_i_err` from your
  resonator fits for meaningful error bars.
- A parameter that ends on a bound raises `ParameterAtBoundWarning`; do not quote its value.

mkidcalculator evaluates the thin-film impedance $1/\sigma$ exactly and references the frequency shift to
$T = 0$, while `mkidtools` uses the linear ratios above and a data reference point. The two agree to first order in
$\delta\sigma_2/\sigma_2$ and $\sigma_1/\sigma_2$. See [Relation to mkidcalculator](relation-to-mkidcalculator.md).

## Response per quasiparticle: S₁, S₂ and β

For pulse analysis and readout heating one needs the response to a small *excess* quasiparticle density, not to
temperature. In the thin-film local limit `mkidtools.models.mb_response` defines

$$
\delta\!\left(\frac{1}{Q}\right) = \alpha S_1\, x_\mathrm{qp},
\qquad
\frac{\delta f_\mathrm{r}}{f_\mathrm{r}} = -\frac{\alpha}{2} S_2\, x_\mathrm{qp},
\qquad
\beta = \frac{S_2}{S_1},
$$

so $S_1 = \sigma_1/(\sigma_2 x_\mathrm{qp})$ and $S_2 = -\delta\sigma_2/(\sigma_2 x_\mathrm{qp})$, with $\sigma_2$ the
zero-temperature value. $\beta$ is the ratio of frequency response to dissipation response, so
$-\delta f_\mathrm{r}/f_\mathrm{r} = (\beta/2)\,\delta(1/Q_\mathrm{qp})$. A pulse moves mostly along the frequency
direction when $\beta$ is large. Gao et al. (2008, J. Low Temp. Phys.) showed that thermal and non-thermal
quasiparticles give nearly the same response per quasiparticle, which is what makes these coefficients useful
outside equilibrium.

### Gao's closed forms

For $k_\mathrm{B}T \ll \Delta_0$ and $\hbar\omega \ll \Delta_0$ (`gao_response_coefficients`), with
$\xi = \hbar\omega/(2k_\mathrm{B}T)$:

$$
S_1 = \frac{2}{\pi}\sqrt{\frac{2\Delta_0}{\pi k_\mathrm{B}T}}\,\sinh\xi\,K_0(\xi),
\qquad
S_2 = 1 + \sqrt{\frac{2\Delta_0}{\pi k_\mathrm{B}T}}\,e^{-\xi} I_0(\xi).
$$

The "1" in $S_2$ is the suppression of the gap by the quasiparticles ($\delta\Delta/\Delta = -x_\mathrm{qp}$). The
second term is the blocking of states near the gap edge. In the limit $\hbar\omega \gg k_\mathrm{B}T$
(`gao_response_coefficients_low_T`) the temperature drops out:

$$
S_1 = \frac{2}{\pi}\sqrt{\frac{\Delta_0}{2\hbar\omega}},
\qquad
S_2 = 1 + \frac{1}{\pi}\sqrt{\frac{2\Delta_0}{\hbar\omega}}.
$$

For aluminum read out at 5 GHz, $S_1 \approx 1$, $S_2 \approx 2.5$ and $\beta \approx 2.5$ near 150 mK.

### Numerical versions

The closed forms lose accuracy when $\hbar\omega/\Delta$ is not small, as in low-gap films. At
$\hbar\omega/\Delta \approx 0.3$, $S_1$ is about 8 % above Gao's value, $S_2$ about 4 % below and $\beta$ about 11 %
lower. The module therefore provides:

- `boltzmann_response_coefficients(T, Delta, f_probe)`: the exact Mattis–Bardeen integrals, to first order in the
  occupation, for a dilute distribution $f(E) = C e^{-E/k_\mathrm{B}T}$. $C$ cancels, so the same function covers a
  thermal distribution and one with a quasiparticle chemical potential. It includes both the blocking term and the
  gap suppression from the linearised gap equation. Edge singularities are removed by substitution, and the
  result agrees with 30-digit reference quadrature to $\lesssim 10^{-15}$ relative.
- `distribution_response_coefficients(E, f, Delta, f_probe)`: the same integrals for any tabulated dilute $f(E)$,
  for example the output of a kinetic-equation model. It also returns $\sigma_1$, $\delta\sigma_2$ split into its
  blocking and gap parts, $\delta\Delta/\Delta$ and $x_\mathrm{qp}$.
- `numeric_thermal_response_coefficients(T, T_c, f_probe)`: a validation tool that finite-differences the full
  Dynes conductivity in temperature. It includes the change of distribution *shape* with T, so it differs from the
  Boltzmann result by $O(k_\mathrm{B}T/\Delta)$ (a few per cent at $T/T_\mathrm{c} \approx 0.12$–0.2).
- `qp_response_ratio(T_eff, Delta0, f_probe, method)`: $\beta$ from any of the three methods (`"boltzmann"`, the
  default, `"gao"` or `"gao_low_T"`), cached for use inside fits.

The derivation and checks are in [`qp_heating_d3_mattis_bardeen.py`](../derivations/qp_heating_d3_mattis_bardeen.py).
These coefficients feed the [readout-heating](readout-heating.md) model.

## How the integrals are computed

Every temperature fit evaluates the conductivity thousands of times, and at low temperature the thermal
$\sigma_1$ can be $10^{-10}$ of $\sigma_2$ or less. The integration in `mkidtools.models.conductivity` is
built for both speed and relative accuracy.

**Reduced units.** All kernels use $e = E/\Delta$, $t = k_\mathrm{B}T/\Delta$, $w = \hbar\omega/\Delta$ and
$g = \Gamma/\Delta$, with $\Delta = \Delta(T)$. The range is $\vert e\vert \le 100$.

**Panels at every feature.** Each integral is split at the gap edges $e = \pm1$ and $\pm1 - w$, at the sign changes
of $\mathrm{sgn}(e)$ and of the thermal factor ($e = 0$ and $e = -w$) and, for $\sigma_1$, at the thermal cutoff
$e = 1 + 40t$, beyond which the occupation is below $e^{-40}$ of its gap-edge value. $\sigma_1$ is also folded onto
$e \ge -w/2$ using its particle–hole symmetry, $K_1(e) = K_1(-e-w)$.

**Square-root substitution at the gap edges.** Near an edge, at distance $\delta$, the integrand grows like
$\delta^{-1/2}$ above the edge and like the Dynes tail $g\,\delta^{-3/2}$ below it, rounded off at
$\delta \sim g$ by complex singularities at $\delta = \pm ig$. Adaptive quadrature that treats such a point as an
endpoint singularity extrapolates wrongly once its bisection reaches the scale $g$. So every panel closer to an
edge than its own length is integrated in $s = \sqrt{\delta}$, anchored at that edge, and split geometrically at
$s = \sqrt{g}\cdot4^k$. Each sub-panel is then smooth, a single 21-point Gauss–Kronrod rule usually converges, and
nothing is extrapolated.

**Relative tolerance.** The default is `epsrel = 1e-10` with no absolute tolerance. An absolute tolerance cannot
suit both integrals: $\sigma_2$ is of order 10–100 while the thermal $\sigma_1$ falls as $e^{-\Delta/k_\mathrm{B}T}$.
The dominant panel is integrated first and sets an absolute floor for the rest. Each edge panel also gets a
precision floor $3\times10^{-15}/\max(s_a^2, g)$, because the distance $\delta$ from an edge is only known to
about $10^{-16}$ in floating point.

**Cancellation-free thermal factors.** $f(e) - f(e+w)$ is evaluated as $f(e)\,f(-e-w)\,(1 - e^{-w/t})$, and
$1 - 2f$ as $\tanh$. This matters in the clean limit, where the plain difference puts $\sigma_1$ off by about 2 %
at $T/T_\mathrm{c} \approx 0.04$.

**Accuracy and speed.** Against an independent brute-force reference with many small panels, the result agrees to
$\lesssim 10^{-12}$ relative for both integrals over $k_\mathrm{B}T/\Delta \in [0.02, 3]$,
$\hbar\omega/\Delta \in [0.01, 1.95]$ and $\Gamma/\Delta \in [10^{-8}, 0.05]$. The unit tests enforce $10^{-9}$. One
call takes about 2 ms. `complex_conductivity_from_physical` also caches results on its exact arguments, because a
finite-difference Jacobian often asks again for an unchanged $\sigma$. Above the gap-closing temperature it returns
the normal state, $(\sigma_1, \sigma_2)/\sigma_\mathrm{n} = (1, 0)$.

!!! note "Why this level of care"
    The fit minimises $\chi^2$ over $\Delta_0$ and $\Gamma$. If the integral has small errors that jump around in
    parameter space, a minimiser with enough freedom can settle on them and produce a spurious minimum. The
    relative tolerance and the edge substitution keep the integration error far below any measurement error,
    everywhere in parameter space.

The Mattis–Bardeen integration and the tabulated gap were written after the `complex_conductivity` and
`gap_functions` modules of N. Zobrist's
[superconductivity](https://github.com/zobristnicholas/superconductivity) package, which mkidcalculator uses for
its temperature fits. For proximity-coupled bilayers, where the density of states comes from the Usadel equation
instead of the Dynes form, see [Proximity effect](proximity-effect.md).

## In the code

- [`complex_conductivity`](../api/models.md) (`mkidtools.models.conductivity`): $\sigma_1/\sigma_\mathrm{n}$ and
  $\sigma_2/\sigma_\mathrm{n}$ from $T$, $\Delta(T)$, $\Gamma$ (J) and $\omega$.
- [`complex_conductivity_from_physical`](../api/models.md) (`mkidtools.models.conductivity`): the same from `T`,
  `T_c`, `bcs_ratio`, `gamma_ratio` and `f_probe`; cached.
- [`coherence_factors`](../api/models.md) (`mkidtools.models.conductivity`): the Dynes $n(E)$ and $p(E)$.
- [`bcs_gap`, `bcs_gap_reduced`, `BCS_RATIO`](../api/models.md) (`mkidtools.models.gap`): the tabulated BCS gap
  $\Delta(T)$.
- [`predict_fr_qi`, `predict_fr_qi_general`](../api/models.md) (`mkidtools.models.temperature_model`): the f_r(T)
  and Q_i(T) model with optional TLS terms.
- [`fit_resonator_sweep`, `bcs_ratio_pair_breaking_floor`](../api/fitting.md) (`mkidtools.fitting.sweep_fit`): the
  temperature- and power-sweep fit and its lower bound on `bcs_ratio`.
- [`thermal_qp_density`, `thermal_qp_density_reduced`](../api/models.md) (`mkidtools.models.mb_response`): low-T
  thermal quasiparticle density.
- [`gao_response_coefficients`, `gao_response_coefficients_low_T`, `boltzmann_response_coefficients`,
  `distribution_response_coefficients`, `numeric_thermal_response_coefficients`,
  `qp_response_ratio`](../api/models.md) (`mkidtools.models.mb_response`): $S_1$, $S_2$ and $\beta$.
- [`make_temperature_sweep`](../api/simulate.md) (`mkidtools.simulate`): simulated temperature sweeps that follow
  `predict_fr_qi`.

## References

- [Mattis & Bardeen (1958)](../references.md#mattis1958): D. C. Mattis and J. Bardeen, Theory of the anomalous skin
  effect in normal and superconducting metals, Phys. Rev. 111, 412.
- [Nam (1967)](../references.md#nam1967): S. B. Nam, Theory of electromagnetic properties of superconducting and
  normal systems, Phys. Rev. 156, 470 and 487.
- [Dynes et al. (1978)](../references.md#dynes1978): R. C. Dynes, V. Narayanamurti, and J. P. Garno, Direct
  measurement of quasiparticle-lifetime broadening in a strong-coupled superconductor, Phys. Rev. Lett. 41, 1509.
- [Žemlička et al. (2015)](../references.md#zemlicka2015): M. Žemlička et al., Finite quasiparticle lifetime in
  disordered superconductors, Phys. Rev. B 92, 224506.
- [Bardeen, Cooper & Schrieffer (1957)](../references.md#bcs1957): Theory of superconductivity, Phys. Rev. 108,
  1175.
- [Li, Suzuki & Garcia-Sciveres (2025)](../references.md#li2025): X. Li, A. Suzuki, and M. Garcia-Sciveres, Low Tc
  hafnium kinetic inductance device with high internal quality factor, arXiv:2502.19818. The Dynes conductivity
  conventions and the f_r/Q_i relations used here follow its v2 and supplement.
- [Gao (2008)](../references.md#gao2008thesis): J. Gao, The Physics of Superconducting Microwave Resonators, Ph.D.
  thesis, California Institute of Technology.
- [Gao et al. (2008)](../references.md#gao2008jltp): J. Gao et al., Equivalence of the effects on the complex
  conductivity of superconductor due to temperature change and external pair breaking, J. Low Temp. Phys. 151, 557.
- [Zmuidzinas (2012)](../references.md#zmuidzinas2012): J. Zmuidzinas, Superconducting microresonators: physics and
  applications, Annu. Rev. Condens. Matter Phys. 3, 169.
- [Goldie & Withington (2013)](../references.md#goldie2013): D. J. Goldie and S. Withington, Non-equilibrium
  superconductivity in quantum-sensing superconducting resonators, Supercond. Sci. Technol. 26, 015004.
- [Zobrist (2022)](../references.md#zobrist2022thesis): N. Zobrist, Improving the Resolving Power of Ultraviolet to
  Near-Infrared Microwave Kinetic Inductance Detectors, Ph.D. dissertation, UC Santa Barbara (Ch. 2, Eq. 2.14 and
  Eq. 2.25).
- [mkidcalculator](../references.md#mkidcalculator): N. Zobrist, https://github.com/zobristnicholas/mkidcalculator
  (GPL-3.0); `Fr.mattis_bardeen`
  ([`models/fr.py` L29–72](https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/fr.py#L29-L72))
  and `Qi.mattis_bardeen`
  ([`models/qi.py` L22–62](https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/qi.py#L22-L62)).
- [superconductivity](../references.md#superconductivity): N. Zobrist,
  https://github.com/zobristnicholas/superconductivity (MIT); `complex_conductivity` and `gap_functions`.
