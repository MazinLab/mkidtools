# Readout heating and the power response

This page explains how a resonator's internal loss and resonance frequency change with readout
power, and how mkidtools models and fits that change. Three mechanisms are combined into one
self-consistent model: saturation of two-level systems (TLS), the kinetic-inductance (KI)
nonlinearity, and heating of quasiparticles by the readout tone. Read it before fitting power
sweeps with [`fit_power_sweep`](../api/fitting.md) or interpreting the heating parameters it
returns. [Tutorial 4](../tutorials/04_power_sweep_nonlinearity.ipynb) applies these tools to
simulated data.

## What changes with readout power

In a power sweep the same resonator is measured at a series of readout powers. As the power
rises, three effects appear:

| Mechanism | Effect on $Q_\mathrm{i}$ | Effect on $f_\mathrm{r}$ | Model parameters |
|---|---|---|---|
| TLS saturation | rises | not modelled (small at $k_\mathrm{B}T \ll hf$) | `tls_A_eff`, `tls_n_sat`, `tls_beta` |
| Kinetic-inductance nonlinearity | none | falls | `n_KI` |
| Quasiparticle heating | falls | falls | `inv_Q_qp0`, `n_h`, `r`, `beta_qp` |

All three depend on the energy stored in the resonator, not directly on the generator power. The
stored energy in turn depends on $Q_\mathrm{i}$ and on how far the drive is from the (shifted)
resonance. This feedback loop distorts the line shape. At high enough power the resonance becomes
**bistable**: two stable states exist at one drive frequency, and the measured curve jumps at a
frequency that depends on the sweep direction.

## Stored energy and photon number

Drive a notch-coupled resonator with power $P_\mathrm{g}$ incident at the device. Its stored energy
is

$$
U = \frac{2\,Q_\mathrm{t}^2\,P_\mathrm{g}}{Q_\mathrm{c}\,\omega\,(1 + 4 Q_\mathrm{t}^2 x^2)},
$$

where $Q_\mathrm{t} = (1/Q_\mathrm{i} + 1/Q_\mathrm{c})^{-1}$ is the loaded quality factor,
$\omega = 2\pi f_\mathrm{r0}$ is set by the low-power resonance frequency $f_\mathrm{r0}$, and
$x = (f - f_\mathrm{r})/f_\mathrm{r0}$ is the detuning of the drive from the *actual*, possibly
power-shifted, resonance $f_\mathrm{r}$. mkidtools writes every power-dependent quantity in terms
of the mean photon number $\bar n = U/(\hbar\omega)$. On resonance,
$\bar n_\mathrm{peak} = 2Q_\mathrm{t}^2 P_\mathrm{g}/(Q_\mathrm{c}\hbar\omega^2)$. For example, take
$f_\mathrm{r0} = 4.5$ GHz and $Q_\mathrm{i} = Q_\mathrm{c} = 5\times10^4$. Then device powers of
$-120$, $-100$ and $-80$ dBm give $\bar n_\mathrm{peak} \approx 3\times10^2$, $3\times10^4$ and
$3\times10^6$. The formula follows from energy conservation: the power missing from the transmitted
and reflected waves, $P_\mathrm{g}(1 - \vert S_{21}\vert^2 - \vert S_{11}\vert^2)$, equals the
internal dissipation $\omega U/Q_\mathrm{i}$
([`qp_heating_d1_energy.py`](../derivations/qp_heating_d1_energy.py)).

!!! note "Asymmetric resonances"
    An impedance mismatch makes the resonance asymmetric (the parameter $x_\mathrm{a}$ of the
    [S21 model](s21-model.md); Khalil et al. 2012). Even then,
    $Q_\mathrm{c} = 1/\mathrm{Re}(1/\hat Q_\mathrm{c})$ is exactly the total external coupling rate,
    so $Q_\mathrm{t}$ above is correct. The stored energy does pick up a constant factor that depends on the background reflection, and $S_{21}$ cannot
    determine that reflection. The factor does not depend on frequency or power, so it acts like an
    error in the line attenuation and the power calibration absorbs it (see
    [Identifiability](#which-parameters-are-identifiable)). This is why `x_a` enters only $S_{21}$
    in `PowerResponseModel`, not the energy balance
    ([`qp_heating_d1_energy.py`](../derivations/qp_heating_d1_energy.py)).

## Why readout power heats quasiparticles

A readout photon carries far less energy than the $2\Delta$ needed to break a Cooper pair
($\hbar\omega/\Delta \approx 0.1$ for aluminium at 4.5 GHz), so it cannot break pairs directly. The
quasiparticles already present absorb photons, however. That absorption *is* the quasiparticle loss
$1/Q_\mathrm{qp}$, and it removes power

$$
P_\mathrm{qp} = \frac{\omega U}{Q_\mathrm{qp}}
$$

from the resonator ([`dissipated_power`](../api/models.md)). A quasiparticle that has absorbed one
or more photons sits above the gap edge and relaxes by emitting phonons. Two quasiparticles then
recombine into a phonon of energy at least $2\Delta$, which can break a new pair before it escapes
into the substrate. The net effect is that a fraction of the absorbed power creates new
quasiparticles. More quasiparticles absorb more power, so readout generation is proportional to
$n_\mathrm{qp}\,U$: a positive feedback. Kinetic-equation calculations find that a few tenths of
the absorbed power goes into pair breaking, and that the driven energy distribution is not thermal
(Goldie & Withington 2013; Guruswamy et al. 2015).

The model in mkidtools keeps only the quasiparticle *density*. It assumes the shape of the
distribution stays fixed while its normalisation changes. As a result, the loss and frequency shift
per quasiparticle are constants (derived two sections below), and the density obeys a
Rothwarf–Taylor rate equation.

## Rothwarf–Taylor steady state

### The rate equation

Per unit volume of the inductor, the quasiparticle density $n_\mathrm{qp}$ obeys

$$
\frac{dn_\mathrm{qp}}{dt} = G_0 + G_\mathrm{ro} - R\,n_\mathrm{qp}^2 - \frac{n_\mathrm{qp}}{\tau_\mathrm{t}} .
$$

The terms are:

- $G_0$: power-independent generation (thermal generation at the bath temperature plus pair
  breaking by stray radiation or phonons);
- $G_\mathrm{ro} = \eta\,P_\mathrm{qp}/(\Delta V)$: readout generation, where $V$ is the inductor
  volume and $\eta$ the effective pair-breaking efficiency (the absorbed power creates
  $\eta P_\mathrm{qp}/\Delta$ quasiparticles per second);
- $R\,n_\mathrm{qp}^2$: recombination, with $R$ the recombination constant renormalised by the
  phonon bottleneck (derivation below);
- $n_\mathrm{qp}/\tau_\mathrm{t}$: a linear loss channel, such as trapping in vortices or
  normal-metal traps, or diffusion out of the inductor.

At zero stored energy the density is $n_\mathrm{qp0}$, fixed by $G_0 = R n_\mathrm{qp0}^2 +
n_\mathrm{qp0}/\tau_\mathrm{t}$. Two dimensionless quantities describe the balance:

- the density ratio $\nu = n_\mathrm{qp}/n_\mathrm{qp0}$;
- the **linear-loss fraction** $r = (n_\mathrm{qp0}/\tau_\mathrm{t})/G_0$, the share of the
  low-power loss flux carried by the linear channel ($r = 0$: pure recombination; $r \to 1$:
  trapping or out-diffusion dominates).

$G_\mathrm{ro}$ is proportional to $\bar n\,\nu$. Dividing the steady state by $G_0$ gives

$$
(1 - r)\,\nu^2 + (r - s)\,\nu - 1 = 0, \qquad s = \bar n / n_\mathrm{h},
$$

where the **heating photon scale** $n_\mathrm{h}$ (`n_h`) is the photon number at which readout
generation, evaluated at $\nu = 1$, equals $G_0$:
$n_\mathrm{h} = \Delta V Q_\mathrm{qp0} G_0/(\eta\hbar\omega^2)$. The product of the two roots is
$-1/(1-r) < 0$, so exactly one root is positive. [`rt_density_ratio`](../api/models.md) returns it
($\nu \ge 1$) in a form that does not lose precision to cancellation for any $s$
([`qp_heating_d2_rothwarf_taylor.py`](../derivations/qp_heating_d2_rothwarf_taylor.py)).

| Regime | $\nu$ |
|---|---|
| weak heating, $s \ll 1$ | $1 + s/(2-r) + s^2/(2-r)^3 + r s^3/(2-r)^5 + \dots$ |
| pure recombination, $r = 0$ | $\left[s + \sqrt{s^2 + 4}\right]/2$ |
| strong heating, $s \gg 1$ | $s/(1-r)$ |
| pure linear loss, $r \to 1$, $s < 1$ | $1/(1 - s)$ |

The last row is a runaway. When generation and loss are both linear in $n_\mathrm{qp}$, the loss
cannot keep up once the readout gain $s$ reaches 1. Any recombination ($r < 1$) caps the runaway
through the $n_\mathrm{qp}^2$ term.

The low-power slope of the quasiparticle loss is the **heating slope**

$$
K_\mathrm{h} = \left.\frac{d(1/Q_\mathrm{qp})}{d\bar n}\right\vert_{\bar n \to 0}
= \frac{1/Q_\mathrm{qp0}}{(2 - r)\,n_\mathrm{h}},
$$

which is what a straight-line fit of $1/Q_\mathrm{i}$ against $\bar n$ at low power measures
([`heating_scale_from_slope`](../api/models.md), [`heating_slope_from_scale`](../api/models.md)).

At high power, on resonance, with quasiparticle loss dominant, $d\ln Q_\mathrm{i}/d\ln P_\mathrm{g}$
tends to $-1/3$ for an under-coupled resonator ($Q_\mathrm{i} \ll Q_\mathrm{c}$) and to $-1$ for an
over-coupled one, for every $r < 1$
([`qp_heating_d2_rothwarf_taylor.py`](../derivations/qp_heating_d2_rothwarf_taylor.py)).

??? note "Derivation: phonon bottleneck and the effective efficiency"
    The full Rothwarf–Taylor model also tracks the density $N_\omega$ of phonons with energy at
    least $2\Delta$:

    $$\begin{aligned}
    \frac{dn}{dt} &= \frac{2N_\omega}{\tau_\mathrm{pb}} - R^* n^2 + G_q - \frac{n}{\tau_\mathrm{t}}, \\
    \frac{dN_\omega}{dt} &= -\frac{N_\omega}{\tau_\mathrm{pb}} + \frac{R^*}{2}n^2
      - \frac{N_\omega - N_\omega^\mathrm{th}}{\tau_\mathrm{esc}} + \Gamma_\mathrm{r} + G_\omega ,
    \end{aligned}$$

    with $\tau_\mathrm{pb}$ the pair-breaking time, $\tau_\mathrm{esc}$ the phonon escape time,
    $\Gamma_\mathrm{r} = \eta_{2\Delta}P_\mathrm{qp}/(2\Delta V)$ the rate of pair-breaking phonons
    produced by the readout ($\eta_{2\Delta}$ is the fraction of $P_\mathrm{qp}$ converted to
    phonons above $2\Delta$), and $G_q$, $G_\omega$ residual sources. Phonons relax in
    nanoseconds, so set $dN_\omega/dt = 0$ and substitute. The result is exactly the
    one-equation model above, with

    $$
    b = \frac{\tau_\mathrm{esc}}{\tau_\mathrm{esc} + \tau_\mathrm{pb}},\quad
    R = R^*(1 - b),\quad \eta = b\,\eta_{2\Delta},\quad
    G_0 = G_q + 2bG_\omega + \frac{2bN_\omega^\mathrm{th}}{\tau_\mathrm{esc}} .
    $$

    Here $b$ is the probability that a $2\Delta$ phonon breaks a pair before it escapes. The
    bottleneck only renormalises $R$; the $n^2$ form of the loss is unchanged. The data determine
    only the product $b\,\eta_{2\Delta}$. Rate convention: $dn/dt\vert_\mathrm{rec} = -Rn^2$, so
    one quasiparticle recombines at rate $Rn$ and a small excess decays at $2Rn$. A
    Chang–Scalapino-style $\tau_r = 1/(2R_\mathrm{CS}n)$ corresponds to $R = 2R_\mathrm{CS}$
    ([`qp_heating_d2_rothwarf_taylor.py`](../derivations/qp_heating_d2_rothwarf_taylor.py)).

### Lifetime and the microscopic meaning of $n_\mathrm{h}$

Linearising the rate equation at zero stored energy gives the small-signal quasiparticle lifetime
$\tau_\mathrm{qp}$: the decay time of a pulse, or the roll-off of the noise, at low readout power.

$$
\frac{1}{\tau_\mathrm{qp}} = 2Rn_\mathrm{qp0} + \frac{1}{\tau_\mathrm{t}} = \frac{(2 - r)\,G_0}{n_\mathrm{qp0}} .
$$

Using $1/Q_\mathrm{qp0} = \alpha S_1 n_\mathrm{qp0}/(2N_0\Delta)$ (next section), $n_\mathrm{qp0}$
drops out of the heating scale:

$$
n_\mathrm{h}\,\hbar\omega = U_\mathrm{h} = \frac{2 N_0 \Delta^2 V}{(2 - r)\,\alpha S_1\,\omega\,\tau_\mathrm{qp}\,\eta} .
$$

So with a measured $\tau_\mathrm{qp}$ and volume, a fitted $n_\mathrm{h}$ gives the efficiency
$\eta = b\,\eta_{2\Delta}$. `PowerSweepFitResult.physical_parameters` returns it as `b_eta_2Delta`.
To get a sense of scale, take an aluminium inductor with $V = 1000\ \mu\mathrm{m}^3$,
$N_0 = 1.7\times10^{10}\ \mathrm{eV^{-1}\,\mu m^{-3}}$, $\alpha = 0.5$, $\tau_\mathrm{qp} = 100\ \mu$s
and $\eta = 0.3$ at 4.5 GHz. Then $n_\mathrm{h} \approx 6\times10^4$ photons, comparable to
ordinary readout photon numbers. This is why heating matters in practice.

The lifetime also changes under readout. At fixed stored energy, linearising about the heated state
gives $\tau(s)/\tau(0) = (2-r)/\sqrt{(s - r)^2 + 4(1 - r)}$. With pure recombination heating
shortens the lifetime, because more quasiparticles recombine faster. With a linear loss channel
($r > 0$), readout generation acts as a gain that partly cancels the loss, and the lifetime
*lengthens* for $0 < s < 2r$, with the maximum at $s = r$
([`qp_heating_d9_lifetime_extension.py`](../derivations/qp_heating_d9_lifetime_extension.py)).

??? note "Interpreting $r$ with Kaplan's recombination constant"
    Kaplan et al. (1976) give the thermal recombination time and density at low temperature. Their
    ratio is $R^* = 2\Delta^2/[N_0\tau_0(k_\mathrm{B}T_\mathrm{c})^3]$, where $\tau_0$ is the
    material's characteristic electron–phonon time and $N_0$ the single-spin density of states. The
    pure-recombination small-signal time is then

    $$
    \tau_\mathrm{rec} = \frac{1}{2Rn_\mathrm{qp0}} = \frac{F\,\alpha S_1\,Q_\mathrm{qp0}\,\tau_0\,(k_\mathrm{B}T_\mathrm{c})^3}{8\Delta^3},
    \qquad F = 1 + \tau_\mathrm{esc}/\tau_\mathrm{pb} .
    $$

    Given a measured low-power $\tau_\mathrm{qp} < \tau_\mathrm{rec}$, the implied linear-loss
    fraction is $r = (\tau_\mathrm{rec} - \tau_\mathrm{qp})/(\tau_\mathrm{rec} - \tau_\mathrm{qp}/2)$.
    It should agree with the fitted $r$, which is weakly constrained by $S_{21}$ alone. A measured
    lifetime much shorter than $\tau_\mathrm{rec}$ implies $r \to 1$
    ([`qp_heating_d2_rothwarf_taylor.py`](../derivations/qp_heating_d2_rothwarf_taylor.py)).

### Direct generation channel

A second readout-generation channel can be switched on with the photon scale $n_\mathrm{d}$
(`n_d`, default `np.inf` = off). It is proportional to the stored energy itself rather than to the
power absorbed by quasiparticles:

$$
(1 - r)\,\nu^2 + (r - s)\,\nu - (1 + s_\mathrm{d}) = 0, \qquad s_\mathrm{d} = \bar n/n_\mathrm{d} .
$$

It describes sub-gap photons breaking pairs through the Dynes tails of the density of states, or
generation proportional to the total absorbed power. de Rooij et al. (2025) report an excess
density that grows as the square root of the absorbed power. With this channel alone and $r = 0$,
$\nu = \sqrt{1 + s_\mathrm{d}}$, the same square-root scaling. At low power both channels add to
one slope, $K_\mathrm{h} = (1/Q_\mathrm{qp0})(1/n_\mathrm{h} + 1/n_\mathrm{d})/(2 - r)$; they
differ only in curvature.

## How quasiparticles change $Q_\mathrm{i}$ and $f_\mathrm{r}$

In the small-signal Mattis–Bardeen limit (thin film, local limit), the loss and the frequency shift
are both proportional to the reduced density $x_\mathrm{qp} = n_\mathrm{qp}/(2N_0\Delta_0)$:

$$
\delta(1/Q) = \alpha S_1\,x_\mathrm{qp}, \qquad \frac{\delta f_\mathrm{r}}{f_\mathrm{r}} = -\frac{\alpha}{2} S_2\,x_\mathrm{qp},
$$

with $\alpha$ the kinetic-inductance fraction and $S_1$, $S_2$ dimensionless response coefficients
(Gao 2008; Zmuidzinas 2012; see [Mattis–Bardeen conductivity](mattis-bardeen.md)). Because
$n_\mathrm{qp} \propto \nu$,

$$
\frac{1}{Q_\mathrm{qp}} = \frac{\nu(\bar n)}{Q_\mathrm{qp0}}, \qquad
\delta x_\mathrm{qp} = \frac{\beta}{2}\,\frac{\nu(\bar n) - 1}{Q_\mathrm{qp0}}, \qquad
\beta = \frac{S_2}{S_1}
$$

([`qp_inverse_q`](../api/models.md), [`qp_detuning`](../api/models.md)). The sign convention is
the one of Swenson et al. (2013): $x = x_\mathrm{g} + \delta x$ with
$x_\mathrm{g} = (f - f_\mathrm{r0})/f_\mathrm{r0}$ the generator detuning, so $\delta x > 0$ means
the resonance moves **down**. The shift is referenced to low power, $\delta x_\mathrm{qp}(0) = 0$.

The ratio $\beta$ (`beta_qp`) is the frequency shift per unit of added loss. When heating broadens
the resonance by a fraction $\epsilon$, the resonance moves by $\beta\epsilon/2$ linewidths. This
ratio decides whether heating alone can make the resonance bistable (below).
[`qp_response_ratio`](../api/models.md) computes $\beta$. Its default `method="boltzmann"` evaluates
the exact Mattis–Bardeen integrals for a dilute Boltzmann-shaped distribution
([`boltzmann_response_coefficients`](../api/models.md)). The closed forms of Gao et al. (2008)
assume $\hbar\omega,\,k_\mathrm{B}T \ll \Delta$ and overestimate $\beta$ when $\hbar\omega/\Delta$
is not small:

| Film | $f$ | $T$ | $\hbar\omega/\Delta_0$ | $\beta$ (exact) | $\beta$ (Gao) |
|---|---|---|---|---|---|
| aluminium, $T_\mathrm{c} = 1.2$ K | 4.5 GHz | 100 mK | 0.10 | 2.20 | 2.31 |
| low-gap film, $T_\mathrm{c} = 0.4$ K | 4.5 GHz | 20 mK | 0.31 | 2.06 | 2.30 |

([`qp_heating_d3_mattis_bardeen.py`](../derivations/qp_heating_d3_mattis_bardeen.py).) By default
`fit_power_sweep` fixes $\beta$ at the exact value for a Boltzmann shape at the bath temperature.

## Kinetic inductance and TLS in the same model

**Kinetic inductance.** The KI nonlinearity is a detuning shift proportional to the stored energy,
$\delta x_\mathrm{KI} = \bar n/n_\mathrm{KI}$. The photon scale $n_\mathrm{KI}$ (`n_KI`) is a
property of the film and geometry. It is related to the per-power Swenson parameter by

$$
a = \frac{Q_\mathrm{t}\,\bar n_\mathrm{peak}}{n_\mathrm{KI}} = \frac{2Q_\mathrm{t}^3 P_\mathrm{g}}{Q_\mathrm{c}\hbar\omega^2 n_\mathrm{KI}}
$$

([`swenson_a_from_ki_scale`](../api/models.md), [`ki_scale_from_swenson_a`](../api/models.md)).
For example, a resonator with $Q_\mathrm{t} = 2.5\times10^4$ that bifurcates ($a \approx 0.77$) at
$\bar n_\mathrm{peak} = 10^6$ has $n_\mathrm{KI} \approx 3\times10^{10}$. With KI alone and a fixed
$Q$, the self-consistent model below reduces exactly to Swenson's cubic, which bifurcates at
$a = 4\sqrt3/9 \approx 0.770$ (see the [S21 model](s21-model.md) and
[`qp_heating_d5_limits.py`](../derivations/qp_heating_d5_limits.py)). In a pure-KI power sweep
$a \propto P_\mathrm{g}$, so $n_\mathrm{KI}$ is constant across powers. A drift of $n_\mathrm{KI}$
signals a frequency shift that is not kinetic inductance, such as heating. The single-power solver
[`solve_nonlinear_detuning`](../api/models.md) uses the same cubic and the same sweep-direction
convention as N. Zobrist's
[mkidcalculator](https://github.com/zobristnicholas/mkidcalculator) (`swenson`) and
[loopfit](https://github.com/zobristnicholas/loopfit) (`detuning`). The self-consistent solver on
this page is separate code.

**Two-level systems.** The TLS loss saturates with photon number,

$$
\frac{1}{Q_\mathrm{TLS}(\bar n)} = \frac{A_\mathrm{eff}}{\sqrt{1 + (\bar n/n_\mathrm{s})^{\beta_\mathrm{TLS}}}} ,
$$

with $A_\mathrm{eff}$ (`tls_A_eff`) the unsaturated loss at the bath temperature, including the
$\tanh(hf/2k_\mathrm{B}T)$ factor, $n_\mathrm{s}$ (`tls_n_sat`) an effective saturation photon
number, and $\beta_\mathrm{TLS}$ (`tls_beta`) the saturation exponent; $\beta_\mathrm{TLS} = 1$ is
the standard tunnelling model. At fixed temperature this is the form of Crowley et al. (2023), and
`PowerResponseModel.from_crowley_tls` builds it from those parameters
($A_\mathrm{eff} = A(T)\tanh$, $n_\mathrm{s} = n_\mathrm{sat}(T)\tanh^{-1/\beta_\mathrm{TLS}}$).
The TLS are treated as instantaneous, and their power-dependent frequency shift is neglected. See
[Two-level systems](tls.md).

## The self-consistent model

The three mechanisms add:

$$\begin{aligned}
\frac{1}{Q_\mathrm{i}(\bar n)} &= \frac{1}{Q_\mathrm{other}} + \frac{1}{Q_\mathrm{TLS}(\bar n)} + \frac{\nu(\bar n)}{Q_\mathrm{qp0}}, \\
\delta x(\bar n) &= \frac{\bar n}{n_\mathrm{KI}} + \frac{\beta}{2}\,\frac{\nu(\bar n) - 1}{Q_\mathrm{qp0}}, \qquad
x = x_\mathrm{g} + \delta x(\bar n) .
\end{aligned}$$

Here $1/Q_\mathrm{other}$ (`inv_Q_other`) is the power-independent remainder of the internal loss.
The stored energy closes the loop:

$$
\bar n = A(\bar n)\cos^2\theta, \qquad \tan\theta = 2\,Q_\mathrm{t}(\bar n)\,x(\bar n), \qquad
A(\bar n) = D\,Q_\mathrm{t}(\bar n)^2,\quad D = \frac{2P_\mathrm{g}}{Q_\mathrm{c}\hbar\omega^2} .
$$

$\theta$ is the phase of the intracavity field relative to the drive. $A(\bar n)$ is the
on-resonance photon number the resonator would hold if its loss were frozen at its value for
$\bar n$. Once the self-consistent $\bar n$ is known at each frequency,
[`s21_self_consistent`](../api/models.md) evaluates the ordinary notch $S_{21}$ with the
self-consistent $x$ and $Q_\mathrm{i}$.

The model is a steady state: at every frequency point both the field and the quasiparticle density
are assumed to have settled (see [Time scales](#time-scales-and-the-quasi-static-assumption)).

`PowerResponseModel` holds the parameters:

| Field | Symbol | Meaning | Typical value |
|---|---|---|---|
| `f_r0` | $f_\mathrm{r0}$ | low-power resonance frequency [Hz] | 4–8 GHz |
| `Q_c` | $Q_\mathrm{c}$ | coupling quality factor | $10^4$–$10^5$ |
| `x_a` | $x_\mathrm{a}$ | asymmetry (enters $S_{21}$ only) | $\lesssim 1/(2Q_\mathrm{c})$ |
| `inv_Q_other` | $1/Q_\mathrm{other}$ | power-independent loss | $10^{-7}$–$10^{-5}$ |
| `tls_A_eff` | $A_\mathrm{eff}$ | unsaturated TLS loss at $T_\mathrm{bath}$ | $10^{-6}$–$10^{-5}$ |
| `tls_n_sat` | $n_\mathrm{s}$ | TLS saturation photon number | 1–$10^4$ |
| `tls_beta` | $\beta_\mathrm{TLS}$ | TLS saturation exponent, in (0, 2] | 1 (STM), often less |
| `inv_Q_qp0` | $1/Q_\mathrm{qp0}$ | low-power quasiparticle loss | $10^{-7}$–$10^{-5}$ |
| `n_h` | $n_\mathrm{h}$ | heating photon scale | $10^3$–$10^8$ |
| `r` | $r$ | linear-loss fraction, in [0, 1) | 0 to 0.999 |
| `beta_qp` | $\beta$ | Mattis–Bardeen $S_2/S_1$ | 2–3 |
| `n_KI` | $n_\mathrm{KI}$ | KI photon scale | $10^8$–$10^{12}$ |
| `n_d` | $n_\mathrm{d}$ | direct-generation photon scale | `np.inf` (off) |

Setting a scale to `np.inf` switches its mechanism off. Every photon scale ($n_\mathrm{s}$,
$n_\mathrm{h}$, $n_\mathrm{KI}$, $n_\mathrm{d}$) enters only through the ratio
$\bar n/\mathrm{scale}$. This has a consequence for what can be measured (see
[Identifiability](#which-parameters-are-identifiable)).

## Multiple roots: folds and bistability

### The response curve

Instead of solving for $\bar n$ at each $x_\mathrm{g}$, the closure can be run backwards: choose
$\bar n$ and compute the detuning that produces it. Let $n_\mathrm{pk}$ be the energy peak, the
solution of $n = A(n)$, and write $\bar n = n_\mathrm{pk}\cos^2\tilde\theta$ with
$\tilde\theta \in (-\pi/2, \pi/2)$. Each $\tilde\theta$ then gives one point of the response curve
explicitly:

$$
x_\mathrm{g}(\tilde\theta) = \frac{\tan\theta}{2Q_\mathrm{t}(\bar n)} - \delta x(\bar n),
\qquad \tan\theta = \mathrm{sgn}(\tilde\theta)\sqrt{A(\bar n)/\bar n - 1} .
$$

Note that $\tan\theta$ uses the power-dependent $Q_\mathrm{t}(\bar n)$, not the low-power value.
Every steady state at every detuning lies on this curve, provided the energy peak is unique. That
holds when $d\ln A/d\ln\bar n < 1$ for all $\bar n$. Heating makes this slope negative, because it
raises the loss. KI does not enter $A$. TLS saturation contributes at most
$\beta_\mathrm{TLS}\,Q_\mathrm{t}/Q_\mathrm{TLS}$, so the condition holds automatically for
`tls_beta` $\le 1$. `PowerResponseModel` checks it at construction
(`tls_max_log_slope() < 1`) and rejects steeper TLS saturation, because TLS-induced multistability
is not supported
([`qp_heating_d4_closure_stability.py`](../derivations/qp_heating_d4_closure_stability.py)).

If $x_\mathrm{g}(\tilde\theta)$ is monotonic, each frequency has one state. If the curve has
turning points (**folds**), a range of frequencies has three states, or rarely more.

### When does the curve fold?

- **KI only.** This is the Swenson case: folds appear when $a > 4\sqrt3/9$.
- **Heating without a frequency pull** ($\beta = 0$, no KI, constant TLS). The curve never folds,
  for any $r \in [0, 1)$. Nonlinear damping alone does not produce bistability
  ([`qp_heating_d5_limits.py`](../derivations/qp_heating_d5_limits.py)).
- **Heating with a pull.** The pull and the broadening are both proportional to $\nu - 1$. Where
  $\nu$ grows linearly with $\bar n$, heating is a Kerr-like pull plus nonlinear damping. Such a
  system folds only if the pull-to-damping ratio exceeds $\sqrt3$ (Yurke & Buks 2006), and for
  heating that ratio is $\beta$. The exact criterion for the Rothwarf–Taylor $\nu(\bar n)$ gives a
  threshold $\beta_\mathrm{c}$ that depends on $r$ and on $q = Q_\mathrm{t0}/Q_\mathrm{qp0}$, the
  quasiparticle share of the low-power total loss
  ([`qp_heating_d6_bistability.py`](../derivations/qp_heating_d6_bistability.py)):

    | $r$ | $q = 1$ | $q = 0.3$ | $q = 0.1$ |
    |---|---|---|---|
    | 0 | 1.732 | 1.732 | 1.732 |
    | 0.5 | 1.666 | 1.732 | 1.732 |
    | 0.9 | 1.217 | 1.440 | 1.732 |
    | 0.99 | 0.660 | 0.721 | 0.857 |
    | 0.999 | 0.361 | 0.373 | 0.404 |

    For $r = 0$ the threshold is exactly $\sqrt3$. Typical films have $\beta \approx 2$–2.3, so
    heating alone *can* fold the resonance even with pure recombination, but only after
    $Q_\mathrm{t}$ has fallen to roughly 0.3–0.4 of its low-power value. Jumps that appear while
    $Q_\mathrm{t}$ is only mildly degraded point to KI adding pull, or to $r$ close to 1.
- **KI and heating together.** KI adds pull without damping, so it lowers the heating needed for a
  fold.

[`has_folds`](../api/models.md) reports whether the curve folds at each power.
[`bifurcation_onset_power`](../api/models.md) bisects in $\ln P_\mathrm{g}$ for the lowest power at
which folds appear; with KI only it reproduces $a = 4\sqrt3/9$.

### Which states are stable

On the curve, pieces where $x_\mathrm{g}$ increases with $\tilde\theta$ are stable and pieces where
it decreases are unstable (the "middle branch"). This rule is exact for KI alone and for heating
alone. With KI and heating together, and quasiparticles slower than the field, the rule is
necessary but not sufficient. The field must also be stable with $\nu$ frozen, which requires the
margin

$$
m = 1 - \beta_\mathrm{TLS}\frac{Q_\mathrm{t}}{Q_\mathrm{TLS}}\frac{u}{1+u} + 4Q_\mathrm{t}^2x^2 + 8Q_\mathrm{t}^2\,x\,\frac{\bar n}{n_\mathrm{KI}} > 0,
\qquad u = (\bar n/n_\mathrm{s})^{\beta_\mathrm{TLS}}
$$

to be positive (the second term is the TLS part of $d\ln A/d\ln\bar n$). Where $m \le 0$ on an
increasing piece, the steady state exists but is unstable, and the system oscillates on a limit
cycle (a relaxation oscillation, cf. the thermal self-oscillation of Segev et al. 2007). This can
happen even where the curve is single-valued. The solver flags such points as `fast_unstable` and
still returns the steady state of the chosen branch. A VNA would report an average over the cycle,
which the model does not describe
([`qp_heating_d4_closure_stability.py`](../derivations/qp_heating_d4_closure_stability.py)).

### Where the sweep jumps

Which state is realised depends on the sweep history:

1. The sweep starts on the stable state of lowest energy at its first frequency, the state reached
   by switching the drive on.
2. It follows that piece of the curve until the piece ends at a fold.
3. At the fold the state relaxes. The flow direction alternates between consecutive roots and
   points upward below the lowest one. So $\bar n$ grows if an even number of other roots lie below
   the fold's $\bar n$, and falls if the number is odd. The state lands on the **first** stable,
   not fast-unstable, root in that direction.

Jumps therefore sit exactly at folds, independent of the frequency grid, and up- and down-sweeps
differ inside the bistable window (choose with `forward_sweep`). The "first root in the direction
of flow" rule differs from the "closest state" rule of Thomas et al. (2020), which can pick the
wrong branch when five or more roots exist. The heating and KI model has at most three roots in
practice, so the landing root is unique
([`qp_heating_d4_closure_stability.py`](../derivations/qp_heating_d4_closure_stability.py)).

## How the solver works

[`solve_self_consistent`](../api/models.md) solves all powers of a sweep in one batched call:

1. **Peak.** It solves $\ln A(n) = \ln n$ for $n_\mathrm{pk}$ at each power, a unique root (see
   above).
2. **Curve.** It samples $x_\mathrm{g}(\tilde\theta)$ on a grid of `n_grid` points (default 2049).
   The grid is redistributed so that no cell spans a large change of $\nu$ or $1/Q_\mathrm{t}$. The
   quantity $A(\bar n) - \bar n$ is formed from exact difference identities, so there is no
   cancellation near the peak.
3. **Folds.** It locates the extrema of $x_\mathrm{g}(\tilde\theta)$ and refines them. Cells where
   the slope nearly vanishes are searched for fold pairs hidden inside one cell. Between folds the
   curve splits into monotone pieces that alternate in direction.
4. **Continuation.** It applies the branch-selection rules above to find the active piece at every
   frequency and the jump positions (`jump_x_g`).
5. **Roots.** Each data point is bracketed on its piece and solved by Illinois regula falsi
   (Dowell & Jarratt 1971) to machine precision. The result is therefore a smooth function of the
   model parameters, so finite-difference Jacobians in a fit are free of solver noise. `n_grid`
   sets only the fold-detection resolution, not the accuracy of the roots.

The returned `SelfConsistentSolution` holds $\bar n$, $\nu$, the loss components, $Q_\mathrm{i}$,
$Q_\mathrm{t}$, $x$, $\delta x$, the fast margin $m$ and `fast_unstable`, the number of roots at
each point (`n_roots`), and the fold and jump positions. [`enumerate_roots`](../api/models.md)
returns *all* steady states at each drive point instead, sorted by $\bar n$ and flagged
`slow_stable`, `fast_unstable` and `stable`.

## Time scales and the quasi-static assumption

| Process | Time scale |
|---|---|
| phonon pair breaking and escape | ns |
| field energy ring-down $Q_\mathrm{t}/\omega$ | ~1 µs ($Q_\mathrm{t} = 2.5\times10^4$, 4.5 GHz) |
| quasiparticle relaxation $\tau_\mathrm{qp}$ | ~10 µs to 10 ms |
| VNA dwell per point, about $N_\mathrm{avg}/\mathrm{IFBW}$ | ~1 ms at 1 kHz IFBW |

The field always follows the drive. The quasiparticles are in steady state only if the dwell per
point is much longer than $\tau_\mathrm{qp}$. Otherwise the sweep lags, and the steady-state model
does not apply. A direct test is to change the IF bandwidth or the averaging and check that the fit
does not change.

Near a fold, relaxation slows down: the surviving state relaxes at a rate proportional to the
square root of the distance to the fold. A sweep at finite speed therefore overshoots the fold. The
delay grows as $(\tau v)^{2/3}$, where $v$ is the sweep rate and $\tau$ the relaxation time.
Fluctuations of the quasiparticle number do the opposite: they trigger the jump slightly *before*
the fold. The observed jump position is the net of the two, so hysteresis widths can depend on the
dwell time when $\tau_\mathrm{qp}$ is long
([`qp_heating_d8_timescales.py`](../derivations/qp_heating_d8_timescales.py)). The fit's
`taper` and `loss="soft_l1"` options reduce the influence of points next to jumps.

## The joint power-sweep fit

[`fit_power_sweep`](../api/fitting.md) fits all powers of one resonator at one bath temperature
simultaneously, directly to complex $S_{21}$:

$$
S_{21,p}(f) = B_p(f)\,R_p(f), \qquad B_p(f) = (c_{0,p} + c_{1,p}\hat x)\,e^{i\varphi_1 x_\mathrm{m}} .
$$

$R_p$ is the self-consistent response at device power $P_{\mathrm{g},p}$, which is the VNA power
minus `input_attenuation_dB`. $B_p$ is a per-power complex baseline: $x_\mathrm{m}$ is the
fractional frequency offset from the band centre, $\hat x$ is $x_\mathrm{m}$ scaled to $[-1, 1]$,
and $\varphi_1$ is a cable-delay phase slope shared by all powers. The baseline coefficients
$c_{0,p}$, $c_{1,p}$ enter linearly. They are eliminated in closed form by variable projection
(Golub & Pereyra 1973, 2003), so the optimiser sees only the physics parameters. Each power is
weighted by its noise $\sigma_p$, estimated from second differences of the data.

`ModelSpec` picks the mechanisms: `ki`, `heating`, `tls` (default on), `direct`, and the switches
`fit_r`, `fit_beta` and `fit_tls_beta`, which free $r$, $\beta$ and $\beta_\mathrm{TLS}$. The fit
parameters are chosen so that each quantity well pinned by low-power data is a single parameter,
and the weakly identified directions are separate parameters:

| Parameter | Meaning | Default |
|---|---|---|
| `df_r0_ppm` | $f_\mathrm{r0} = f_\mathrm{ref}\,(1 + 10^{-6}\,v)$ for value $v$ | free |
| `log10_Qc` | $\log_{10} Q_\mathrm{c}$ | free |
| `asym` | $2Q_\mathrm{c}x_\mathrm{a}$ | free |
| `log10_Qfloor` | $1/Q_\mathrm{floor} = 1/Q_\mathrm{other} + 1/Q_\mathrm{qp0}$, the low-power non-TLS loss | free |
| `phi1` | cable-delay slope $\varphi_1$ | fixed for `baseline="linear"` |
| `f_qp` | quasiparticle share of the floor, $Q_\mathrm{floor}/Q_\mathrm{qp0} \in [10^{-4}, 1]$ | free |
| `log10_Kh` | heating slope $K_\mathrm{h}$ [per photon] | free |
| `log10_one_minus_r` | $r = 1 - 10^v$, $v \in [-8, 0]$ | fixed at $r = 0$ unless `fit_r` |
| `beta_qp` | $\beta = S_2/S_1$ | exact Boltzmann value at $T_\mathrm{bath}$ unless `fit_beta` |
| `f_direct` | share of $K_\mathrm{h}$ carried by the direct channel | free with `heating` and `direct` |
| `log10_nKI` | $\log_{10} n_\mathrm{KI}$ | free |
| `log10_Atls`, `log10_nsat` | $\log_{10} A_\mathrm{eff}$, $\log_{10} n_\mathrm{s}$ | free |
| `tls_beta` | $\beta_\mathrm{TLS}$ | 1 unless `fit_tls_beta` |

The physical parameters follow as $1/Q_\mathrm{qp0} = f_\mathrm{qp}/Q_\mathrm{floor}$,
$1/Q_\mathrm{other} = (1 - f_\mathrm{qp})/Q_\mathrm{floor}$ and
$n_\mathrm{h} = (1/Q_\mathrm{qp0})/[(2 - r)K_\mathrm{h}]$. A heating spec needs `T_c` or `Delta0`
so that the default $\beta$ can be computed; alternatively, pass `beta_qp` directly.

**Starting values.** [`initial_guess`](../api/fitting.md) works in four steps:

1. It fits each power separately with the Swenson model ([`fit_s21`](../api/fitting.md) with
   `nonlinear=True`) and takes $f_\mathrm{ref}$, $Q_\mathrm{c}$ and the asymmetry from the lowest
   third of the powers.
2. It fits $1/Q_\mathrm{i}(\bar n_p) = L_0 + A_\mathrm{eff}/\sqrt{1 + (\bar n/n_\mathrm{s})^{\beta_\mathrm{TLS}}} + K_\mathrm{h}\bar n$
   across powers.
3. It derives the KI scale from the per-power Swenson $a$. That $a$ measures the total pull per
   photon, $1/n_\mathrm{KI} + \beta K_\mathrm{h}/2$, so the heating part is subtracted.
4. It flags powers whose data contain a jump. The fit then does those powers last (`homotopy`).

The `taper` option down-weights points within three frequency steps of a model jump, which keeps
the residual continuous in the parameters.

**Uncertainties.** Standard errors come from the covariance of the projected Jacobian, scaled by a
reduced $\chi^2$ that counts the eliminated baseline coefficients.
`PowerSweepFitResult.unconstrained_parameters()` lists free parameters whose linearised errors are
meaningless, for example log parameters uncertain by more than a decade. `param_summary()` reports
the parameters and derived quantities with their errors.

### Model ladder

[`fit_power_sweep_ladder`](../api/fitting.md) fits a nested sequence of specs and ranks them by the
Bayesian information criterion, BIC (Schwarz 1978):

```text
tls → {tls+ki, tls+heating} → tls+ki+heating → tls+ki+heating+r → tls+ki+heating+r+beta
```

Each rung is seeded from its parents and from the automatic initial guess, and the lowest-$\chi^2$
attempt is kept. Optional rungs add the direct channel (`direct=True`) or drop TLS
(`include_no_tls=True`). The selected rung (`LadderResult.best`) is the converged fit with the
lowest BIC. For the nested one-parameter extensions the table also gives a p-value. The `+r` and
heating-plus-direct rungs use the mixture $\tfrac12\chi^2_0 + \tfrac12\chi^2_1$, because $r = 0$
and $f_\mathrm{direct} \in \{0, 1\}$ lie on the boundary of the allowed range. The `+beta` rung
uses $\chi^2_1$. The `+r` rung tries starting values $r = 0$, 0.68 and 0.99 (`r_starts`).

### Profile likelihood

[`profile_parameter`](../api/fitting.md) pins one parameter at a list of values and refits the
others at each value. It walks outward from the best fit, warm-starting each refit from its
neighbour. $\Delta\chi^2 = 1$, after dividing by the best fit's reduced $\chi^2$, marks the
$1\sigma$ interval. Use it for the weak directions `f_qp` and `log10_one_minus_r`; it can profile
$r$ even on a spec that fixes $r = 0$. If a profile point ends up below the best fit, the result is
flagged `below_best`, and `new_best` holds the improved free fit.

[`fit_s21_self_consistent`](../api/fitting.md) runs the same machinery on a single sweep. Its
default spec is KI only, the self-consistent equivalent of a Swenson fit.

## Which parameters are identifiable

### The attenuation degeneracy

The steady-state equations are exactly invariant under

$$
P_\mathrm{g} \to cP_\mathrm{g},\qquad n_\mathrm{h},\,n_\mathrm{KI},\,n_\mathrm{s},\,n_\mathrm{d} \to c\,(\cdot),
$$

with $\nu$, $x$, $Q_\mathrm{t}$, and hence $S_{21}$, unchanged
([`qp_heating_d7_identifiability.py`](../derivations/qp_heating_d7_identifiability.py)). $S_{21}$
alone therefore cannot distinguish an error in the line attenuation from a change of all the energy
scales, and the asymmetric-coupling factor of the stored energy is absorbed the same way. A fitted
photon scale has meaning only together with the attenuation it was computed at.
`PowerSweepFitResult.energy_scales()` returns the scales along with `assumed_attenuation_dB`.
`rescaled_to_attenuation(new_dB)` and [`rescale_for_attenuation`](../api/models.md) convert them:
photon numbers, energies and powers scale as $10^{(A_\mathrm{assumed} - A_\mathrm{new})/10}$, and
$K_\mathrm{h}$ scales inversely. The quality factors, $r$, $\beta$ and $f_\mathrm{qp}$ are
unaffected. Only an independent absolute energy reference breaks the degeneracy, for example a
calibrated line or a microscopic prediction of $n_\mathrm{h}$.

### What each order of the power series measures

Expanding the heating loss in powers of $\bar n$:

$$
\delta(1/Q_\mathrm{i}) = C_1\bar n + C_2\bar n^2 + C_3\bar n^3 + \dots,\qquad
C_1 = \frac{1}{(2-r)\,n_\mathrm{h} Q_\mathrm{qp0}},\quad
C_2 = \frac{1}{(2-r)^3\,n_\mathrm{h}^2 Q_\mathrm{qp0}},\quad
C_3 = \frac{r}{(2-r)^5\,n_\mathrm{h}^3 Q_\mathrm{qp0}},
$$

so that $C_2/C_1^2 = Q_\mathrm{qp0}/(2 - r)$ and $C_1C_3/C_2^2 = r$. Each order of the expansion
measures a different combination:

- **First order** measures only $C_1 = K_\mathrm{h}$, which is why `log10_Kh` is a fit parameter.
  $r$, $n_\mathrm{h}$ and $Q_\mathrm{qp0}$ are degenerate at this order.
- **Second order** determines $Q_\mathrm{qp0}$, and with it the split `f_qp` of the low-power floor
  between quasiparticles and other loss.
- **Third order** is the first to contain $r$.
- **Frequency.** $\delta x = \bar n/n_\mathrm{KI} + (\beta/2)\,\delta(1/Q_\mathrm{qp})$. At first
  order only $1/n_\mathrm{KI} + \beta K_\mathrm{h}/2$ is measured. KI is exactly linear in
  $\bar n$ and heating is not, so the curvature separates them: $\beta = 2X_2/C_2$, with $X_2$ the
  second-order coefficient of $\delta x$.
- **TLS** saturation lowers the loss without shifting the frequency, which separates it from
  heating.

A Fisher-matrix analysis
([`qp_heating_d7_identifiability.py`](../derivations/qp_heating_d7_identifiability.py)) finds the
weakest direction in the combination $(Q_\mathrm{other}, Q_\mathrm{qp0}, n_\mathrm{h}, r)$, and the
next weakest in $(\beta, n_\mathrm{KI})$. Compare a sweep that reaches strong heating,
$s = \bar n/n_\mathrm{h} \sim 30$, with one confined to $s \le 0.3$: the information along the
weakest direction rises by more than two orders of magnitude. In practice:

- Treat `f_qp` and $r$ as weakly identified unless the data reach $s \gtrsim 1$, and quote
  profile-likelihood intervals for them.
- Keep $\beta$ fixed at its Mattis–Bardeen value unless the high-power data show clear curvature.
- Report the efficiency as $b\,\eta_{2\Delta}$, and quote energy scales together with their
  assumed attenuation.
- Fits at several bath temperatures give a consistency check, because Mattis–Bardeen predicts how
  $Q_\mathrm{qp0}$ and $\beta$ vary with temperature.

## Limitations

- **Fixed distribution shape.** The driven distribution is non-thermal, so its $S_1$, $S_2$ and
  pair-breaking efficiency may differ from the Boltzmann values. The efficiency also depends weakly
  on power (Goldie & Withington 2013).
- **One lumped volume.** The current density is not uniform, and out-diffusion makes the active
  volume $V$ ill-defined.
- **No substrate heating.** The phonon bath temperature is held fixed. A rise of the phonon
  temperature with power could mimic quasiparticle heating with a different power dependence.
- **Simplified TLS.** The TLS frequency shift and the TLS response time are neglected.
- **Steady state only.** The model does not apply when the dwell per point is not much longer than
  $\tau_\mathrm{qp}$, and relaxation oscillations are flagged but not modelled.

??? note "Relation to published heating models"
    de Visser et al. (2010) described readout heating with an effective quasiparticle temperature
    and found hysteretic switching between hot and cold states.

    At $r = 0$ and without KI, multiplying the closure by a common factor gives exactly the
    detuning-dependent quartic of Sun et al. (2026b, Eq. 8). On resonance it gives Thomas et al.
    (2020, Eq. 73). Their scaling power corresponds to
    $P_\mathrm{c} = Q_\mathrm{qp0}\,\omega\,U_\mathrm{h}/(2Q_\mathrm{c}^2)$, which
    `energy_scales()` returns as `P_c_W`. Sun et al. define the efficiency per $\Delta$ rather than
    per $2\Delta$, so $\eta_\mathrm{Sun} = \eta_{2\Delta}/2$. Those models keep $f_\mathrm{r}$
    fixed or work only on resonance, and their quartic has a single positive root. The frequency
    pull is what produces heating bistability here
    ([`qp_heating_d5_limits.py`](../derivations/qp_heating_d5_limits.py)).

    The derivation scripts check several equations of Thomas et al. (2020); as printed, they differ
    from what the model implies
    ([`qp_heating_d2_rothwarf_taylor.py`](../derivations/qp_heating_d2_rothwarf_taylor.py),
    [`qp_heating_d4_closure_stability.py`](../derivations/qp_heating_d4_closure_stability.py)):

    - Eq. (66) needs $1 + (2Q_\mathrm{t}x)^2$ in place of $1 + (2Q_\mathrm{c}x)^2$ to agree with
      Eq. (17); the two coincide at $x = 0$.
    - Eqs. (75), (78) and (79) should carry $4\epsilon_r$, not $2\epsilon_r$. Eq. (68) as printed
      is consistent with 4.
    - Eq. (77) has $\eta$ where $\epsilon_r$ belongs.
    - Eq. (80) does not follow from Eq. (79): the slope in $\log P$ is $-1/3$, and a
      $\log_{10}(n_* Q_\mathrm{c})$ term is missing.
    - Eq. (87) should read $h'(x_0) = (n/d)\,[1 - (1 + q^{-1} + x_0^{n/d})\,x_0/\rho_r]$, with
      $\rho_r$ in place of $2\rho_r$.
    - The stability criterion $\vert h'\vert < 1$ of Eq. (88) is the convergence condition of
      fixed-point iteration. The dynamical criterion is $h' < 1$, so states with $h' < -1$ are
      stable.
    - In Eq. (92) the exponent is $-n/(n+d)$, not $-d/(n+d)$.

    These may be typesetting slips: Thomas et al.'s numerical results use the correct Eqs. (68) and
    (73).

## In the code

- [`PowerResponseModel`](../api/models.md) (`mkidtools.models.self_consistent`): loss and
  detuning mechanisms as functions of $\bar n$; `from_crowley_tls` builds the TLS term.
- [`solve_self_consistent`](../api/models.md) and [`s21_self_consistent`](../api/models.md):
  self-consistent state and $S_{21}$ along a frequency sweep, with branch continuation.
- [`enumerate_roots`](../api/models.md), [`has_folds`](../api/models.md),
  [`bifurcation_onset_power`](../api/models.md): all steady states with stability flags, fold
  detection, onset power of bistability.
- [`rt_density_ratio`](../api/models.md), [`rt_density_ratio_derivative`](../api/models.md)
  (`mkidtools.models.quasiparticle`): Rothwarf–Taylor $\nu(\bar n)$ and $d\nu/d\bar n$.
- [`qp_inverse_q`](../api/models.md), [`qp_detuning`](../api/models.md): quasiparticle loss and
  pull.
- [`heating_scale_from_slope`](../api/models.md), [`heating_slope_from_scale`](../api/models.md):
  convert between $K_\mathrm{h}$ and $n_\mathrm{h}$.
- [`qp_response_ratio`](../api/models.md), [`boltzmann_response_coefficients`](../api/models.md),
  [`gao_response_coefficients`](../api/models.md) (`mkidtools.models.mb_response`): $\beta$, $S_1$,
  $S_2$.
- [`stored_energy`](../api/models.md), [`peak_photon_number`](../api/models.md),
  [`dissipated_power`](../api/models.md) (`mkidtools.models.energy`): energy, photon number,
  absorbed power.
- [`swenson_a_from_ki_scale`](../api/models.md), [`ki_scale_from_swenson_a`](../api/models.md):
  convert between Swenson $a$ and $n_\mathrm{KI}$.
- [`rescale_for_attenuation`](../api/models.md): convert energy scales to another attenuation.
- [`solve_nonlinear_detuning`](../api/models.md), [`A_SAT`](../api/models.md)
  (`mkidtools.models.nonlinearity`):
  single-power Swenson cubic.
- [`ModelSpec`](../api/fitting.md), [`fit_power_sweep`](../api/fitting.md),
  [`PowerSweepFitResult`](../api/fitting.md) (`mkidtools.fitting.power_sweep_fit`): joint
  power-sweep fit; the result has `energy_scales`, `physical_parameters` and
  `rescaled_to_attenuation`.
- [`fit_power_sweep_ladder`](../api/fitting.md), [`LadderResult`](../api/fitting.md): nested model
  ladder ranked by BIC.
- [`profile_parameter`](../api/fitting.md), [`ProfileResult`](../api/fitting.md): $\chi^2$
  profiles for weakly identified parameters.
- [`initial_guess`](../api/fitting.md), [`PowerSweepInit`](../api/fitting.md): automatic starting
  values.
- [`fit_s21_self_consistent`](../api/fitting.md): self-consistent fit of a single sweep.

## References

- [Rothwarf & Taylor (1967)](../references.md#rothwarf1967): A. Rothwarf and B. N. Taylor,
  Measurement of recombination lifetimes in superconductors, Phys. Rev. Lett. 19, 27.
- [Kaplan et al. (1976)](../references.md#kaplan1976): S. B. Kaplan et al., Quasiparticle and
  phonon lifetimes in superconductors, Phys. Rev. B 14, 4854.
- [Chang & Scalapino (1977)](../references.md#chang1977): J.-J. Chang and D. J. Scalapino,
  Kinetic-equation approach to nonequilibrium superconductivity, Phys. Rev. B 15, 2651.
- [Mattis & Bardeen (1958)](../references.md#mattis1958): D. C. Mattis and J. Bardeen, Theory of
  the anomalous skin effect in normal and superconducting metals, Phys. Rev. 111, 412.
- [Gao et al. (2008)](../references.md#gao2008jltp): J. Gao et al., Equivalence of the effects on
  the complex conductivity of superconductor due to temperature change and external pair breaking,
  J. Low Temp. Phys. 151, 557.
- [Gao (2008)](../references.md#gao2008thesis): J. Gao, The Physics of Superconducting Microwave
  Resonators, PhD thesis, California Institute of Technology.
- [Zmuidzinas (2012)](../references.md#zmuidzinas2012): J. Zmuidzinas, Superconducting
  microresonators: physics and applications, Annu. Rev. Condens. Matter Phys. 3, 169.
- [Swenson et al. (2013)](../references.md#swenson2013): L. J. Swenson et al., Operation of a
  titanium nitride superconducting microresonator detector in the nonlinear regime, J. Appl. Phys.
  113, 104501.
- [Crowley et al. (2023)](../references.md#crowley2023): K. D. Crowley et al., Disentangling losses
  in tantalum superconducting circuits, Phys. Rev. X 13, 041005.
- [de Visser et al. (2010)](../references.md#devisser2010): P. J. de Visser, S. Withington and
  D. J. Goldie, Readout-power heating and hysteretic switching between thermal quasiparticle states
  in kinetic inductance detectors, J. Appl. Phys. 108, 114504.
- [Goldie & Withington (2013)](../references.md#goldie2013): D. J. Goldie and S. Withington,
  Non-equilibrium superconductivity in quantum-sensing superconducting resonators, Supercond. Sci.
  Technol. 26, 015004.
- [Guruswamy et al. (2015)](../references.md#guruswamy2015): T. Guruswamy, D. J. Goldie and
  S. Withington, Nonequilibrium superconducting thin films with sub-gap and pair-breaking photon
  illumination, Supercond. Sci. Technol. 28, 054002.
- [Thomas et al. (2020)](../references.md#thomas2020): C. N. Thomas et al., Nonlinear effects in
  superconducting thin film microwave resonators, New J. Phys. 22, 073028.
- [de Rooij et al. (2025)](../references.md#derooij2025): S. A. H. de Rooij et al., Volume
  dependence of microwave-induced excess quasiparticles in superconducting resonators, Phys. Rev.
  Applied 24, 024007.
- [Sun et al. (2026a)](../references.md#sun2026a): Z. Sun, S. Withington and S. Zhao,
  Quasiparticle quality factors in superconducting resonators: effects of bath temperature and
  readout power, arXiv:2605.08591.
- [Sun et al. (2026b)](../references.md#sun2026b): Z. Sun et al., Oval-shaped resonance distortion
  as a signature of quasiparticle heating effect in a niobium superconducting resonator,
  arXiv:2607.17791.
- [Yurke & Buks (2006)](../references.md#yurke2006): B. Yurke and E. Buks, Performance of
  cavity-parametric amplifiers, employing Kerr nonlinearites, in the presence of two-photon loss,
  J. Lightwave Technol. 24, 5054.
- [Segev et al. (2007)](../references.md#segev2007): E. Segev, B. Abdo, O. Shtempluck and E. Buks,
  Thermal instability and self-sustained modulation in superconducting NbN stripline resonators,
  J. Phys.: Condens. Matter 19, 096206.
- [Khalil et al. (2012)](../references.md#khalil2012): M. S. Khalil et al., An analysis method for
  asymmetric resonator transmission applied to superconducting devices, J. Appl. Phys. 111, 054510.
- [Dowell & Jarratt (1971)](../references.md#dowell1971): M. Dowell and P. Jarratt, A modified
  regula falsi method for computing the root of an equation, BIT 11, 168.
- [Golub & Pereyra (1973)](../references.md#golub1973): G. H. Golub and V. Pereyra, The
  differentiation of pseudo-inverses and nonlinear least squares problems whose variables separate,
  SIAM J. Numer. Anal. 10, 413.
- [Golub & Pereyra (2003)](../references.md#golub2003): G. Golub and V. Pereyra, Separable
  nonlinear least squares: the variable projection method and its applications, Inverse Probl. 19,
  R1.
- [Schwarz (1978)](../references.md#schwarz1978): G. Schwarz, Estimating the dimension of a model,
  Ann. Stat. 6, 461.
- [mkidcalculator](../references.md#mkidcalculator): N. Zobrist, mkidcalculator,
  <https://github.com/zobristnicholas/mkidcalculator> (GPL-3.0), `swenson` in
  `mkidcalculator/models/nonlinearity.py`.
- [loopfit](../references.md#loopfit): N. Zobrist, loopfit,
  <https://github.com/zobristnicholas/loopfit> (MIT), `detuning` in `src/loopfit/ceres_fit.hpp`.
