# IQ inversion: from an IQ sample to the resonator state

A photon absorbed in an MKID changes two things at once: the internal loss $1/Q_\mathrm{i}$ and
the resonance frequency $f_\mathrm{r}$. The readout records one complex number per sample at a
fixed tone. This page explains how mkidtools turns each calibrated IQ sample into the
instantaneous $1/Q_\mathrm{i}$, detuning $y$ and stored energy exactly, how it removes the
kinetic-inductance nonlinearity, and how it corrects for the ring-down time of the resonator.
Read it before using the set-(b) pulse coordinates (`Y`, `X`, `dn`, `Xqp`) of
[tutorial 5](../tutorials/05_analog_pulses_energy_resolution.ipynb).

The inversion is the $\Theta_2/D_2$ transform of Zobrist et al. (2021), written in complex
form. The stored-energy coordinate, the kinetic-inductance subtraction and the ring-down
(dynamic) correction are added on top of it.

## Why invert instead of linearizing

In pulse readout a single tone at $f_\mathrm{tone}$, close to $f_\mathrm{r}$, drives the
resonator continuously. The transmitted signal is digitized as $I + iQ$ at a sample rate
$f_\mathrm{s}$ of about 1 MHz. An absorbed photon breaks Cooper pairs. The extra quasiparticles
raise the loss ($1/Q_\mathrm{i}$ up) and the kinetic inductance ($f_\mathrm{r}$ down), and both
move the IQ point (see the [MKID primer](mkid-primer.md)).

The *geometric* phase and dissipation (the angle and radius of the IQ point about the centre of
the resonance loop) and the *linearized* ones (the displacement projected onto the two
small-signal response directions) measure how far the IQ point has moved. They are proportional
to $\delta f_\mathrm{r}$ and $\delta(1/Q_\mathrm{i})$ only for small displacements. A bright pulse
moves the IQ point a large fraction of the way around the loop, and these coordinates then
compress, saturate and mix frequency into loss
([comparison below](#comparison-with-other-coordinates)). mkidcalculator's
*analytic* phase and dissipation, coordinate set (a) below, are not of this kind: they are the
exact inversion described on this page, multiplied by constants.

At a fixed tone with fixed coupling, however, the [S21 model](s21-model.md) maps two real
numbers, $1/Q_\mathrm{i}$ and $f_\mathrm{r}$, one-to-one onto one complex number, so it can be
inverted exactly at every sample. The inverted coordinates are linear in
$\delta(1/Q_\mathrm{i})$ and $\delta y$ at any pulse size. They are absolute: they do not depend
on where the tone sits, so they can be compared across bias points and with sweep fits. And
they come with the stored energy, which is what is needed to remove the kinetic-inductance
nonlinearity. For small signals all these coordinate systems agree to first order, with the
same signal-to-noise ratio, because the map is conformal. The gain is in linearity and
physical meaning, not in small-signal resolution.

## Step 1: remove the readout chain

The raw mixer output $z_\mathrm{meas}$ is converted to the resonator's own transmission with
the readout-chain parameters of the paired frequency sweep, fitted at the same readout power
([`fit_s21`](../api/fitting.md); see the [S21 model](s21-model.md)):

$$
S_{21} = \frac{\mathrm{mixer}^{-1}(z_\mathrm{meas})}{g(f_\mathrm{tone})}.
$$

- **Mixer.** An IQ mixer with amplitude imbalance $\alpha$, phase imbalance $\beta$ and offsets
  $\gamma + i\delta$ outputs $I_\mathrm{m} = I + \gamma$ and
  $Q_\mathrm{m} = \alpha(I\sin\beta + Q\cos\beta) + \delta$. The inverse is
  $I = I_\mathrm{m} - \gamma$, $Q = [(Q_\mathrm{m} - \delta)/\alpha - I\sin\beta]/\cos\beta$.
  The defaults $\alpha = 1$, $\beta = \gamma = \delta = 0$ are the identity (a VNA).
- **Baseline.** $g(f) = (g_0 + g_1 x_\mathrm{m} + g_2 x_\mathrm{m}^2)\,
  e^{i(\phi_0 + \phi_1 x_\mathrm{m})}$ with $x_\mathrm{m} = (f - f_\mathrm{m})/f_\mathrm{m}$ is the
  gain and phase of cables and amplifiers. Its linear phase is the cable delay
  $\tau = -\phi_1/(2\pi f_\mathrm{m})$ (tens of ns). At a fixed tone $g(f_\mathrm{tone})$ is one
  complex constant.

This is mkidcalculator's record calibration (`S21.calibrate` with `center=False`), implemented
by [`calibrate_iq`](../api/models.md) and [`LoopParams.calibrate`](../api/pulses.md). After it
$S_{21} \to 1$ far from resonance. The quantity that gets inverted is

$$
\zeta \equiv 1 - \frac{S_{21}}{g}
$$

([`zeta_from_s21`](../api/models.md); `g = 1` for calibrated data). It vanishes far from
resonance and, as shown below, is proportional to the field inside the resonator.

!!! note "Loop orientation"
    The equations assume the time convention in which the steady-state loop has the form of the
    S21 model (with $+2iy$). If a record must be complex-conjugated to match the fitted loop,
    conjugate it before inverting. This matters most for the dynamic inversion, whose ring-down
    term changes sign with the time convention.

## Step 2: the resonator at a fixed tone

The package S21 (Khalil et al. 2012; `resonance_from_detuning` in `mkidtools.models.s21`)
rearranges into a compact form:

$$
S_{21} = \frac{Q_\mathrm{c} + 2iQ_\mathrm{i}Q_\mathrm{c}(y + x_\mathrm{a})}
{Q_\mathrm{i} + Q_\mathrm{c} + 2iQ_\mathrm{i}Q_\mathrm{c}\,y}
= 1 - \frac{1/\hat Q_\mathrm{c}}{w},\qquad
w \equiv \frac{1}{Q_\mathrm{r}} + 2iy,\qquad
\frac{1}{\hat Q_\mathrm{c}} = \frac{1 - i\,\mathrm{asym}}{Q_\mathrm{c}}.
$$

| Symbol | Code name | Meaning | Typical value |
|---|---|---|---|
| $f_\mathrm{r}$ | `f_r` | instantaneous resonance frequency | 4–8 GHz |
| $y$ | `y` (`x_n` in `models.s21`) | detuning $(f_\mathrm{tone} - f_\mathrm{r})/f_\mathrm{r}$; grows when $f_\mathrm{r}$ drops | a few $\times 10^{-5}$ |
| $Q_\mathrm{i}$ | `Q_i`; `inv_Qi` $= 1/Q_\mathrm{i}$ | internal quality factor (losses inside the resonator) | $10^5$ |
| $Q_\mathrm{c}$ | `Q_c` | coupling quality factor, exactly $1/\mathrm{Re}(1/\hat Q_\mathrm{c})$ | $2\times10^4$–$10^5$ |
| $Q_\mathrm{r}$ | `Q_r` | loaded quality factor, $1/Q_\mathrm{r} = 1/Q_\mathrm{i} + 1/Q_\mathrm{c}$ | $10^4$–$5\times10^4$ |
| $x_\mathrm{a}$ | `x_a` | asymmetry from impedance mismatch | $\sim 10^{-6}$ |
| asym | `asym` | $2Q_\mathrm{c}x_\mathrm{a}$, dimensionless asymmetry | 0.01–0.3 |
| $1/\hat Q_\mathrm{c}$ | `iqc` | complex coupling rate | |
| $w$ | | complex state: total loss (real part), detuning (imaginary part) | $\sim 1/Q_\mathrm{r}$ |
| $u$ | | $2Q_\mathrm{r}y$, the detuning in half-linewidths | $-1$ to $1$ |

$w$ is the complex decay rate of the resonator field in units of $\omega/2$. As $y$ varies at
fixed $Q_\mathrm{r}$, $\zeta = (1/\hat Q_\mathrm{c})/w$ traces a circle through the origin with
centre $c = Q_\mathrm{r}/(2\hat Q_\mathrm{c})$. The asymmetry only rotates this circle about
the origin by $-\arctan(\mathrm{asym})$ and enlarges it by $\sqrt{1 + \mathrm{asym}^2}$.

## Step 3: the exact inversion

$S_{21}/g = 1 - (1/\hat Q_\mathrm{c})/w$ is a Möbius (fractional linear) map of $w$. Its inverse
is again a Möbius map, with no small-signal expansion:

$$
w = \frac{1}{\hat Q_\mathrm{c}\,\zeta},\qquad
\frac{1}{Q_\mathrm{i}} = \mathrm{Re}\,w - \frac{1}{Q_\mathrm{c}},\qquad
y = \tfrac12\,\mathrm{Im}\,w,\qquad
f_\mathrm{r} = \frac{f_\mathrm{tone}}{1 + y}.
$$

[`invert_s21_state`](../api/models.md) returns $(1/Q_\mathrm{i}, y)$ for every sample, and
[`s21_from_state`](../api/models.md) is the forward map. The forward map forms the numerator of
$g\,(w - 1/\hat Q_\mathrm{c})/w$ directly, so it stays accurate where $|S_{21}|$ is small (an
over-coupled resonator on resonance). The inversion holds for whatever
$(Q_\mathrm{i}, f_\mathrm{r})$ the resonator has at that instant, so power-dependent resonators
are covered. Noise can make $1/Q_\mathrm{i}$ negative; no clipping is applied.

In terms of the calibrated $z = S_{21} = I + iQ$,

$$
y = \frac{Q + 2Q_\mathrm{c}x_\mathrm{a}(I - 1)}{2Q_\mathrm{c}|1 - z|^2},\qquad
\frac{1}{Q_\mathrm{i}} = \frac{I - |z|^2 + 2Q_\mathrm{c}x_\mathrm{a}Q}{Q_\mathrm{c}|1 - z|^2}.
$$

These are the bracketed quantities in the $\Theta_2$ and $D_2$ of Zobrist et al. (2021)
(Eqs. 10a–b in the arXiv numbering). [`iq_inversion_d1.py`](../derivations/iq_inversion_d1.py)
proves the identity symbolically.

??? note "Derivation from coupled-mode theory"
    Let $A$ be the field amplitude in the resonator ($|A|^2 = U$, the stored energy) and
    $s_\mathrm{in}$ the incident wave ($|s_\mathrm{in}|^2 = P_\mathrm{g}$, the incident power).
    In the frame rotating with the tone at constant drive, single-mode coupled-mode theory with
    a lossless reciprocal background (Suh et al. 2004) gives

    $$
    \dot A = -\left(i\Delta + \tfrac{\kappa_\mathrm{tot}}{2}\right)A + d_1 s_\mathrm{in},\qquad
    s_\mathrm{out} = C_{21}s_\mathrm{in} + d_2 A,\qquad \Delta = \omega - \omega_\mathrm{r},
    $$

    with $\kappa_\mathrm{tot} = \omega_\mathrm{r}/Q_\mathrm{r}$ the total energy decay rate (not
    the factor $\kappa$ of set (a) below), $d_{1,2}$ the
    couplings to the two ports and $C_{21}$ the background transmission (absorbed into $g$). The
    output relation is instantaneous, so for **any** $A(t)$

    $$
    \zeta = 1 - \frac{s_\mathrm{out}}{C_{21}s_\mathrm{in}} = -\frac{d_2\,A}{C_{21}s_\mathrm{in}}.
    $$

    In steady state $A = d_1 s_\mathrm{in}/(i\Delta + \kappa_\mathrm{tot}/2)$, so
    $\zeta = (\varepsilon/2)/(i\Delta + \kappa_\mathrm{tot}/2)$ with $\varepsilon = -2d_1d_2/C_{21}$.
    Dividing by $\omega_\mathrm{r}/2$ and setting $y = \Delta/\omega_\mathrm{r}$ and
    $1/\hat Q_\mathrm{c} = \varepsilon/\omega_\mathrm{r}$ gives $\zeta = (1/\hat Q_\mathrm{c})/w$.
    Writing $\varepsilon/\omega$ instead of $\varepsilon/\omega_\mathrm{r}$ changes the result at
    order $y$, far below any calibration error.

**Assumptions.** The static inversion treats each sample as if the resonator were in steady
state (a *slaved* field). That requires the state to change slowly compared with the field
ring time, about 1 µs. The rise of a photon pulse violates this; the
[dynamic inversion](#the-dynamic-inversion) removes the assumption. The other assumptions are
a constant drive amplitude and phase, a baseline that is flat across the channel bandwidth
apart from the cable delay, and no other resonance inside that bandwidth.

## Stored energy at every sample

Because $\zeta \propto A$ at every instant, $|\zeta|^2$ is proportional to the stored energy,
even during the ring-down. The constant cancels in a ratio:

$$
\frac{\bar n}{\bar n_\mathrm{op}} = \frac{P_\mathrm{g}}{P_\mathrm{g,op}}\,
\frac{|\zeta|^2 - \sigma^2}{|\zeta_\mathrm{op}|^2}.
$$

$\bar n$ is the mean photon number in the resonator. The subscript op marks the operating point
(the dark state at the bias tone), and $\sigma^2$ is the variance of the additive amplifier
noise on $\zeta$. This is [`stored_energy_ratio`](../api/models.md) with arguments `noise_var`
($\sigma^2$) and `power_ratio` ($P_\mathrm{g}/P_\mathrm{g,op}$, default 1). The reference
$\zeta_\mathrm{op}$ must be noise-averaged: the mean of $\zeta$ over a dark record, not the mean
of $|\zeta|$ ([`zeta_reference`](../api/pulses.md)).

The absolute photon number follows from the incident power $P_\mathrm{g}$ at the device
([`photon_number_from_zeta`](../api/models.md)):

$$
\bar n = c_U\,\frac{2P_\mathrm{g}Q_\mathrm{c}\,(|\zeta|^2 - \sigma^2)}{\hbar\omega^2(1 + \mathrm{asym}^2)}
= \frac{D\,Q_\mathrm{r}^2}{1 + 4Q_\mathrm{r}^2y^2},\qquad D = \frac{2P_\mathrm{g}}{Q_\mathrm{c}\hbar\omega^2}.
$$

$\omega = 2\pi f_\mathrm{r}$, with the low-power $f_\mathrm{r}$ by convention. The second form
(for $c_U = 1$, $\sigma = 0$) agrees with `stored_energy` in `mkidtools.models.energy`. The
coupling factor $c_U = 2|d_1|^2/\kappa_\mathrm{c}$ is 1 for symmetric port coupling. S21 does not
determine it; it is absorbed by the attenuation calibration.

The noise bias $E|\zeta + \nu|^2 = |\zeta|^2 + \sigma^2$ is constant. It drops out of pulse
heights measured from a pre-pulse baseline (the `dn` channel below does not subtract it), but
it matters for the absolute $\bar n$. Only amplifier noise belongs in $\sigma^2$. Noise
generated in the resonator (two-level systems, generation–recombination) is a real
fluctuation of the stored energy.

## The kinetic-inductance nonlinearity

The readout current itself raises the kinetic inductance, so $f_\mathrm{r}$ drops in
proportion to the stored energy. mkidtools writes the shift as
$\delta x_\mathrm{KI} = \bar n/n_\mathrm{KI}$. The photon scale $n_\mathrm{KI}$ is set by the
material and geometry (`n_KI` of `PowerResponseModel` in `mkidtools.models.self_consistent`).
In a frequency sweep this gives the Swenson et al. (2013) lineshape

$$
Q_\mathrm{r}x_\mathrm{n} = Q_\mathrm{r}x_\mathrm{g} + \frac{a}{1 + 4Q_\mathrm{r}^2x_\mathrm{n}^2},
\qquad a = \frac{Q_\mathrm{r}\,n_\mathrm{peak}}{n_\mathrm{KI}},
$$

with $x_\mathrm{g}$ the detuning from the low-power resonance, $x_\mathrm{n}$ the actual
detuning and $n_\mathrm{peak} = DQ_\mathrm{r}^2$ the on-resonance photon number. The
nonlinearity parameter $a$ (`a`) grows with power and bifurcates at $a = 4\sqrt3/9 \approx 0.77$
([S21 model](s21-model.md)). Predicting S21 from the generator frequency (the forward problem)
requires solving this cubic.

During a pulse the photon moves $f_\mathrm{r}$. That changes $\bar n$, which moves
$f_\mathrm{r}$ again through the kinetic inductance. The inverted $y$ is the *total*
instantaneous detuning, KI part included. Since $\bar n(t)$ is measured, the KI part can be
removed explicitly ([`ki_corrected_detuning`](../api/models.md)):

$$
y_\mathrm{qp}(t) = y(t) - x_\mathrm{KI,op}\left(\frac{\bar n(t)}{\bar n_\mathrm{op}} - 1\right),
\qquad x_\mathrm{KI,op} = \frac{\bar n_\mathrm{op}}{n_\mathrm{KI}},
$$

and $y_\mathrm{qp} - y_\mathrm{op} = \delta x_\mathrm{qp}$ is the detuning change due to
quasiparticles alone. The inverse direction needs no cubic. At fixed drive $a \propto
Q_\mathrm{r}^3$, so the Swenson term at the instantaneous state is
$(a/Q_\mathrm{r})/(1 + 4Q_\mathrm{r}^2x^2) = DQ_\mathrm{r}^2/[n_\mathrm{KI}(1 + 4Q_\mathrm{r}^2x^2)]
= \bar n/n_\mathrm{KI} = x_\mathrm{KI,op}|\zeta|^2/|\zeta_\mathrm{op}|^2$. Zobrist et al. (2021)
do not apply this correction, because the Swenson term seemed to need a noisy real-time
estimate of $Q_\mathrm{i}$. In the inverse direction that estimate enters only through
$|\zeta|^2$, which is measured directly.

$x_\mathrm{KI,op}$ should come from a power-sweep fit that includes readout heating
(`PowerResponseModel`: its `n_KI` and the model $\bar n$ at the operating point; see
[readout heating](readout-heating.md)). Without one, `LoopParams.x_ki_op_swenson(f)`
$= (a/Q_\mathrm{r})/(1 + 4Q_\mathrm{r}^2x^2)$, with $x$ the Swenson detuning at the tone, is a
provisional value. `ExactCoordinates.from_loop` and the pulse reduction use it when no value is
given, and label it `PROVISIONAL`.

!!! warning "Readout heating biases the Swenson $a$"
    When the readout power heats the quasiparticles, their slow frequency shift also pulls
    $f_\mathrm{r}$ down with power, and a Swenson-only fit absorbs it into $a$. That shift follows
    the quasiparticle time scale, not the field, so an instantaneous subtraction with this $a$
    over-corrects.

**Conditioning and noise.** At small signal, $(1/Q_\mathrm{i}, y) \to (1/Q_\mathrm{i},
y_\mathrm{qp})$ is a linear shear with
$\partial y_\mathrm{qp}/\partial y = 1 + 4Q_\mathrm{r}x_\mathrm{KI}u/(1 + u^2)$, which is
exactly the Swenson fold factor. Solving the cubic divides by this factor (hence the
ill-conditioning near bifurcation); the subtraction multiplies by it and is never singular.
The shear is invertible, so a two-channel optimal filter has the same information before and
after it. For white circular noise on $\zeta$,
$\mathrm{Var}\,y_\mathrm{qp}/\mathrm{Var}\,y = 1 + 16(x_\mathrm{KI}^2 + x_\mathrm{KI}y)/|w|^2$,
which can be below 1 for a tone below resonance ($y < 0$). This matters only for
frequency-only analyses.

## Pulse coordinates

The pulse reduction (`mkidtools.pulses.reduce`) computes set (a) and set (b) on every
calibrated record. The geometric set is available for comparison.

### Set (b): exact resonator state

[`ExactCoordinates`](../api/pulses.md), usually built with
`ExactCoordinates.from_loop(loop, f_bias, sample_rate, zeta_op, x_ki_op)`, references every
sample to $w_\mathrm{op} = (1/\hat Q_\mathrm{c})/\zeta_\mathrm{op}$, where $\zeta_\mathrm{op}$ is
the mean of $\zeta$ over the paired noise record:

| Channel | Definition | Meaning | Photon pulse |
|---|---|---|---|
| `Y` | $10^6\,\mathrm{Re}(w - w_\mathrm{op})$ | $10^6\,\delta(1/Q_\mathrm{i})$ (ppm) | positive |
| `X` | $10^6\,\mathrm{Im}(w - w_\mathrm{op})/2$ | $10^6\,\delta y \approx -10^6\,\delta f_\mathrm{r}/f_\mathrm{r}$ | positive |
| `dn` | $\vert\zeta\vert^2/\vert\zeta_\mathrm{op}\vert^2 - 1$ | $\delta\bar n/\bar n_\mathrm{op}$ (exact) | depends on bias |
| `Xqp` | $X - 10^6\,x_\mathrm{KI,op}\,\mathrm{dn}$ | $10^6\,\delta x_\mathrm{qp}$ (KI removed) | positive |
| `Y_dyn`, `X_dyn`, `Xqp_dyn` | as above, with the dynamic $w$ | ring-down corrected | positive |

The factor $10^6$ is the `scale` argument. Mind the letters: capital `Y` is the loss channel and
`X` the frequency channel, while lowercase $y$ is the detuning and $x$ the detuning at the
operating point. `dn` changes sign with the bias. For a tone below
resonance the photon pulls $f_\mathrm{r}$ toward the tone, and the stored energy can rise even
though the loss grows. The default 2-D filter of set (b) uses (`Xqp`, `Y`).

### Set (a): mkidcalculator's analytic phase and dissipation

[`AnalyticCoordinates`](../api/pulses.md) reproduces
`mkidcalculator.models.S21.phase_and_dissipation(form='analytic')` term by term:

$$
\begin{aligned}
\text{phase} &= -4Q_\mathrm{r}\kappa\left[\frac{Q + 2Q_\mathrm{c}x_\mathrm{a}(I - 1)}{2Q_\mathrm{c}|1 - z|^2} - x\right],\\
\text{dissipation} &= -2Q_\mathrm{r}\kappa\left[\frac{I - |z|^2 + 2Q_\mathrm{c}x_\mathrm{a}Q}{Q_\mathrm{c}|1 - z|^2} - \frac{1}{Q_\mathrm{i}}\right],
\end{aligned}
\qquad \kappa = \frac{1}{1 + 4Q_\mathrm{r}^2x^2}.
$$

$Q_\mathrm{r}$, $Q_\mathrm{c}$, $x_\mathrm{a}$ and $Q_\mathrm{i}$ are loop-fit values, and $z$ is
the calibrated sample. $x$ is the Swenson detuning at the bias tone (`LoopParams.x_bias(f_bias)`,
computed once from the fitted $a$; $f_\mathrm{bias}$ is the readout tone $f_\mathrm{tone}$): the
steady-state detuning $y$ that the fitted loop predicts at the tone, which is $x_\mathrm{n}$ of the
Swenson equation above and where $a$ enters set (a). $\kappa$ here is a dimensionless Lorentzian
factor, unrelated to the decay rate $\kappa_\mathrm{tot}$ of the derivation in Step 3. By Step 3
the brackets are $y - x$ and
$1/Q_\mathrm{i} - 1/Q_{\mathrm{i,fit}}$:

$$
\text{phase} = -4Q_\mathrm{r}\kappa\,(y - x),\qquad
\text{dissipation} = -2Q_\mathrm{r}\kappa\,\bigl(1/Q_\mathrm{i} - 1/Q_{\mathrm{i,fit}}\bigr).
$$

So set (a) is already the exact inversion, multiplied by constants and referenced to the
fitted model state rather than the measured operating point. The prefactors are the
small-signal slopes of the loop-centred angle, so near the operating point the phase is close
to $\Theta_1$ in radians; for large pulses $\Theta_1$ saturates while the phase stays linear in
$y$. Both channels go negative for a photon. Static `X` and `Y` carry the
same information as phase and dissipation; set (b) adds `dn`, `Xqp` and the dynamic channels.
See also [relation to mkidcalculator](relation-to-mkidcalculator.md).

### Geometric coordinates $\Theta_1$, $D_1$

[`GeometricCoordinates`](../api/pulses.md) gives Zobrist's loop-centred polar coordinates. With
loop centre $c = Q_\mathrm{r}/(2\hat Q_\mathrm{c}) = Q_\mathrm{r}/(2Q_\mathrm{c}) -
iQ_\mathrm{r}x_\mathrm{a}$ and radius $r = |c|$ from the loop fit,

$$
\Theta_1 = \mathrm{unwrap}\,\arg\!\left[(\zeta - c)\,\overline{(\zeta_\mathrm{op} - c)}\right],\qquad
D_1 = \frac{|\zeta - c|}{r} - 1.
$$

$\Theta_1$ is referenced to the operating point; $D_1$ is not. To first order
$\Theta_1 \approx -4Q_\mathrm{r}\,\delta y/(1 + u^2)$ and
$D_1 \approx -2Q_\mathrm{r}\,\delta(1/Q_\mathrm{r})/(1 + u^2)$, the same small-signal limit as
set (a).

### Comparison with other coordinates

| Coordinates | Small signal | Large signal |
|---|---|---|
| exact $(1/Q_\mathrm{i}, y)$: sets (a), (b) | $\propto \delta(1/Q_\mathrm{i})$, $\delta y$ | linear to all orders |
| geometric $\Theta_1$, $D_1$ | same; orthogonal at any detuning | saturate; off resonance, loss leaks into phase at second order |
| linearized IQ projection | same | compressed by $1 + \delta w/w_\mathrm{op}$; spurious dissipation |

??? note "Why the geometric and linearized coordinates saturate"
    The loop-centred coordinates are angles and radii on a circle. A pure frequency shift gives
    $\Theta_1 = -2[\arctan(2Q_\mathrm{r}y) - \arctan(2Q_\mathrm{r}y_0)]$, which is bounded. On
    resonance, a loss change $1/Q_\mathrm{r} \to (1 + e)/Q_\mathrm{r}$ gives
    $D_1 = |2/(1 + e) - 1| - 1$. This is not monotonic: $D_1 = -1$ when the loss doubles (the
    state passes through the loop centre), and $e = 1/2$ and $e = 2$ both give $D_1 = -2/3$.

    Projecting the IQ displacement onto the small-signal responsivity vectors gives
    $\delta w_\mathrm{lin} = -\delta\zeta/(\hat Q_\mathrm{c}\zeta_\mathrm{op}^2)$, which is exactly
    $\delta w/(1 + \delta w/w_\mathrm{op})$. It compresses once the pulse becomes comparable to
    the complex linewidth $|w_\mathrm{op}|$. The second-order expansions are in
    [`iq_inversion_d1.py`](../derivations/iq_inversion_d1.py).

## Ring-down: when the field cannot follow

Substituting $A \propto \zeta$ into the coupled-mode equation gives the equation of motion of
$\zeta$ for any time-dependent state $w(t)$:

$$
\dot\zeta = -\frac{\omega}{2}\left(w\,\zeta - \frac{1}{\hat Q_\mathrm{c}}\right),\qquad \omega = 2\pi f_\mathrm{tone}.
$$

For constant $w$ the field relaxes exponentially to the steady state
$\zeta_\infty = (1/\hat Q_\mathrm{c})/w$:

$$
\zeta(t) = \zeta_\infty + (\zeta_0 - \zeta_\infty)\,e^{-t/\tau_\mathrm{c}},\qquad
\tau_\mathrm{c} = \frac{2}{\omega w}.
$$

The ring time $\tau_\mathrm{c}$ is complex. Its decay part is the field (amplitude) ring time
$\tau_\mathrm{r} = 2Q_\mathrm{r}/\omega = Q_\mathrm{r}/(\pi f)$, and the stored energy decays
twice as fast. Off resonance the field also rotates at $\omega y \approx
2\pi(f_\mathrm{tone} - f_\mathrm{r})$ while it relaxes. In the code, `ExactCoordinates.tau_c` is
$2/(\omega w_\mathrm{op})$, and `describe()["tau_field_s"]` is
$|\tau_\mathrm{c}| = 2/(\omega|w_\mathrm{op}|) = \tau_\mathrm{r}/\sqrt{1 + u^2}$. For
$Q_\mathrm{r} = 2\times10^4$ at 5 GHz, $\tau_\mathrm{r} \approx 1.3$ µs. That is longer than a
typical sample interval (0.5–1 µs) and longer than the quasiparticle rise of a photon pulse.

The static estimate $w_\mathrm{qs} = 1/(\hat Q_\mathrm{c}\zeta)$ therefore sees the state
through a one-pole filter. Linearized about the operating point,
$\delta w_\mathrm{qs}(s) = \delta w(s)/(1 + s\tau_\mathrm{c})$ (Zobrist 2022, Eq. 2.26). To
first order in the slowness it lags, $w_\mathrm{qs} \approx w - \tau_\mathrm{c}\dot w$. Off
resonance $\tau_\mathrm{c}$ is complex, so the lag mixes the channels:

$$
\begin{aligned}
\delta(1/Q_\mathrm{r})_\mathrm{qs} &= \delta(1/Q_\mathrm{r}) - \mathrm{Re}\,\tau_\mathrm{c}\,\tfrac{d}{dt}\delta(1/Q_\mathrm{r}) + \mathrm{Im}\,\tau_\mathrm{c}\cdot 2\dot y,\\
2\,\delta y_\mathrm{qs} &= 2\,\delta y - \mathrm{Re}\,\tau_\mathrm{c}\cdot 2\dot y - \mathrm{Im}\,\tau_\mathrm{c}\,\tfrac{d}{dt}\delta(1/Q_\mathrm{r}).
\end{aligned}
$$

During the rise the static dissipation picks up $\mathrm{Im}\,\tau_\mathrm{c}$ times the
frequency slew rate. Since $\mathrm{Im}\,\tau_\mathrm{c} \propto -y$, the sign of this leak
depends on which side of the resonance the tone is on.

For small signals the ring-down is an invertible linear filter that acts identically on the
signal and on all noise generated inside the resonator. An optimal filter built on static
coordinates therefore loses no resolution. The correction matters for large pulses (where
$\tau_\mathrm{c} = 2/(\omega w(t))$ changes during the pulse), for interpreting rise times and
pulse directions, and for joint fits across bias points.

## The dynamic inversion

The equation of motion can be solved for $w$ exactly, for any time dependence, within
single-mode coupled-mode theory:

$$
w = \frac{1/\hat Q_\mathrm{c} - (2/\omega)\,\dot\zeta}{\zeta}.
$$

[`invert_s21_state_dynamic`](../api/models.md)`(s21, Q_c, asym, f_tone, sample_rate)`
implements this. `ExactCoordinates(..., dynamic=True)` (the default) returns it as `Y_dyn`,
`X_dyn` and `Xqp_dyn`. `dn` needs no dynamic version, because $|\zeta|^2$ is already the
instantaneous stored energy. $\omega$ is the tone frequency; using $\omega_\mathrm{r}$ would
change an already small term at order $y$.

The time derivative amplifies white amplifier noise in proportion to frequency above about
$1/(2\pi|\tau_\mathrm{c}|)$. Apply the dynamic inversion to band-limited data, or low-pass the
result. The reduction uses the dynamic channels for averaged pulse shapes, while its default
filters use the static ones. The anti-alias filter and channelizer are linear in the field,
so they convolve $\zeta$; to first order this delays every coordinate. For pulses as fast as
the filter response, deconvolve the filter from $\zeta$ before inverting.

## Central-difference bias right after a photon hit

`invert_s21_state_dynamic` and `ExactCoordinates` estimate $\dot\zeta$ like `numpy.gradient`:
central differences in the interior and one-sided differences at the first and last samples.
With sample interval $\Delta t = 1/f_\mathrm{s}$,

$$
w_k^\mathrm{dyn} = \frac{1/\hat Q_\mathrm{c} - (2/\omega)(\zeta_{k+1} - \zeta_{k-1})/(2\Delta t)}{\zeta_k}.
$$

This is exact only if $\zeta$ varies slowly over $2\Delta t$. Just after a photon hit it does
not. The quasiparticle response rises in well under a microsecond, and then $\zeta$ rings
toward the new steady state on the $\tau_\mathrm{c}$ of the *post-hit* state $w$.

**After the rise.** Take a sample whose stencil $[t_{k-1}, t_{k+1}]$ lies after a fast rise,
while $w$ is still roughly constant (and without KI feedback). $\zeta$ is then a pure
exponential, and its central difference equals the true derivative times
$\sinh\varepsilon/\varepsilon$, with

$$
\varepsilon = \frac{\Delta t}{\tau_\mathrm{c}} = \frac{\omega w\,\Delta t}{2}
= \frac{\Delta t}{\tau_\mathrm{r}}\,(1 + iu).
$$

Since $(2/\omega)\dot\zeta/\zeta = w_\mathrm{qs} - w$, the error of the estimator is exactly

$$
w^\mathrm{dyn}_k - w = -\left(\frac{\sinh\varepsilon}{\varepsilon} - 1\right)(w_{\mathrm{qs},k} - w)
\approx -\frac{\varepsilon^2}{6}\,(w_{\mathrm{qs},k} - w),
$$

a fixed fraction of the static lag, with the opposite sign. For a small pulse of height
$\Delta w$, $w_\mathrm{qs} - w \approx -\Delta w\,e^{-t/\tau_\mathrm{c}}$. The dynamic estimate
therefore overshoots by about $(\varepsilon^2/6)\,\Delta w\,e^{-t/\tau_\mathrm{c}}$, and the
overshoot dies away on the ring time. Off resonance $\varepsilon$ is complex and the bias is
rotated, so a pure frequency pulse gets a short spurious dissipation transient. For a small
pulse with the tone on resonance (real $\varepsilon$), as a fraction of the pulse height:

| $\Delta t/\tau_\mathrm{r}$ | $\sinh\varepsilon/\varepsilon - 1$ | bias at $t = \tau_\mathrm{r}$ | bias at $t = 3\tau_\mathrm{r}$ |
|---|---|---|---|
| 0.25 | 1.0% | 0.4% | 0.05% |
| 0.5 | 4.2% | 1.6% | 0.2% |
| 1 | 17.5% | 6.4% | 0.9% |

With typical sampling ($\Delta t/\tau_\mathrm{r} \sim 0.25$–1) the dynamic channels are biased
at the percent level for one to a few ring times after the hit. A larger post-hit loss
shortens $\tau_\mathrm{c}$ and raises $\varepsilon$. For large pulses, use the exact expression
with the large-signal $w_\mathrm{qs} - w$.

**The onset sample.** If the rise is faster than $\Delta t$, the sample whose stencil straddles
it averages the flat field before the hit with the steep ring-up after. With the hit exactly
at $t_k$, $w_k^\mathrm{dyn} = w_0 + \Delta w\,(1 - e^{-\varepsilon})/(2\varepsilon)$, which is
less than half the step: 44% for $\varepsilon = 0.25$ and 32% for $\varepsilon = 1$.

**What the code does about it.** The code does not correct the data, which would require
knowing the pulse shape and onset time in advance. Instead, `mkidtools.models.readout_forward`
compares a model $w(t)$ (for example a quasiparticle kinetic model) with the data in the
*measured* coordinates, by pushing the model through the same chain as the data:

1. [`ring_field`](../api/models.md) integrates
   $\dot\zeta = (\omega/2)(1/\hat Q_\mathrm{c} - w\zeta)$ for a state that is piecewise constant
   on a fine grid of step $h$. Each step uses the exact solution
   $\zeta(h) = \zeta_\infty + (\zeta_0 - \zeta_\infty)e^{-\omega wh/2}$. Optionally it adds the
   KI pull $2i\,x_\mathrm{KI}(|\zeta|^2/|\zeta_\mathrm{ref}|^2 - 1)$ and a further
   power-dependent change of state (`state_nl`, for example
   [`power_dependent_loss`](../api/models.md) for TLS and readout-generated quasiparticle loss).
   Both are evaluated at a predicted mid-step field, which makes the integration second order
   in $h$.
2. [`single_pole`](../api/models.md) applies an optional causal one-pole anti-alias filter: for
   input $s_k$, the output is $v_{k+1} = p\,v_k + (1 - p)(s_k + s_{k+1})/2$ with
   $p = e^{-h/\tau}$. Its group delay is absorbed by aligning the pulse onsets.
3. The field is sampled at the data rate, and
   [`dynamic_inversion_central`](../api/models.md) applies the same estimator. Its output
   equals the interior samples of `ExactCoordinates` (checked by a unit test).

Model and data then carry the same central-difference and filter bias, so it cancels in the
comparison. Away from the rise, where the state changes on the pulse decay time $T$ (tens of
µs or more), the central-difference error is smaller than the already small lag
$\tau_\mathrm{c}\dot w$ by a factor of order $(\Delta t/T)^2$, so the dynamic channels can be
read directly.

## Calibration errors and noise

The inversion is exact only with the correct calibration and in the absence of noise. The
baseline $g$ at the tone matters most, because its error is amplified by a factor of order
$2/|\zeta|$ (a coupling error is not). It makes pulse amplitude and direction depend on pulse
size. Amplifier noise
keeps the IQ signal-to-noise ratio, but its variance in $(1/Q_\mathrm{i}, y)$ changes during
a pulse. The closed forms are below, derived in
[`iq_inversion_d1.py`](../derivations/iq_inversion_d1.py).

??? note "Error and noise formulas"
    - **Baseline error** $g \to g(1 + \eta)$, with $\eta = \delta\ln|g| + i\,\delta\phi$, gives
      $w_\mathrm{est} = (1 + \eta)(1/\hat Q_\mathrm{c})/(\zeta + \eta)$. The small-signal
      responsivity becomes $1 + \eta(1 - 2/\zeta)$, a complex factor that rescales and rotates the
      pulse response. It grows as $|\zeta|$ shrinks: in weakly coupled resonators, at far-detuned
      bias points and at the peaks of large pulses. A baseline error therefore makes pulse
      amplitude and direction depend on pulse size, which mimics a nonlinear detector. Conversely,
      an energy-dependent pulse direction in the exact coordinates points to a baseline error.
    - **Coupling error** $1/\hat Q_\mathrm{c} \to (1 + \mu)/\hat Q_\mathrm{c}$ gives
      $w_\mathrm{est} = (1 + \mu)w$, a pure scale and rotation of the $(1/Q_\mathrm{r}, 2y)$ plane,
      with $\mathrm{Im}\,\mu = -\delta\mathrm{asym}/(1 + \mathrm{asym}^2)$. The pulse direction
      $\beta = 2\,\delta y/\delta(1/Q_\mathrm{i})$ changes by $(1 + \beta^2)\,\mathrm{Im}\,\mu$.
      Setting asym = 0 when it is not leaks about $-2\,\mathrm{asym}\cdot y$ into $1/Q_\mathrm{i}$.
    - **Noise gain.** Additive noise $\nu$ on $\zeta$, with $\sigma^2 = E|\nu|^2$, maps to
      $\delta w = -\nu/(\hat Q_\mathrm{c}\zeta^2)$. This is the same factor as the responsivity, so
      the signal-to-noise ratio is that of the IQ data. The map is holomorphic, so circular noise
      (equal in all IQ directions) stays circular:
      $\mathrm{Var}(1/Q_\mathrm{r}) = \mathrm{Var}(2y) = \sigma^2/(2|\hat Q_\mathrm{c}|^2|\zeta|^4)$,
      uncorrelated.
    - **Non-stationarity.** Amplifier noise is stationary in $\zeta$, so its variance in $w$ scales
      as $1/|\zeta(t)|^4$ during a pulse. Noise generated inside the resonator is stationary in $w$.
    - **Bias of $1/\zeta$.** For circular Gaussian noise,
      $E[1/(\zeta + \nu)] = (1/\zeta)(1 - e^{-|\zeta|^2/\sigma^2})$, which is exponentially small
      at any useful per-sample SNR. Non-circular noise with $\rho = E[\nu^2] \neq 0$ (drive phase
      noise, IQ imbalance) gives a leading bias $w\rho/\zeta^2$.

## In the code

- [`calibrate_iq`](../api/models.md) (`mkidtools.models.s21`): mixer inverse and baseline
  division, following mkidcalculator's `S21.calibrate`.
- [`LoopParams`](../api/pulses.md) (`mkidtools.pulses.loop`): loop-fit parameters, with
  `calibrate`, `x_bias` (Swenson detuning at the tone) and `x_ki_op_swenson`.
- [`zeta_from_s21`](../api/models.md), [`invert_s21_state`](../api/models.md),
  [`invert_s21_state_dynamic`](../api/models.md), [`s21_from_state`](../api/models.md)
  (`mkidtools.models.iq_inversion`): $\zeta$, the static and dynamic inversions and the forward
  map.
- [`stored_energy_ratio`](../api/models.md), [`photon_number_from_zeta`](../api/models.md):
  relative and absolute stored energy from $|\zeta|^2$.
- [`ki_corrected_detuning`](../api/models.md): the kinetic-inductance subtraction
  $y_\mathrm{qp}$.
- [`ring_field`](../api/models.md), [`single_pole`](../api/models.md),
  [`dynamic_inversion_central`](../api/models.md), [`power_dependent_loss`](../api/models.md)
  (`mkidtools.models.readout_forward`): forward model of the field, the anti-alias filter and
  the sampled dynamic inversion.
- [`ExactCoordinates`](../api/pulses.md), [`AnalyticCoordinates`](../api/pulses.md),
  [`GeometricCoordinates`](../api/pulses.md), [`zeta_reference`](../api/pulses.md)
  (`mkidtools.pulses.coordinates`): coordinate sets (b), (a), $\Theta_1/D_1$, and the operating
  point.
- [`iq_inversion_d1.py`](../derivations/iq_inversion_d1.py): symbolic and numerical checks of
  the equations on this page.

## References

- [Zobrist et al. (2021)](../references.md#zobrist2021): N. Zobrist et al., "Improving the
  dynamic range of single photon counting kinetic inductance detectors," J. Astron. Telesc.
  Instrum. Syst. 7, 010501; arXiv:2012.05192. The $\Theta_1/D_1$ and $\Theta_2/D_2$ coordinates.
- [Zobrist (2022)](../references.md#zobrist2022thesis): N. Zobrist, "Improving the Resolving
  Power of Ultraviolet to Near-Infrared Microwave Kinetic Inductance Detectors," Ph.D.
  dissertation, UC Santa Barbara. Ch. 2 (ring-down transfer function, Eq. 2.26) and App. B.
- [Khalil et al. (2012)](../references.md#khalil2012): M. S. Khalil et al., "An analysis method
  for asymmetric resonator transmission applied to superconducting devices," J. Appl. Phys.
  111, 054510.
- [Swenson et al. (2013)](../references.md#swenson2013): L. J. Swenson et al., "Operation of a
  titanium nitride superconducting microresonator detector in the nonlinear regime," J. Appl.
  Phys. 113, 104501.
- [Suh, Wang and Fan (2004)](../references.md#suh2004): W. Suh, Z. Wang and S. Fan, "Temporal
  coupled-mode theory and the presence of non-orthogonal modes in lossless multimode cavities,"
  IEEE J. Quantum Electron. 40, 1511.
- [mkidcalculator](../references.md#mkidcalculator): N. Zobrist,
  <https://github.com/zobristnicholas/mkidcalculator> (GPL-3.0). `S21.calibrate` and
  `S21.phase_and_dissipation(form='analytic')`, which `calibrate_iq` and `AnalyticCoordinates`
  follow.
