# The S21 resonator model

This page explains the model that [`fit_s21`](../api/fitting.md) fits to a frequency sweep of a
single resonator: the ideal notch resonance, the asymmetry caused by impedance mismatches, the
readout-chain baseline (gain, phase and cable delay), the IQ-mixer imbalance of homodyne readout,
and the kinetic-inductance nonlinearity that leads to bifurcation. Read it before interpreting
any fitted $f_\mathrm{r}$, $Q_\mathrm{i}$ or $Q_\mathrm{c}$.

The model is the one derived in Appendix B of Zobrist (2022) and implemented in N. Zobrist's
[mkidcalculator](https://github.com/zobristnicholas/mkidcalculator) and
[loopfit](https://github.com/zobristnicholas/loopfit). mkidtools uses the same equations and,
for the mixer term, the same order of floating-point operations.

## What is measured

An MKID array is a set of superconducting resonators, each weakly coupled to a common
transmission line (the *feedline*). A vector network analyzer (VNA), or a homodyne IQ mixer
in an analog readout, sends a tone of frequency $f$ down the feedline and records the complex
transmission

$$
S_{21}(f) = \frac{V_\mathrm{out}(f)}{V_\mathrm{in}(f)} = I + iQ .
$$

Far from any resonance the feedline transmits almost everything and $S_{21}$ is set by the
cables, attenuators and amplifiers. Near a resonance frequency $f_\mathrm{r}$ the resonator
absorbs and re-radiates part of the wave, which produces a dip in $\lvert S_{21}\rvert$ and a
circle in the complex plane. The full model is a product of a *resonance* factor, which
contains the physics, and a *baseline* factor, which describes the readout chain, followed by an
optional *mixer* distortion:

$$
S_{21}(f) = \mathrm{mixer}\big[\,\mathrm{baseline}(f)\times\mathrm{resonance}(f)\,\big].
$$

## The ideal notch resonance

### Quality factors

A resonator stores energy and loses a fraction of it each cycle. The quality factor
$Q = 2\pi\times(\text{energy stored})/(\text{energy lost per cycle})$ measures how slowly this
happens. Two loss channels matter:

- the **internal quality factor** $Q_\mathrm{i}$ (code name `Q_i`) counts energy lost *inside*
  the resonator: absorption by quasiparticles, by two-level systems in dielectrics, by
  radiation, and so on. It is the quantity that responds to light and to temperature.
  Typical MKID values are $10^4$ to $10^6$.
- the **coupling quality factor** $Q_\mathrm{c}$ (code name `Q_c`) counts energy that leaks
  back out into the feedline. It is set by the geometry of the coupler and should not change
  with temperature or readout power. Typical design values are $10^4$ to $10^5$.

Loss rates add, so the **loaded** (total) quality factor $Q_\mathrm{r}$ (`Q` in a fit result;
sometimes written $Q_\mathrm{t}$ or $Q_\mathrm{l}$ in docstrings) is

$$
\frac{1}{Q_\mathrm{r}} = \frac{1}{Q_\mathrm{i}} + \frac{1}{Q_\mathrm{c}},
\qquad
Q_\mathrm{r} = \frac{Q_\mathrm{i}Q_\mathrm{c}}{Q_\mathrm{i}+Q_\mathrm{c}} .
$$

$Q_\mathrm{r}$ sets the resonance linewidth, $f_\mathrm{r}/Q_\mathrm{r}$, and the time the
resonator field needs to respond to a change.

### The Lorentzian circle

Define the fractional detuning of the probe tone from resonance,

$$
x = \frac{f - f_\mathrm{r}}{f_\mathrm{r}} .
$$

A shunt-coupled ("notch") resonator with no impedance mismatch transmits

$$
\bar S_{21}(x) = 1 - \frac{Q_\mathrm{r}/Q_\mathrm{c}}{1 + 2iQ_\mathrm{r}x} .
$$

The second term is the field re-radiated by the resonator. It has the Lorentzian frequency
dependence of any damped oscillator driven near its natural frequency, and it interferes
destructively with the transmitted wave. Three properties are worth memorizing:

- far from resonance ($\lvert x\rvert \gg 1/Q_\mathrm{r}$), $\bar S_{21}\to 1$;
- on resonance, $\bar S_{21} = 1 - Q_\mathrm{r}/Q_\mathrm{c} = Q_\mathrm{r}/Q_\mathrm{i}$, so the
  dip is deep when $Q_\mathrm{c}\ll Q_\mathrm{i}$ (over-coupled) and shallow when
  $Q_\mathrm{c}\gg Q_\mathrm{i}$ (under-coupled);
- as $f$ sweeps through resonance, $\bar S_{21}$ traces a circle of diameter
  $Q_\mathrm{r}/Q_\mathrm{c}$ that touches the point 1 and is centred at
  $1 - Q_\mathrm{r}/(2Q_\mathrm{c})$ on the real axis.

So the circle's size gives $Q_\mathrm{r}/Q_\mathrm{c}$, its width in frequency gives
$Q_\mathrm{r}$, and together they give $Q_\mathrm{i}$ and $Q_\mathrm{c}$ separately.

## Asymmetry from impedance mismatch: $x_\mathrm{a}$

Real feedlines have impedance discontinuities (wire bonds, connectors, packaging) on either
side of the resonator. Standing waves between them make the effective impedance the resonator
sees complex, which rotates the resonance circle about the off-resonance point and makes the
$\lvert S_{21}\rvert$ dip asymmetric. mkidtools models this with a fractional **asymmetry
detuning** $x_\mathrm{a}$ (code name `x_a`), following Zobrist (2022, Eq. B.5):

$$
\bar S_{21}(x) =
\frac{Q_\mathrm{c} + 2iQ_\mathrm{i}Q_\mathrm{c}\,(x + x_\mathrm{a})}
     {Q_\mathrm{i} + Q_\mathrm{c} + 2iQ_\mathrm{i}Q_\mathrm{c}\,x}
= 1 - \frac{Q_\mathrm{r}/Q_\mathrm{c} - 2iQ_\mathrm{r}x_\mathrm{a}}{1 + 2iQ_\mathrm{r}x} .
$$

This is exactly what [`resonance_from_detuning`](../api/models.md) evaluates. With
$x_\mathrm{a}=0$ it reduces to the symmetric form above. Because the asymmetry enters only the
numerator, the circle still has diameter set by $Q_\mathrm{r}$ but is tilted by an angle
$\varphi$ with $\tan\varphi = -2Q_\mathrm{c}x_\mathrm{a}$. In practice
$\lvert x_\mathrm{a}\rvert$ is small compared with $1/Q_\mathrm{c}$; the fit bounds it to
$\lvert x_\mathrm{a}\rvert \le 0.01$.

!!! note "What $f_\mathrm{r}$ means when $x_\mathrm{a}\neq 0$"
    $f_\mathrm{r}$ is the frequency at which the denominator's detuning vanishes, i.e. the
    resonance of the resonator itself. With an asymmetric loop the minimum of
    $\lvert S_{21}\rvert$ is slightly offset from $f_\mathrm{r}$, which is why a fit, not the
    position of the dip, defines $f_\mathrm{r}$.

??? note "Derivation from the circuit (Zobrist 2022, App. B)"
    Model the resonator as an impedance $Z_3$ shunting a line of impedance $Z_0$, with series
    mismatch impedances $Z_1$ and $Z_2$ on its two sides. ABCD matrices give

    $$
    S_{21} = \frac{2Z_0}{2Z_0 + Z_1 + Z_2}\left[1 - \frac{1}{1 + 2Z_3/\tilde Z_0}\right],
    \qquad
    \tilde Z_0 = \frac{2(Z_0+Z_1)(Z_0+Z_2)}{2Z_0+Z_1+Z_2}.
    $$

    The prefactor varies slowly with frequency and is absorbed into the baseline. Near
    resonance expand $Z_3 \approx R_3 + 2\pi i L_3 (f - \bar f_\mathrm{r})$ and write
    $\tilde Z_0 = R_0 + iX_0$. The reactance $X_0$ of the mismatched line does two things:
    it shifts the resonance to $f_\mathrm{r} = \bar f_\mathrm{r} + \delta f_\mathrm{a}$ with
    $\delta f_\mathrm{a} = -X_0/(4\pi L_3)$, and it rotates the circle. Identifying
    $R_3 \to 2\pi L_3 f_\mathrm{r}/Q_\mathrm{i}$,
    $R_0 \to 2\pi L_3 f_\mathrm{r}(1/Q_\mathrm{c} - 1/Q_\mathrm{i})$ and
    $X_0 \to -4\pi L_3\,\delta f_\mathrm{a}$ gives the expression above with
    $x_\mathrm{a} = \delta f_\mathrm{a}/f_\mathrm{r}$. With $Z_1 = Z_2 = 0$,
    $\tilde Z_0 = Z_0$ is real and $x_\mathrm{a} = 0$.

## The readout-chain baseline

Between the signal generator and the digitizer the tone passes through attenuators, cables,
the device package and amplifiers. Over the narrow band of one resonance their effect is a
smooth complex gain, which mkidtools writes as ([`baseline`](../api/models.md))

$$
\mathrm{baseline}(f) = \left(g_0 + g_1x_\mathrm{m} + g_2x_\mathrm{m}^2\right)
\exp\!\big[i\,(\varphi_0 + \varphi_1x_\mathrm{m})\big],
\qquad
x_\mathrm{m} = \frac{f - f_\mathrm{m}}{f_\mathrm{m}} .
$$

| Symbol | Code name | Meaning |
|---|---|---|
| $f_\mathrm{m}$ | `f_m` | Centre of the measurement band [Hz]. Fixed, not fitted; [`guess_s21_params`](../api/fitting.md) uses the midpoint of the sweep. |
| $g_0$ | `g0` | Transmission magnitude at the band centre (real, $\ge 0$ in the fit) [data units]. |
| $g_1$ | `g1` | Linear slope of the gain across the band [data units per unit $x_\mathrm{m}$]. |
| $g_2$ | `g2` | Quadratic gain curvature [data units per unit $x_\mathrm{m}^2$]. Fixed at 0 unless `fit_s21(..., quadratic_gain=True)`. |
| $\varphi_0$ | `phi0` | Overall phase [rad]: line length, mixer and LO phase. |
| $\varphi_1$ | `phi1` | Linear phase slope [rad], i.e. the cable delay. |

The gain polynomial is additive: $g_1$ and $g_2$ are in the units of the data, like $g_0$, not
fractions of $g_0$. Expanding about the band centre in the dimensionless $x_\mathrm{m}$ makes
$g_0$ and $\varphi_0$ the gain and phase at the centre of the window. The higher coefficients
are not of order one, because $x_\mathrm{m}$ is tiny across one resonance window (about
$\pm 5/Q_\mathrm{r}$ for a window ten linewidths wide). Typical magnitudes:
$|\varphi_1| \sim 10^3$ rad for a cable delay of tens of ns at 5 GHz ($\varphi_1 \approx -1571$
for 50 ns); $|g_1| \sim 10$–$100\,g_0$ for a gain slope of a few tenths of a percent to a percent
across the window; and $|g_2|$ up to $10^5$–$10^6\,g_0$ for a bow of a few percent. The phase is
expanded only to first order because a pure time delay $\tau$ multiplies the signal by
$e^{-2\pi i f\tau}$, which is linear in $f$, and nothing else in the chain produces a significant
curvature of the phase over one linewidth. The **cable delay** is

$$
\tau = -\frac{\varphi_1}{2\pi f_\mathrm{m}},
$$

available as the derived parameter `tau` [s] in a fit result. It is typically tens of
nanoseconds for cryostat wiring. Forgetting it makes the loop look like a spiral rather than a
circle.

[`calibrate_iq`](../api/models.md) and [`strip_baseline`](../api/fitting.md) divide measured data
by the fitted baseline (after undoing the mixer, if one was fitted). The result tends to 1 far
from resonance and is the resonator-only $\bar S_{21}$ used by the
[IQ inversion](iq-inversion.md) and the pulse coordinates.

## IQ-mixer imbalance

A VNA measures $S_{21}$ directly. An analog (homodyne) readout instead mixes the output tone
with a copy of the drive in an IQ mixer, whose two arms are never exactly matched. mkidtools
models the distortion as in mkidcalculator and loopfit ([`mixer`](../api/models.md)):

$$
I_\mathrm{m} = I + \gamma,
\qquad
Q_\mathrm{m} = \alpha\,(I\sin\beta + Q\cos\beta) + \delta ,
$$

where $I + iQ$ is the ideal signal (baseline times resonance) and $I_\mathrm{m} + iQ_\mathrm{m}$
is what the digitizer records.

| Symbol | Code name | Meaning | Ideal value |
|---|---|---|---|
| $\alpha$ | `alpha` | Gain of the Q arm relative to the I arm (amplitude imbalance). | 1 |
| $\beta$ | `beta` | Phase error of the Q arm [rad]. $\beta\approx\pi$ means a sign-inverted Q channel. | 0 |
| $\gamma$ | `gamma` | DC offset of the I channel (raw units). | 0 |
| $\delta$ | `delta` | DC offset of the Q channel (raw units). | 0 |

An imbalanced mixer maps the resonance circle onto an ellipse, which is how the fit can tell
the two apart: [`guess_mixer_imbalance`](../api/fitting.md) fits an ellipse to the loop to get
starting values of $\alpha$ and $\beta$. The map is linear plus a constant with determinant
$\alpha\cos\beta$, so it can be undone except at $\cos\beta = 0$
([`mixer_inverse`](../api/models.md)):

$$
I = I_\mathrm{m} - \gamma,
\qquad
Q = \frac{(Q_\mathrm{m} - \delta)/\alpha - I\sin\beta}{\cos\beta}.
$$

The mixer term is opt-in. With the defaults $(\alpha,\beta,\gamma,\delta) = (1,0,0,0)$ it is
the identity, and the VNA model is unchanged bit for bit. In `fit_s21(..., mixer=True)`,
$\alpha$ and $\beta$ are free; the offsets are fixed at a measured value (`iq_offset`) unless
`fit_offset=True`, because an offset is degenerate with the gain polynomial unless the gain is
calibrated independently.

!!! warning "Two different alphas"
    The mixer amplitude imbalance $\alpha$ is unrelated to the kinetic inductance fraction
    $\alpha$ used on the [Mattis–Bardeen](mattis-bardeen.md) and
    [readout-heating](readout-heating.md) pages. Both are called `alpha` in the code, in
    different functions.

## Kinetic-inductance nonlinearity and bifurcation

### Why the resonance bends

The kinetic inductance of a superconductor grows with the current it carries,

$$
L_\mathrm{k}(I) = L_\mathrm{k}(0)\left[1 + \frac{I^2}{I_*^2} + \dots\right],
$$

where $I_*$ is a current scale of order the critical current. More stored energy means more
current, a larger inductance and a lower resonance frequency. The stored energy itself depends
on how close the tone is to resonance (it follows the Lorentzian
$\propto 1/(1 + 4Q_\mathrm{r}^2x^2)$), so the frequency shift depends on the detuning, which
depends on the shift. Swenson et al. (2013) showed that this feedback replaces the generator
detuning $x_\mathrm{g} = (f - f_\mathrm{r})/f_\mathrm{r}$ in the resonance formula by a
nonlinear detuning $x_\mathrm{n}$ that solves

$$
Q_\mathrm{r}x_\mathrm{n} = Q_\mathrm{r}x_\mathrm{g} + \frac{a}{1 + 4Q_\mathrm{r}^2x_\mathrm{n}^2},
$$

and $\bar S_{21}$ is evaluated at $x = x_\mathrm{n}$. Here $f_\mathrm{r}$ is the *low-power*
resonance frequency.

The dimensionless **nonlinearity parameter** $a \ge 0$ (code name `a`) is the maximum
frequency shift in units of the linewidth. It is proportional to the readout power:
[`swenson_a_from_ki_scale`](../api/models.md) gives

$$
a = \frac{Q_\mathrm{r}\,\bar n_\mathrm{peak}}{n_\mathrm{KI}}
  = \frac{2Q_\mathrm{r}^3P_\mathrm{g}}{Q_\mathrm{c}\hbar\omega^2n_\mathrm{KI}},
$$

where $P_\mathrm{g}$ is the feedline power at the device, $\omega = 2\pi f_\mathrm{r}$,
$\bar n_\mathrm{peak}$ the on-resonance photon number, and $n_\mathrm{KI}$ a
material-and-geometry photon scale defined by "the kinetic-inductance detuning is
$\bar n/n_\mathrm{KI}$". A power sweep in which $a\propto P_\mathrm{g}$ gives a constant
$n_\mathrm{KI}$; a drift points to other power-dependent physics (see
[readout heating](readout-heating.md)).

At small $a$ the peak response simply moves to $f \approx f_\mathrm{r}(1 - a/Q_\mathrm{r})$ and
the line keeps its Lorentzian shape, so a linear fit absorbs the shift into $f_\mathrm{r}$. At
larger $a$ the dip leans toward lower frequency and its low-frequency side steepens.

### Solving the cubic

With $y = Q_\mathrm{r}x_\mathrm{n}$ and $y_0 = Q_\mathrm{r}x_\mathrm{g}$, the Swenson equation
is the cubic

$$
4y^3 - 4y_0y^2 + y - (y_0 + a) = 0 .
$$

[`solve_nonlinear_detuning`](../api/models.md) solves it at every frequency point. Below
bifurcation there is one real root, found by vectorized Newton iteration from $y = y_0$.

### Bifurcation at $a = 4\sqrt3/9$

Parametrize the response curve by the phase $\theta$ of the resonator field relative to the
drive, $\tan\theta = 2y$. Then the whole curve is

$$
y_0(\theta) = \tfrac12\tan\theta - a\cos^2\theta,
\qquad -\tfrac{\pi}{2} < \theta < \tfrac{\pi}{2}.
$$

The curve folds back on itself where $dy_0/d\theta = 0$, i.e. where
$1 + 4a\sin\theta\cos^3\theta = 0$. Since $\sin\theta\cos^3\theta \ge -3\sqrt3/16$ (at
$\theta = -\pi/6$), folds exist only when

$$
a > a_\mathrm{sat} = \frac{4\sqrt3}{9} \approx 0.770
$$

(`mkidtools.models.A_SAT`). Above this value there is a window of tone frequencies with three
solutions: a low-energy branch, a high-energy branch, and an unstable middle branch. The state
the resonator is in depends on its history. This is **bifurcation**, and it shows up in data
as a discontinuous jump in $S_{21}$ whose position depends on the sweep direction.

mkidtools picks the branch the way a swept measurement would. With `forward_sweep=True` (low to
high frequency) it stays on the low-energy branch until that branch ends at its fold, then jumps
to the high-energy branch; with `forward_sweep=False` it stays on the high-energy branch until its
fold. The jumps are placed exactly at the folds, independent of the frequency grid, by solving
the cubic with a safeguarded Newton iteration inside a bracket that contains only the selected
root. If a sweep starts inside the bistable window, the lower-energy root is taken (the state
reached by turning the drive on from zero).

MKIDs are usually read out just below bifurcation: a stronger tone raises the signal relative
to the amplifier noise, until the resonance becomes hysteretic.

## Fitting in mkidtools

[`fit_s21`](../api/fitting.md) fits the full model to a [`SweepData`](../api/data.md) by
weighted least squares (lmfit, Levenberg–Marquardt by default). The steps are:

1. **Initial guess** ([`guess_s21_params`](../api/fitting.md)). The phase slope of the 5 % of
   points at each end of the sweep gives $\varphi_0$ and $\varphi_1$; their mean magnitude and
   slope give $g_0$ and $g_1$. After removing that baseline, the deepest point in the inner 80 %
   of the band gives $f_\mathrm{r}$ and the dip depth $d = \lvert\bar S_{21}(f_\mathrm{r})\rvert$;
   the width at the level $\sqrt{(1+d^2)/2}$ gives $Q_\mathrm{r}$; then
   $Q_\mathrm{c} = Q_\mathrm{r}/(1-d)$ and $1/Q_\mathrm{i} = 1/Q_\mathrm{r} - 1/Q_\mathrm{c}$.
2. **Weights.** Residuals are divided by the white-noise level of the data, estimated from
   second differences of the off-resonance parts of the sweep (separately for I and Q when the
   mixer is fitted).
3. **Linear fit** with $a = 0$.
4. **Nonlinear refinement** (only with `nonlinear=True`): $a$ is freed, bounded by `a_max`
   (default 0.77, just below bifurcation; raise it to fit sweeps past bifurcation). The refined
   fit is kept only if it lowers the Akaike information criterion. With
   `robust_nonlinear=True` (the default when `mixer=True`) the nonlinear stage is started from
   several values of $a$ and from both the linear result and the initial guess, and the lowest
   $\chi^2$ wins, because strongly nonlinear loops can trap a single start.

Parameter uncertainties (`params[name].stderr`) come from the covariance matrix at the minimum.
They are `None` when lmfit cannot estimate that matrix;
[Fitting tips](../how-to/fitting-tips.md#when-fitsuccess-is-false) explains when this happens and
how to get them.
A temperature or power series is fitted one sweep at a time, in parallel with
[`fit_s21_many`](../api/fitting.md); $Q_\mathrm{c}$ should then be nearly constant across the
series, and a drifting $Q_\mathrm{c}$ usually signals a fitting problem. The resulting
$f_\mathrm{r}(T)$ and $Q_\mathrm{i}(T)$ are fitted to physics models by
[`fit_resonator_sweep`](../api/fitting.md) (see [Mattis–Bardeen conductivity](mattis-bardeen.md)
and [two-level systems](tls.md)).

### Parameter summary

| Symbol | Code name | Unit | Typical value | Fit default |
|---|---|---|---|---|
| $f_\mathrm{r}$ | `f_r` | Hz | 4–8 GHz | free, inside the inner 80 % of the band |
| $Q_\mathrm{i}$ | `Q_i` | – | $10^4$–$10^6$ | free, $[10^2, 10^8]$ |
| $Q_\mathrm{c}$ | `Q_c` | – | $10^4$–$10^5$ | free, $[10^2, 10^8]$ |
| $x_\mathrm{a}$ | `x_a` | – | $\ll 1/Q_\mathrm{c}$ | free, $[-0.01, 0.01]$ |
| $a$ | `a` | – | 0–0.77 | fixed at 0 unless `nonlinear=True` |
| $g_0, g_1, g_2$ | `g0, g1, g2` | data units | – | `g2` fixed at 0 unless `quadratic_gain=True` |
| $\varphi_0, \varphi_1$ | `phi0, phi1` | rad | – | free |
| $f_\mathrm{m}$ | `f_m` | Hz | band centre | fixed |
| $\alpha,\beta$ | `alpha, beta` | –, rad | 1, 0 | only with `mixer=True` |
| $\gamma,\delta$ | `gamma, delta` | data units | measured | fixed unless `fit_offset=True` |
| $Q_\mathrm{r}$, $\tau$ | `Q`, `tau` | –, s | – | derived |

## Relation to other parametrizations

**Khalil et al. (2012)** write the resonance as
$1 - (Q_\mathrm{r}/\lvert\hat Q_\mathrm{c}\rvert)e^{i\varphi}/(1 + 2iQ_\mathrm{r}x)$ with a
complex coupling quality factor $\hat Q_\mathrm{c}$. The two forms are identical with

$$
\frac{1}{Q_\mathrm{c}} = \mathrm{Re}\,\frac{1}{\hat Q_\mathrm{c}}
= \frac{\cos\varphi}{\lvert\hat Q_\mathrm{c}\rvert},
\qquad
x_\mathrm{a} = -\frac{\sin\varphi}{2\lvert\hat Q_\mathrm{c}\rvert}
= -\frac{\tan\varphi}{2Q_\mathrm{c}} ,
$$

i.e. $1/\hat Q_\mathrm{c} = (1 - 2iQ_\mathrm{c}x_\mathrm{a})/Q_\mathrm{c}$. Khalil's overall
amplitude, phase and $e^{-2\pi i f\tau}$ correspond to $g_0$, $\varphi_0$ and $\varphi_1$ at
$f\approx f_\mathrm{m}$. The $Q_\mathrm{c}$ reported by mkidtools is therefore the "real part"
convention $1/Q_\mathrm{c} = \mathrm{Re}(1/\hat Q_\mathrm{c})$, not $\lvert\hat Q_\mathrm{c}\rvert$.

**Li et al. (2025)** divide the resonance term by $\cos\varphi$ so that the off-resonance
amplitude is independent of $\varphi$; this only redefines the overall gain.

**mkidcalculator and loopfit** use this exact model with different names: `f_r`↔`f0` (Hz here,
GHz there), `Q_i`↔`qi`, `Q_c`↔`qc`, `x_a`↔`xa`, `a`↔`a`, `g0..g2`↔`gain0..gain2`,
`phi0, phi1`↔`phase0, phase1`, `f_m`↔`fm`, and identical mixer names. Their derived `fr`,
$f_0(1 - a/Q_\mathrm{r})$, is the nonlinearly shifted peak, and their `tau` is in ns. See
[Relation to mkidcalculator](relation-to-mkidcalculator.md).

## In the code

- [`fit_s21`](../api/fitting.md): fit one sweep; returns an `S21FitResult` with `params`,
  `s21_model`, `s21_calibrated` and the properties `f_r`, `Q_i`, `Q_c`, `Q`.
- [`guess_s21_params`](../api/fitting.md), [`guess_mixer_imbalance`](../api/fitting.md):
  starting values.
- [`fit_s21_many`](../api/fitting.md): fit every sweep of a temperature or power series in
  parallel.
- [`s21_model`](../api/models.md), [`resonance`](../api/models.md),
  [`resonance_from_detuning`](../api/models.md), [`baseline`](../api/models.md),
  [`mixer`](../api/models.md), [`mixer_inverse`](../api/models.md) (`mkidtools.models.s21`):
  the forward model as pure functions.
- [`calibrate_iq`](../api/models.md), [`strip_baseline`](../api/fitting.md): remove the readout
  chain from data.
- [`solve_nonlinear_detuning`](../api/models.md), `A_SAT` (`mkidtools.models.nonlinearity`):
  the Swenson equation and its bifurcation threshold.
- [`swenson_a_from_ki_scale`](../api/models.md), [`ki_scale_from_swenson_a`](../api/models.md)
  (`mkidtools.models.energy`): convert between $a$ and the photon scale $n_\mathrm{KI}$.

Tutorials [1](../tutorials/01_s21_resonator_fit.ipynb) and
[4](../tutorials/04_power_sweep_nonlinearity.ipynb) apply this model to simulated data.

## References

- [Zobrist (2022)](../references.md#zobrist2022thesis): N. Zobrist, *Improving the Resolving Power of
  Ultraviolet to Near-Infrared Microwave Kinetic Inductance Detectors*, PhD thesis, University
  of California, Santa Barbara (2022), Sec. 2.2.4 and Appendix B.
- [Swenson et al. (2013)](../references.md#swenson2013): L. J. Swenson et al., Operation of a
  titanium nitride superconducting microresonator detector in the nonlinear regime,
  J. Appl. Phys. 113, 104501.
- [Khalil et al. (2012)](../references.md#khalil2012): M. S. Khalil, M. J. A. Stoutimore,
  F. C. Wellstood and K. D. Osborn, An analysis method for asymmetric resonator transmission
  applied to superconducting devices, J. Appl. Phys. 111, 054510.
- [Geerlings (2013)](../references.md#geerlings2013thesis): K. Geerlings, *Improving Coherence of
  Superconducting Qubits and Resonators*, PhD thesis, Yale University (2013); background for the
  asymmetric-coupling parametrization.
- [Probst et al. (2015)](../references.md#probst2015): S. Probst et al., Efficient and robust
  analysis of complex scattering data under noise in microwave resonators, Rev. Sci. Instrum. 86,
  024706.
- [Pozar (2011)](../references.md#pozar2011): D. M. Pozar, *Microwave Engineering*, 4th ed.
  (Wiley, 2011), for ABCD matrices and scattering parameters.
- [Zmuidzinas (2012)](../references.md#zmuidzinas2012): J. Zmuidzinas, Superconducting
  microresonators: physics and applications, Annu. Rev. Condens. Matter Phys. 3, 169.
- [Li et al. (2025)](../references.md#li2025): X. Li, A. Suzuki and M. Garcia-Sciveres, Low Tc
  hafnium kinetic inductance device with high internal quality factor, arXiv:2502.19818.
- [McCarrick et al. (2014)](../references.md#mccarrick2014): H. McCarrick et al., Horn-coupled,
  commercially-fabricated aluminum lumped-element kinetic inductance detectors for millimeter
  wavelengths, Rev. Sci. Instrum. 85, 123117.
- [Halíř and Flusser (1998)](../references.md#halir1998): the direct least-squares ellipse fit used
  by `guess_mixer_imbalance`.
- [Akaike (1974)](../references.md#akaike1974): the information criterion used to accept the
  nonlinear fit.
- N. Zobrist, [mkidcalculator](../references.md#mkidcalculator) (GPL-3.0),
  `mkidcalculator/models/s21.py`, and [loopfit](../references.md#loopfit) (MIT),
  `src/loopfit/ceres_fit.hpp`.
