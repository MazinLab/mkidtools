# MKID primer

This page is a short introduction to the physics of microwave kinetic inductance detectors
(MKIDs) for readers who are new to them: what the device is, why it responds to light, how it
is read out, and what limits its energy resolution. It defines the quantities that the rest of
the documentation and the code use, and points to the page that treats each topic in depth.

!!! note "Where this comes from"
    The presentation follows Chapter 2 of N. Zobrist's PhD thesis
    ([Zobrist 2022](../references.md#zobrist2022thesis)), which develops the MKID response model
    that mkidtools implements, and the review by
    [Zmuidzinas (2012)](../references.md#zmuidzinas2012), which is the standard reference on
    superconducting microresonators. Both are worth reading in full; this page is only a map.

## What an MKID is

An MKID is a superconducting thin-film resonator, either a lumped inductor–capacitor circuit or
a section of transmission line, with a resonance frequency $f_\mathrm{r}$ of a few GHz. Many
resonators, each designed with a slightly different $f_\mathrm{r}$, are coupled to one
feedline. Each is read out by its own microwave tone, so a single pair of coaxial cables can
serve thousands of pixels. This is *frequency-domain multiplexing*, and it is the main reason
MKIDs scale to large arrays.

The detection principle is that light changes the superconductor itself. An absorbed photon
breaks Cooper pairs into *quasiparticles* (excitations above the superconducting gap). Fewer
pairs mean a larger inductance and more loss, so the resonance moves to a lower frequency and
becomes broader and shallower. A tone parked at the resonance sees its transmitted amplitude
and phase change, and that change, recorded as a function of time, is the photon pulse.

## Kinetic inductance

In a normal metal, electrons scatter every $\sim 10^{-14}$ s, so at GHz frequencies their
inertia is irrelevant and the metal behaves as a resistor. Cooper pairs do not scatter. When a
supercurrent flows, the kinetic energy of the moving pairs is stored and returned each cycle,
exactly like the magnetic energy of an inductor. This contribution is the **kinetic
inductance** $L_\mathrm{k}$. It adds to the ordinary *geometric* (magnetic) inductance
$L_\mathrm{g}$ of the circuit, and the **kinetic inductance fraction**

$$
\alpha = \frac{L_\mathrm{k}}{L_\mathrm{k} + L_\mathrm{g}}
$$

(code name `alpha`) measures how much of the resonator's inductance responds to the state of the
superconductor. It ranges from a few percent for thick, clean films in large geometries to
nearly 1 for thin, disordered, high-resistivity films.

The electrodynamics is summarized by the complex conductivity

$$
\sigma = \sigma_1 - i\sigma_2 ,
$$

where $\sigma_1$ (dissipative) comes from quasiparticles and $\sigma_2$ (reactive, inductive)
from the pairs. For a film much thinner than its penetration depth, the surface impedance is
$Z_\mathrm{s} = 1/(\sigma t)$ for thickness $t$, so the kinetic surface inductance is
$L_\mathrm{s} = 1/(\omega t\sigma_2)$ when $\sigma_1\ll\sigma_2$. At zero temperature
Mattis–Bardeen theory gives $\sigma_2/\sigma_\mathrm{n} = \pi\Delta_0/(\hbar\omega)$, hence the
useful estimate

$$
L_\mathrm{s} = \frac{\hbar R_\mathrm{n}}{\pi\Delta_0}\quad\text{per square},
$$

with $R_\mathrm{n}$ the normal-state sheet resistance and $\Delta_0$ the gap. Films with a
high normal resistance have a large kinetic inductance: about a picohenry per square for a thin
aluminum film, tens to hundreds of picohenries per square for disordered nitride or silicide
films.

## The superconducting gap and quasiparticles

### The gap

BCS theory predicts an energy gap $\Delta(T)$ in the excitation spectrum. It is largest at
$T=0$, where weak-coupling BCS theory gives

$$
\Delta_0 = 1.764\,k_\mathrm{B}T_\mathrm{c},
$$

and it vanishes at the critical temperature $T_\mathrm{c}$. Real films often deviate from 1.764,
so mkidtools treats the ratio $\Delta_0/(k_\mathrm{B}T_\mathrm{c})$ as a parameter, called
`bcs_ratio` (the weak-coupling value is `mkidtools.models.gap.BCS_RATIO` $=\pi e^{-\gamma_\mathrm{E}}
\approx 1.7639$). For aluminum, $T_\mathrm{c}\approx 1.2$ K and $\Delta_0\approx 180\ \mu$eV.

Breaking a pair costs at least $2\Delta$. For aluminum $2\Delta/h\approx 90$ GHz, far above the
readout frequency, so the readout tone does not break pairs directly (it can heat the
quasiparticles that are already there; see [readout heating](readout-heating.md)).

Disordered films do not have a perfectly sharp gap edge. mkidtools models this with the Dynes
broadening parameter $\Gamma$ (given as `gamma_ratio` $=\Gamma/\Delta_0$), which fills in
states below the gap. See [Mattis–Bardeen conductivity](mattis-bardeen.md).

### Quasiparticle density

In thermal equilibrium at $k_\mathrm{B}T\ll\Delta_0$, the quasiparticle density is
exponentially small:

$$
n_\mathrm{qp} \approx 2N_0\sqrt{2\pi k_\mathrm{B}T\Delta_0}\;e^{-\Delta_0/k_\mathrm{B}T},
$$

where $N_0$ is the single-spin density of electron states at the Fermi level
[J$^{-1}$ m$^{-3}$; about $1.7\times10^{10}$ eV$^{-1}\,\mu$m$^{-3}$ for aluminum]. This is
[`thermal_qp_density`](../api/models.md). The code often uses the dimensionless density

$$
x_\mathrm{qp} = \frac{n_\mathrm{qp}}{2N_0\Delta_0},
$$

the fraction of the electrons within $\Delta_0$ of the Fermi level that are excited. MKIDs are
operated at $T\lesssim T_\mathrm{c}/8$, where thermal quasiparticles are rare. In practice a
residual, non-thermal quasiparticle population usually remains.

### Quasiparticles from a photon

A photon of energy $E\gg\Delta$ breaks a pair into two energetic quasiparticles, which relax by
emitting phonons that break further pairs. The cascade ends with about

$$
N_\mathrm{qp} \approx \frac{\eta E}{\Delta}
$$

quasiparticles near the gap edge, where the efficiency $\eta\approx0.6$ accounts for energy
lost to sub-gap phonons. A 1 eV photon in aluminum produces about 3000 quasiparticles. They
recombine back into pairs, emitting phonons, on the quasiparticle lifetime $\tau_\mathrm{qp}$
(microseconds to milliseconds, longer at lower density), so the pulse decays on that timescale.
The rate equations of Rothwarf and Taylor (1967) describe this recombination; mkidtools uses
their steady state for [readout heating](readout-heating.md).

## How the resonator responds

### From conductivity to $f_\mathrm{r}$ and $Q_\mathrm{i}$

The resonance frequency scales as $f_\mathrm{r}\propto 1/\sqrt{L}$, and only the kinetic part
of $L$ changes. A small change $\delta L_\mathrm{k}$ therefore shifts the frequency by

$$
\frac{\delta f_\mathrm{r}}{f_\mathrm{r}} = -\frac{\alpha}{2}\frac{\delta L_\mathrm{k}}{L_\mathrm{k}} ,
$$

and extra loss in the film lowers the internal quality factor $Q_\mathrm{i}$. In the
thin-film limit used throughout mkidtools these become

$$
\frac{\delta f_\mathrm{r}}{f_\mathrm{r}} = \frac{\alpha}{2}\,\frac{\delta\sigma_2}{\sigma_2},
\qquad
\delta\!\left(\frac{1}{Q_\mathrm{i}}\right) = \alpha\,\delta\!\left(\frac{\sigma_1}{\sigma_2}\right).
$$

Both quasiparticles and temperature reduce $\sigma_2$ and raise $\sigma_1$, so the resonance
moves down and broadens. Thicker films need a geometric factor $\gamma$ multiplying $\alpha$
($\gamma = 1$ thin film, $1/2$ thick film in the local limit, $1/3$ in the extreme anomalous
limit); the temperature model exposes it as `gamma_geom`.

### Response per quasiparticle

For small quasiparticle densities the changes are linear in $x_\mathrm{qp}$
([`mkidtools.models.mb_response`](../api/models.md)):

$$
\delta\!\left(\frac{1}{Q_\mathrm{i}}\right) = \alpha\,S_1\,x_\mathrm{qp},
\qquad
\frac{\delta f_\mathrm{r}}{f_\mathrm{r}} = -\frac{\alpha}{2}\,S_2\,x_\mathrm{qp}.
$$

The dimensionless coefficients $S_1$ and $S_2$ depend on $\hbar\omega/\Delta_0$ and
$k_\mathrm{B}T/\Delta_0$. Gao et al. (2008) give closed forms for
$k_\mathrm{B}T,\hbar\omega\ll\Delta_0$:

$$
S_1 = \frac{2}{\pi}\sqrt{\frac{2\Delta_0}{\pi k_\mathrm{B}T}}\,\sinh\xi\,K_0(\xi),
\qquad
S_2 = 1 + \sqrt{\frac{2\Delta_0}{\pi k_\mathrm{B}T}}\,e^{-\xi}I_0(\xi),
\qquad
\xi = \frac{hf}{2k_\mathrm{B}T},
$$

with $K_0$ and $I_0$ modified Bessel functions
([`gao_response_coefficients`](../api/models.md)). The ratio $\beta = S_2/S_1$ says how much
more the frequency responds than the loss; for an aluminum-like gap at 5 GHz and 50–150 mK,
$S_1\approx 1$, $S_2\approx 2.5$ and $\beta\approx 2$–3. The same coefficients describe thermal
and photon-generated quasiparticles, because to this order only the number near the gap edge
matters (Gao et al. 2008). For low-gap films where $\hbar\omega/\Delta_0$ is not small, use the
exact [`boltzmann_response_coefficients`](../api/models.md); see
[Mattis–Bardeen conductivity](mattis-bardeen.md).

## Reading out a resonator

The resonator is characterized by sweeping a tone across it and measuring the complex
transmission $S_{21}(f)$, which traces a circle in the complex plane. Fitting that circle gives
$f_\mathrm{r}$, the internal quality factor $Q_\mathrm{i}$, the coupling quality factor
$Q_\mathrm{c}$, and the loaded quality factor $1/Q_\mathrm{r} = 1/Q_\mathrm{i} + 1/Q_\mathrm{c}$.
The model, including the readout-chain calibration and the power-dependent kinetic-inductance
nonlinearity, is the subject of [the S21 model](s21-model.md).

To detect photons, the tone is fixed near $f_\mathrm{r}$ and $S_{21}$ is recorded as a
timestream, either with a homodyne IQ mixer (analog readout, as read by
[`mkidtools.io`](../api/io.md)) or with digital electronics. The resonator field cannot follow a
change instantly: it rings up and down on the time $2Q_\mathrm{r}/\omega = Q_\mathrm{r}/(\pi
f_\mathrm{r})$, about 3.5 µs for $Q_\mathrm{r} = 5\times10^4$ at 4.5 GHz. This sets the rise time
of a pulse; the quasiparticle lifetime sets its decay.

## Phase and dissipation

After the readout chain is divided out (see [`calibrate_iq`](../api/models.md)), the resonance
circle has diameter $Q_\mathrm{r}/Q_\mathrm{c}$ and touches the point 1. A photon moves the
operating point in two directions:

- a frequency shift moves it **along** the circle, measured by the **phase** coordinate;
- a change of $Q_\mathrm{i}$ moves it **across** the circle (the circle shrinks), measured by
  the **dissipation** coordinate.

mkidcalculator's *analytic* phase and dissipation, which mkidtools computes with
[`AnalyticCoordinates`](../api/pulses.md), are

$$
\theta = -4Q_\mathrm{r}\kappa\,(y - x),
\qquad
D = -2Q_\mathrm{r}\kappa\left(\frac{1}{Q_\mathrm{i}} - \frac{1}{Q_\mathrm{i,fit}}\right),
\qquad
\kappa = \frac{1}{1 + 4Q_\mathrm{r}^2x^2}.
$$

Here $y = (f_\mathrm{tone} - f_\mathrm{r})/f_\mathrm{r}$ and $1/Q_\mathrm{i}$ are the resonator's
detuning and loss at that instant, $x$ is the detuning of the tone at the operating point
predicted by the loop fit, and $Q_\mathrm{r}$, $Q_\mathrm{i,fit}$ are loop-fit values. For a tone on
resonance ($x = 0$, $\kappa = 1$) they become

$$
\theta \approx 4Q_\mathrm{r}\,\frac{\delta f_\mathrm{r}}{f_\mathrm{r}},
\qquad
D = -2Q_\mathrm{r}\,\delta\!\left(\frac{1}{Q_\mathrm{i}}\right),
$$

where the only approximation is $\delta y \approx -\delta f_\mathrm{r}/f_\mathrm{r}$, good to
order $y \sim 10^{-5}$. Both are negative-going for a photon: $f_\mathrm{r}$ drops and the loss
grows. The factor $4Q_\mathrm{r}$ is why high-$Q$ resonators are sensitive: a fractional frequency
shift of one part per million moves the phase by $4\times10^{-6}Q_\mathrm{r}$ rad, about 0.2 rad
for $Q_\mathrm{r} = 5\times10^4$.

These are not small-signal approximations. Up to the constant factors $-4Q_\mathrm{r}\kappa$ and
$-2Q_\mathrm{r}\kappa$, they are the exact inversion of the resonance formula at every sample
(see [IQ inversion](iq-inversion.md)), so they stay proportional to $\delta y$ and
$\delta(1/Q_\mathrm{i})$ even for large pulses, and the "phase" is not an angle: it is not
limited to $\pm\pi$. The *geometric* phase and dissipation, the angle and radius of the IQ point
about the centre of the loop ($\Theta_1$ and $D_1$ of Zobrist et al. 2021,
[`GeometricCoordinates`](../api/pulses.md)), agree with them for small signals but compress and
saturate for large pulses, because an angle on a circle is bounded. The
[IQ inversion](iq-inversion.md) page compares the coordinate systems and adds the stored energy,
the kinetic-inductance correction and the ring-down correction.

## Responsivity

Combining the response per quasiparticle with the phase and dissipation coordinates gives the
responsivity, the signal per quasiparticle in a resonator of active volume $V$
($x_\mathrm{qp} = N_\mathrm{qp}/(2N_0\Delta_0V)$):

$$
\frac{d\theta}{dN_\mathrm{qp}} = -\frac{\alpha S_2 Q_\mathrm{r}}{N_0\Delta_0V},
\qquad
\frac{dD}{dN_\mathrm{qp}} = -\frac{\alpha S_1 Q_\mathrm{r}}{N_0\Delta_0V}.
$$

The design rules follow directly: a large kinetic inductance fraction, a high quality factor, a
small inductor volume and a small gap all increase the signal. The phase response is larger
than the dissipation response by $\beta = S_2/S_1$. For a photon,
$N_\mathrm{qp}\approx\eta E/\Delta_0$, so the phase pulse height is roughly
$\alpha S_2Q_\mathrm{r}\eta E/(N_0\Delta_0^2V)$.

## Noise, optimal filtering and energy resolution

### Noise

Each timestream also contains noise, described by its power spectral density (PSD) $J(f)$.
mkidtools uses one-sided Welch spectra in the units of the coordinate squared per hertz (e.g.
rad$^2$/Hz for phase), with the same conventions as mkidcalculator
([`PSDAccumulator`](../api/pulses.md)). The main sources are:

- **amplifier noise**, white and equal in the two quadratures of the IQ plane; it usually
  dominates at high frequency and sets the case for reading out at the highest power the
  resonator tolerates;
- **two-level-system noise**, a frequency (phase-direction) noise with a $\sim f^{-1/2}$
  spectrum from dielectric defects (see [two-level systems](tls.md));
- **generation–recombination noise**, from random fluctuations of the quasiparticle number,
  rolled off above $1/(2\pi\tau_\mathrm{qp})$.

### Optimal filter

A photon pulse has a nearly fixed shape, the **template** $s(t)$, scaled by an amplitude $A$
that grows with photon energy. The minimum-variance linear estimate of $A$ weights each
frequency by the signal-to-noise ratio there (the *optimal filter*). It is a noise-weighted
matched filter that estimates one number, the amplitude. The MKID and TES literature often calls
it a Wiener filter, although in signal processing that name usually means a filter that
estimates a whole waveform. With the Fourier transform
$\tilde s(f) = \int s(t)\,e^{-2\pi i f t}\,dt$ of the template (in units of the coordinate times
seconds) and the one-sided noise PSD $J(f)$ (in units of the coordinate squared per Hz, so that
$\int_0^\infty J\,df$ is the noise variance), the variance of the dimensionless amplitude
estimate is

$$
\sigma_A^{-2} = 4\int_0^\infty \frac{\lvert\tilde s(f)\rvert^2}{J(f)}\,df .
$$

The factor 4 is 2 from folding the negative frequencies onto the positive ones, times 2 because
the two-sided PSD is $J/2$. mkidtools, like mkidcalculator, normalizes the template to a peak of
magnitude 1 (1 rad for the phase), so $A$ is the pulse height in the units of the coordinate and
$\sigma_A$ its noise.

When phase and dissipation are filtered together, $\lvert\tilde s\rvert^2/J$ becomes
$\tilde s^\dagger J^{-1}\tilde s$ with $J$ the $2\times2$ matrix of auto and cross spectra, so
correlated noise in the two channels can be partly cancelled. mkidtools builds these filters
with [`make_filter_bank`](../api/pulses.md), following mkidcalculator's `Pulse.make_filters`.

### Resolving power

An energy calibration $E(r)$ maps the filter response $r$ to energy. The energy resolution is
quoted as the full width at half maximum $\Delta E$ of a line of known, single energy, and the
**resolving power** is

$$
R = \frac{E}{\Delta E},
\qquad
\Delta E = 2\sqrt{2\ln2}\;\sigma_E \approx 2.355\,\sigma_E .
$$

mkidtools measures $R$ from the histogram of calibrated energies with a kernel density estimate,
and predicts the noise-limited value $\sigma_E = \sigma_r\lvert dE/dr\rvert$ from the filter
variance. Comparing the two shows how much of the line width comes from the measured noise and
how much from other effects (for example, a response that depends on where in the inductor the
photon was absorbed).

Two modules implement this. [`mkidtools.pulses.calibration`](../api/pulses.md) is the fast chain
that [tutorial 5](../tutorials/05_analog_pulses_energy_resolution.ipynb) uses: `make_calibration`
for $E(r)$, `kde_fwhm_fast` for the line width, `bootstrap_R` for its error and `noise_limited_R`
for the noise limit. [`mkidtools.pulses.resolution`](../api/pulses.md) is the direct port of
mkidcalculator (`energy_calibration`, `resolving_power`, `noise_limited_resolving_power`). Both
use mkidcalculator's kernel density estimate, and for the same calibrated energies their line
widths agree to better than 0.2 % (the fast version bins the data first, which makes it about 100
times faster). They differ in the calibration curve: the port always uses mkidcalculator's
quadratic spline, while `make_calibration` offers that spline (`"spline"`) and linear, quadratic
and log-log fits. Use the first module for routine work, and the second to reproduce
mkidcalculator step by step.

### The fundamental limit

Even with no readout noise, the number of quasiparticles created by a photon fluctuates. The
fluctuations are smaller than Poisson by the Fano factor $F\approx0.2$, which gives

$$
R_\mathrm{Fano} = \frac{1}{2.355}\sqrt{\frac{\eta E}{F\Delta}} .
$$

At $E = 1$ eV this is about 55 for $\Delta = 180\ \mu$eV and about 100 for $\Delta = 50\ \mu$eV,
which is one reason low-gap materials are attractive for optical and near-infrared MKIDs.
Practical detectors fall short of this limit because of amplifier and TLS noise, the readout
power the resonator can tolerate, and energy lost to phonons that escape the film before
breaking pairs.

## Where to go next

| Topic | Page |
|---|---|
| Fitting a frequency sweep: $f_\mathrm{r}$, $Q_\mathrm{i}$, $Q_\mathrm{c}$, nonlinearity | [The S21 model](s21-model.md) |
| $f_\mathrm{r}(T)$ and $Q_\mathrm{i}(T)$, the gap, Dynes broadening | [Mattis–Bardeen conductivity](mattis-bardeen.md) |
| Low-temperature, low-power loss and frequency shifts from dielectrics | [Two-level systems](tls.md) |
| Power dependence: heating of quasiparticles by the readout tone | [Readout heating](readout-heating.md) |
| Exact conversion of IQ timestreams to resonator state | [IQ inversion](iq-inversion.md) |
| Bilayers and the proximity effect | [Proximity effect](proximity-effect.md) |
| Symbols and units | [Glossary](glossary.md) |

## In the code

- [`fit_s21`](../api/fitting.md): extract $f_\mathrm{r}$, $Q_\mathrm{i}$, $Q_\mathrm{c}$ from a
  sweep.
- [`thermal_qp_density`](../api/models.md), [`thermal_qp_density_reduced`](../api/models.md):
  $n_\mathrm{qp}$ and $x_\mathrm{qp}$ in thermal equilibrium.
- [`gao_response_coefficients`](../api/models.md),
  [`boltzmann_response_coefficients`](../api/models.md): $S_1$ and $S_2$.
- `bcs_gap`, `BCS_RATIO` (`mkidtools.models.gap`, see [models](../api/models.md)): the BCS gap
  $\Delta(T)$.
- [`AnalyticCoordinates`](../api/pulses.md), [`ExactCoordinates`](../api/pulses.md),
  [`GeometricCoordinates`](../api/pulses.md): analytic phase and dissipation, the exact resonator
  state, or the loop-centred angle and radius, from calibrated timestreams.
- [`PSDAccumulator`](../api/pulses.md), [`make_filter_bank`](../api/pulses.md): noise spectra
  and optimal filters.
- [`make_calibration`](../api/pulses.md), [`kde_fwhm_fast`](../api/pulses.md),
  [`bootstrap_R`](../api/pulses.md), [`noise_limited_R`](../api/pulses.md)
  (`mkidtools.pulses.calibration`, used in tutorial 5): from filter responses to $R$. The
  mkidcalculator port [`energy_calibration`](../api/pulses.md),
  [`resolving_power`](../api/pulses.md) and [`noise_limited_resolving_power`](../api/pulses.md)
  (`mkidtools.pulses.resolution`) gives the same $R$.

Tutorial [5](../tutorials/05_analog_pulses_energy_resolution.ipynb) goes from simulated pulses to
a resolving power.

## References

- [Zobrist (2022)](../references.md#zobrist2022thesis): N. Zobrist, *Improving the Resolving
  Power of Ultraviolet to Near-Infrared Microwave Kinetic Inductance Detectors*, PhD thesis,
  University of California, Santa Barbara (2022), Ch. 2.
- [Zmuidzinas (2012)](../references.md#zmuidzinas2012): J. Zmuidzinas, Superconducting
  microresonators: physics and applications, Annu. Rev. Condens. Matter Phys. 3, 169.
- [Day et al. (2003)](../references.md#day2003): P. K. Day, H. G. LeDuc, B. A. Mazin,
  A. Vayonakis and J. Zmuidzinas, A broadband superconducting detector suitable for use in large
  arrays, Nature 425, 817.
- [Gao (2008)](../references.md#gao2008thesis): J. Gao, *The Physics of Superconducting
  Microwave Resonators*, PhD thesis, California Institute of Technology (2008).
- [Gao et al. (2008)](../references.md#gao2008jltp): J. Gao et al., Equivalence of the effects
  on the complex conductivity of superconductor due to temperature change and external pair
  breaking, J. Low Temp. Phys. 151, 557.
- [Bardeen, Cooper and Schrieffer (1957)](../references.md#bcs1957): Theory of
  superconductivity, Phys. Rev. 108, 1175.
- [Mattis and Bardeen (1958)](../references.md#mattis1958): Theory of the anomalous skin effect
  in normal and superconducting metals, Phys. Rev. 111, 412.
- [Rothwarf and Taylor (1967)](../references.md#rothwarf1967): Measurement of recombination
  lifetimes in superconductors, Phys. Rev. Lett. 19, 27.
- [Kaplan et al. (1976)](../references.md#kaplan1976): Quasiparticle and phonon lifetimes in
  superconductors, Phys. Rev. B 14, 4854.
- [Guruswamy et al. (2014)](../references.md#guruswamy2014): T. Guruswamy, D. J. Goldie and
  S. Withington, Quasiparticle generation efficiency in superconducting thin films,
  Supercond. Sci. Technol. 27, 055012.
- [Zobrist et al. (2021)](../references.md#zobrist2021): Improving the dynamic range of single
  photon counting kinetic inductance detectors, J. Astron. Telesc. Instrum. Syst. 7, 010501.
- N. Zobrist, [mkidcalculator](../references.md#mkidcalculator) (GPL-3.0): the phase and
  dissipation coordinates, noise spectra, optimal filters and resolving-power estimate follow
  it.
