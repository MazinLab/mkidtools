# Glossary

Short definitions of the symbols and terms used in the mkidtools documentation and code, with
units, typical values, and a link to the page that explains each one. Code names are given in
backticks where they differ from the symbol.

## Resonator and readout

Resonance frequency $f_\mathrm{r}$ (`f_r`) [Hz]
:   The frequency at which the resonator's reactances cancel; typically 4–8 GHz for MKIDs. In a
    fit by [`fit_s21`](../api/fitting.md) it is the *low-power* resonance: the nonlinear shift
    is described separately by $a$. With an asymmetric loop it is not exactly the frequency of
    minimum $\lvert S_{21}\rvert$. See [S21 model](s21-model.md).

$f_0$, `f_r0`, `f_r_base` [Hz]
:   Reference resonance frequencies. mkidcalculator and loopfit call the low-power resonance
    `f0` (mkidtools' `f_r`) and use `fr` for the power-shifted peak
    $f_0(1 - a/Q_\mathrm{r})$. In the power-response model
    ([`PowerResponseModel`](../api/models.md)) `f_r0` is the low-power resonance that sets
    $\omega = 2\pi f_\mathrm{r0}$ and the detuning. In the temperature model, `f_r_base` is
    $f_\mathrm{r}$ at the reference data point. Elsewhere in the literature $f_0$ often means
    $f_\mathrm{r}$ at $T = 0$. See [readout heating](readout-heating.md) and
    [Mattis–Bardeen conductivity](mattis-bardeen.md).

Internal quality factor $Q_\mathrm{i}$ (`Q_i`)
:   $2\pi\times$ stored energy / energy lost per cycle *inside* the resonator (quasiparticles,
    TLS, radiation, other loss). The quantity that responds to light and temperature. Typically
    $10^4$–$10^6$. See [S21 model](s21-model.md).

Coupling quality factor $Q_\mathrm{c}$ (`Q_c`)
:   The same ratio for energy leaking into the feedline. Set by the coupler geometry and
    independent of temperature and power. mkidtools uses the convention
    $1/Q_\mathrm{c} = \mathrm{Re}(1/\hat Q_\mathrm{c})$ for a complex coupling
    $\hat Q_\mathrm{c}$. Typically $10^4$–$10^5$. See [S21 model](s21-model.md).

Loaded quality factor $Q_\mathrm{r}$ (`Q`; also written $Q_\mathrm{t}$, $Q_\mathrm{l}$, `Q_t`)
:   Total quality factor, $1/Q_\mathrm{r} = 1/Q_\mathrm{i} + 1/Q_\mathrm{c}$. Sets the linewidth
    $f_\mathrm{r}/Q_\mathrm{r}$ and the ring time. See [S21 model](s21-model.md).

Detuning $x$ (also $x_\mathrm{g}$, $y$)
:   Fractional distance of the tone from resonance, $x = (f - f_\mathrm{r})/f_\mathrm{r}$
    (dimensionless). $x_\mathrm{g}$ is the generator detuning before the nonlinear shift and
    $x_\mathrm{n}$ the detuning after it. On the [IQ inversion](iq-inversion.md) page and in
    tutorial 5 the state variable $y = (f_\mathrm{tone} - f_\mathrm{r})/f_\mathrm{r}$ is the
    detuning of the fixed tone from the instantaneous resonance, and $x$ in the phase and
    dissipation formulas is `LoopParams.x_bias(f_bias)`: the steady-state (Swenson,
    $x_\mathrm{n}$) detuning of the tone that the loop fit predicts at the operating point. Do not
    confuse lowercase $y$ with the loss channel `Y` of the exact coordinates.

Readout tone $f_\mathrm{tone}$ (`f_bias`, `f_tone`) [Hz]
:   The fixed frequency at which the resonator is driven and recorded during pulse and noise
    measurements, chosen from a frequency sweep near $f_\mathrm{r}$. The analog-readout files and
    `AnalogPulseFile.f_bias` call it the bias frequency. See [IQ inversion](iq-inversion.md).

Asymmetry $x_\mathrm{a}$ (`x_a`)
:   Fractional detuning that describes the rotation of the resonance circle caused by impedance
    mismatches around the resonator (dimensionless; $\lvert x_\mathrm{a}\rvert \ll
    1/Q_\mathrm{c}$ typically). Related to the mismatch angle $\varphi$ of Khalil et al. by
    $x_\mathrm{a} = -\tan\varphi/(2Q_\mathrm{c})$. See [S21 model](s21-model.md).

Nonlinearity parameter $a$ (`a`)
:   Swenson's dimensionless measure of the kinetic-inductance nonlinearity: the maximum
    frequency shift caused by the stored energy, in units of the linewidth. Proportional to
    readout power. $a = 0$ is linear; see *bifurcation*. See [S21 model](s21-model.md).

Bifurcation
:   For $a > a_\mathrm{sat} = 4\sqrt3/9 \approx 0.770$ (`A_SAT`), the nonlinear resonance has
    three solutions over a range of tone frequencies; the resonator becomes hysteretic and a
    swept $S_{21}$ jumps at a point that depends on the sweep direction. The onset power of
    bifurcation in a power sweep is [`bifurcation_onset_power`](../api/models.md). See
    [S21 model](s21-model.md) and [readout heating](readout-heating.md).

Kinetic-inductance photon scale $n_\mathrm{KI}$ (`n_KI`)
:   Photon scale of the kinetic-inductance nonlinearity: stored energy shifts the resonance by
    $\delta f_\mathrm{r}/f_\mathrm{r} = -\bar n/n_\mathrm{KI}$, so the tone's detuning from it
    grows by $\bar n/n_\mathrm{KI}$. A material and geometry property, large (one photon
    shifts the resonance very little), related to the per-power Swenson parameter by
    $a = Q_\mathrm{r}\bar n_\mathrm{peak}/n_\mathrm{KI}$. See [S21 model](s21-model.md) and
    [readout heating](readout-heating.md).

Ring time
:   The time the resonator field takes to respond to a change, $2Q_\mathrm{r}/\omega =
    Q_\mathrm{r}/(\pi f_\mathrm{r})$ for the field amplitude (µs for MKIDs). It limits the
    pulse rise time. See [IQ inversion](iq-inversion.md).

Cable delay $\tau$ (`tau`, from `phi1`) [s]
:   Group delay of the readout chain, which rotates the phase of $S_{21}$ linearly with
    frequency, $e^{-2\pi i f\tau}$. In the baseline, $\tau = -\varphi_1/(2\pi f_\mathrm{m})$.
    Tens of ns for cryostat wiring. See [S21 model](s21-model.md).

Baseline (`g0, g1, g2, phi0, phi1, f_m`)
:   The smooth complex gain of the readout chain,
    $(g_0 + g_1x_\mathrm{m} + g_2x_\mathrm{m}^2)\,e^{i(\varphi_0 + \varphi_1x_\mathrm{m})}$ with
    $x_\mathrm{m} = (f - f_\mathrm{m})/f_\mathrm{m}$: a quadratic gain polynomial whose three
    coefficients are all in data units, times a linear phase. Divided out by
    [`calibrate_iq`](../api/models.md). See [S21 model](s21-model.md).

IQ mixer
:   The homodyne demodulator of an analog readout: it multiplies the output tone by the drive
    and by a 90°-shifted copy to produce $I$ and $Q$. Imperfections are modelled by the
    amplitude imbalance `alpha`, phase imbalance `beta` [rad] and DC offsets `gamma`, `delta`
    (identity: 1, 0, 0, 0). The mixer `alpha` is unrelated to the kinetic inductance fraction.
    See [S21 model](s21-model.md).

Internal power $P_\mathrm{int}$ (`P_int_dbm`) [W or dBm]
:   The circulating power that drives TLS saturation and heating. mkidtools defines it on
    resonance as $P_\mathrm{int} = 2Q_\mathrm{r}^2P_\mathrm{g}/Q_\mathrm{c} = \omega U$, where
    $P_\mathrm{g}$ is the feedline power *at the device* (source power minus input
    attenuation) and $U$ the stored energy, so that the photon number is
    $\bar n = P_\mathrm{int}/(\hbar\omega^2)$ ([`internal_power_dbm`](../api/models.md)). Some
    papers include an extra factor $1/\pi$; check before comparing numbers. See
    [two-level systems](tls.md).

Photon number $\bar n$
:   Mean number of microwave photons stored in the resonator, $\bar n = U/(\hbar\omega)$. All
    power-dependent physics in mkidtools (TLS saturation, nonlinearity, heating) is written in
    terms of $\bar n$ divided by a scale. See [readout heating](readout-heating.md).

## Superconductivity

Critical temperature $T_\mathrm{c}$ (`T_c`) [K]
:   Temperature at which the film becomes superconducting; 1.2 K for aluminum. MKIDs operate
    at $T\lesssim T_\mathrm{c}/8$.

Gap $\Delta_0$ (`Delta0`, `Delta`) [J or eV]
:   The superconducting energy gap at $T = 0$; breaking a Cooper pair costs $2\Delta$.
    $\Delta(T)$ decreases with temperature and vanishes at $T_\mathrm{c}$
    ([`bcs_gap`](../api/models.md)). About 180 µeV for aluminum. See
    [MKID primer](mkid-primer.md).

`bcs_ratio`
:   $\Delta_0/(k_\mathrm{B}T_\mathrm{c})$. Weak-coupling BCS theory gives
    $\pi e^{-\gamma_\mathrm{E}}\approx 1.764$ (`BCS_RATIO`); real films deviate, so it is a fit
    parameter of the temperature model. See [Mattis–Bardeen conductivity](mattis-bardeen.md).

Dynes broadening $\Gamma$ (`Gamma` [J]; `gamma_ratio` $=\Gamma/\Delta_0$)
:   Phenomenological pair-breaking rate that smears the gap edge and puts states below the
    gap; $\Gamma/\Delta_0\sim10^{-3}$–$10^{-2}$ in disordered films. It explains a frequency
    shift that starts at lower temperature than the loss. See
    [Mattis–Bardeen conductivity](mattis-bardeen.md).

Kinetic inductance $L_\mathrm{k}$; kinetic inductance fraction $\alpha$ (`alpha`)
:   $L_\mathrm{k}$ is the inductance from the inertia of the Cooper pairs. $\alpha =
    L_\mathrm{k}/(L_\mathrm{k} + L_\mathrm{g})$ is the fraction of the total inductance that is
    kinetic: a few percent for thick clean films, near 1 for thin disordered films. It scales
    all superconducting responses: $\delta f_\mathrm{r}/f_\mathrm{r} = -(\alpha/2)\,\delta
    L_\mathrm{k}/L_\mathrm{k}$. See [MKID primer](mkid-primer.md).

Geometric factor $\gamma$ (`gamma_geom`)
:   Exponent of $Z_\mathrm{s}\propto\sigma^{-\gamma}$: 1 for thin films (the default), 1/2 for
    thick films in the local limit, 1/3 in the extreme anomalous limit. Multiplies $\alpha$ in
    the temperature model. See [Mattis–Bardeen conductivity](mattis-bardeen.md).

Quasiparticle; density $n_\mathrm{qp}$ [m$^{-3}$ or µm$^{-3}$]; reduced density $x_\mathrm{qp}$
:   A quasiparticle is an excitation above the gap (half of a broken Cooper pair).
    $n_\mathrm{qp}$ is their number per volume; in equilibrium
    $n_\mathrm{qp}\approx 2N_0\sqrt{2\pi k_\mathrm{B}T\Delta_0}\,e^{-\Delta_0/k_\mathrm{B}T}$
    ([`thermal_qp_density`](../api/models.md)). $x_\mathrm{qp} = n_\mathrm{qp}/(2N_0\Delta_0)$
    is the dimensionless form used in the response formulas. See
    [MKID primer](mkid-primer.md).

Density of states $N_0$ (`N0`) [J$^{-1}$ m$^{-3}$]
:   Single-spin electronic density of states at the Fermi level; about
    $1.7\times10^{10}$ eV$^{-1}\,\mu$m$^{-3}$ for aluminum. [`n0_from_ev_um3`](../api/models.md)
    converts from eV$^{-1}\,\mu$m$^{-3}$. See [proximity effect](proximity-effect.md).

Complex conductivity $\sigma_1$, $\sigma_2$
:   $\sigma = \sigma_1 - i\sigma_2$. $\sigma_1$ is the dissipative part (from quasiparticles),
    $\sigma_2$ the inductive part (from the pairs). The code returns both normalized to the
    normal-state conductivity $\sigma_\mathrm{n}$, with $\sigma_2 > 0$. In thin films
    $\delta f_\mathrm{r}/f_\mathrm{r} = (\alpha/2)\,\delta\sigma_2/\sigma_2$ and
    $\delta(1/Q_\mathrm{i}) = \alpha\,\delta(\sigma_1/\sigma_2)$. See
    [Mattis–Bardeen conductivity](mattis-bardeen.md).

Response coefficients $S_1$, $S_2$; ratio $\beta$
:   Dimensionless loss and frequency response per quasiparticle:
    $\delta(1/Q_\mathrm{i}) = \alpha S_1x_\mathrm{qp}$,
    $\delta f_\mathrm{r}/f_\mathrm{r} = -(\alpha/2)S_2x_\mathrm{qp}$, and $\beta = S_2/S_1$
    (typically 2–4). See [MKID primer](mkid-primer.md) and
    [Mattis–Bardeen conductivity](mattis-bardeen.md).

Proximity effect; minigap
:   In a stack of superconducting and normal (or weaker superconducting) layers in good
    electrical contact, pairing leaks across the interfaces, so each layer has properties
    between those of its isolated material. The minigap is the resulting gap in the
    density of states, smaller than the bulk gap. See [proximity effect](proximity-effect.md).

## Loss and noise mechanisms

Two-level systems (TLS)
:   Atomic-scale defects in amorphous dielectrics (oxides, interfaces) that behave as quantum
    two-level systems and couple to the resonator's electric field. They cause loss and a
    frequency shift that depend on temperature and power, and frequency noise. See
    [two-level systems](tls.md).

TLS strength $F\tan\delta$ (`F_tan_delta`)
:   Product of the filling factor $F$ (fraction of electric energy stored in the TLS-hosting
    dielectric) and the intrinsic loss tangent $\tan\delta$. Equal to the low-temperature,
    low-power TLS loss $1/Q_\mathrm{TLS}$; typically $10^{-6}$–$10^{-3}$. See
    [two-level systems](tls.md).

TLS saturation power $P_\mathrm{c}$ (`Pc_dbm`) [dBm]
:   Internal power at which the TLS loss is reduced by $1/\sqrt2$:
    $1/Q_\mathrm{TLS}\propto 1/\sqrt{1 + P_\mathrm{int}/P_\mathrm{c}}$. Equivalent to a saturation
    photon number $n_\mathrm{c} = P_\mathrm{c}/(\hbar\omega^2)$. See [two-level systems](tls.md).

Readout heating
:   Heating of the quasiparticles by the power the readout tone deposits in them, which raises
    $n_\mathrm{qp}$ and the loss as the readout power increases. In the Rothwarf–Taylor steady
    state used by mkidtools the density ratio $\nu = n_\mathrm{qp}/n_\mathrm{qp0}$ depends on
    $\bar n/n_\mathrm{h}$, where the heating photon scale $n_\mathrm{h}$ (`n_h`) is the photon
    number at which readout generation equals the power-independent generation, and on the
    linear-loss fraction `r` ([`rt_density_ratio`](../api/models.md)). See
    [readout heating](readout-heating.md).

## Pulses and energy resolution

Phase and dissipation coordinates (set a)
:   The two directions in which a photon moves the calibrated IQ point: along the resonance
    circle (phase $\theta$, frequency response) and across it (dissipation $D$, loss response).
    mkidcalculator's analytic form ([`AnalyticCoordinates`](../api/pulses.md)) is
    $\theta = -4Q_\mathrm{r}\kappa\,(y - x)$ and
    $D = -2Q_\mathrm{r}\kappa\,(1/Q_\mathrm{i} - 1/Q_\mathrm{i,fit})$ with
    $\kappa = 1/(1 + 4Q_\mathrm{r}^2x^2)$: the exact inversion of the resonance formula times
    constants, so linear in $\delta y$ and $\delta(1/Q_\mathrm{i})$ at any pulse size and not
    limited to $\pm\pi$. On resonance,
    $\theta\approx 4Q_\mathrm{r}\,\delta f_\mathrm{r}/f_\mathrm{r}$ and
    $D = -2Q_\mathrm{r}\,\delta(1/Q_\mathrm{i})$; both are negative-going for a photon. See
    [MKID primer](mkid-primer.md) and [IQ inversion](iq-inversion.md).

Geometric coordinates $\Theta_1$, $D_1$
:   The angle and the normalized radius of the IQ point about the centre of the fitted
    resonance loop (Zobrist et al. 2021; [`GeometricCoordinates`](../api/pulses.md)). Equal to the
    analytic phase and dissipation for small signals, but they compress and saturate for large
    pulses, because an angle on a circle is bounded. See [IQ inversion](iq-inversion.md).

Exact resonator-state coordinates (set b): `Y`, `X`, `dn`, `Xqp`
:   The pulse channels of [`ExactCoordinates`](../api/pulses.md), relative to the operating
    point and in ppm: `Y` $= 10^6\,\delta(1/Q_\mathrm{i})$ (loss), `X` $= 10^6\,\delta y$
    (frequency), `dn` $= \delta\bar n/\bar n_\mathrm{op}$ (relative change of the stored energy,
    dimensionless) and `Xqp`, which is `X` with the kinetic-inductance shift caused by the change
    of stored energy removed. `Y`, `X` and `Xqp` are positive for a photon. The suffix `_dyn`
    marks the ring-down-corrected versions. Capital `Y` and `X` are channel names, not the
    detunings $y$ and $x$. See [IQ inversion](iq-inversion.md).

Template
:   The average shape of a photon pulse in each coordinate, normalized to unit amplitude and
    estimated from many aligned pulses; the optimal filter is matched to it. See
    [MKID primer](mkid-primer.md).

Mask
:   A per-record cut that removes records that would bias a line: a second photon before the
    trigger (pre-pulse rms), a second photon after it (post-pulse slope), or a peak at the wrong
    time or depth. In the reduction products each is a boolean array `mask_<name>`
    (`True` = keep), and `mask_final` is their AND. See
    [tutorial 5](../tutorials/05_analog_pulses_energy_resolution.ipynb).

Prologue
:   The records at the start of a pulse run that were taken before the light source was on.
    They are dark counts and other background events, flagged in `is_prologue` and left out of
    the template and the lines.

Photopeak
:   The main peak of the pulse-height (or energy) histogram of a single-wavelength run: the
    photons fully absorbed in the inductor, as opposed to background and partially absorbed
    events. Its width sets the resolving power.

Noise PSD $J(f)$
:   Power spectral density of the noise in each coordinate (and cross spectra between
    coordinates), one-sided, in coordinate units squared per Hz (e.g. rad$^2$/Hz), computed
    with Welch's method as in mkidcalculator ([`PSDAccumulator`](../api/pulses.md)). See
    [MKID primer](mkid-primer.md).

Optimal filter
:   The linear filter that estimates the pulse amplitude with minimum variance, weighting each
    frequency by template power over noise power; its variance is
    $\sigma_A^{-2} = 4\int_0^\infty\lvert\tilde s\rvert^2/J\,df$
    ([`make_filter_bank`](../api/pulses.md)). It is a noise-weighted matched filter for one
    amplitude, which the MKID and TES literature often calls a Wiener filter. A *2-D filter*
    uses two coordinates at once with their $2\times2$ noise matrix. See
    [MKID primer](mkid-primer.md).

Response $r$ (`resp_<set>_<filter>`)
:   The output of an optimal filter for one record: the pulse amplitude in units of the unit
    template, e.g. the phase depth in radians. The template keeps the pulse's sign (its phase
    minimum is −1), so a photon gives a positive response even though the phase and dissipation
    go negative.
    In the reduction products, `resp_a_phase` is the 1-D phase filter of set (a), `resp_a_2d` its
    2-D filter, `resp_b_Xqp` and `resp_b_2d` the same for set (b); the response variance is
    `meta["filter_variance"][set][filter]`.

Energy calibration $E(r)$
:   Map from filter response $r$ to photon energy, built from lines of known energy
    ([`make_calibration`](../api/pulses.md) in `mkidtools.pulses.calibration`, or the
    mkidcalculator port [`energy_calibration`](../api/pulses.md)).

Resolving power $R = E/\Delta E$
:   Photon energy divided by the full width at half maximum of the measured line,
    $\Delta E = 2\sqrt{2\ln2}\,\sigma_E$. [`kde_fwhm_fast`](../api/pulses.md) (with
    [`bootstrap_R`](../api/pulses.md) for the error) measures the width from the calibrated
    energies; [`noise_limited_R`](../api/pulses.md) predicts $R$ from the filter variance.
    [`resolving_power`](../api/pulses.md) and
    [`noise_limited_resolving_power`](../api/pulses.md) are the mkidcalculator ports of the same
    two quantities and give the same $R$. The Fano limit is
    $R_\mathrm{Fano} = (1/2.355)\sqrt{\eta E/(F\Delta)}$ with $\eta\approx0.6$ and
    $F\approx0.2$. See [MKID primer](mkid-primer.md).

Pair-breaking efficiency $\eta$; Fano factor $F$
:   $\eta\approx 0.6$ is the fraction of an absorbed photon's energy that ends up in
    quasiparticles, $N_\mathrm{qp}\approx\eta E/\Delta$. $F\approx0.2$ is the ratio of the
    variance of $N_\mathrm{qp}$ to its Poisson value. See [MKID primer](mkid-primer.md).

## Fitting and statistics

Reduced chi-square $\chi^2_\nu$ (`redchi`)
:   The sum of squared, noise-weighted residuals divided by the degrees of freedom $\nu$ (data
    values minus free parameters). Close to 1 when the model describes the data and the noise
    estimate is right; for one fit it scatters around 1 by about $\sqrt{2/\nu}$. Much larger
    values mean the model misses something or the noise is underestimated. See
    [Fitting tips](../how-to/fitting-tips.md).

Pull
:   (fitted value − true value) / uncertainty. With simulated data the true value is known, and
    if the uncertainties are right the pulls of many fits follow a standard normal distribution
    (mean 0, standard deviation 1). See
    [tutorial 1](../tutorials/01_s21_resonator_fit.ipynb).

AIC (Akaike information criterion)
:   A fit statistic that rewards a lower $\chi^2$ and penalises extra parameters; lmfit computes
    it as $N\ln(\chi^2/N) + 2k$ for $N$ data values and $k$ free parameters. `fit_s21` with
    `nonlinear=True` keeps the nonlinear fit only if it lowers the AIC (`fit.nonlinear` says
    which fit was kept). The power-sweep model ladder ranks models by the similar BIC,
    $N\ln(\chi^2/N) + k\ln N$, which penalises extra parameters more.

## In the code

- [`fit_s21`](../api/fitting.md), [`s21_model`](../api/models.md): resonator parameters.
- [`fit_resonator_sweep`](../api/fitting.md): fit $f_\mathrm{r}(T, P)$ and $Q_\mathrm{i}(T, P)$
  to the Mattis–Bardeen + TLS model (`bcs_ratio`, `gamma_ratio`, `alpha`, `F_tan_delta`,
  `Pc_dbm`).
- [`internal_power_dbm`](../api/models.md), [`photon_number`](../api/models.md),
  [`stored_energy`](../api/models.md): power and photon-number conversions.
- [`AnalyticCoordinates`](../api/pulses.md), [`ExactCoordinates`](../api/pulses.md),
  [`GeometricCoordinates`](../api/pulses.md), [`make_filter_bank`](../api/pulses.md): pulse
  coordinates and optimal filters.
- [`make_calibration`](../api/pulses.md), [`kde_fwhm_fast`](../api/pulses.md),
  [`bootstrap_R`](../api/pulses.md), [`noise_limited_R`](../api/pulses.md): energy calibration
  and resolving power, as in tutorial 5 (the mkidcalculator ports are
  [`energy_calibration`](../api/pulses.md), [`resolving_power`](../api/pulses.md) and
  [`noise_limited_resolving_power`](../api/pulses.md)).

## References

- [Zmuidzinas (2012)](../references.md#zmuidzinas2012): J. Zmuidzinas, Superconducting
  microresonators: physics and applications, Annu. Rev. Condens. Matter Phys. 3, 169.
- [Zobrist (2022)](../references.md#zobrist2022thesis): N. Zobrist, *Improving the Resolving
  Power of Ultraviolet to Near-Infrared Microwave Kinetic Inductance Detectors*, PhD thesis,
  University of California, Santa Barbara (2022).
- [Gao (2008)](../references.md#gao2008thesis): J. Gao, *The Physics of Superconducting
  Microwave Resonators*, PhD thesis, California Institute of Technology (2008).
