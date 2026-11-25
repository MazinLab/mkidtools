# Relation to mkidcalculator

This page is for readers who have used N. Zobrist's
[mkidcalculator](https://github.com/zobristnicholas/mkidcalculator). It lists which mkidtools
function corresponds to which mkidcalculator function, which conventions the two packages share,
and where mkidtools deliberately does something different. Read it before comparing numbers from
the two packages, or when moving an analysis from one to the other.

## Where the code comes from

mkidtools builds on four packages by Nicholas Zobrist:

- **mkidcalculator** (GPL-3.0): resonator loop fitting, temperature models, noise spectra, optimal
  filters and energy resolution. A large part of mkidtools is a port of this code: the IQ-mixer
  $S_{21}$ model and its calibration, most of the photon-pulse chain in `mkidtools.pulses`, the
  readers for analog-readout data, and the parameterisation of the temperature fit.
- **loopfit** (MIT): a C++ implementation of the same $S_{21}$ model. `mkidtools.models.s21`
  follows the structure of its model functions and shares its parameter names.
- **superconductivity** (MIT): the Mattis–Bardeen conductivity and gap functions that
  mkidcalculator calls. The Dynes conductivity in `mkidtools.models.conductivity` and the gap
  table in `mkidtools.models.gap` were written after it.
- **analogreadout** (GPL-3.0): the acquisition software that writes the analog-readout files that
  `mkidtools.io.analog_readout` reads. mkidtools contains none of its code.

All source links on this page point at fixed commits: mkidcalculator 0.10.1, commit
[`b6cfda7`](https://github.com/zobristnicholas/mkidcalculator/tree/b6cfda7ad351d71f78b1a99483402d0ec5c39c84),
and loopfit commit
[`300216b`](https://github.com/zobristnicholas/loopfit/tree/300216b0212b57abb8a240a596887bbd14772bea).
The module docstrings of mkidtools name the mkidcalculator functions each module follows, with
links to the source lines, in their `References` sections.

!!! note "Licensing"
    mkidcalculator is distributed under the GNU General Public License v3.0 (its `LICENSE` file
    and `setup.py` at the commit above). mkidtools is also distributed under the GNU General
    Public License v3.0 (`license = "GPL-3.0-only"` in `pyproject.toml`, full text in `LICENSE`).
    The file `THIRD_PARTY_NOTICES.md` in the repository lists the parts adapted from
    mkidcalculator and keeps the MIT notices of loopfit and superconductivity. It states that
    mkidtools as a whole is GPL-3.0 because parts of it derive from GPL-3.0 code.

## Function map

Links in the right-hand column go to the API page that documents the function.

### Loop (S21) fitting

| mkidcalculator | mkidtools | Relation |
|---|---|---|
| `models.S21.baseline`, `.resonance`, `.mixer`, `.mixer_inverse`, `.model` | [`baseline`, `resonance`, `mixer`, `mixer_inverse`, `s21_model`](../api/models.md) (`mkidtools.models.s21`) | same equations; the mixer has the same order of floating-point operations |
| `models.S21.x` (Swenson detuning) | [`solve_nonlinear_detuning`](../api/models.md) for a sweep; [`LoopParams.x_bias`](../api/pulses.md) at a single tone | same cubic and branch rule, different solver for sweeps |
| `models.nonlinearity.swenson` | [`swenson_y_increasing`](../api/pulses.md) (`mkidtools.pulses.loop`) | scalar port of the increasing-sweep branch |
| `models.S21.calibrate(center=False)` | [`calibrate_iq`](../api/models.md), [`LoopParams.calibrate`](../api/pulses.md); for VNA data without a mixer, [`strip_baseline`](../api/fitting.md) | same operation: undo the mixer, divide by the baseline |
| `models.S21.guess` | [`guess_s21_params`](../api/fitting.md), [`guess_mixer_imbalance`](../api/fitting.md) | different algorithm (see below) |
| `experiments.basic_fit`, `Loop.lmfit`, `Loop.loopfit` | [`fit_s21`](../api/fitting.md) | same model and residual layout |
| `experiments.multiple_fit` (with `linear_fit`, `nonlinear_fit`) | `fit_s21(..., nonlinear=True)` | linear fit, then nonlinear refit, chosen by AIC |
| `experiments.basic_fit` on many loops in parallel | `fit_s21_many` (`mkidtools.fitting.batch`) | process pool over a list of sweeps |
| `models.utils._compute_sigma` | `fit_s21(..., sigma=...)` | different noise estimator (see below) |

### Temperature and power dependence

| mkidcalculator | mkidtools | Relation |
|---|---|---|
| `models.Fr.model`, `models.Qi.model`, `models.Joint` | [`predict_fr_qi`](../api/models.md) (`mkidtools.models.temperature_model`) | same physics, different reference point (see below) |
| `Resonator.lmfit` with `Fr`/`Qi`/`Joint` | [`fit_resonator_sweep`](../api/fitting.md) | joint fit of $f_\mathrm{r}$ and $1/Q_\mathrm{i}$ |
| `Fr.two_level_systems`, `Qi.two_level_systems` | [`tls_frequency_shift`, `tls_inverse_q`](../api/models.md) (`mkidtools.models.tls`) | same loss term; the shift differs by a constant (see below) |
| `Fr.mattis_bardeen`, `Qi.mattis_bardeen` (through `superconductivity`) | [`complex_conductivity`](../api/models.md), [`bcs_gap`](../api/models.md) | Dynes–Mattis–Bardeen integrals; the gap equation differs (see below) |

### Data I/O

| mkidcalculator | mkidtools | Relation |
|---|---|---|
| `io.data.AnalogReadoutLoop` | [`read_sweep`, `AnalogSweep`](../api/io.md) | same file format; data returned unchanged, frequencies in Hz |
| `io.data.AnalogReadoutNoise` | [`read_noise`, `AnalogNoise`](../api/io.md) | same file format |
| `io.data.AnalogReadoutPulse` | [`AnalogPulseFile`](../api/io.md), [`AnalogPulseSource`](../api/pulses.md) | same file format, read in blocks |
| `Loop.from_file` with pulse and noise files | [`build_manifest`](../api/io.md) | pairs runs by acquisition timestamp |
| `io.utils.ev_nm_convert` | `wavelength_to_energy_ev` (`mkidtools.io.analog_readout`) | $E = hc/\lambda$ |
| loop-fit parameter dictionaries | [`LoopParams.from_mkc`](../api/pulses.md), `MKC_TO_PACKAGE` (`mkidtools.io.analog_readout`) | name and unit conversion |

### Pulse analysis

| mkidcalculator | mkidtools | Relation |
|---|---|---|
| `S21.phase_and_dissipation(form='analytic')` | [`AnalyticCoordinates`](../api/pulses.md) | identical formulas |
| `S21.phase_and_dissipation(form='geometric')` | [`GeometricCoordinates`](../api/pulses.md) | same loop-centred coordinates, phase referenced differently |
| `Noise.compute_psd` | [`PSDAccumulator`](../api/pulses.md) (`mkidtools.pulses.filters`) | same Welch settings and cross-spectrum order |
| `Pulse.make_filters` | [`make_filter_bank`](../api/pulses.md) | same 1-D and 2-D filters and variances |
| `Pulse.apply_filter`, `Pulse.compute_responses('optimal_filter')` | [`circular_responses`](../api/pulses.md); sub-sample readouts in `mkidtools.pulses.readout` | same result, computed with FFTs |
| `Pulse.characterize_traces`, `Pulse.mask_*` | [`peak_metrics`, `global_peak_offset`, `prepulse_postpulse_metrics`, `apply_masks`](../api/pulses.md) | same metrics and mask rule, vectorised |
| `Pulse.make_template` | template passes of [`reduce_pulse_file`](../api/pulses.md) (helpers in `mkidtools.pulses.template`) | same two-pass template |
| `Loop.process_pulses` and the steps above | `reduce_pulse_file(..., ReductionSettings.mkc())` | whole chain with mkidcalculator's settings |
| `Loop.compute_energy_calibration` | [`energy_calibration`](../api/pulses.md) (`mkidtools.pulses.resolution`) | identical |
| `Pulse.compute_spectrum(adaptive=False)`, `Pulse._compute_fwhm`, `Pulse.resolving_power` | [`kde_fwhm`, `resolving_power`](../api/pulses.md); fast version `kde_fwhm_fast` (`mkidtools.pulses.calibration`) | identical for the fixed-bandwidth KDE |
| `io.utils.quadratic_spline_roots` | `quadratic_spline_roots` (`mkidtools.pulses.resolution`) | identical |

## Shared conventions

### The S21 model and its parameter names

Both packages fit the same model of the measured transmission,

$$
S_{21}(f) = \mathrm{mixer}\!\left[\Big(g_0 + g_1 x_\mathrm{m} + g_2 x_\mathrm{m}^2\Big)\,
e^{i(\phi_0 + \phi_1 x_\mathrm{m})}\;
\frac{Q_\mathrm{c} + 2iQ_\mathrm{i}Q_\mathrm{c}(x + x_\mathrm{a})}
     {Q_\mathrm{i} + Q_\mathrm{c} + 2iQ_\mathrm{i}Q_\mathrm{c}\,x}\right],
\qquad x_\mathrm{m} = \frac{f - f_\mathrm{m}}{f_\mathrm{m}},
$$

the asymmetric notch resonance of Khalil et al. (2012) times a polynomial gain and a linear phase
(the cable delay), as derived in Appendix B of Zobrist (2022). The [S21 model](s21-model.md) page
explains each factor. The parameter names map as follows
(mkidcalculator `S21.guess`, `models/s21.py`
[L499–526](https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/s21.py#L499-L526);
loopfit `src/loopfit/ceres_fit.hpp`
[L29–110](https://github.com/zobristnicholas/loopfit/blob/300216b0212b57abb8a240a596887bbd14772bea/src/loopfit/ceres_fit.hpp#L29-L110)):

| mkidcalculator / loopfit | mkidtools | Meaning |
|---|---|---|
| `f0` [GHz] | `f_r` [Hz] | low-power resonance frequency |
| `qi`, `qc` | `Q_i`, `Q_c` | internal and coupling quality factors (both real) |
| `q0` (derived) | `Q` (derived in `fit_s21`), `LoopParams.Q_r` | loaded quality factor |
| `xa` | `x_a` | asymmetry from impedance mismatch |
| `a_sqrt`, `a` (derived) | `a` | Swenson nonlinearity parameter |
| `gain0`, `gain1`, `gain2` | `g0`, `g1`, `g2` | gain polynomial |
| `phase0`, `phase1` | `phi0`, `phi1` | phase offset and linear phase slope [rad] |
| `phase2` | not supported | quadratic phase (off by default in mkidcalculator, absent in loopfit) |
| `fm` [GHz] | `f_m` [Hz] | band centre, fixed |
| `tau` [ns] (derived) | `tau` [s] (derived) | cable delay $-\phi_1/(2\pi f_\mathrm{m})$ |
| `fr` (derived) | none | $f_0(1 - a/q_0)$, near the frequency of the deepest point of a nonlinear loop |
| `alpha`, `beta`, `gamma`, `delta` | same names | mixer amplitude imbalance, phase imbalance [rad], I and Q offsets |

The only unit difference is that mkidcalculator works in GHz (so its `tau` is in ns) and
mkidtools in Hz (so `tau` is in seconds). For a uniform frequency grid the band centres agree:
mkidcalculator takes the median of the frequencies, mkidtools the mean of the two end points.

### Detuning sign and quality factors

Both packages use the generator detuning $x = (f - f_\mathrm{r})/f_\mathrm{r}$, positive above
resonance. A photon lowers $f_\mathrm{r}$, so at a fixed readout tone it increases $x$. The loaded
quality factor is $Q = (1/Q_\mathrm{i} + 1/Q_\mathrm{c})^{-1}$ in both. $Q_\mathrm{c}$ is real; the
asymmetry is carried entirely by $x_\mathrm{a}$. With nonlinearity, $x$ is replaced by the root
$y/Q$ of the Swenson cubic

$$
4y^3 - 4y_0\,y^2 + y - (y_0 + a) = 0, \qquad y_0 = Q\,\frac{f - f_\mathrm{r}}{f_\mathrm{r}},
$$

with the smallest real root on an increasing-frequency sweep and the largest on a decreasing one
(Swenson et al. 2013; mkidcalculator `models/nonlinearity.py`
[L4–52](https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/nonlinearity.py#L4-L52)).
Bifurcation sets in at $a = 4\sqrt{3}/9 \approx 0.770$.

### Gain, cable delay and the IQ mixer

The mixer model is the same in both packages (mkidcalculator `models/s21.py`
[L120–161](https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/s21.py#L120-L161)):

$$
I_\mathrm{m} = I + \gamma, \qquad Q_\mathrm{m} = \alpha\,(I\sin\beta + Q\cos\beta) + \delta .
$$

As in mkidcalculator's `basic_fit`, the I/Q offset $\gamma + i\delta$ of analog-readout data is the
mean of the sweep's `z_offset` record and is held fixed unless `fit_offset=True`. mkidtools
exposes this mean as `AnalogSweep.iq_offset`; pass it to `fit_s21(..., iq_offset=...)`. At the
default values $\alpha = 1$, $\beta = \gamma = \delta = 0$ the mixer is the identity, which is
the right model for VNA data. Calibrating a pulse or noise record means undoing the mixer and
dividing by the baseline at the tone frequency (mkidcalculator `S21.calibrate`, `models/s21.py`
[L164–190](https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/s21.py#L164-L190));
`calibrate_iq` does the same, with the sweep's fit parameters.

### Phase and dissipation

`AnalyticCoordinates` reproduces mkidcalculator's analytic form (`models/s21.py`
[L310–331](https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/s21.py#L310-L331))
term by term. With $z$ the calibrated $S_{21}$, $x$ the Swenson detuning at the readout tone and
$\kappa = 1/(1 + 4Q^2x^2)$:

$$
\begin{aligned}
\text{phase} &= -4Q\kappa\left[\frac{\operatorname{Im}z + 2Q_\mathrm{c}x_\mathrm{a}(\operatorname{Re}z - 1)}{2Q_\mathrm{c}\,\vert 1 - z\vert^2} - x\right],\\
\text{dissipation} &= -2Q\kappa\left[\frac{\operatorname{Re}z - \vert z\vert^2 + 2Q_\mathrm{c}x_\mathrm{a}\operatorname{Im}z}{Q_\mathrm{c}\,\vert 1 - z\vert^2} - \frac{1}{Q_\mathrm{i}}\right].
\end{aligned}
$$

The brackets are the changes $\delta x$ and $\delta(1/Q_\mathrm{i})$ obtained by solving the loop
equation for the instantaneous state, so a photon pulse is negative-going in both channels. Both
are dimensionless (the phase is in radians). mkidtools records this sign as `polarity = -1` and
uses it when normalising templates. The exact coordinates of
[`ExactCoordinates`](../api/pulses.md) ([IQ inversion](iq-inversion.md)) are related to these by
constant scales and offsets, but are expressed in ppm and are positive-going.

### Noise spectra

`PSDAccumulator` uses the settings of mkidcalculator's `Noise.compute_psd` (`io/noise.py`
[L344–424](https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/io/noise.py#L344-L424)):
`scipy.signal.welch` and `csd` with a Hann window, 50 % overlap, constant detrending and
`scaling='density'`, one-sided, averaged over noise records. The spectra are therefore one-sided
power spectral densities in (channel unit)²/Hz, for example rad²/Hz for phase. The cross spectrum
is $S_{01} = \langle C_0 C_1^*\rangle$ (mkidcalculator's `pd_psd = csd(d, p)`, following Gao's
thesis), and the noise matrix at each frequency is

$$
J(f) = \begin{pmatrix} S_{00} & S_{01} \\ S_{01}^* & S_{11} \end{pmatrix}.
$$

The segment length must equal the filter length. mkidcalculator enforces this in
`Pulse.make_filters`; mkidtools computes the spectra at each filter length it needs.

### Optimal filter

`make_filter_bank` reproduces `Pulse.make_filters` (`io/pulse.py`
[L594–652](https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/io/pulse.py#L594-L652)).
With $T_k$ the real FFT of the template at frequency bin $k$:

- the 2-D filter uses the template normalised by $\vert e_0 + e_1\vert$, where $e_c$ is the pulse
  extreme (the minimum) of channel $c$, and solves $J_k^{\mathsf T}F_k = T_k^*$ for $k \ge 1$, with
  $F_0 = 0$;
- the 1-D filter of channel $c$ uses $t_c/\vert e_c\vert$ and $F_k = T_k^*/S_{cc}(k)$, $F_0 = 0$;
- the variance of the amplitude estimate is $\sigma^2 = f_\mathrm{s} L / \big(4\,\mathrm{Re}\sum_k F_k T_k\big)$,
  with $f_\mathrm{s}$ the sample rate and $L$ the filter length;
- the time-domain filter is scaled so that the filtered template peaks at 1, so a pulse $A$ times
  the template has response $A$ and $\sigma^2$ is the response variance.

The response of a trace is the maximum of the filtered record, with no search window
(mkidcalculator `Pulse.compute_responses`, `io/pulse.py`
[L868–970](https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/io/pulse.py#L868-L970)).
Because the 2-D template is normalised by the sum of both extremes, a 2-D response is in units of
"phase plus dissipation" pulse height.

### Energy calibration and resolving power

The calibration is a quadratic not-a-knot spline through the point (0, 0) and the median
response of each single-wavelength run, sorted by response (mkidcalculator
`Loop.compute_energy_calibration`, `io/loop.py`
[L1017–1051](https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/io/loop.py#L1017-L1051)).
`energy_calibration` builds the same spline.

The resolving power is $R = E/\mathrm{FWHM}$, where $E$ is the line energy and the FWHM is read
from a Gaussian kernel density estimate of the calibrated energies (`io/pulse.py`
[L1233–1339](https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/io/pulse.py#L1233-L1339)).
The kernel bandwidth factor is Scott's rule with a robust width,
$b = n^{-1/5}\,\sigma_\mathrm{MAD}/\sigma$, where $\sigma_\mathrm{MAD}$ is the median absolute
deviation divided by $\Phi^{-1}(0.75)$ and $\sigma$ the sample standard deviation. The peak is the
highest stationary point of a cubic spline through the density, and the FWHM is the distance
between the two half-maximum crossings closest to it. `kde_fwhm` and `resolving_power` follow
this step by step; `kde_fwhm_fast` evaluates the same kernel by linear binning, agrees to better
than 0.2 % and is about 100 times faster.

### Temperature models

mkidcalculator's `Fr` and `Qi` models and mkidtools' `predict_fr_qi` contain the same three
pieces: the Dynes-broadened Mattis–Bardeen response, a TLS term and a constant loss
([Mattis–Bardeen](mattis-bardeen.md), [TLS](tls.md)). The parameters map as follows:

| mkidcalculator | mkidtools | Note |
|---|---|---|
| `f0` | `f_r_base` | $f_\mathrm{r}$ at $T = 0$ there, at the reference data point here |
| `tc` | `T_c` | |
| `bcs` | `bcs_ratio` | $\Delta_0/(k_\mathrm{B}T_\mathrm{c})$; equal only as $\Gamma \to 0$ (see below) |
| `scaled_alpha`, `alpha` | `scaled_alpha`, `alpha` | same map $s = \tan[\pi(\alpha - 1/2)]$ |
| `dynes_sqrt`, `dynes` | `gamma_sqrt`, `gamma_ratio` | $\Gamma/\Delta_0 = s^2$, started at 0.01 in both |
| `fd` (fitted as `fd_scaled`) | `F_tan_delta` | TLS filling factor times loss tangent |
| `pc` | `Pc_dbm` | saturation power [dBm]; a different power is meant (see below) |
| `q0_inv` | `Q_i_floor_inv` | constant loss |

The square-root and tangent maps keep $\Gamma \ge 0$ and $0 < \alpha < 1$ without hard bounds
(mkidcalculator `models/fr.py`
[L257–283](https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/fr.py#L257-L283)).

## Deliberate differences

### Loop fitting

- **Starting values.** `guess_s21_params` estimates the cable delay from the phase of the outer
  5 % of the sweep, finds the deepest point of the normalised magnitude inside the inner 80 %, and
  takes $Q$ from the half-power bandwidth and $Q_\mathrm{c}$ from the dip depth. It has no
  Savitzky–Golay smoothing option.
- **Mixer imbalance.** mkidcalculator starts $(\alpha, \beta)$ from an imbalance calibration
  recording, or from keywords, and holds them fixed by default (`fit_imbalance=False`).
  `fit_s21(..., mixer=True)` frees both, starting from a direct least-squares ellipse fit to the
  loop (`guess_mixer_imbalance`, Halíř and Flusser 1998), with $\beta$ bounded to the start
  $\pm\pi/2$ as in mkidcalculator.
- **Nonlinearity.** mkidcalculator fits `a_sqrt` without bounds; mkidtools fits `a` directly in
  $[0, a_\mathrm{max}]$ with $a_\mathrm{max} = 0.77$ by default. The linear fit always runs first;
  the nonlinear refit, started at $a = 0.01$ (or from several starts with
  `robust_nonlinear=True`), replaces it only if it lowers the AIC.
- **Branch selection.** mkidcalculator infers the sweep direction from the order of the first two
  frequencies. `resonance` and `s21_model` take a `forward_sweep` argument instead, and
  `fit_s21` always uses the forward (increasing-frequency) branch.
- **Fit strategy.** mkidcalculator's `multiple_fit` refits each loop from neighbouring
  temperatures and powers and keeps the result with the lowest AIC (`io/utils.py`
  [L329–335](https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/io/utils.py#L329-L335)).
  `fit_s21` fits each sweep on its own; [`fit_power_sweep`](../api/fitting.md) fits all powers of
  one resonator jointly with a [readout-heating](readout-heating.md) model.
- **Bounds.** mkidtools bounds $Q_\mathrm{i}$ and $Q_\mathrm{c}$ to $[10^2, 10^8]$ and
  $x_\mathrm{a}$ to $\pm 0.01$; mkidcalculator uses $[1, 10^8]$ and leaves $x_\mathrm{a}$ free.
- **Noise weights.** mkidcalculator weights the I and Q residuals by the standard deviations of
  the quietest detrended 10-point window (`models/utils.py`
  [L28–43](https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/utils.py#L28-L43)).
  mkidtools estimates the white-noise level from second differences in the outer quarters of the
  band: one value for both quadratures by default, separate values for $I$ and $Q$ with
  `mixer=True`. The minimum over many windows is biased low, so mkidcalculator's $\chi^2$ tends
  to come out larger. Compare $\chi^2$ values only between fits that used the same estimator.

### Temperature models

- **Reference point.** mkidcalculator references the frequency shift to $T = 0$ with the thin-film
  form $-\tfrac{\alpha}{2}\,\mathrm{Im}(1/\sigma - 1/\sigma_0)/\mathrm{Im}(1/\sigma_0)$ (`models/fr.py`
  [L28–72](https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/fr.py#L28-L72)).
  mkidtools uses $\tfrac{\alpha\gamma}{2}[\sigma_2(T)/\sigma_2(T_0) - 1]$ referenced to a measured
  data point $T_0$ (the coldest, after sorting), which avoids assuming that the coldest point is
  already at the $T = 0$ limit. The two agree to first order in $\sigma_1/\sigma_2$ and in the
  shift. The loss term $\alpha\sigma_1/\sigma_2$ is the same, but mkidtools subtracts its value at
  $T_0$ and lets `Q_i_floor_inv` absorb the constant.
- **Gap equation.** Through the `superconductivity` package, mkidcalculator solves a gap
  equation in which $\Gamma$ enters the self-consistency, and its `bcs` relates the $\Gamma = 0$
  gap to the $\Gamma = 0$ transition temperature (superconductivity `gap_functions.py`
  [L290–315](https://github.com/zobristnicholas/superconductivity/blob/1a87c7dbc540652ead6e1803ecae243c5728c4ac/src/superconductivity/gap_functions.py#L290-L315)).
  mkidtools uses the BCS gap $\Delta(T)$ and puts $\Gamma$ only in the density of states, with
  `bcs_ratio` $= \Delta_0/(k_\mathrm{B}T_\mathrm{c})$. The fitted gap ratios agree only as
  $\Gamma/\Delta_0 \to 0$.
- **Residual.** mkidcalculator's `Qi` residual is in $Q_\mathrm{i}$; `fit_resonator_sweep` fits
  $f_\mathrm{r}$ and $1/Q_\mathrm{i}$ in one residual, with uncertainties `f_r_err` and `Q_i_err`
  (the latter on $1/Q_\mathrm{i}$).
- **What is free by default.** mkidcalculator's `Fr.guess` frees $\alpha$ and the gap ratio by
  default and holds $\Gamma$ fixed. `fit_resonator_sweep` holds $\alpha$, `bcs_ratio`, $T_\mathrm{c}$
  and `f_r_base` fixed unless you pass `fit_alpha`, `fit_bcs_ratio`, `fit_T_c` or `fit_f_r_base`,
  and $\Gamma$ is always free.
- **TLS power.** mkidcalculator's `pc` is compared with each loop's power at the resonator input
  (a relative number unless the power calibration was set). mkidtools converts the VNA power,
  minus `input_attenuation_dB`, into the internal circulating power with
  [`internal_power_dbm`](../api/models.md), so `Pc_dbm` is an internal power. By default
  (`fit_pc=False`) mkidcalculator sets `pc` to infinity, i.e. no saturation. In a
  temperature-only fit mkidtools holds `Pc_dbm` at its starting value (−90 dBm by default) and
  warns that $F\tan\delta$ and $P_\mathrm{c}$ are then degenerate.
- **TLS frequency shift.** The loss term $F\tan\delta\,\tanh(hf/2k_\mathrm{B}T)/\sqrt{1 + P/P_\mathrm{c}}$
  is identical. In the frequency shift, mkidcalculator uses the bracket
  $\mathrm{Re}\,\psi(\tfrac12 + iy) - \ln(2\pi y)$ with $y = hf/(2\pi k_\mathrm{B}T)$ (`models/fr.py`
  [L74–107](https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/models/fr.py#L74-L107)),
  and mkidtools uses $\mathrm{Re}\,\psi(\tfrac12 + iy) - \ln y$, which tends to zero as
  $T \to 0$. The two differ by the constant $(F\tan\delta/\pi)\ln 2\pi$, multiplied by the
  saturation factor $1/\sqrt{1 + P/P_\mathrm{c}}$. At a single power the reference frequency
  absorbs it. In a fit over several powers it acts as a power-dependent offset, so `fd` and `pc`
  from mkidcalculator are not directly comparable with `F_tan_delta` and `Pc_dbm`.

### Pulse analysis

`ReductionSettings.mkc()` reproduces mkidcalculator's choices: filter and template length 1000
samples (mkidcalculator's `shrink=3000` on 4000-sample records), centred on the record, a template
built from all masked traces, and the maximum of the filtered record as the response. The default
`ReductionSettings()` differs in the following ways:

- records are streamed in blocks and never all held in memory; the metrics are vectorised, and the
  aligned template is summed in the frequency domain;
- filters are applied with length-$N$ FFTs over the whole record, which equals mkidcalculator's
  wrap-padded convolution, and arrival times are refined between samples;
- traces from the dark-count prologue before the source turns on are kept out of the template, and
  the production filter length is chosen from the pulse decay instead of being fixed by `shrink`;
- the mask windows can be placed for any record length and scaled to each run's pulse depth and
  noise (`MaskSettings.for_record`, `RelativeMaskRule`);
- further coordinates (exact resonator state, loop-centred $\Theta_1$/$D_1$), sub-sample readouts,
  re-filtering with frozen filters, a pre-trigger operating-point correction and an energy-blind
  calibration chain (`mkidtools.pulses.calibration`) are added.

Three further points matter when comparing numbers:

- **KDE.** mkidcalculator's `compute_spectrum` uses an adaptive-bandwidth kernel by default
  (`adaptive=True`). mkidtools implements only the fixed-bandwidth path, so compare with
  `compute_spectrum(adaptive=False)`.
- **Geometric phase.** `GeometricCoordinates` uses the same loop centre and radius as
  mkidcalculator's `form='geometric'`, but references the phase to the measured operating point
  (the mean of the noise record) instead of the model point at the tone. The two phases differ by
  a constant.
- **Pairing pulses with noise.** mkidcalculator's `Loop.add_pulses` sorts pulse runs by tone and
  energy, `Loop.add_noise` sorts noise runs by tone only, and `process_pulses` pairs them by list
  position (`io/loop.py`
  [L734](https://github.com/zobristnicholas/mkidcalculator/blob/b6cfda7ad351d71f78b1a99483402d0ec5c39c84/mkidcalculator/io/loop.py#L734)).
  With several runs at one tone, check which noise run each pulse run was given.
  `build_manifest` pairs them by acquisition timestamp.

### Not ported

mkidtools has no equivalent of mkidcalculator's pulse-shape fits (`Pulse.fit_traces` and the
`optimal_fit` response types), the adaptive KDE, MCMC loop fits (`Loop.emcee`), the wide-sweep
loaders (mkidtools finds resonators with [`find_resonators`](../api/resonator_id.md) instead) or
the legacy data formats.

## Moving a fit from mkidcalculator

A loop fit from mkidcalculator (an `lmfit.Parameters` object, or any mapping of its names) can be
converted directly:

```python
from mkidtools.pulses import LoopParams

loop = LoopParams.from_mkc(params)   # GHz -> Hz, a_sqrt -> a, mkidcalculator names -> mkidtools names
s21_cal = loop.calibrate(z, f_tone)  # same as S21.calibrate(params, z, f, center=False)
```

`from_mkc` refuses a fit with a nonzero `phase2`, because the mkidtools baseline has no quadratic
phase term.

## In the code

- [`s21_model`, `baseline`, `resonance`, `mixer`, `mixer_inverse`, `calibrate_iq`](../api/models.md) (`mkidtools.models.s21`): the shared $S_{21}$ model.
- [`solve_nonlinear_detuning`](../api/models.md) (`mkidtools.models.nonlinearity`): Swenson detuning on a sweep.
- [`fit_s21`, `guess_s21_params`, `guess_mixer_imbalance`](../api/fitting.md) (`mkidtools.fitting.s21_fit`): loop fitting.
- [`fit_resonator_sweep`](../api/fitting.md) (`mkidtools.fitting.sweep_fit`) and [`predict_fr_qi`](../api/models.md) (`mkidtools.models.temperature_model`): temperature and power dependence.
- [`tls_frequency_shift`, `tls_inverse_q`, `internal_power_dbm`](../api/models.md) (`mkidtools.models.tls`): TLS terms.
- [`read_sweep`, `read_noise`, `AnalogPulseFile`, `build_manifest`](../api/io.md) (`mkidtools.io.analog_readout`): analog-readout files.
- [`LoopParams`](../api/pulses.md) (`mkidtools.pulses.loop`): loop parameters, conversion from mkidcalculator names, record calibration.
- [`AnalyticCoordinates`, `GeometricCoordinates`, `ExactCoordinates`](../api/pulses.md) (`mkidtools.pulses.coordinates`): pulse coordinates.
- [`PSDAccumulator`, `make_filter_bank`, `circular_responses`](../api/pulses.md) (`mkidtools.pulses.filters`): noise spectra and optimal filters.
- [`reduce_pulse_file`, `ReductionSettings`](../api/pulses.md) (`mkidtools.pulses.reduce`): the streaming pulse chain.
- [`energy_calibration`, `kde_fwhm`, `resolving_power`](../api/pulses.md) (`mkidtools.pulses.resolution`): calibration and resolving power.

## References

- N. Zobrist, [mkidcalculator](../references.md#mkidcalculator), <https://github.com/zobristnicholas/mkidcalculator> (GPL-3.0), commit `b6cfda7`.
- N. Zobrist, [loopfit](../references.md#loopfit), <https://github.com/zobristnicholas/loopfit> (MIT), commit `300216b`.
- N. Zobrist, [superconductivity](../references.md#superconductivity), <https://github.com/zobristnicholas/superconductivity> (MIT), commit `1a87c7d`.
- N. Zobrist, [analogreadout](../references.md#analogreadout), <https://github.com/zobristnicholas/analogreadout> (GPL-3.0).
- [Zobrist (2022)](../references.md#zobrist2022thesis): N. Zobrist, Improving the Resolving Power of Ultraviolet to Near-Infrared Microwave Kinetic Inductance Detectors, PhD dissertation, University of California, Santa Barbara; Appendix B for the $S_{21}$ model.
- [Zobrist et al. (2021)](../references.md#zobrist2021): N. Zobrist et al., Improving the dynamic range of single photon counting kinetic inductance detectors, J. Astron. Telesc. Instrum. Syst. 7, 010501; loop-centred and inverted-loop pulse coordinates.
- [Khalil et al. (2012)](../references.md#khalil2012): M. S. Khalil, M. J. A. Stoutimore, F. C. Wellstood and K. D. Osborn, An analysis method for asymmetric resonator transmission applied to superconducting devices, J. Appl. Phys. 111, 054510.
- [Swenson et al. (2013)](../references.md#swenson2013): L. J. Swenson et al., Operation of a titanium nitride superconducting microresonator detector in the nonlinear regime, J. Appl. Phys. 113, 104501.
- [McCarrick et al. (2014)](../references.md#mccarrick2014): H. McCarrick et al., Horn-coupled, commercially-fabricated aluminum lumped-element kinetic inductance detectors for millimeter wavelengths, Rev. Sci. Instrum. 85, 123117; closed-form root of the Swenson cubic.
- [Gao (2008)](../references.md#gao2008thesis): J. Gao, The Physics of Superconducting Microwave Resonators, PhD thesis, California Institute of Technology; cross-spectrum convention and the TLS model.
- [Welch (1967)](../references.md#welch1967): P. Welch, The use of fast Fourier transform for the estimation of power spectra, IEEE Trans. Audio Electroacoust. 15, 70.
- [Scott (1992)](../references.md#scott1992): D. W. Scott, Multivariate Density Estimation (Wiley); the KDE bandwidth rule.
- [Halíř and Flusser (1998)](../references.md#halir1998): R. Halíř and J. Flusser, Numerically stable direct least squares fitting of ellipses, Proc. WSCG '98.
- [Akaike (1974)](../references.md#akaike1974): H. Akaike, A new look at the statistical model identification, IEEE Trans. Autom. Control 19, 716.
- [Dynes et al. (1978)](../references.md#dynes1978): R. C. Dynes, V. Narayanamurti and J. P. Garno, Direct measurement of quasiparticle-lifetime broadening in a strong-coupled superconductor, Phys. Rev. Lett. 41, 1509.
