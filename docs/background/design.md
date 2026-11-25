# Package design

This page explains how mkidtools is organised, the design rules the code follows and why, and the
known limitations of the current version. Read it before extending the package, or when a result
depends on one of the limitations listed at the end.

## Package layout

The package has five subpackages and four top-level modules:

| Module | Contents |
|---|---|
| `mkidtools.data` | `SweepData` (one frequency sweep) and `MultiPowerSweep` (several readout powers at one temperature) |
| `mkidtools.io` | loaders for VNA sweeps (NPZ, CSV) and directories of them, and readers for analog-readout (IQ-mixer) sweep, noise and pulse files |
| `mkidtools.resonator_id` | finding resonators in a wide feedline sweep, by amplitude or by phase slope |
| `mkidtools.models` | physics as pure functions: the $S_{21}$ model and Swenson nonlinearity, BCS gap and Mattis–Bardeen conductivity, TLS, the $f_\mathrm{r}(T)$ and $Q_\mathrm{i}(T)$ model, readout heating and the self-consistent power response, IQ inversion, and Usadel solvers for uniform films and multilayer stacks |
| `mkidtools.fitting` | lmfit-based fits built on `models`: single sweeps (`fit_s21`), $f_\mathrm{r}$ and $Q_\mathrm{i}$ versus temperature and power (`fit_resonator_sweep`), joint power-sweep fits (`fit_power_sweep`), and many sweeps in parallel (`fit_s21_many` in `mkidtools.fitting.batch`) |
| `mkidtools.pulses` | streaming reduction of analog-readout photon-pulse runs: calibration, pulse coordinates, masks, templates, noise spectra, optimal filters, energy calibration and resolving power |
| `mkidtools.simulate` | synthetic sweeps, feedlines, temperature and power sweeps and analog-readout runs with known parameters |
| `mkidtools.datasets` | locates the optional measured tutorial datasets (environment variable `MKIDTOOLS_TUTORIAL_DATA`) |
| `mkidtools.utils` | helpers for parallel worker processes |

The tutorials walk through these in order, from a single resonator fit to pulse analysis.

## Design principles

### Models are pure functions; fitting lives elsewhere

Everything in `mkidtools.models` takes NumPy arrays and physical parameters and returns NumPy
arrays. No model imports lmfit. The lmfit parameter objects, bounds, starting values and
residuals live in `mkidtools.fitting` (and nowhere else in the package).

This keeps each model usable on its own: you can evaluate `s21_model` to plot a resonance, call
`complex_conductivity` to check a number against a paper, or build your own residual with a
different minimiser, without going through a fit. It also means each model is tested directly,
for example against limiting cases, independently of any fit. Functions that accept fit
parameters, such as `calibrate_iq`, take either a plain mapping or an `lmfit.Parameters` object
without importing lmfit.

### Reduced units inside numerical kernels

The Mattis–Bardeen integrals work in reduced, dimensionless variables: energy $e = E/\Delta$,
temperature $t = k_\mathrm{B}T/\Delta$, frequency $w = hf/\Delta$ and broadening
$g = \Gamma/\Delta$. The BCS gap table is a function of $t = k_\mathrm{B}T/\Delta_0$ only. Physical
units (kelvin, hertz, joules) are converted at the boundary, in functions such as
`complex_conductivity`, `complex_conductivity_from_physical` and `bcs_gap`.

Reduced units make the kernels universal and well scaled. The reduced gap
$\Delta(T)/\Delta_0$ as a function of $t$ is the same for every material, so one table
(2000 points, cubic spline, built on first use, Debye cutoff $100\,\Delta_0$) serves all values of
$T_\mathrm{c}$ and of the gap ratio. Integrands of order one are also easier for adaptive
quadrature than integrands in joules. Public functions take and return SI units, and their
docstrings say so; reduced units appear only inside kernels whose docstrings state them.

### One kernel for BCS and Dynes

The conductivity integrals always include Dynes broadening. A request for $\Gamma = 0$ is evaluated
at $\Gamma/\Delta = 10^{-8}$, which reproduces the BCS result while avoiding the square-root
singularity at the gap edge. One integration path is easier to test and keep accurate than
separate BCS and Dynes code. See [Mattis–Bardeen conductivity](mattis-bardeen.md).

### Metadata comes from filenames and acquisition files

VNA sweeps carry their temperature, readout power and nominal resonator frequency in the file
name, for example `4.500ghz_10.000mK.npz` or `Dev1_4p50000GHz-65dBm_80mK.csv`, and the loaders
extract them with regular expressions. No separate metadata file is needed. Analog-readout data
are described instead by the YAML configuration files that the acquisition software writes next
to the data, and pulse runs are paired with their noise records by acquisition timestamp.

The power read from a file is the instrument setting. `SweepData` keeps it as `power_vna_dbm`
and stores the input-line attenuation separately (`input_attenuation_dB`), so the correction to
the power at the device is always explicit.

### Resonator identification is separate from I/O

The loaders only read files and return data containers. Finding resonator dips in a wide sweep
is physics and signal processing, so it lives in `mkidtools.resonator_id`, which takes a
`SweepData` and returns candidates with windowed sub-sweeps. `resonator_id` depends only on
`mkidtools.data`. The feedline loader `load_feedline_temperature_sweep` calls `find_resonators`
because its job is to match the same resonator across temperatures, but the detection itself stays
in one place. Single-resonator files (one resonator per file, selected by the frequency in the
name) and feedline files (many resonators per file) have separate loaders because their data
models differ.

### A flat public API

The functions a notebook user needs are importable from `mkidtools` directly (`fit_s21`,
`fit_resonator_sweep`, `load_temperature_sweep`, `find_resonators`, `calibrate_iq`, the IQ
inversion and Usadel functions, and so on), or from one subpackage level down
(`mkidtools.models`, `mkidtools.fitting`, `mkidtools.io`, `mkidtools.pulses`). Each package
lists its public names in `__all__`. Underscore-prefixed modules and functions are internal and
not part of the documented API.

### Fits are staged, reparameterised and explicit about bounds

- `fit_s21` always fits the linear model first, and accepts the Swenson nonlinear refit only if it
  lowers the Akaike information criterion. The linear fit is robust and seeds the nonlinear one;
  the AIC keeps the extra parameter out when the data do not need it.
- Parameters with a physical range are fitted through smooth maps instead of hard bounds:
  $\Gamma/\Delta_0 = s^2$ (`gamma_sqrt`, started at $s^2 = 0.01$, where the derivative is
  nonzero) and $\alpha = \arctan(s)/\pi + 1/2$ (`scaled_alpha`), as in mkidcalculator.
- lmfit clips a value to its bounds without warning. `fit_resonator_sweep` therefore refuses a free
  parameter that starts outside or on its bounds, holds a fixed parameter at its value instead of
  clipping it, and warns with `ParameterAtBoundWarning` (and lists the parameter in
  `ResonatorFitResult.params_at_bounds`) when a free parameter ends on a bound. A value on a bound
  is the edge of the allowed range, not an estimate.
- The temperature model is referenced to a measured data point (the coldest, by default) rather
  than to $T = 0$, so the coldest point need not be in the zero-temperature limit.

### Optional physics is off by default

Extra model terms leave the basic model unchanged when they are not used. The IQ-mixer term of
the $S_{21}$ model is the identity at its defaults ($\alpha = 1$, $\beta = \gamma = \delta = 0$),
so VNA fits are unaffected bit for bit; the TLS term of the temperature model is fitted only when
$Q_\mathrm{c}$ is supplied; the generalised (Crowley et al.) TLS form is used only when requested
with `tls_form="general"`.

### Pulse runs are streamed, and coordinates are pluggable

A photon-pulse run can hold tens of thousands of records. `reduce_pulse_file` never holds them all
in memory: it reads blocks, re-calibrates them in each pass (calibration is per sample and cheap)
and keeps only small products. Pulse coordinates are classes with a common interface
(`CoordinateTransform`), and data sources follow the `PulseSource` interface, so a new coordinate
or a new file format is one class. The chain follows mkidcalculator, and
`ReductionSettings.mkc()` reproduces its settings; see
[relation to mkidcalculator](relation-to-mkidcalculator.md).

### Parallel code uses spawned workers

Parallel helpers (`fit_s21_many`, the pulse driver) start worker processes with the `spawn` method
on every platform and set BLAS libraries to one thread per worker. Spawned workers behave the same
on Linux, macOS and Windows and from Jupyter, and they avoid the problems of forking a process that
already runs threaded numerical libraries.

### Synthetic data with known answers

`mkidtools.simulate` produces data in the same containers and file formats as measured data,
together with the true parameters. Tests and tutorials run on it, and it is the quickest way to
check that a fit set-up recovers the parameters you care about before trusting it on real data.

## Known limitations

The following hold for the current version.

**Loop fits**

- `fit_s21` evaluates the model on the forward (increasing-frequency) branch only. This matters
  only past bifurcation ($a > 0.77$, which requires raising `a_max`). For a decreasing sweep
  of a bifurcated resonator, call `s21_model(..., forward_sweep=False)` with your own residual.
- The baseline has a linear phase term only; there is no quadratic phase (`phase2` in
  mkidcalculator). `LoopParams.from_mkc` refuses a fit with nonzero `phase2`.
- The starting-value routine has no smoothing option, so it can misplace the resonance in very
  noisy sweeps; pass your own `params` in that case.
- Uncertainties come from the lmfit covariance matrix at the minimum. There is no MCMC option,
  which matters when parameters are strongly correlated.

**Temperature and power fits**

- $\Gamma/\Delta_0$ cannot be held fixed in `fit_resonator_sweep`: `gamma_sqrt` is always free
  when temperature varies (there is no `fit_gamma` flag). A fixed-$\Gamma$ fit needs its own
  residual built on `predict_fr_qi`.
- If `f_r_err` and `Q_i_err` are not given, `fit_resonator_sweep` assumes
  $\sigma_{f_\mathrm{r}} = 10^{-7} f_\mathrm{r}$ and a 5 % error on $1/Q_\mathrm{i}$. Pass the
  standard errors from the `fit_s21` results if you want $\chi^2$ and parameter errors that reflect
  the data.
- The gap $\Delta(T)$ is the BCS gap: the Dynes $\Gamma$ broadens the density of states but does not
  enter the gap equation. N. Zobrist's superconductivity package, used by mkidcalculator, includes
  $\Gamma$ in the gap equation.
- `bcs_gap_reduced` does not reach exactly zero at $T_\mathrm{c}$: it returns about 0.011 at
  $k_\mathrm{B}T/\Delta_0 = 1/$`BCS_RATIO`, and reaches zero about 0.5 % above it, because the
  cubic-spline table rounds off the square-root onset of the gap. (The direct solver gives 0 at
  $T_\mathrm{c}$.) MKID fits use $T \ll T_\mathrm{c}$, so this does not affect them in practice.
- The conductivity integrals cover the sub-gap regime $hf < 2\Delta(T)$ only and raise an error
  outside it. `fit_resonator_sweep` therefore sets the default lower bound on `bcs_ratio` so that
  $2\Delta(T_\mathrm{max}) \ge 1.1\,hf$ at the hottest data point.

**Data loading**

- Filenames must follow one of the documented NPZ or CSV patterns (see `mkidtools.io`). The power
  read from a filename is always taken as negative dBm.
- Powers are VNA settings unless you set `input_attenuation_dB`; TLS saturation powers from a fit
  are only as accurate as that correction.
- Analog-readout NPZ files store metadata as pickled Python objects, so the readers load them with
  `allow_pickle=True`. Use them only on files you trust.

**Pulse analysis**

- The pulse engine reads analog-readout runs in the mkidcalculator file format, or records already
  in memory (`ArrayPulseSource`). Other formats need a new `PulseSource` class.
- The kernel density estimate for the resolving power has a fixed bandwidth (Scott's rule with a
  robust width). mkidcalculator's adaptive-bandwidth option is not available.

**Parallel processing**

- Spawned workers import the worker function by name, so a function defined in a notebook cell or
  in a script's `__main__` cannot be used as a worker. Put it in an importable module.

## In the code

- [`SweepData`, `MultiPowerSweep`](../api/data.md) (`mkidtools.data`): data containers.
- [`load_temperature_sweep`, `load_feedline_temperature_sweep`, `load_csv`, `load_npz`, `read_sweep`](../api/io.md) (`mkidtools.io`): loaders and filename parsing.
- [`find_resonators`, `find_resonators_phase`](../api/resonator_id.md) (`mkidtools.resonator_id`): resonator identification.
- [`s21_model`, `calibrate_iq`, `complex_conductivity`, `bcs_gap`, `predict_fr_qi`](../api/models.md) (`mkidtools.models`): pure-function models.
- [`fit_s21`, `fit_resonator_sweep`, `ParameterAtBoundWarning`, `fit_power_sweep`](../api/fitting.md) (`mkidtools.fitting`): fits.
- [`reduce_pulse_file`, `ReductionSettings`, `CoordinateTransform`, `PulseSource`](../api/pulses.md) (`mkidtools.pulses`): streaming pulse reduction.
- [`make_s21_sweep`, `make_temperature_sweep`, `write_analog_run`](../api/simulate.md) (`mkidtools.simulate`): synthetic data.
- [`tutorial_data_dir`](../api/datasets.md) (`mkidtools.datasets`): measured tutorial data.

## References

- N. Zobrist, [mkidcalculator](../references.md#mkidcalculator), <https://github.com/zobristnicholas/mkidcalculator> (GPL-3.0); the pulse chain and the fit reparameterisations follow it.
- N. Zobrist, [superconductivity](../references.md#superconductivity), <https://github.com/zobristnicholas/superconductivity> (MIT); reference implementation for the conductivity and gap modules.
- [Akaike (1974)](../references.md#akaike1974): H. Akaike, A new look at the statistical model identification, IEEE Trans. Autom. Control 19, 716.
- [Swenson et al. (2013)](../references.md#swenson2013): L. J. Swenson et al., Operation of a titanium nitride superconducting microresonator detector in the nonlinear regime, J. Appl. Phys. 113, 104501.
- [Dynes et al. (1978)](../references.md#dynes1978): R. C. Dynes, V. Narayanamurti and J. P. Garno, Direct measurement of quasiparticle-lifetime broadening in a strong-coupled superconductor, Phys. Rev. Lett. 41, 1509.
- [Li et al. (2025)](../references.md#li2025): X. Li, A. Suzuki and M. Garcia-Sciveres, Low Tc hafnium kinetic inductance device with high internal quality factor, arXiv:2502.19818; the reduced-unit conductivity integrals and the BCS gap equation.
- [Crowley et al. (2023)](../references.md#crowley2023): K. D. Crowley et al., Disentangling losses in tantalum superconducting circuits, Phys. Rev. X 13, 041005; the generalised TLS form.
- [Zobrist (2022)](../references.md#zobrist2022thesis): N. Zobrist, Improving the Resolving Power of Ultraviolet to Near-Infrared Microwave Kinetic Inductance Detectors, PhD dissertation, University of California, Santa Barbara.
