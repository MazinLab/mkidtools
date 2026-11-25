# Quickstart

This page walks you through the two most common analyses in about ten minutes: fitting one resonator's $S_{21}$
sweep, and turning a temperature sweep into the superconducting gap. Everything runs on synthetic data from
`mkidtools.simulate`, so you can compare each result with the true value. Run the code blocks in order in a Jupyter
notebook (see [Installation](installation.md#use-mkidtools-from-jupyter)).

## 1. Make a synthetic sweep

A VNA measures the complex transmission $S_{21}(f)$ of the feedline at a list of probe frequencies $f$. Near a
resonance, $|S_{21}|$ dips and the complex value traces a circle. `make_s21_sweep` simulates such a measurement,
including the readout chain (an overall gain, a cable delay that rotates the phase with frequency) and noise:

```python
import matplotlib.pyplot as plt
import numpy as np

from mkidtools import fit_s21
from mkidtools.simulate import make_s21_sweep

sweep, truth = make_s21_sweep(f_r=4.5e9, Q_i=2e5, Q_c=5e4, noise=2e-4, seed=1)

print(f"{sweep.freqs.size} points, {sweep.freqs[0] / 1e9:.6f} to {sweep.freqs[-1] / 1e9:.6f} GHz")
print(f"temperature {sweep.temperature} K, VNA power {sweep.power_vna_dbm} dBm")
```

The arguments are the resonant frequency $f_\mathrm{r}$ = 4.5 GHz, the internal quality factor
$Q_\mathrm{i} = 2\times10^5$ (losses inside the resonator), the coupling quality factor
$Q_\mathrm{c} = 5\times10^4$ (energy leaking into the feedline), the noise level relative to the baseline
amplitude, and a random seed. `sweep` is a [`SweepData`](../api/data.md) object, the same container the file
loaders return: it holds `freqs` (in Hz), the complex `s21`, the bath `temperature` (in K) and the VNA output power
`power_vna_dbm` (in dBm). `truth` is a dictionary of the parameters used.

## 2. Fit the resonance

```python
fit = fit_s21(sweep)


def fmt_err(err, spec):
    """Format an uncertainty, or 'n/a' if lmfit could not estimate it (stderr is None)."""
    return "n/a" if err is None else format(err, spec)


print("converged with uncertainties:", fit.success)
print(f"f_r = {fit.f_r / 1e9:.9f} GHz ± {fmt_err(fit.params['f_r'].stderr, '.1f')} Hz"
      f"   (true {truth['f_r'] / 1e9:.9f})")
print(f"Q_i = {fit.Q_i:.0f} ± {fmt_err(fit.params['Q_i'].stderr, '.0f')}   (true {truth['Q_i']:.0f})")
print(f"Q_c = {fit.Q_c:.0f} ± {fmt_err(fit.params['Q_c'].stderr, '.0f')}   (true {truth['Q_c']:.0f})")
print(f"loaded Q = {fit.Q:.0f}, reduced chi-square = {fit.redchi:.2f}")
```

`fit_s21` makes an initial guess from the data, then runs a least-squares fit of the full model (resonance times
readout-chain baseline) to the real and imaginary parts of $S_{21}$. It returns an
[`S21FitResult`](../api/fitting.md):

- `fit.f_r`, `fit.Q_i`, `fit.Q_c` are the best-fit values, and `fit.Q` is the loaded quality factor
  $Q = Q_\mathrm{i} Q_\mathrm{c} / (Q_\mathrm{i} + Q_\mathrm{c})$, which sets the resonance linewidth
  $f_\mathrm{r}/Q$.
- `fit.params` is the full set of [lmfit](https://lmfit.github.io/lmfit-py/) parameters, including the baseline
  terms. Each has a `.value` and a `.stderr` (the 1σ uncertainty, or `None` if it could not be estimated).
- `fit.redchi` is the reduced chi-square. With the default noise estimate it should be close to 1 for a good fit.
- `fit.success` is `True` when the fit converged and the uncertainties were estimated.

!!! note "When `stderr` is `None`"
    In a few fits out of a hundred, the minimizer converges but lmfit's default method (`leastsq`) cannot estimate
    the uncertainties. Then `fit.success` is `False`, every `stderr` is `None`, and lmfit's own flags tell you why:
    `fit.lmfit_result.success` is `True` (the minimizer converged) and `fit.lmfit_result.errorbars` is `False`. The
    best-fit values are still good. Simulated sweeps, which are centred exactly on $f_\mathrm{r}$, trigger it most
    often. This is a known issue in `fit_s21` that will be fixed. Until then, refit with
    `fit_s21(sweep, method="least_squares")`, which usually gives the uncertainties. Change `seed=1` to `seed=2`
    in section 1 to see a case. The `fmt_err` helper prints "n/a" instead of failing.
    [Fitting tips](../how-to/fitting-tips.md#when-fitsuccess-is-false) explains the cause.

The f-strings above print one parameter at a time. `param_summary()` returns all the resonator parameters at once,
as `{name: (value, stderr)}`:

```python
for name, (value, err) in fit.param_summary().items():
    print(f"{name:>4s} = {value:.10g} ± {fmt_err(err, '.2g')}")
```

Here `x_a` is a small asymmetry of the dip caused by impedance mismatches in the feedline, and `a` is the
kinetic-inductance nonlinearity parameter, held at zero unless you fit with `nonlinear=True`. The
[S21 model](../background/s21-model.md) page defines every parameter.

## 3. Plot data and model

Always look at the fit. The first two panels show the measured (raw) data: $|S_{21}|$ in dB against frequency, and
the path of $S_{21}$ in the complex (I/Q) plane. The third panel shows the *calibrated* data, with the fitted gain
and cable delay divided out, which is the resonance alone: a circle that starts at 1 far from resonance.

```python
detuning_khz = (sweep.freqs - fit.f_r) / 1e3  # distance from resonance [kHz]
model_calibrated = fit.calibrate_iq(fit.s21_model, sweep.freqs)

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
axes[0].plot(detuning_khz, 20 * np.log10(np.abs(sweep.s21)), ".", ms=2, label="data")
axes[0].plot(detuning_khz, 20 * np.log10(np.abs(fit.s21_model)), label="model")
axes[0].set(xlabel="f - f_r [kHz]", ylabel="|S21| [dB]", title="raw magnitude")
axes[0].legend()

axes[1].plot(sweep.s21.real, sweep.s21.imag, ".", ms=2)
axes[1].plot(fit.s21_model.real, fit.s21_model.imag)
axes[1].set(xlabel="I", ylabel="Q", title="raw I/Q")
axes[1].set_aspect("equal", adjustable="datalim")

axes[2].plot(fit.s21_calibrated.real, fit.s21_calibrated.imag, ".", ms=2)
axes[2].plot(model_calibrated.real, model_calibrated.imag)
axes[2].set(xlabel="Re S21", ylabel="Im S21", title="calibrated")
axes[2].set_aspect("equal", adjustable="datalim")

fig.tight_layout()
plt.show()
```

`fit.s21_model` is the best-fit model at the data frequencies, `fit.s21_calibrated` is the data with the fitted
readout chain removed, and `fit.calibrate_iq(z, f)` applies the same calibration to any other complex array, here
the model. A good fit leaves no systematic pattern between the points and the line. The
[Fitting tips](../how-to/fitting-tips.md) page explains what to do when the fit is poor.

## 4. A temperature sweep

As the bath temperature $T$ rises, thermally excited quasiparticles lower $f_\mathrm{r}$ and add loss, so
$Q_\mathrm{i}$ falls. How fast both change depends on the superconducting gap $\Delta_0$ and on the kinetic
inductance fraction $\alpha = L_\mathrm{k}/L_\mathrm{total}$, the fraction of the resonator's inductance that comes
from the superconductor's kinetic inductance. Fitting $f_\mathrm{r}(T)$ and $Q_\mathrm{i}(T)$ with the
Mattis–Bardeen theory measures both.

First, simulate a resonator at 11 bath temperatures between 50 and 300 mK and fit every sweep. The film has a
critical temperature $T_\mathrm{c}$ = 1.2 K (close to aluminium) and $\alpha$ = 0.5:

```python
from mkidtools.fitting import fit_s21_many
from mkidtools.simulate import make_temperature_sweep

temperatures = np.linspace(0.05, 0.30, 11)  # bath temperatures [K]
sweeps, truth_T = make_temperature_sweep(temperatures, T_c=1.2, alpha=0.5, seed=3)

fits = fit_s21_many(sweeps)
# Refit, with method="least_squares", any sweep whose fit has no uncertainties (see the note in section 2)
fits = [fit if fit.success else fit_s21(sweep, method="least_squares") for fit, sweep in zip(fits, sweeps)]

f_r = np.array([fit.f_r for fit in fits])  # [Hz]
Q_i = np.array([fit.Q_i for fit in fits])
f_r_err = np.array([fit.params["f_r"].stderr for fit in fits], dtype=float)  # [Hz]; None becomes nan
Q_i_err = np.array([fit.params["Q_i"].stderr for fit in fits], dtype=float)
ok = np.isfinite(f_r_err) & np.isfinite(Q_i_err)  # the fits that have uncertainties
print(f"{ok.sum()} of {ok.size} fits have uncertainties")
```

`fit_s21_many` runs `fit_s21` on every sweep in parallel worker processes and returns the results in the same
order. Starting the workers takes a second or two, so for a handful of sweeps a plain loop,
`fits = [fit_s21(s) for s in sweeps]`, is just as fast; for hundreds of sweeps the parallel version saves real time.
If a fit raises an error, its entry is `None` and you get a warning.

The second line refits the occasional sweep whose uncertainties are missing. `dtype=float` turns any `stderr` that
is still `None` into `nan`, and the mask `ok` leaves those points out of the next fit, which cannot use a point
without a weight.

!!! note "Running this as a script"
    In a notebook this works as written. If you copy the code into a `.py` script, put it under
    `if __name__ == "__main__":`, or the worker processes will fail to start. [Parallel processing](../how-to/parallel.md)
    explains why.

Now fit the temperature dependence. `fit_resonator_sweep` takes one $f_\mathrm{r}$ and one $Q_\mathrm{i}$ per
temperature and fits the Mattis–Bardeen model. Pass the uncertainties from the $S_{21}$ fits so that each point is
weighted correctly.

!!! warning "`Q_i_err` is the uncertainty of $1/Q_\mathrm{i}$, not of $Q_\mathrm{i}$"
    The fit works with the loss $1/Q_\mathrm{i}$, so its `Q_i_err` argument is
    $\sigma(1/Q_\mathrm{i}) = \sigma_{Q_\mathrm{i}}/Q_\mathrm{i}^2$. Passing `fit.params["Q_i"].stderr` directly
    raises no error but gives weights that are wrong by a factor $Q_\mathrm{i}^2$ (about $10^{10}$). Always divide
    by `Q_i**2`, as below.

```python
from mkidtools import fit_resonator_sweep

T_c = 1.2  # critical temperature [K], measured separately
result = fit_resonator_sweep(
    temperatures[ok], f_r[ok], Q_i[ok], T_c=T_c, fit_alpha=True, fit_bcs_ratio=True,
    f_r_err=f_r_err[ok], Q_i_err=Q_i_err[ok] / Q_i[ok] ** 2,
)

for name, (value, err) in result.param_summary().items():
    print(f"{name:>14s} = {value:.5g}" + ("" if not err else f" ± {err:.2g}"))
```

The model needs $T_\mathrm{c}$, which you normally measure separately (for example from the resistance of a test
structure); it is held fixed unless you pass `fit_T_c=True`. Do not combine `fit_T_c=True` with
`fit_bcs_ratio=True`: the model depends on them only through their product $\Delta_0$, so the fit cannot separate
them. The fitted parameters are:

- `bcs_ratio`, the gap ratio $\Delta_0/(k_\mathrm{B} T_\mathrm{c})$, where $k_\mathrm{B}$ is the Boltzmann
  constant. BCS theory predicts 1.76 for a weak-coupling superconductor.
- `alpha`, the kinetic inductance fraction.
- `gamma_ratio`, the Dynes broadening $\Gamma/\Delta_0$ of the quasiparticle density of states.
- `Q_i_floor_inv`, $1/Q_\mathrm{i}$ from temperature-independent losses.

Parameters listed with no uncertainty were held fixed. The other entries in the printout are the fixed
$T_\mathrm{c}$ and the two-level-system (TLS) parameters `F_tan_delta`, `Pc_dbm`, `p`, `beta1` and `beta2`, which
are explained in [Two-level systems](../background/tls.md). TLS loss is off here because no $Q_\mathrm{c}$ values
were passed; see the
[temperature-sweep tutorial](../tutorials/03_temperature_sweep_gap.ipynb) for fits that include it.

The gap follows from the fitted ratio $r$ (`bcs_ratio`) and the assumed $T_\mathrm{c}$:
$\Delta_0 = r\, k_\mathrm{B} T_\mathrm{c}$.

```python
from scipy.constants import e, k as k_B

Delta0 = result.bcs_ratio * k_B * T_c  # [J]
ratio_err = result.params["bcs_ratio"].stderr  # None if the uncertainties could not be estimated
Delta0_err = None if ratio_err is None else ratio_err * k_B * T_c / e * 1e6  # [µeV]
print(f"Delta_0 = {Delta0 / e * 1e6:.3f} ± {fmt_err(Delta0_err, '.3f')} µeV"
      f"   (true {truth_T['Delta0_J'] / e * 1e6:.2f} µeV)")
print(f"alpha = {result.alpha:.4f}   (true {truth_T['alpha']})")
```

Dividing by the elementary charge $e$ converts joules to electron-volts. Because the fit determines $\Delta_0$
itself, an error in the assumed $T_\mathrm{c}$ moves `bcs_ratio` but not $\Delta_0$.

Finally, compare data and model. `result.f_r_model` and `result.Q_i_model` are the model at the data points, and
`result.temperatures`, `result.f_r_data` and `result.Q_i_data` are the inputs sorted by temperature:

```python
T_mK = result.temperatures * 1e3
f_ref = result.f_r_data[0]

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].plot(T_mK, (result.f_r_data - f_ref) / f_ref, "o", label="fits")
axes[0].plot(T_mK, (result.f_r_model - f_ref) / f_ref, label="Mattis-Bardeen model")
axes[0].set(xlabel="T [mK]", ylabel="fractional frequency shift")
axes[0].legend()
axes[1].semilogy(T_mK, 1 / result.Q_i_data, "o")
axes[1].semilogy(T_mK, 1 / result.Q_i_model)
axes[1].set(xlabel="T [mK]", ylabel="1 / Q_i")
fig.tight_layout()
plt.show()
```

## Where to go next

- The [tutorials](../tutorials/index.md) cover each workflow in depth: [fitting a resonator](../tutorials/01_s21_resonator_fit.ipynb),
  [finding resonators on a feedline](../tutorials/02_find_resonators.ipynb),
  [temperature sweeps](../tutorials/03_temperature_sweep_gap.ipynb),
  [power sweeps](../tutorials/04_power_sweep_nonlinearity.ipynb),
  [photon pulses and energy resolution](../tutorials/05_analog_pulses_energy_resolution.ipynb) and
  [proximity-effect bilayers](../tutorials/06_proximity_bilayer.ipynb).
- [Using your own data](your-own-data.md) shows how to load measured files.
- [Fitting tips](../how-to/fitting-tips.md) covers nonlinear resonators, IQ-mixer data and fits that go wrong.
- The [Mattis–Bardeen](../background/mattis-bardeen.md) page explains the temperature-sweep model.
