# Fitting tips

This page collects practical advice for $S_{21}$ fits (`fit_s21`) and temperature-sweep fits
(`fit_resonator_sweep`): how the starting values are chosen, which options to switch on for which data, how to tell a
good fit from a bad one, and the known limitations. The model itself is derived in
[The S21 resonator model](../background/s21-model.md). The examples use simulated data; run them in order in one
notebook.

```python
import dataclasses
import warnings

import lmfit
import matplotlib.pyplot as plt
import numpy as np

from mkidtools import fit_resonator_sweep, fit_s21, guess_s21_params
from mkidtools.simulate import make_s21_sweep, make_temperature_sweep
```

## The parameters of an S21 fit

`fit_s21` fits the measured $S_{21}(f)$ as a resonance multiplied by a readout-chain baseline (and, for IQ-mixer
data, passed through a mixer model). Its parameters, as named in `fit.params`, are:

| Name | Meaning | Unit | Default bounds |
|---|---|---|---|
| `f_r` | Resonant frequency (the low-power value when `a` > 0) | Hz | inner 80 % of the sweep |
| `Q_i`, `Q_c` | Internal and coupling quality factors | – | 100 to $10^8$ |
| `x_a` | Asymmetry of the dip from impedance mismatch, as a fractional detuning | – | ±0.01 |
| `a` | Kinetic-inductance nonlinearity (fixed at 0 unless `nonlinear=True`) | – | 0 to `a_max` |
| `g0`, `g1`, `g2` | Baseline gain $g_0 + g_1 x_m + g_2 x_m^2$, with $x_m = (f - f_m)/f_m$ (`g2` fixed at 0 unless `quadratic_gain=True`) | data units (all three) | `g0` ≥ 0 |
| `phi0`, `phi1` | Baseline phase $\phi_0 + \phi_1 x_m$; a cable delay $\tau$ gives $\phi_1 = -2\pi f_m \tau$ | rad | none |
| `f_m` | Centre of the sweep, fixed | Hz | – |
| `alpha`, `beta`, `gamma`, `delta` | IQ-mixer amplitude imbalance, phase imbalance (rad) and offset $\gamma + i\delta$ (only with the mixer options) | –, rad, data units | `alpha` ≥ 0 |

Two derived parameters are also reported: the loaded quality factor `Q` $= Q_\mathrm{i}Q_\mathrm{c}/(Q_\mathrm{i} +
Q_\mathrm{c})$ and the cable delay `tau` $= -\phi_1/(2\pi f_m)$ in seconds.

## Initial guesses

Least-squares fits find the nearest minimum, so they need reasonable starting values. `fit_s21` gets them from
`guess_s21_params(sweep)`, which works like this:

1. It fits a straight line to the unwrapped phase of the outer 5 % of points on each side of the sweep, giving
   `phi0` and `phi1` (cable delay), and removes that phase.
2. It takes the gain `g0` and slope `g1` from the magnitude of the same edge points.
3. It looks for the deepest point of the normalised $|S_{21}|$ in the inner 80 % of the sweep; that frequency is the
   guess for `f_r`.
4. It estimates the loaded $Q$ from the width of the dip at half depth (in power), and splits it into $Q_\mathrm{c}$
   and $Q_\mathrm{i}$ using the dip depth, $|S_{21}|_\mathrm{min} = 1 - Q/Q_\mathrm{c}$.

This tells you what the guess needs from your data: the resonance must lie in the inner 80 % of the sweep, and the
first and last 5 % of points must be off resonance. If the guess fails, the usual cause is a window that is too
narrow, or a second resonance or a glitch in the window.

You can inspect the guess, change it, and pass it back with `params=`:

```python
sweep, truth = make_s21_sweep(f_r=4.5e9, Q_i=1e5, Q_c=5e4, seed=1)

params = guess_s21_params(sweep)
print({name: f"{params[name].value:.4g}" for name in ("f_r", "Q_i", "Q_c", "g0", "phi1")})

params["Q_c"].set(value=4e4, min=1e3, max=1e6)  # a better starting value and tighter bounds
fit = fit_s21(sweep, params=params)
print(f"Q_i = {fit.Q_i:.4g}, Q_c = {fit.Q_c:.4g}")
```

When you pass `params`, `fit_s21` still sets `a` to 0 and holds it fixed for the first (linear) stage; with
`nonlinear=True` it frees `a` in the second stage. Mixer parameters present in `params` are used as given.

## Nonlinear resonators: nonlinear=True

At high readout power the kinetic inductance depends on the current in the resonator, so the resonance shifts to
lower frequency while you sweep through it, and the dip leans to the low-frequency side
([Swenson et al. 2013](../references.md#swenson2013)). The model describes this with one dimensionless parameter
$a$, roughly proportional to the readout power: $a = 0$ is linear, and above $a = 4\sqrt{3}/9 \approx 0.770$ the
resonance **bifurcates**, which shows up as a sudden jump in the data.

With `nonlinear=True`, `fit_s21` first fits with $a = 0$, then frees $a$ (starting at 0.01) and refits from that
result. It keeps the nonlinear fit only if it is better by the Akaike information criterion (AIC), which penalises
the extra parameter; `fit.nonlinear` tells you which fit was kept. Fitting a nonlinear sweep with the linear model
biases every parameter:

```python
sweep_nl, truth_nl = make_s21_sweep(a=0.5, seed=4)
linear = fit_s21(sweep_nl)
nonlinear = fit_s21(sweep_nl, nonlinear=True)
for label, fit in (("linear", linear), ("nonlinear", nonlinear)):
    print(f"{label:>9s}: Q_i = {fit.Q_i:.4g}, f_r - true = {fit.f_r - truth_nl['f_r']:+.0f} Hz, "
          f"a = {fit.params['a'].value:.3f}, reduced chi-square = {fit.redchi:.3g}")
```

Use `nonlinear=True` for any sweep near the power where the dip starts to lean, and always in power sweeps. The cost
is a slower fit. Note that with $a > 0$, `f_r` is the low-power resonant frequency; the deepest point of the dip sits
near $f_\mathrm{r}(1 - a/Q)$.

### Bifurcated sweeps: a_max and robust_nonlinear

By default $a$ is bounded by `a_max=0.77`, just below bifurcation. If your sweep has bifurcated, raise `a_max`, and
also pass `robust_nonlinear=True`. A strongly nonlinear sweep drives the linear first stage far from the answer, and a
single nonlinear start from there can get stuck; `robust_nonlinear=True` starts the nonlinear stage from both the
linear result and the initial guess, each at $a$ = 0.01, 0.1, 0.3 and 0.6 (those below `a_max`), and keeps the best
fit:

```python
sweep_bif, _ = make_s21_sweep(a=1.5, seed=5)  # past bifurcation
for options in ({}, {"a_max": 3.0}, {"a_max": 3.0, "robust_nonlinear": True}):
    fit = fit_s21(sweep_bif, nonlinear=True, **options)
    print(f"{str(options):45s} a = {fit.params['a'].value:.3f}, reduced chi-square = {fit.redchi:.3g}")
```

`robust_nonlinear` is on by default for IQ-mixer fits (`mixer=True`) and off otherwise, because it runs up to eight
nonlinear fits instead of one.

!!! warning "Sweep direction"
    In the bistable region the measured branch depends on the direction of the sweep. `fit_s21` always models a
    sweep from low to high frequency. A bifurcated sweep taken from high to low frequency cannot be fitted
    correctly, so sweep upwards at high power, and record the direction.

## Curved baselines: quadratic_gain=True

The baseline gain is a polynomial in the fractional detuning from the sweep centre, $g_0 + g_1 x_m + g_2 x_m^2$.
`quadratic_gain=True` frees the quadratic term `g2`. Switch it on when the off-resonance magnitude is visibly curved
across the window (a wide window, amplifier roll-off, a slow standing wave), which shows up as a bowl-shaped pattern
in the residuals. The analog-readout fits use it routinely. The baseline phase has only a constant and a linear
(cable-delay) term.

All three gain coefficients are in the units of the data, and the polynomial is additive, not relative to `g0`.
Because $x_m$ is tiny across one resonance window (about $\pm 5/Q$ for a window ten linewidths wide, e.g.
$\pm 1.5\times10^{-4}$ for $Q = 3.3\times10^4$), the fitted `g1` and `g2` are large numbers: a gain change of 1 % of
`g0` at the window edge needs $|g_1| \approx 0.01\,g_0/x_m \approx 70\,g_0$ there, and a 3 % bow needs
$|g_2| \approx 0.03\,g_0/x_m^2 \approx 10^6\,g_0$. Judge them by the gain change they produce, $g_1 x_m$ and
$g_2 x_m^2$, not by their size.

## IQ-mixer data

An analog homodyne readout measures $S_{21}$ through an IQ mixer whose two channels have slightly different gains and
are not exactly 90° apart, and whose outputs carry a DC offset. The mixer model (the one used by mkidcalculator and
loopfit) adds four parameters: the amplitude imbalance `alpha`, the phase imbalance `beta` (rad), and the offset
`gamma` + i `delta`.

- `mixer=True` frees `alpha` and `beta`. Their starting values come from an ellipse fit to the measured loop
  (`guess_mixer_imbalance`); override them with `mixer_guess=(alpha, beta)`. `beta` may move ±π/2 from its start.
- `iq_offset=` gives the measured offset, which is held fixed. For analog-readout files it is
  `AnalogSweep.iq_offset`, the mean of the offset measurement stored with the sweep.
- `fit_offset=True` frees the offset too. This is rarely a good idea: the offset is nearly degenerate with the gain
  polynomial, so it is normally measured and fixed, as mkidcalculator does.
- With the mixer, the noise is estimated separately for I and Q (`sigma="components"`, see below), and
  `robust_nonlinear` defaults to `True`.

Passing `iq_offset` without `mixer=True` subtracts a fixed offset but assumes a perfect mixer (`alpha` = 1,
`beta` = 0).

```python
from mkidtools.models.s21 import mixer

sweep_vna, truth = make_s21_sweep(a=0.4, seed=2)
offset = -0.010 + 0.005j
raw = mixer(sweep_vna.s21, alpha=1.2, beta=3.2, gamma=offset.real, delta=offset.imag)
sweep_iq = dataclasses.replace(sweep_vna, s21=raw)  # what an imperfect IQ mixer would record

fit_iq = fit_s21(sweep_iq, nonlinear=True, quadratic_gain=True, mixer=True, iq_offset=offset)
for name in ("Q_i", "Q_c", "a", "alpha", "beta"):
    print(f"{name:>5s} = {fit_iq.params[name].value:.4g}")
```

For measured analog-readout sweeps, use `fit_s21(sw.to_sweep_data(), nonlinear=True, quadratic_gain=True,
mixer=True, iq_offset=sw.iq_offset)` with `sw = read_sweep(path)`; [Parallel processing](parallel.md) shows how to
fit many such sweeps with `fit_s21_many`.

## Noise estimates and weights: sigma

The fit minimises the sum of squared residuals divided by the noise $\sigma$ of each point. By default `fit_s21`
estimates $\sigma$ from the data, from the second differences $z_{k+1} - 2z_k + z_{k-1}$ of the outer quarter of the
sweep on each side (off resonance, where the signal is smooth): for white noise their variance is $6\sigma^2$.

| `sigma=` | Meaning |
|---|---|
| `None` (default) | `"scalar"` for VNA data, `"components"` with `mixer=True` |
| `"scalar"` | one $\sigma$ for both I and Q (their quadrature mean) |
| `"components"` | separate $\sigma_I$ and $\sigma_Q$; an imbalanced mixer scales the two channels differently |
| a number | your own $\sigma$ for both components, in data units |
| a complex number | your own $\sigma_I$ + i$\sigma_Q$ |

`fit.sigma` reports the $(\sigma_I, \sigma_Q)$ that were used. What $\sigma$ changes:

- **The best-fit values do not depend on a constant $\sigma$.**
- **The reduced chi-square** `fit.redchi` is the mean squared residual in units of $\sigma^2$, so it is close to 1
  when the model describes the data down to the noise.
- **The uncertainties** (`stderr`) are rescaled by lmfit so that they correspond to the observed scatter of the
  residuals (lmfit's default `scale_covar=True`): if the reduced chi-square is 4, the uncertainties are twice what
  $\sigma$ alone would give. They are statistical uncertainties under the model; they do not include systematic
  errors from a model that does not fit.

If the outer quarters of your window contain structure (part of the resonance, a neighbouring dip, a glitch),
$\sigma$ is overestimated and the reduced chi-square comes out well below 1. Widen or clean the window.

## Read the residuals

The reduced chi-square summarises a fit in one number; the residuals show what is wrong. Plot them in units of
$\sigma$:

```python
def plot_residuals(fit):
    """Plot the real and imaginary residuals of an S21 fit, in units of the noise."""
    resid = fit.sweep.s21 - fit.s21_model
    detuning = (fit.sweep.freqs - fit.f_r) / fit.f_r * fit.Q  # in linewidths
    plt.plot(detuning, resid.real / fit.sigma[0], ".", ms=2, label="I")
    plt.plot(detuning, resid.imag / fit.sigma[1], ".", ms=2, label="Q")
    plt.xlabel("(f - f_r) / linewidth")
    plt.ylabel("residual / sigma")
    plt.title(f"reduced chi-square = {fit.redchi:.3g}")
    plt.legend()
    plt.show()


plot_residuals(linear)  # the linear fit of the nonlinear sweep above
```

A good fit leaves featureless scatter of about ±1–3. Typical patterns:

- **Wiggles within a few linewidths of resonance**: the resonance model is wrong. Try `nonlinear=True`, check for a
  second resonance, or check that the sweep did not bifurcate.
- **A smooth bowl or slope across the window**: the baseline is wrong. Try `quadratic_gain=True` or a narrower
  window.
- **Oscillations across the window**: a standing wave in the cabling; narrow the window.
- **Isolated spikes**: glitches in the data; remove those points.

A reduced chi-square far above 1 with featureless residuals means $\sigma$ is underestimated (for example, noise
that is not white); far below 1, overestimated.

## When fit.success is False

`fit.success` is `False` when lmfit did not converge or could not estimate the uncertainties (the `stderr` values
are then `None`), and `fit_s21` logs "Fit may not have converged or covariance estimation failed". lmfit's own
flags tell the two cases apart: `fit.lmfit_result.success` says whether the minimizer converged, and
`fit.lmfit_result.errorbars` whether the uncertainties were estimated. Look at the report:

```python
sweeps_T, _ = make_temperature_sweep(np.linspace(0.05, 0.30, 11), seed=0)
fit = fit_s21(sweeps_T[2])
print(fit.success, fit.lmfit_result.success, fit.lmfit_result.errorbars, "-", fit.lmfit_result.message)
# print(lmfit.fit_report(fit.lmfit_result))  # the full report

fit = fit_s21(sweeps_T[2], method="least_squares")
print(fit.success, f"- f_r = {fit.f_r:.1f} ± {fit.params['f_r'].stderr:.1f} Hz")
```

**Converged, but no uncertainties.** The first fit converged (`lmfit_result.success` is `True`) but has no error
bars (`errorbars` is `False`), and the message ends in "Could not estimate error-bars". This is a known issue of
`fit_s21` with the default `method="leastsq"`, which will be fixed in the package. It hits a few percent of fits of
simulated sweeps (4 of the first 40 seeds of `make_s21_sweep(f_r=4.5e9, Q_i=2e5, Q_c=5e4, seed=s)`), and it does not
depend on the asymmetry or on any particular choice of seed. The cause is numerical: lmfit maps a bounded parameter
onto an internal variable that is zero at the centre of its bounds, and `leastsq` takes its finite-difference step
in proportion to that internal value. When the fitted `f_r` ends within about 0.1 Hz of the centre of its bounds,
the step is smaller than the floating-point resolution of a frequency of several GHz. The derivative with respect to
`f_r` then comes out as zero, and the covariance matrix cannot be computed. Simulated sweeps are centred exactly on
$f_\mathrm{r}$, so they hit this far more often than measured ones. The best-fit values are fine. Refit with
`method="least_squares"` (scipy's trust-region solver, which handles bounds directly) to get the uncertainties.

When you fit many sweeps, refit only those without uncertainties, and make your own code tolerate a `None` that
remains, for example by converting to a float array, in which `None` becomes `nan`, and masking:

```python
fits = [fit_s21(s) for s in sweeps_T]
fits = [f if f.success else fit_s21(s, method="least_squares") for f, s in zip(fits, sweeps_T)]
Q_i_err = np.array([f.params["Q_i"].stderr for f in fits], dtype=float)  # None -> nan
print(f"{np.isfinite(Q_i_err).sum()} of {len(fits)} fits have uncertainties")
```

**Did not converge.** If `lmfit_result.success` is `False`, the values themselves are suspect. Read the message
and the full report, look at the fit and the residuals, and check the initial guess (see
[Initial guesses](#initial-guesses)).

## Parameters at their bounds

lmfit stops a parameter at its bound without complaint and may still report success. A value on a bound is the edge
of the allowed range, not a measurement, and its uncertainty is meaningless.

**In `fit_s21`** nothing warns you, so check. The usual cases are `Q_i` at its upper bound of $10^8$ (a strongly
overcoupled resonator, $Q_\mathrm{i} \gg Q_\mathrm{c}$, whose internal loss is too small to measure), `a` at
`a_max` (raise it), and `x_a` at ±0.01. This helper lists them; [tutorial 1](../tutorials/01_s21_resonator_fit.ipynb)
uses the same code:

```python
def params_at_bounds(fit, rtol=1e-3):
    """Names of the free parameters of a fit that ended on (or within rtol of) a bound.

    The tolerance is rtol times the smaller of the bound's magnitude and the width of the
    allowed range. For a bound at zero with no finite bound on the other side, only a value
    of exactly zero counts.
    """
    hits = []
    for name, p in fit.params.items():
        if not p.vary or p.expr is not None:
            continue
        for edge in (p.min, p.max):
            if not np.isfinite(edge):
                continue
            scale = min(abs(edge) if edge != 0 else np.inf, p.max - p.min)
            if not np.isfinite(scale):
                scale = abs(p.value) or 1.0
            if abs(p.value - edge) <= rtol * scale:
                hits.append(name)
    return hits


overcoupled, _ = make_s21_sweep(Q_i=1e9, Q_c=2e4, seed=1)
fit = fit_s21(overcoupled)
print(fit.success, f"Q_i = {fit.Q_i:.3g}", params_at_bounds(fit))
```

**In `fit_resonator_sweep`** a free parameter that ends on a bound raises a `ParameterAtBoundWarning` and is listed
in `result.params_at_bounds`; treat a non-empty list as a failed fit, whatever `result.success` says. A zero lower
bound of `gamma_ratio`, `Q_i_floor_inv` or `F_tan_delta` does not count, because zero is a physical value there (no
broadening, no floor loss, no TLS). To stop on such fits instead of continuing, turn the warning into an error:

```python
from mkidtools import ParameterAtBoundWarning

warnings.simplefilter("error", ParameterAtBoundWarning)  # for the rest of this session
```

A free parameter must also *start* strictly inside its bounds; otherwise `fit_resonator_sweep` raises a
`ValueError` rather than letting lmfit clip it silently.

## Temperature-sweep fits

### What is fixed and what is fitted

`fit_resonator_sweep(temperatures, f_r, Q_i, *, T_c, ...)` fits the Dynes-broadened Mattis–Bardeen model (plus,
optionally, TLS) to one $f_\mathrm{r}$ and one $Q_\mathrm{i}$ per temperature. By default:

| Parameter | Default | Option |
|---|---|---|
| `gamma_ratio` ($\Gamma/\Delta_0$), `Q_i_floor_inv` | fitted | – |
| `alpha` | fixed at `alpha_init=0.5` | `fit_alpha=True` |
| `bcs_ratio` ($\Delta_0/k_\mathrm{B}T_\mathrm{c}$) | fixed at the BCS value 1.764 | `fit_bcs_ratio=True`, `bcs_ratio_bounds` |
| `T_c` | fixed at the value you pass | `fit_T_c=True` (±20 %) |
| `f_r_base` | fixed at the lowest-temperature $f_\mathrm{r}$ | `fit_f_r_base=True` |
| TLS (`F_tan_delta`, `Pc_dbm`) | fitted only if you pass `Q_c` | `fit_tls`, `fit_Pc` |

Recommendations:

- **Fit `alpha` and `bcs_ratio`, and fix `T_c`** at a measured value. The model depends on $T_\mathrm{c}$ and
  `bcs_ratio` only through their product $\Delta_0 = \text{ratio}\cdot k_\mathrm{B}T_\mathrm{c}$, so freeing both
  is degenerate. The fitted $\Delta_0$ does not depend on the $T_\mathrm{c}$ you assume, but the ratio does: with a
  DC $T_\mathrm{c}$ from a different film or an onset $T_\mathrm{c}$, ratios far from 1.76 are normal.
- **Fix `alpha` only if you know it**, for example from simulations of the resonator geometry. A wrong fixed
  `alpha` biases $\Delta_0$, because both set how fast $f_\mathrm{r}$ falls with temperature.
- **Free `f_r_base`** (`fit_f_r_base=True`) for final results. By default the model passes exactly through the
  coldest point, so that one point's error shifts every other residual.
- The default `bcs_ratio` bounds run from the smallest gap for which readout photons cannot break pairs at the
  hottest temperature ($2\Delta(T_\mathrm{max}) \ge 1.1\,h f$, where the model stops being valid) up to 3.0.

### Pass the measured uncertainties

Without `f_r_err` and `Q_i_err`, every point gets the same relative weight (1e-7 of $f_\mathrm{r}$ and 5 % of
$1/Q_\mathrm{i}$), whatever its real precision. Pass the uncertainties from the $S_{21}$ fits. The fit works with
$1/Q_\mathrm{i}$, so `Q_i_err` is the uncertainty of $1/Q_\mathrm{i}$, $\sigma_{Q_\mathrm{i}}/Q_\mathrm{i}^2$:

```python
def fit_all(sweeps):
    """S21 fits of a list of sweeps, refitting with least_squares any fit without uncertainties."""
    fits = [fit_s21(s) for s in sweeps]
    return [f if f.success else fit_s21(s, method="least_squares") for f, s in zip(fits, sweeps)]


def resonator_arrays(fits):
    """T [K], f_r [Hz], Q_i, Q_c and the uncertainties of f_r [Hz] and 1/Q_i from S21 fits.

    Fits that still have no uncertainties (stderr None) are left out.
    """
    f_r_err = np.array([f.params["f_r"].stderr for f in fits], dtype=float)  # None -> nan
    Q_i_err = np.array([f.params["Q_i"].stderr for f in fits], dtype=float)
    ok = np.isfinite(f_r_err) & np.isfinite(Q_i_err)
    T = np.array([f.sweep.temperature for f in fits])[ok]
    f_r = np.array([f.f_r for f in fits])[ok]
    Q_i = np.array([f.Q_i for f in fits])[ok]
    Q_c = np.array([f.Q_c for f in fits])[ok]
    return T, f_r, Q_i, Q_c, f_r_err[ok], Q_i_err[ok] / Q_i**2


temperatures = np.linspace(0.05, 0.30, 11)  # [K]
sweeps, truth_T = make_temperature_sweep(temperatures, seed=3)
T, f_r, Q_i, Q_c, f_r_err, Q_i_err = resonator_arrays(fit_all(sweeps))

result = fit_resonator_sweep(
    T, f_r, Q_i, T_c=1.2, fit_alpha=True, fit_bcs_ratio=True, f_r_err=f_r_err, Q_i_err=Q_i_err,
)
print(f"bcs_ratio = {result.bcs_ratio:.4f}, alpha = {result.alpha:.4f}, "
      f"reduced chi-square = {result.redchi:.2f} with {result.lmfit_result.nfree} degrees of freedom")
```

With realistic weights the reduced chi-square becomes meaningful. For a good fit it is close to 1 *on average*, but
one fit scatters around 1 by about $\sqrt{2/\nu}$ for $\nu$ degrees of freedom: about ±0.33 for the 18 degrees of
freedom here. Values between roughly 0.4 and 1.7 are therefore normal; in 40 simulated temperature sweeps like this
one, the reduced chi-square averaged 0.98, and one in ten exceeded 1.6. Be suspicious only of values well outside
that range, or of residuals with a trend. Measured data often give values somewhat above 1: the $S_{21}$
uncertainties do not include noise that is not white, and the model does not describe every film exactly.

### TLS in a temperature-only sweep

Two-level systems (TLS) in the dielectrics add loss that saturates at high power and a frequency shift that matters
at low temperature ([Two-level systems](../background/tls.md)). The TLS terms are switched on when you pass `Q_c`,
which the fit needs to convert the power at the device into the power circulating in the resonator. Pass the VNA
powers and your line attenuation too, so that this internal power is right:

```python
sweeps_tls, _ = make_temperature_sweep(temperatures, F_tan_delta=1e-5, seed=3)  # with TLS loss
T, f_r, Q_i, Q_c, f_r_err, Q_i_err = resonator_arrays(fit_all(sweeps_tls))

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    result_tls = fit_resonator_sweep(
        T, f_r, Q_i, Q_c=Q_c,
        powers_vna_dbm=np.full(T.size, -60.0), input_attenuation_dB=60.0,
        T_c=1.2, fit_alpha=True, fit_bcs_ratio=True, f_r_err=f_r_err, Q_i_err=Q_i_err,
    )
for w in caught:
    print(f"{w.category.__name__}: {w.message}")
print(f"mode {result_tls.mode}, F*tan(delta) = {result_tls.F_tan_delta:.3g}, "
      f"Pc_dbm = {result_tls.Pc_dbm} (fixed), reduced chi-square = {result_tls.redchi:.2f}")
```

With a single readout power (`result.mode == "T"`), the TLS saturation power $P_c$ cannot be separated from the TLS
strength $F\tan\delta$: the loss only depends on $F\tan\delta/\sqrt{1 + P/P_c}$. The fit therefore holds `Pc_dbm`
fixed at `Pc_dbm_init` (−90 dBm by default) and warns that the fitted `F_tan_delta` is really that combination. To
measure both, take the temperature sweep at several powers: with temperatures and powers both varying (mode `"TP"`),
$P_c$ is fitted. If you do not want TLS terms at all, leave out `Q_c` (or pass `fit_tls=False`).

## Known limitations

- **One resonance per window.** `fit_s21` has no model for overlapping resonances; window each one (see
  [Large datasets](large-datasets.md#window-wide-sweeps-before-fitting)).
- **Upward sweeps only** for bifurcated resonances, as explained above.
- **Baseline shape.** The gain is at most quadratic and the phase linear in frequency. Strong standing waves need a
  narrower window.
- **Constant mixer offset.** The IQ offset is the mean of the offset measurement; its variation across the band is
  ignored, as in mkidcalculator.
- **Statistical uncertainties only.** The `stderr` values come from the covariance matrix at the minimum, rescaled
  by the reduced chi-square. They assume the model is right and the parameters are not near a bound, and they ignore
  systematic errors such as an uncertain input attenuation or $T_\mathrm{c}$. They are `None` when the covariance
  could not be estimated (see [When fit.success is False](#when-fitsuccess-is-false)).
- **Sub-gap Mattis–Bardeen only.** The conductivity model requires readout photons below the pair-breaking energy,
  $hf < 2\Delta(T)$, which sets the lower bound on `bcs_ratio` described above.

Power sweeps (`fit_power_sweep`, `fit_power_sweep_ladder`, `profile_parameter`) have their own options for readout
heating and TLS saturation; the [power-sweep tutorial](../tutorials/04_power_sweep_nonlinearity.ipynb) covers them,
and [Readout heating](../background/readout-heating.md) explains the model.
