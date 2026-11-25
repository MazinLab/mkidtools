# Using your own data

This page shows how to load measured data into `mkidtools`, how to tell the package the attenuation of your input
line, how to check a sweep before fitting it, and what to write down while you measure. The exact file layouts are
described in [Data formats](../how-to/data-formats.md).

## The data containers

Every loader returns one of two containers from `mkidtools.data`, and every fit takes them as input:

- [`SweepData`](../api/data.md): one frequency sweep at one temperature and one readout power. It holds `freqs`
  (probe frequencies in Hz), `s21` (complex transmission), `temperature` (bath temperature in K), `power_vna_dbm`
  (the power the VNA reports, in dBm), `input_attenuation_dB` (attenuation between the VNA and the device, in dB),
  and optionally `resonator_freq_nominal` (approximate resonance, in Hz) and `source_file`.
- [`MultiPowerSweep`](../api/data.md): sweeps at several readout powers that share one frequency grid, at one
  temperature. `s21_by_power` maps each VNA power (dBm) to a complex array; `at_power(p)` returns one power as a
  `SweepData`.

The loaders read the temperature, power and nominal frequency from the **file name**, because the files written by
the lab's VNA scripts do not store them inside. The file name conventions are listed below.

???+ example "Make practice files to try the loaders on"
    If you do not have data yet, this block writes small files in each supported format, from simulated sweeps, into
    a folder `practice_data/`. The examples on this page read these files. Its `write_keysight_csv` function is also
    a template for saving your own sweeps (or simulated ones) as CSV files that `load_csv` can read.

    ```python
    from pathlib import Path

    import numpy as np

    from mkidtools.simulate import make_feedline_sweep, make_s21_sweep

    folder = Path("practice_data")
    for sub in ("csv", "npz", "power_csv", "feedline"):
        (folder / sub).mkdir(parents=True, exist_ok=True)


    def write_keysight_csv(path, sweep):
        """Write a sweep in the Keysight VNA CSV layout that load_csv reads."""
        with open(path, "w") as fh:
            fh.write("!CSV A.01.01\n!Keysight Technologies,E5080B\n")
            fh.write("BEGIN CH1_DATA\nFreq(Hz),S21(REAL),S21(IMAG)\n")
            for f, z in zip(sweep.freqs, sweep.s21):
                fh.write(f"{f:.3f},{z.real:.9e},{z.imag:.9e}\n")
            fh.write("END\n")


    temperatures_mK = [30, 80, 150]
    for i, t_mK in enumerate(temperatures_mK):
        Q_i = 2e5 / (1 + i)  # pretend the loss grows with temperature
        # one CSV per temperature at -65 dBm, named <device>_<f>GHz-<P>dBm_<T>mK.csv
        sweep, _ = make_s21_sweep(f_r=4.5e9, Q_i=Q_i, temperature=t_mK * 1e-3, seed=i)
        write_keysight_csv(folder / "csv" / f"Dev1_4p50000GHz-65dBm_{t_mK}mK.csv", sweep)
        # one NPZ per temperature with three powers, named <f>ghz_<T>mK.npz
        arrays = {}
        for power in (-75, -65, -55):
            sweep, _ = make_s21_sweep(f_r=4.5e9, Q_i=Q_i, seed=10 * i - power)
            arrays["freqs"] = sweep.freqs
            arrays[str(power)] = sweep.s21
        np.savez(folder / "npz" / f"4.500ghz_{t_mK:.3f}mK.npz", **arrays)

    # a manual power sweep at one temperature: files named only by power
    for power in (-45, -35, -25):
        sweep, _ = make_s21_sweep(f_r=4.5e9, seed=-power)
        write_keysight_csv(folder / "power_csv" / f"{power}dBm.csv", sweep)

    # wide feedline sweeps with three resonators, named by the band centre
    for i, t_mK in enumerate(temperatures_mK):
        shift = -2e3 * i  # resonances move down slightly as T rises
        resonators = [(4.10e9 + shift, 1e5, 3e4), (4.25e9 + shift, 1e5, 3e4), (4.40e9 + shift, 1e5, 3e4)]
        feedline = make_feedline_sweep(resonators, f_lo=4.0e9, f_hi=4.5e9, step=5e3, noise=1e-3, seed=i)
        np.savez(folder / "feedline" / f"4.250ghz_{t_mK:.3f}mK.npz", freqs=feedline.freqs, **{"-60": feedline.s21})

    print(sorted(str(p.relative_to(folder)) for p in folder.rglob("*.*")))
    ```

## VNA CSV files

`load_csv` reads one sweep exported by a Keysight VNA (the E5080B and similar models) as CSV: comment lines start
with `!`, and the data columns `Freq(Hz)`, `S21(REAL)` and `S21(IMAG)` are read, so other columns are ignored.

```python
from mkidtools.io import load_csv

sweep = load_csv("practice_data/csv/Dev1_4p50000GHz-65dBm_80mK.csv", input_attenuation_dB=60.0)
print(sweep.temperature, sweep.power_vna_dbm, sweep.resonator_freq_nominal, sweep.power_at_device_dbm)
```

The file name tells the loader the temperature, power and frequency. Two forms are understood:

| Form | Example | Parsed as |
|---|---|---|
| `<device>_<f>GHz-<P>dBm_<T>mK.csv`, with `p` as the decimal point in the frequency | `Dev1_4p50000GHz-65dBm_80mK.csv` | $f$ = 4.5 GHz, $P$ = −65 dBm, $T$ = 80 mK |
| Any name containing a `<T>mK` and a `<P>dBm` field, in any order; a `<f>GHz` field is optional | `Dev1_feedline_30mK-65dBm.csv`, `chipA_80.5mK_-60dBm_4.5GHz.csv` | $T$ = 30 mK, $P$ = −65 dBm, no frequency; $T$ = 80.5 mK, $P$ = −60 dBm, $f$ = 4.5 GHz |

!!! warning "Powers are always read as negative"
    The power field is read as $-|P|$, because MKID readout powers are almost always below 0 dBm. A file named
    `..._+5dBm_...` or `..._5dBm_...` is loaded as −5 dBm. If you measured at a positive VNA power, pass
    `power_vna_dbm=` explicitly.

If the name has no temperature and power fields, give them as arguments; `load_csv` then does not parse the name:

```python
sweep = load_csv("practice_data/power_csv/-35dBm.csv", temperature=0.030, power_vna_dbm=-35.0)
```

## NPZ files

`load_npz` reads a NumPy `.npz` archive holding a `freqs` array (Hz) and one complex $S_{21}$ array per readout
power, keyed by the VNA power as a string such as `"-65"`. It returns a `MultiPowerSweep`:

```python
from mkidtools.io import load_npz

multi = load_npz("practice_data/npz/4.500ghz_80.000mK.npz", input_attenuation_dB=60.0)
print(multi.temperature, multi.vna_powers, multi.powers_at_device_dbm)
sweep = multi.at_power(-65.0)  # a SweepData
```

`at_power` needs one of the stored powers exactly (`multi.vna_powers` lists them). The name must contain the
frequency and temperature in one of these forms:

| Form | Example | Parsed as |
|---|---|---|
| `<f>ghz_<T>mK.npz` | `4.500ghz_10.000mK.npz` | $f$ = 4.5 GHz, $T$ = 10 mK |
| `<f>ghz_nominal_<Tset>mK_<T>.npz` (temperature set point, then the thermometer reading in mK) | `4.500ghz_nominal_20mK_20.005000.npz` | $f$ = 4.5 GHz, $T$ = 20.005 mK |
| `<f>ghz_baseline_<T>.npz` (base temperature) | `4.500ghz_baseline_10.000000.npz` | $f$ = 4.5 GHz, $T$ = 10 mK |

Text before the frequency is allowed (`res2_4.512ghz_100.0mK.npz` works), and letter case does not matter.

## Folders of files

Measurements usually produce one file per temperature, so there are loaders for whole folders. Each returns its
sweeps sorted by temperature.

```python
from mkidtools.io import (
    list_resonators,
    load_power_sweep_csv_directory,
    load_temperature_power_directory,
    load_temperature_sweep,
)

# one SweepData per file at one VNA power (works for NPZ and CSV files)
sweeps = load_temperature_sweep("practice_data/npz", power_vna_dbm=-65.0, input_attenuation_dB=60.0)
print([s.temperature for s in sweeps])

# one MultiPowerSweep per NPZ file (all powers)
multis = load_temperature_power_directory("practice_data/npz", input_attenuation_dB=60.0)

# CSV files named only by power, all at one temperature you supply
power_sweep = load_power_sweep_csv_directory(
    "practice_data/power_csv", temperature=0.030, input_attenuation_dB=60.0
)
print(power_sweep.vna_powers)

# which resonators (filename frequencies) a folder contains
print(list_resonators("practice_data/npz"))
```

When one folder holds files for several resonators, pass `resonator_freq=` (in Hz) to `load_temperature_sweep` or
`load_temperature_power_directory` to select one; files whose name frequency is more than `freq_tolerance_hz`
(default 1 MHz) away are skipped. `list_resonators` lists the frequencies that occur in a folder's file names.

For wide **feedline** sweeps that contain several resonators per file, `load_feedline_temperature_sweep` finds the
resonators in every file with [`find_resonators`](../api/resonator_id.md), cuts a window around each, and groups
the windows by resonator across temperatures:

```python
from mkidtools.io import load_feedline_temperature_sweep

by_resonator = load_feedline_temperature_sweep("practice_data/feedline", power_vna_dbm=-60.0)
for f_nominal, windows in by_resonator.items():
    print(f"{f_nominal / 1e9:.4f} GHz: {len(windows)} temperatures")
```

The keys are the resonance frequencies found in the coldest file. The
[resonator-finding tutorial](../tutorials/02_find_resonators.ipynb) explains the detection options
(`resonator_id_kwargs`).

!!! warning "Folder loaders skip files they cannot parse"
    The folder loaders silently skip files whose names do not match a convention, files at a different power, and
    files they cannot read. Always check that the number of sweeps you got back is the number of files you expected.
    `load_temperature_sweep` compares powers exactly, so pass the power as it appears in the file names (for
    example `-65.0`, not `-65.2`).

## Analog-readout (IQ mixer) data

Data from the lab's analog homodyne readout (the mkidcalculator file format, written by the analogreadout
acquisition software) has its own readers in `mkidtools.io`. The main ones are:

- `read_sweep(path)` reads one `sweep_*.npz` into an `AnalogSweep`. Its `to_sweep_data()` method returns a
  `SweepData` of the raw mixer output, and `iq_offset` is the measured I/Q offset of the mixer, which the fit
  needs.
- `build_manifest(root, resonators={...})` lists every sweep and pulse run under a data folder, pairs each pulse
  run with its noise file and sweep by timestamp, and returns a `pandas.DataFrame`.
- `AnalogPulseFile` and `mkidtools.pulses.AnalogPulseSource` read pulse records without loading the whole file
  into memory (see [Large datasets](../how-to/large-datasets.md)).

An IQ-mixer sweep is fitted with the mixer terms switched on:

```python
from pathlib import Path

from mkidtools import fit_s21
from mkidtools.io import read_sweep

run_dir = Path("analog_run")  # your folder of analogreadout files
analog = read_sweep(sorted(run_dir.glob("sweep_*.npz"))[0])
fit = fit_s21(
    analog.to_sweep_data(), nonlinear=True, quadratic_gain=True, mixer=True, iq_offset=analog.iq_offset
)
print(f"f_r = {fit.f_r / 1e9:.6f} GHz, Q_i = {fit.Q_i:.3g}, Q_c = {fit.Q_c:.3g}")
```

[Data formats](../how-to/data-formats.md#analog-readout-files) lists the files in such a folder,
[Fitting tips](../how-to/fitting-tips.md#iq-mixer-data) explains the mixer options, and the
[photon-pulse tutorial](../tutorials/05_analog_pulses_energy_resolution.ipynb) goes through a whole run.
`mkidtools.simulate.write_analog_run` writes a synthetic run in this format if you want one to practise on.

## When your files do not match: build a SweepData yourself

If your files have another layout or naming scheme, read the arrays with NumPy or pandas and create the container
directly. Only `freqs`, `s21`, `temperature` and `power_vna_dbm` are required.

```python
import numpy as np

from mkidtools import MultiPowerSweep, SweepData

# For example, a text file with columns: frequency [Hz], |S21| [dB], phase [deg]
freqs = np.linspace(4.4995e9, 4.5005e9, 801)
mag_db = np.full(freqs.size, -30.0)
phase_deg = np.zeros(freqs.size)
# freqs, mag_db, phase_deg = np.loadtxt("my_sweep.txt", unpack=True)

s21 = 10 ** (mag_db / 20) * np.exp(1j * np.deg2rad(phase_deg))  # dB and degrees to complex
sweep = SweepData(
    freqs=freqs,
    s21=s21,
    temperature=0.050,  # [K]
    power_vna_dbm=-60.0,  # [dBm]
    input_attenuation_dB=62.0,  # [dB]
    source_file="my_sweep.txt",
)

# Several powers on one frequency grid
multi = MultiPowerSweep(
    freqs=freqs,
    s21_by_power={-70.0: s21, -60.0: s21},
    temperature=0.050,
    input_attenuation_dB=62.0,
)
```

Two conversions trip people up:

- **Frequency must be in Hz.** Many instruments export GHz or MHz; multiply by `1e9` or `1e6`.
- **Magnitude in dB means $20\log_{10}|S_{21}|$**, so the linear magnitude is $10^{\,\mathrm{dB}/20}$, not
  $10^{\,\mathrm{dB}/10}$. If your file gives real and imaginary parts, use `re + 1j * im` directly.

If you load data in a new format often, consider adding a loader to `mkidtools.io`; see
[Contributing](../contributing.md).

## Set the input attenuation

The VNA reports the power at its output port, $P_\mathrm{VNA}$. The power that reaches the resonator is lower by the
total attenuation $A$ of the input line: the cryogenic attenuators at each temperature stage plus the loss of the
cables, at the resonance frequency,

$$P_\mathrm{device}\,[\mathrm{dBm}] = P_\mathrm{VNA}\,[\mathrm{dBm}] - A\,[\mathrm{dB}].$$

Typical input lines have $A$ = 50–80 dB. Power-dependent physics (TLS saturation, the nonlinearity, readout heating)
depends on $P_\mathrm{device}$, so set `input_attenuation_dB` whenever you analyse a power sweep or fit TLS loss.
For a single $S_{21}$ fit it does not matter.

Every loader takes `input_attenuation_dB=`, and you can also set it afterwards, because the containers are ordinary
Python dataclasses:

```python
for s in sweeps:
    s.input_attenuation_dB = 62.0
print(sweeps[0].power_vna_dbm, sweeps[0].power_at_device_dbm)
```

The joint power-sweep fits read the attenuation from the `MultiPowerSweep` unless you pass it. `fit_resonator_sweep`
takes plain arrays, so give it `input_attenuation_dB=` (and `powers_vna_dbm=`) yourself. For analog-readout data,
`AnalogSweep.to_sweep_data()` stores the negative of the attenuator setting as `power_vna_dbm` and leaves
`input_attenuation_dB` at 0; add your line's attenuation yourself.

Your attenuation estimate is uncertain by a few dB (cable losses change on cooling and with frequency). Record how
you arrived at the number, and quote device powers with that uncertainty.

## Check a loaded sweep before fitting

Look at every new data set before fitting it. This function plots the magnitude, the unwrapped phase, and the path
in the complex plane:

```python
import matplotlib.pyplot as plt


def plot_sweep(sweep):
    """Plot |S21| [dB], unwrapped phase [rad] and the I/Q path of one SweepData."""
    f_ghz = sweep.freqs / 1e9
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    axes[0].plot(f_ghz, 20 * np.log10(np.abs(sweep.s21)))
    axes[0].set(xlabel="frequency [GHz]", ylabel="|S21| [dB]")
    axes[1].plot(f_ghz, np.unwrap(np.angle(sweep.s21)))
    axes[1].set(xlabel="frequency [GHz]", ylabel="phase [rad]")
    for ax in axes[:2]:
        ax.ticklabel_format(axis="x", useOffset=False)
    axes[2].plot(sweep.s21.real, sweep.s21.imag, ".", ms=2)
    axes[2].set(xlabel="I", ylabel="Q")
    axes[2].set_aspect("equal", adjustable="datalim")
    fig.suptitle(f"T = {sweep.temperature * 1e3:.1f} mK, P_VNA = {sweep.power_vna_dbm:.1f} dBm")
    fig.tight_layout()
    plt.show()


sweep = load_csv("practice_data/csv/Dev1_4p50000GHz-65dBm_80mK.csv")
print(f"{sweep.freqs.size} points, {sweep.freqs.min() / 1e9:.6f}-{sweep.freqs.max() / 1e9:.6f} GHz")
plot_sweep(sweep)
```

Things to check:

- **Units and range.** The printed frequencies should be in GHz after dividing by $10^9$; if they come out as
  0.0000045, the file was in GHz already. The resonance should be inside the sweep, ideally near the middle.
- **Span and sampling.** The span should cover several linewidths $f_\mathrm{r}/Q$ (the simulated sweeps use
  ten), with at least ten or so points across the linewidth. Too narrow a span leaves the baseline unconstrained;
  too few points make $Q$ unreliable.
- **A clean circle.** In the I/Q panel the resonance should trace a smooth (possibly tilted, offset) circle. A
  steady phase slope across the band is cable delay and is fitted; a ripple in $|S_{21}|$ is a standing wave in the
  cabling.
- **Nonlinearity.** At high power the dip leans to lower frequency and becomes sharp on one side; past
  bifurcation it jumps. Fit such sweeps with `nonlinear=True` (see [Fitting tips](../how-to/fitting-tips.md)).
- **Glitches.** Isolated outlier points, steps, or a second resonance in the window will bias the fit; cut the window
  or remove them.

## Fit a measured sweep: recipe and checklist

For a measured VNA sweep, start from this call:

```python
from mkidtools import fit_s21

fit = fit_s21(sweep, nonlinear=True, quadratic_gain=True)
print(f"success = {fit.success}, reduced chi-square = {fit.redchi:.2f}, nonlinear fit kept = {fit.nonlinear}")
print(f"a = {fit.params['a'].value:.3f}, cable delay = {fit.params['tau'].value * 1e9:.1f} ns")
for name, (value, err) in fit.param_summary().items():
    print(f"{name:>4s} = {value:.10g} ± {'n/a' if err is None else f'{err:.2g}'}")
```

`nonlinear=True` lets the fit find the kinetic-inductance nonlinearity; it keeps the nonlinear fit only if the
Akaike information criterion improves, so it costs nothing on a linear sweep except time. `quadratic_gain=True`
lets the baseline curve, which measured baselines usually do. For IQ-mixer data add `mixer=True` and
`iq_offset=` (see [Fitting tips](../how-to/fitting-tips.md#iq-mixer-data)).

Then check, in this order:

1. **`fit.success`.** If it is `False`, look at `fit.lmfit_result.message`. If the minimizer converged
   (`fit.lmfit_result.success` is `True`) but `fit.lmfit_result.errorbars` is `False`, the values are fine but the
   uncertainties are missing: refit with `method="least_squares"`
   ([details](../how-to/fitting-tips.md#when-fitsuccess-is-false)).
2. **`fit.redchi`.** Close to 1 for a good fit; somewhat above 1 is common on measured data. Values of several or
   more mean the model misses something ([noise and weights](../how-to/fitting-tips.md#noise-estimates-and-weights-sigma)).
3. **`fit.nonlinear` and `a`.** `fit.nonlinear` says whether the nonlinear fit was kept. `a` should be well below
   `a_max` = 0.77; at `a_max`, the sweep may have bifurcated
   ([bifurcated sweeps](../how-to/fitting-tips.md#bifurcated-sweeps-a_max-and-robust_nonlinear)).
4. **No parameter on a bound.** `fit_s21` does not warn about this; use the `params_at_bounds` helper from
   [Fitting tips](../how-to/fitting-tips.md#parameters-at-their-bounds).
5. **The residuals.** Plot them (the `plot_residuals` helper in
   [Fitting tips](../how-to/fitting-tips.md#read-the-residuals), or `plot_fit` in
   [tutorial 1](../tutorials/01_s21_resonator_fit.ipynb)). They should show no pattern near the resonance.

The cable delay is a useful sanity check too: tens of nanoseconds for cryostat wiring. Tutorial 1 works through
each check, including what failed fits look like.

## What to record during measurements

Most metadata cannot be recovered afterwards. Record at least the following in your lab notebook or in a file next
to the data, and use a file naming scheme the loaders understand.

**Device and setup**

- Device, chip and wafer identifiers; the film material and thickness; the design resonance frequencies.
- Cooldown identifier and date; anything changed in the setup since the last cooldown.
- Every attenuator on the input line (value and temperature stage), cable types and lengths, and measured cable
  losses, so you can compute `input_attenuation_dB`.
- The output chain: cryogenic amplifier (model, bias), room-temperature amplifiers.
- Magnetic shielding, light-tightness (dark or illuminated), and any optical source.

**Each sweep**

- Bath temperature, the thermometer used and its location, and how long you waited for it to settle; for
  temperature sweeps, the set point and the reading.
- VNA output power, IF bandwidth, averaging, number of points, span and centre.
- Sweep direction (up or down in frequency); this matters for nonlinear and bifurcated resonances.
- The critical temperature $T_\mathrm{c}$ of the film, if measured (needed for temperature-sweep fits).

**Analog readout and photon pulses**

- Synthesiser power and attenuator settings, the readout tone frequency, and the sweep used to choose it.
- IQ-mixer calibration (if any), sample rate, record length, trigger level and position.
- Source wavelength (or energy), filters, and the photon rate; which runs had the source off (dark counts).
