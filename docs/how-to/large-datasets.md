# Large datasets

This page covers data that is too big to handle carelessly: pulse files of hundreds of megabytes, the products of
pulse reductions, the results of thousands of fits, and wide sweeps with many resonators. The common idea is to keep
only what you need in memory, and to save results in plain, portable formats.

## Stream pulse files instead of loading them

An analog-readout pulse run stores its records in a `.npy` file as half-precision (float16) I and Q values, 4 bytes
per sample. A run of 50 000 records of 4000 samples is therefore 800 MB on disk, and 3.2 GB once converted to
complex128 numbers in memory. Loading several such runs at once can exhaust a laptop's memory, so `mkidtools` reads
them in blocks of records.

### AnalogPulseFile

`mkidtools.io.AnalogPulseFile` is a lightweight handle on one run. Creating it reads only the small
`pulse_<stamp>.npz` file and the header of the `.npy` (its shape and data type), not the records:

```python
from pathlib import Path

import numpy as np

from mkidtools.io import AnalogPulseFile

run_dir = Path("analog_run")  # your folder of analogreadout files
pulse_path = sorted(run_dir.glob("pulse_*.npz"))[0]

pf = AnalogPulseFile(pulse_path)
print(pf)
print(f"{pf.n_pulses} records x {pf.n_samples} samples at {pf.sample_rate / 1e6:.2f} MHz")
print(f"photon energy {pf.energy_eV:.3f} eV, readout tone {pf.f_bias / 1e9:.6f} GHz")
print(f"in memory as complex128: {pf.n_pulses * pf.n_samples * 16 / 1e9:.2f} GB")
print("aborted run (fewer records than configured):", pf.truncated)
```

The records are read through a memory map: the operating system pages in the parts of the file you touch, and
nothing else. `iter_chunks(chunk, start, stop)` yields the records as complex128 arrays of shape
`(n, n_samples)`, at most `chunk` records at a time, so the peak memory is set by `chunk`, not by the file size.
This example computes a rough pulse height for every record, one block at a time:

```python
chunk = 1000
heights = np.empty(pf.n_pulses)
with pf:  # drops the memory map at the end of the block
    for i0, block in zip(range(0, pf.n_pulses, chunk), pf.iter_chunks(chunk=chunk)):
        baseline = block[:, : pf.n_samples // 4].mean(axis=1, keepdims=True)
        heights[i0 : i0 + len(block)] = np.abs(block - baseline).max(axis=1)

print(f"median raw pulse height: {np.median(heights):.3g} (ADC units)")
```

`pf.read(start, stop)` returns a range of records as one array; use it only for small ranges. `pf.open()` returns the
memory map itself (structured float16, shape `(channel, n_pulses, n_samples)`), and `pf.close()` drops it.

### AnalogPulseSource

`mkidtools.pulses.AnalogPulseSource` combines a pulse run with its noise record and is what the pulse reduction
reads. Its `iter_chunks` yields `(first_index, block)` pairs, and maps **only the current block** of the file,
dropping the map before the next one. Use it for full passes over very large files: with one long-lived memory map,
as in `AnalogPulseFile`, every page you have touched counts towards the process's resident memory (on macOS in
particular) until the map is closed, even though the system can reclaim it.

```python
from mkidtools.pulses import AnalogPulseSource

noise_path = pulse_path.with_name(pulse_path.name.replace("pulse_", "noise_"))
src = AnalogPulseSource(pulse_path, noise_path)

n_seen = 0
for i0, block in src.iter_chunks(chunk=1000):
    n_seen += len(block)  # process the block here
print(n_seen, "records;", sum(1 for _ in src.noise_rows()), "noise rows")
```

Raw blocks are the mixer output in ADC units. To convert them to the resonator's $S_{21}$, fit the sweep that set the
readout tone and apply its calibration. The calibration acts on each sample separately, so it can be applied block by
block:

```python
from mkidtools import fit_s21
from mkidtools.io import read_sweep

sweep = read_sweep(run_dir / pf.sweep_file)  # the sweep used to choose the tone
fit = fit_s21(
    sweep.to_sweep_data(), nonlinear=True, quadratic_gain=True, mixer=True, iq_offset=sweep.iq_offset
)
s21_block = fit.calibrate_iq(block, pf.f_bias)  # resonator-only S21 of every sample
print(s21_block.shape, np.abs(s21_block[:, :100]).mean())
```

Noise files are smaller, but `read_noise` still converts every trace to complex128 by default. Pass
`load_traces=False` to read only the metadata and the stored spectrum, or `dtype=np.complex64` to halve the memory
(lossless for float16 data).

`reduce_pulse_file` itself never holds more than one block of records (`ReductionSettings.chunk`, default 500). It
reads the file several times, once per pass, rather than keeping intermediate results for every record, because
reading and calibrating are cheap compared with running out of memory.

## Save and load reduction products

A reduction turns a run of hundreds of megabytes into products of about a megabyte: per-pulse scalars (filter
responses, arrival times, mask flags), templates, filters, noise spectra and averaged pulses, plus metadata.
`save_products` writes them to two files with a common stem:

- `<stem>.npz`: all arrays, compressed (`numpy.savez_compressed`).
- `<stem>.json`: the metadata as human-readable JSON: the settings, the source files, the loop parameters, the
  filter length, the resolving-power scan, timings, and `array_doc`, a description of every array. Non-finite
  numbers are stored as the strings `"nan"` and `"inf"`, and complex numbers as `[real, imag]`.

`load_products(stem)` reads both back into a `ReductionProducts` object with `arrays` and `meta` dictionaries:

```python
from mkidtools.pulses import (
    LoopParams,
    MaskSettings,
    ReductionSettings,
    load_products,
    reduce_pulse_file,
    save_products,
)

loop = LoopParams.from_package(fit.params)
settings = ReductionSettings(chunk=500, masks=MaskSettings.for_record(src.n_samples, loose=True))
products = reduce_pulse_file(src, loop, settings, energy_eV=pf.energy_eV)
npz_path, json_path = save_products(products, Path("reduced") / pf.stamp)
print(f"{npz_path.stat().st_size / 1e6:.1f} MB + {json_path.stat().st_size / 1e3:.0f} kB")

products = load_products(Path("reduced") / pf.stamp)
meta = products.meta
print(meta["n_records"], "records,", meta["n_mask_final"], "pass the masks; filter length", meta["filter_length"])
print(meta["array_doc"]["resp_<set>_<filter>"])
responses = products.arrays["resp_a_phase"]  # phase optimal-filter response of every record
row = next(
    r for r in meta["scan"]
    if r["L"] == meta["filter_length"] and r["set"] == "a" and r["filter"] == "phase"
)
print(f"resolving power: {row['R_gauss_lin']:.1f} measured, {row['R_noise_lin']:.1f} noise limit")
```

The in-memory filter banks (`products.banks`) are not saved; the filters themselves are in the arrays. The
[photon-pulse tutorial](../tutorials/05_analog_pulses_energy_resolution.ipynb) explains the arrays and how to get an
energy resolution from them.

These formats were chosen over Python's `pickle` on purpose. An `.npz` of plain numeric arrays and a JSON text file
can be read by any later version of `mkidtools`, numpy or Python, and from other languages. They can be inspected in
a text editor, and opening them cannot run code. A pickle, by contrast, stores references to the classes that
created it, so it can stop loading when the package changes; and loading a pickle from someone else can execute
arbitrary code.

## Cache fit results

When fitting takes minutes, save the results so you do not fit again every time you restart a notebook. Save the
**numbers**, not the Python objects, for the same reasons as above: a pickled `S21FitResult` contains lmfit and
`mkidtools` objects that may not load after an update. A table with one row per sweep, written to CSV, is enough for
almost everything:

```python
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from mkidtools.fitting import fit_s21_many
from mkidtools.simulate import make_temperature_sweep

cache = Path("temperature_sweep_fits.csv")
if cache.exists():
    table = pd.read_csv(cache)
else:
    sweeps, _ = make_temperature_sweep(np.linspace(0.05, 0.30, 11), seed=3)
    fits = fit_s21_many(sweeps)
    rows = []
    for sweep, fit in zip(sweeps, fits):
        row = {
            "T_K": sweep.temperature,
            "P_vna_dBm": sweep.power_vna_dbm,
            "attenuation_dB": sweep.input_attenuation_dB,
            "source_file": sweep.source_file,
            "success": fit.success,
            "redchi": fit.redchi,
        }
        for name, (value, err) in fit.param_summary().items():
            row[name] = value
            row[f"{name}_err"] = err
        rows.append(row)
    table = pd.DataFrame(rows)
    table["mkidtools_version"] = version("mkidtools")
    table.to_csv(cache, index=False)

print(table[["T_K", "f_r", "f_r_err", "Q_i", "Q_i_err"]].head())
```

pandas writes floats at full precision, so the cached values are the same as the fitted ones. Delete the cache file
whenever you change the fit settings or the data.

If you need the complete parameter set of a fit, including the baseline terms and bounds (for example to restart a
fit from it later), lmfit can write it as JSON:

```python
import lmfit

from mkidtools.simulate import make_s21_sweep

sweep_1, _ = make_s21_sweep()
fit_1 = fit_s21(sweep_1)
Path("fit_params.json").write_text(fit_1.params.dumps())

params = lmfit.Parameters().loads(Path("fit_params.json").read_text())
refit = fit_s21(sweep_1, params=params)  # start from the saved parameters
print(params["Q_i"].value, refit.Q_i)
```

Arrays such as the best-fit model or the calibrated data can be stored with `numpy.savez`, like the sweeps
themselves.

## Window wide sweeps before fitting

`fit_s21` fits one resonance. Give it a window around one resonator, not a wide feedline sweep: other dips in the
window bias the fit, and a sweep with many points is slow to fit and expensive to send to parallel workers.

The easiest way to get windows is resonator finding. Each candidate returned by
[`find_resonators`](../api/resonator_id.md) or `find_resonators_phase` carries a windowed `SweepData` in its
`sweep` attribute. The window extends `window_n_fwhm` times the dip's estimated full width at half depth on each
side (5 by default for `find_resonators`), and is clipped halfway to the neighbouring resonators:

```python
from mkidtools.resonator_id import find_resonators
from mkidtools.simulate import make_feedline_sweep

resonators = [(4.1e9, 1e5, 3e4), (4.25e9, 1e5, 3e4), (4.4e9, 1e5, 3e4)]  # (f_r [Hz], Q_i, Q_c)
feedline = make_feedline_sweep(resonators, f_lo=4.0e9, f_hi=4.5e9, step=2e3, noise=1e-3)
windows = [c.sweep for c in find_resonators(feedline)]
print(feedline.freqs.size, "points in the feedline sweep;", [w.freqs.size for w in windows], "per window")
```

To cut a window yourself, for example around a known frequency, select the points and copy the sweep with
`dataclasses.replace`, which keeps the metadata:

```python
import dataclasses


def window(sweep, center_hz, half_width_hz):
    """Return the part of a SweepData within center_hz ± half_width_hz [Hz]."""
    keep = np.abs(sweep.freqs - center_hz) <= half_width_hz
    return dataclasses.replace(sweep, freqs=sweep.freqs[keep], s21=sweep.s21[keep])


Q_r = 1e5 * 3e4 / (1e5 + 3e4)  # loaded Q of the simulated resonators
one = window(feedline, 4.25e9, half_width_hz=5 * 4.25e9 / Q_r)  # ±5 linewidths
print(one.freqs.size, "points")
```

A good window spans several linewidths $f_\mathrm{r}/Q$ on each side of the resonance (the simulated sweeps span
ten linewidths in total): enough off-resonance points to pin down the baseline, few enough that neighbouring dips and
slow ripples stay out.
