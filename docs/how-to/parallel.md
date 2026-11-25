# Parallel processing

This page explains how `mkidtools` uses several CPU cores at once, what that means for code you write in notebooks
and scripts, and how to run your own functions in parallel. Read it before you fit hundreds of sweeps or reduce more
than a few pulse files.

## Why run in parallel

One $S_{21}$ fit takes from about 10 ms (a linear fit of a clean sweep) to a second (a nonlinear, multi-start fit of
IQ-mixer data). A feedline with 50 resonators measured at 20 temperatures and 10 powers is 10 000 fits. A photon-pulse
reduction takes tens of seconds to minutes per file. Your computer has several cores, but a single Python process
runs Python code on one core at a time, so `mkidtools` starts several **worker processes**, each with its own Python
interpreter, and hands each one part of the work.

Two functions do this for you:

- [`fit_s21_many`](../api/fitting.md) fits many sweeps with `fit_s21`.
- [`reduce_tasks`](../api/pulses.md) (in `mkidtools.pulses.driver`) reduces many pulse runs with
  `reduce_pulse_file`.

## How the workers start, and what that means for you

Python can start worker processes in two main ways. *Fork* copies the running process; *spawn* starts a fresh
Python interpreter. `mkidtools` always uses **spawn**, on every operating system. Spawn is the default on Windows and
macOS, it behaves the same everywhere, and it avoids subtle crashes and slowdowns that forking a process with running
threads (a Jupyter kernel, a multithreaded linear-algebra library) can cause.

A spawned worker starts empty, so everything it needs is sent to it by
[pickling](https://docs.python.org/3/library/pickle.html): the data are copied, and a function is sent **by name**
(its module and function name). The worker then imports that module to find the function. This has two
consequences.

### Functions defined in a notebook cannot be sent to workers

A function you define in a notebook cell lives in the notebook's `__main__` namespace, which a fresh interpreter
cannot import. If you pass such a function to a spawn-based process pool, the worker fails with

```text
AttributeError: Can't get attribute 'my_function' on <module '__main__' ...>
```

and the notebook reports `BrokenProcessPool: A process in the process pool was terminated abruptly`. Lambdas and
functions defined inside other functions cannot be pickled at all.

**The fix** is to put the function in a `.py` file next to the notebook and import it. For example, save this as
`my_analysis.py` in the notebook's folder:

```python
"""Functions for parallel runs (in a module, so that worker processes can import them)."""

from mkidtools import fit_s21


def fit_and_summarise(sweep):
    """Fit one sweep and return only the numbers we need."""
    fit = fit_s21(sweep, nonlinear=True)
    return {
        "T": sweep.temperature,
        "f_r": fit.f_r,
        "Q_i": fit.Q_i,
        "Q_c": fit.Q_c,
        "a": fit.params["a"].value,
        "success": fit.success,
    }
```

and use it from the notebook:

```python
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
from my_analysis import fit_and_summarise

from mkidtools.simulate import make_temperature_sweep
from mkidtools.utils.parallel import single_threaded_blas

sweeps, _ = make_temperature_sweep(np.linspace(0.05, 0.30, 24), seed=3)

with single_threaded_blas():
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(fit_and_summarise, sweeps))

print(rows[0])
```

The workers find `my_analysis.py` because they start in the notebook's folder with the notebook's module search
path. `single_threaded_blas` is explained [below](#blas-threads).

!!! note "Editing the module"
    Workers import the current version of `my_analysis.py` every time a pool starts, but the notebook keeps the
    version it imported first. After editing the file, restart the kernel so that both use the same code.

You do not need this for `fit_s21_many` or `reduce_tasks`: their worker functions live inside `mkidtools`, which the
workers can always import.

### Scripts need an `if __name__ == "__main__":` guard

When a worker starts, it imports your script as a module to recreate its functions. Every statement at the top level
of the script runs again in every worker. If the top level starts a process pool, each worker tries to start its own
pool, and Python stops with

```text
RuntimeError: An attempt has been made to start a new process before the
current process has finished its bootstrapping phase.
```

So put the work in a function and call it under the guard, which is true only in the process you started:

```python
"""Fit every sweep of a temperature sweep in parallel (save as fit_sweeps.py, run with python fit_sweeps.py)."""

import numpy as np

from mkidtools.fitting import fit_s21_many
from mkidtools.simulate import make_temperature_sweep


def main():
    temperatures = np.linspace(0.05, 0.30, 24)  # [K]
    sweeps, _ = make_temperature_sweep(temperatures, seed=3)
    fits = fit_s21_many(sweeps, n_workers=4)
    np.savetxt(
        "fit_results.csv",
        [(s.temperature, f.f_r, f.Q_i, f.Q_c) for s, f in zip(sweeps, fits)],
        delimiter=",",
        header="T_K,f_r_Hz,Q_i,Q_c",
    )
    print(f"fitted {len(fits)} sweeps")


if __name__ == "__main__":
    main()
```

Imports and function definitions stay at the top level; anything that does work goes inside `main()`. Notebooks do
not need the guard.

## Fitting many sweeps: fit_s21_many

`fit_s21_many(sweeps, n_workers=None, per_sweep_kwargs=None, *, errors="warn", **fit_kwargs)` fits a list of
`SweepData` objects and returns a list of `S21FitResult`, in the same order. Keyword arguments that are not its own
are passed to every `fit_s21` call. A typical use is fitting every resonator found on a feedline:

```python
from mkidtools.fitting import fit_s21_many
from mkidtools.resonator_id import find_resonators
from mkidtools.simulate import make_feedline_sweep

resonators = [(4.0e9 + 10e6 * k, 1e5, 3e4) for k in range(1, 50)]  # (f_r [Hz], Q_i, Q_c)
feedline = make_feedline_sweep(resonators, f_lo=4.0e9, f_hi=4.5e9, step=2e3, noise=1e-3)
candidates = find_resonators(feedline)
print(f"found {len(candidates)} resonators")

fits = fit_s21_many([c.sweep for c in candidates], nonlinear=True)
print([f"{fit.Q_i:.3g}" for fit in fits[:5]])
```

The options:

- **`n_workers`**: the number of worker processes. The default is the number of CPU cores, but no more than the
  number of sweeps. Starting the workers costs one to a few seconds, so for fewer than a few dozen sweeps a plain loop
  (`[fit_s21(s) for s in sweeps]`) is just as fast. The fits are independent, so the results are identical to such a
  loop.
- **`n_workers=1`** fits in your own process without starting workers. Use it while you set up an analysis: printed
  output and log messages appear directly, and you avoid the start-up cost.
- **`errors="warn"`** (default): if a fit raises an exception, its entry in the output is `None` and you get a
  `RuntimeWarning` naming the sweep's index and the error. **`errors="raise"`** collects all failures and raises one
  `RuntimeError` listing them after every fit has finished. Either way the message gives the exception, not the full
  traceback; to debug a failing sweep, call `fit_s21` on it directly.
- **`per_sweep_kwargs`**: a list with one dictionary per sweep, for arguments that differ between sweeps. They are
  merged over the shared keyword arguments, so a per-sweep value wins.

A fit that ran but converged badly is still returned; check `fit.success` and the residuals (see
[Fitting tips](fitting-tips.md)).

The most common use of `per_sweep_kwargs` is analog-readout (IQ-mixer) data, where every sweep has its own measured
I/Q offset:

```python
from pathlib import Path

from mkidtools.fitting import fit_s21_many
from mkidtools.io import read_sweep

run_dir = Path("analog_run")  # your folder of analogreadout files
analog_sweeps = [read_sweep(p) for p in sorted(run_dir.glob("sweep_*.npz"))]

fits = fit_s21_many(
    [sw.to_sweep_data() for sw in analog_sweeps],
    per_sweep_kwargs=[{"iq_offset": sw.iq_offset} for sw in analog_sweeps],
    nonlinear=True,
    quadratic_gain=True,
    mixer=True,
)
```

You can also pass per-sweep starting parameters this way, for example `{"params": previous_fit.params}` from a fit
at a neighbouring temperature.

## Reducing many pulse runs: reduce_tasks

A pulse reduction reads a large file, so `mkidtools.pulses.driver` runs each file in its own worker process, which
exits after one file (so memory is returned to the system), and saves each file's products to disk. You describe each
run with a `ReductionTask` and pass the list to `reduce_tasks`:

```python
from pathlib import Path

from mkidtools.fitting import fit_s21
from mkidtools.io import build_manifest, read_sweep
from mkidtools.pulses import LoopParams, MaskSettings, ReductionSettings, load_products
from mkidtools.pulses.driver import ReductionTask, reduce_tasks

manifest = build_manifest("analog_data", resonators={"A": 4.5e9})
runs = manifest[(manifest.kind == "pulse") & ~manifest.exclude]

# Fit each sweep once; several pulse runs usually share one sweep.
loops = {}
for sweep_path in runs.sweep_path.unique():
    sw = read_sweep(sweep_path)
    fit = fit_s21(sw.to_sweep_data(), nonlinear=True, quadratic_gain=True, mixer=True, iq_offset=sw.iq_offset)
    loops[sweep_path] = LoopParams.from_package(fit.params)

out_dir = Path("reduced")
tasks = []
for row in runs.itertuples():
    settings = ReductionSettings(masks=MaskSettings.for_record(int(row.n_samples), loose=True))
    tasks.append(
        ReductionTask(
            key=f"{row.dataset}/{row.stamp}",
            pulse_path=row.pulse_path,
            noise_path=row.noise_path,
            loop=loops[row.sweep_path],
            settings=settings,
            out_stem=str(out_dir / row.dataset / row.stamp),
            energy_eV=row.energy_eV,
        )
    )

for result in reduce_tasks(tasks, n_workers=2):
    status = "ok" if result["ok"] else "FAILED\n" + result["error"]
    print(f"{result['key']}: {status} ({result['wall_s']:.0f} s)")

products = load_products(out_dir / runs.iloc[0].dataset / runs.iloc[0].stamp)
```

Notes:

- `reduce_tasks` is a generator: nothing runs until you loop over it, and results arrive in the order the runs
  finish, not the order of `tasks`. Each result is a dictionary with the task `key`, `ok`, the run time `wall_s`,
  the output `out_stem`, the sizes of the written files, the peak memory of the worker (`peak_rss_bytes`, `None` on
  Windows) and, on failure, the full traceback in `error`. A failed run does not stop the others.
- Each run writes `<out_stem>.npz` and `<out_stem>.json`; [Large datasets](large-datasets.md#save-and-load-reduction-products)
  explains these files.
- The mask settings above (`loose=True`, only a peak-position window) are for a first pass. Choose real mask windows
  from the metric histograms of your data; the
  [photon-pulse tutorial](../tutorials/05_analog_pulses_energy_resolution.ipynb) shows how.
- A custom coordinate transform (`ReductionTask.transform_b`) is pickled to the worker like everything else, so it
  must be a function defined at the top level of an importable module.

## BLAS threads

numpy and scipy do linear algebra with a BLAS library (OpenBLAS, Apple Accelerate, or Intel MKL), which by default
starts one thread per core. With eight workers on an eight-core machine, that would be 64 busy threads competing for
8 cores, which is slower than one thread per worker.

The thread count is read from environment variables when numpy is first imported. `mkidtools` therefore sets them to
1 in your process just before it starts workers, so each new worker inherits them, and restores your previous values
when the pool closes. The variables are listed in `mkidtools.utils.parallel.BLAS_ENV`: `OMP_NUM_THREADS`,
`OPENBLAS_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`, `MKL_NUM_THREADS` and `NUMEXPR_NUM_THREADS`. Your own process
keeps its threads, since its numpy is already loaded.

`fit_s21_many` and `reduce_tasks` do this automatically. For your own pools, use the context manager
`mkidtools.utils.parallel.single_threaded_blas()` as in the example above: create the pool inside the `with` block,
and let the pool finish (leave its own `with` block) before the outer block ends.

## Notebooks or scripts?

Both work with the parallel functions. As a rule of thumb:

- **Notebooks** are best for exploring a dataset, checking fits by eye and making figures, and for runs of up to a
  few minutes.
- **Scripts** are better for long batch jobs (many pulse files, a whole cooldown of sweeps), runs on a remote or
  shared machine (start them with `nohup` or inside `tmux` so they survive a closed connection), and anything you
  want to rerun identically. Have the script save its results (see [Large datasets](large-datasets.md)), then load
  and plot them in a notebook.

The repository has two example scripts to start from: `examples/fit_temperature_sweep.py` fits a whole VNA
temperature (and power) sweep from a folder of NPZ files with `fit_s21_many` and `fit_resonator_sweep`, and
`examples/reduce_analog_run.py` reduces every pulse run of an analog-readout data set with `reduce_tasks`. The
docstring at the top of each script explains how to run it; copy them into your analysis folder and adapt them.

## Memory

Each worker is a separate Python process. It needs roughly 100–200 MB for Python, numpy and scipy alone, plus its
share of the data.

- **Arguments and results are copied** between processes by pickling. Send each worker only the data it needs: fit
  windowed sweeps (for example from `find_resonators`), not a whole feedline sweep per resonator. An `S21FitResult`
  holds the sweep, the model, the calibrated data and the lmfit result, several times the size of the sweep itself;
  for thousands of fits, have your own worker function return only the numbers you need, as `fit_and_summarise`
  does above.
- **Pulse reductions** hold one block of records at a time. Memory per worker grows with
  `ReductionSettings.chunk` (records per block, default 500) times the record length. Check `peak_rss_bytes` in the
  results of `reduce_tasks`; if the machine starts swapping, lower `n_workers` or `chunk`.
- As a rule, use no more workers than physical cores, and keep the number of workers times the peak memory per
  worker below about two thirds of the machine's RAM.
