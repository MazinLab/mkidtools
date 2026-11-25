# Tutorial datasets

The tutorials and the test suite run on simulated data from `mkidtools.simulate`, so they work on any computer. The
lab also keeps a small set of **measured** datasets that let you repeat parts of the tutorials on real data. This
page explains where those datasets live, how to point `mkidtools` at them, and the rules for using them.

You do not need the tutorial datasets to use the package or to follow the tutorials.

## Where the data live

The datasets are not in the git repository: they are too large for git, and measured lab data are not meant to be
published with the code. They are kept in a folder on a lab drive. Ask your group for its location; it is not
recorded in the repository. Copy the folder to your computer (or mount the drive) anywhere you like.

The folder contains one subfolder per dataset:

```text
mkidtools-tutorial-data/
├── temperature_sweep/   VNA sweeps of three resonators at several bath temperatures and readout powers,
│                        one NPZ file per resonator and temperature
└── analog_run/          a trimmed analog-readout photon-pulse run: sweep, noise and pulse files
                         in the mkidcalculator file format
```

Both are in the formats described in [Data formats](../how-to/data-formats.md), so the ordinary loaders read them:
`load_temperature_sweep` and `load_temperature_power_directory` for `temperature_sweep/`, and the readers in
`mkidtools.io.analog_readout` for `analog_run/`.

### `metadata.yaml`: what the files don't record

Some numbers an analysis needs are not in the data files: they were measured separately or are properties of the
cryostat. Each dataset folder therefore has a small `metadata.yaml`, which the tutorials and the `realdata` tests
read:

| File | Key | Meaning |
|---|---|---|
| `temperature_sweep/metadata.yaml` | `T_c_K` | Critical temperature of the film [K], measured by DC transport |
| | `input_attenuation_dB` | Total attenuation from the VNA output to the device input [dB] |
| `analog_run/metadata.yaml` | `resonators` | Label → approximate resonance frequency [Hz], the mapping `build_manifest` needs |
| | `T_c_K` | Critical temperature of the film [K], when known |

For your own data you supply these values yourself, either in a file like this or directly as variables in your
analysis. They matter: the gap ratio from a temperature fit is only as good as the T_c you give it, and the input
attenuation sets the internal power that the TLS and readout-heating models depend on.

## Point mkidtools at the data

`mkidtools` finds the folder through the environment variable `MKIDTOOLS_TUTORIAL_DATA`, which must hold the path of
the top-level folder (the one that contains `temperature_sweep/` and `analog_run/`). Choose one of the following
ways to set it.

### In your shell

On macOS or Linux, add this line to your shell start-up file (`~/.zshrc` for zsh, the macOS default, or `~/.bashrc`
for bash), then open a new terminal:

```bash
export MKIDTOOLS_TUTORIAL_DATA="$HOME/data/mkidtools-tutorial-data"
```

On Windows, run this once in a Command Prompt or the Miniforge Prompt; it takes effect in terminals you open
afterwards:

```bat
setx MKIDTOOLS_TUTORIAL_DATA "D:\data\mkidtools-tutorial-data"
```

### In the conda environment

conda can store variables with an environment, so they are set whenever the environment is active. With the
environment activated:

```bash
conda env config vars set MKIDTOOLS_TUTORIAL_DATA="$HOME/data/mkidtools-tutorial-data"
conda deactivate
conda activate mkidtools
```

The variable takes effect after you re-activate the environment. `conda env config vars list` shows the stored
variables, and `conda env config vars unset MKIDTOOLS_TUTORIAL_DATA` removes it. On Windows, write the path out in
full (for example `D:\data\mkidtools-tutorial-data`), since `$HOME` is not expanded there.

### In a notebook

You can also set the variable from Python at the top of a notebook, before any code looks for the data:

```python
import os

os.environ["MKIDTOOLS_TUTORIAL_DATA"] = "/path/to/mkidtools-tutorial-data"
```

This lasts until the kernel restarts. Do not commit a notebook with your local path in it; prefer one of the methods
above.

!!! note "Restart Jupyter after setting the variable in a shell"
    A program sees the environment variables that existed when it started. If you set the variable in your shell or
    conda environment while JupyterLab was running, close JupyterLab and start it again from a new terminal.

## Check that the data are found

`mkidtools.datasets.tutorial_data_dir` returns the folder as a `pathlib.Path`, or `None` when the variable is unset
or empty or the folder does not exist. Pass a dataset name to get one subfolder:

```python
from mkidtools.datasets import tutorial_data_dir

print(tutorial_data_dir())                     # the top-level folder, or None
print(tutorial_data_dir("temperature_sweep"))  # one dataset, or None
print(tutorial_data_dir("analog_run"))
```

## How the tutorials use the data

Each tutorial runs completely on simulated data. Where a tutorial has an optional real-data section, it starts by
asking for the dataset and skips the section when the answer is `None`, so the notebook still runs top to bottom
without the data. You can use the same pattern in your own notebooks:

```python
from mkidtools import list_resonators
from mkidtools.datasets import tutorial_data_dir

data_dir = tutorial_data_dir("temperature_sweep")
if data_dir is None:
    print("Tutorial data not found (see MKIDTOOLS_TUTORIAL_DATA); skipping this section.")
else:
    resonators = list_resonators(data_dir)
    print(f"{len(resonators)} resonators:", [f"{f / 1e9:.4f} GHz" for f in resonators])
```

If you write a tutorial with a real-data section, follow the same pattern: keep all real-data work inside the branch
that runs only when the data are found, and print a message starting with "Tutorial data not found" otherwise.
`tools/execute_notebooks.py` checks for that message when it re-executes the tutorials.

The test suite works the same way: tests marked `realdata` run only when `MKIDTOOLS_TUTORIAL_DATA` points at the
data, and are skipped otherwise (and always in continuous integration). Run them with `pytest -m realdata`.

## Rules for real data

The repository is public, so measured data and results derived from them must not end up in it.

- **Never commit real-data results.** That includes notebook outputs (printed numbers and figures), saved figures,
  fit results and reduced files. Before committing a tutorial you ran with the data, re-execute it with
  `python tools/execute_notebooks.py`, which unsets `MKIDTOOLS_TUTORIAL_DATA` so that only the simulated-data cells
  produce output. For other notebooks, clear the outputs with
  `jupyter nbconvert --clear-output --inplace <notebook>.ipynb`.
- **Never copy the data into the repository**, not even into an ignored folder that might be added by mistake.
- **Keep your own analyses elsewhere.** Analysis of your measurements belongs in a separate analysis repository (or
  folder) that imports `mkidtools`; see [Contributing](../contributing.md).
