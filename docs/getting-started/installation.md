# Installation

This page shows how to install `mkidtools` on your computer, check that it works, and use it from Jupyter. It
takes about ten minutes. You need Python 3.10 or newer; the lab uses Python 3.13.

`mkidtools` is installed from a copy of its git repository (a *clone*), in **editable** mode. Editable means that
Python imports the package straight from your clone, so when you update the clone with `git pull` you get the new
version without reinstalling.

## Before you start

You need two programs:

- **git**, to download the repository. On macOS, run `xcode-select --install` in a terminal if `git --version`
  does not work. On Windows, install [Git for Windows](https://git-scm.com/download/win).
- **conda**, to manage Python environments. We recommend
  [Miniforge](https://github.com/conda-forge/miniforge), a minimal conda installer that uses the community
  `conda-forge` package channel. On Apple-silicon Macs (M1 and later) it installs native arm64 packages, which are
  much faster than the Intel versions.

If you already manage Python another way (for example with `venv` and pip), skip to
[Option B](#option-b-pip-into-an-existing-environment).

Get the repository address from the lab (it is the address of the lab's GitHub repository) and clone it:

```bash
git clone <repository URL>
cd mkidtools
```

All the commands below are run from inside this `mkidtools` folder.

## Option A: a conda environment (recommended)

The file `environment.yml` at the top of the repository describes a complete environment named `mkidtools`: Python
3.13, the scientific dependencies from `conda-forge`, JupyterLab, and `mkidtools` itself installed in editable mode
with its development and documentation extras.

```bash
conda env create -f environment.yml
conda activate mkidtools
```

Activate the environment (`conda activate mkidtools`) every time you open a new terminal to work with the package.

## Option B: pip into an existing environment

Activate the Python environment you want to use (Python 3.10 or newer), then install the package in editable mode:

```bash
pip install -e .
```

This installs the required dependencies: numpy (≥ 2.0), scipy, matplotlib, lmfit, PyYAML and pandas. Two optional
groups of extras add tools you may want:

| Extra | Command | Adds |
|---|---|---|
| `dev` | `pip install -e ".[dev]"` | pytest, pytest-cov and hypothesis (testing), ruff (linting), sympy (for the derivation scripts), nbmake (testing notebooks), ipykernel (Jupyter) |
| `docs` | `pip install -e ".[docs]"` | MkDocs Material and the plugins that build this documentation site |
| `em` | `pip install -e ".[em]"` | gdstk, to read and write GDSII layouts for the electromagnetic solver (`mkidtools.em`); generated layouts work without it |

You can combine them: `pip install -e ".[dev,docs]"`. Keep the quotes; without them, zsh (the default shell on
macOS) tries to interpret the square brackets and fails with `no matches found`.

## Check the installation

First check that Python finds the package, and that it comes from your clone:

```bash
python -c "import mkidtools; print(mkidtools.__file__)"
```

The printed path should end in `mkidtools/src/mkidtools/__init__.py` inside the folder you cloned. If it points
somewhere else, an older copy is installed in that environment; remove it with `pip uninstall mkidtools` and
install again.

Then run a real fit on synthetic data:

```bash
python -c "from mkidtools.simulate import make_s21_sweep; from mkidtools import fit_s21; sweep, truth = make_s21_sweep(); print(fit_s21(sweep).Q_i)"
```

This should print a number close to 100000, the internal quality factor of the simulated resonator.

If you installed the `dev` extra, you can also run the test suite from the repository folder (it can take several
minutes):

```bash
pytest
```

## Use mkidtools from Jupyter

Jupyter runs your notebook code in a *kernel*, a Python process that belongs to one environment. To use
`mkidtools` from a notebook, the kernel must come from the environment where you installed it.

The conda environment from Option A already contains JupyterLab, so the simplest way is to start JupyterLab from
that environment:

```bash
conda activate mkidtools
jupyter lab
```

If you prefer to run JupyterLab (or VS Code) from a different environment, register the `mkidtools` environment as
a named kernel once:

```bash
conda activate mkidtools
python -m ipykernel install --user --name mkidtools --display-name "Python (mkidtools)"
```

The kernel "Python (mkidtools)" then appears in the kernel menu of JupyterLab, Jupyter Notebook and VS Code. With
Option B, install `ipykernel` first (it is part of the `dev` extra).

To check that a notebook uses the right environment, run this in a cell:

```python
import sys
import mkidtools

print(sys.executable)
print(mkidtools.__file__)
```

The first line should point into the `mkidtools` environment and the second into your clone.

!!! tip "Restart the kernel after updating"
    Python imports each module only once per kernel. After you `git pull` (or edit the package source), restart the
    kernel (Kernel → Restart) so the notebook picks up the new code.

## Notes for Windows

- Run the commands above in the **Miniforge Prompt** (or Anaconda Prompt), which has conda on its path.
- Write file paths with forward slashes (`"D:/data/run1"`), as raw strings (`r"D:\data\run1"`), or with
  `pathlib.Path`. In an ordinary Python string, backslashes start escape sequences, so `"D:\data\new"` contains a
  newline character.
- Parallel functions such as `fit_s21_many` start fresh Python worker processes. In a script, the code that calls
  them must sit under `if __name__ == "__main__":`; see [Parallel processing](../how-to/parallel.md). Notebooks
  work without changes.
- The peak-memory figures that the pulse-reduction driver records are not available on Windows and are stored as
  `None`.

## Notes for macOS

- Use the arm64 (Apple silicon) build of Miniforge on M-series Macs. You can check with
  `python -c "import platform; print(platform.machine())"`, which should print `arm64`.
- numpy and scipy from `conda-forge` use a multithreaded linear-algebra (BLAS) library. `mkidtools` limits each
  parallel worker to one BLAS thread, so you do not need to set thread variables yourself; see
  [Parallel processing](../how-to/parallel.md#blas-threads).

## Upgrade to a newer version

Because the package is installed in editable mode, updating your clone updates the package:

```bash
cd mkidtools
git pull
```

Then restart any running Jupyter kernels. Read `CHANGELOG.md` in the repository for what changed.

Reinstall only when the dependencies change (when `pyproject.toml` or `environment.yml` changed in the update):

```bash
conda env update -f environment.yml --prune   # Option A
pip install -e ".[dev]"                       # Option B
```

If you edited files in the package yourself, `git pull` may refuse to overwrite them. Keep your own analysis code
outside the repository (for example in a separate analysis folder or repository that imports `mkidtools`), so
updating never conflicts with your work.

## Build the documentation locally

The documentation you are reading is built with MkDocs. With the `docs` extra installed, run this from the
repository folder:

```bash
mkdocs serve
```

and open the address it prints (usually <http://127.0.0.1:8000>) in a browser. The site rebuilds when you edit a
page.
