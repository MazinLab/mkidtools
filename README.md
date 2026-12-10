# mkidtools

`mkidtools` is a Python package for analysing measurements of microwave kinetic inductance detectors (MKIDs). It
fits resonator transmission ($S_{21}$) sweeps from vector network analysers and IQ-mixer readouts, turns temperature
and power sweeps into physical parameters (the superconducting gap, the kinetic inductance fraction, two-level-system
loss, readout heating), and processes photon pulses into optimal filters and energy resolution. It also models
resonators from their layout: a fast quasi-static electromagnetic solver gives the resonance frequency, current
density, kinetic inductance fraction, coupling quality factor and the response to photons absorbed anywhere on the
resonator. Every analysis can be tried first on synthetic data with known parameters from `mkidtools.simulate`.

## Features

- **S21 resonator fits** (`fit_s21`, `fit_s21_many`): resonant frequency, internal and coupling quality factors,
  asymmetry and kinetic-inductance nonlinearity, with uncertainties; VNA data and analog IQ-mixer data (mixer
  imbalance and offset); parallel fitting of many sweeps.
- **Temperature sweeps** (`fit_resonator_sweep`): Dynes-broadened Mattis–Bardeen fits for the gap $\Delta_0$ and the
  kinetic inductance fraction $\alpha$, with optional two-level-system (TLS) loss.
- **Power sweeps** (`fit_power_sweep`, `fit_power_sweep_ladder`): joint fits of kinetic-inductance nonlinearity, TLS
  saturation and readout heating.
- **Photon pulses** (`mkidtools.pulses`): streaming, low-memory reduction of analog-readout pulse runs: masks,
  templates, optimal filters, energy calibration and resolving power, with a parallel driver for many runs.
- **Resonator finding** (`find_resonators`, `find_resonators_phase`): locate and window resonators in wide feedline
  sweeps.
- **Superconductivity models**: BCS gap, Mattis–Bardeen conductivity, and Usadel solvers for proximity-effect
  multilayers.
- **Planar resonator electromagnetics** (`mkidtools.em`): from a GDSII layout (or a parametric one) and each film's
  sheet inductance, in seconds rather than a full-wave simulation:
  - the resonance frequency, the current density on all metal, and the kinetic inductance fraction of each material
    (the active fraction of hybrid resonators), including the geometric inductance;
  - the sheet inductance that matches a measured frequency;
  - the coupling quality factor $Q_c$ with its capacitive and inductive parts;
  - the response to a quasiparticle at each point, pulse shapes for every absorption point and pulse-height
    distributions for devices without a microlens, including quasiparticle trapping in hybrid resonators.

  Coplanar-waveguide line parameters are in `mkidtools.models.cpw`.
- **Loaders** for Keysight VNA CSV files, NPZ sweep files and the mkidcalculator / analogreadout file format.

## Installation

`mkidtools` needs Python 3.10 or newer. Clone the repository, then either create the conda environment (recommended;
it includes JupyterLab and the development tools):

```bash
git clone <repository URL>
cd mkidtools
conda env create -f environment.yml
conda activate mkidtools
```

or install into an existing environment with pip, in editable mode:

```bash
pip install -e .            # the package and its dependencies
pip install -e ".[dev]"     # plus pytest, ruff, nbmake, ipykernel
pip install -e ".[docs]"    # plus MkDocs, to build the documentation
pip install -e ".[em]"      # plus gdstk, to read and write GDSII layouts
```

See [Installation](docs/getting-started/installation.md) for Jupyter setup, platform notes and upgrading.

## Quickstart

Fit a simulated resonator, then fit a simulated temperature sweep to get the superconducting gap:

```python
import numpy as np
from scipy.constants import e, k as k_B

from mkidtools import fit_resonator_sweep, fit_s21
from mkidtools.simulate import make_s21_sweep, make_temperature_sweep

# One resonator: f_r = 4.5 GHz, Q_i = 2e5, Q_c = 5e4, with readout-chain gain, cable delay and noise
sweep, truth = make_s21_sweep(f_r=4.5e9, Q_i=2e5, Q_c=5e4, seed=1)
fit = fit_s21(sweep)
Q_i_err = fit.params["Q_i"].stderr  # None when lmfit could not estimate the uncertainties
Q_i_err = "n/a" if Q_i_err is None else f"{Q_i_err:.0f}"
print(f"f_r = {fit.f_r / 1e9:.6f} GHz, Q_i = {fit.Q_i:.0f} ± {Q_i_err}, Q_c = {fit.Q_c:.0f}")

# A temperature sweep: fit every sweep, then fit f_r(T) and Q_i(T) with Mattis-Bardeen theory
temperatures = np.linspace(0.05, 0.30, 11)  # [K]
T_c = 1.2  # critical temperature [K]
sweeps, _ = make_temperature_sweep(temperatures, T_c=T_c, alpha=0.5, seed=3)
fits = [fit_s21(s) for s in sweeps]
result = fit_resonator_sweep(
    temperatures,
    [f.f_r for f in fits],
    [f.Q_i for f in fits],
    T_c=T_c,
    fit_alpha=True,
    fit_bcs_ratio=True,
)
Delta0 = result.bcs_ratio * k_B * T_c  # gap [J]
print(f"Delta_0 = {Delta0 / e * 1e6:.1f} ueV, alpha = {result.alpha:.3f}")
```

Model a resonator from its layout (a few seconds):

```python
from mkidtools import em

layout = em.shapes.lekid()  # or em.Layout.from_gds("chip.gds", {"metal": (1, 0)}, window=...)
materials = em.MaterialMap.uniform(em.Material(L_s=10e-12), ["metal"])  # 10 pH/sq film
mode = em.solve_layout(layout, materials, em.Substrate(eps_r=11.45), h=1e-6,
                       magnetics="first-order")[0]
coupling = em.coupling_q(mode)
print(f"f_r = {mode.f_r / 1e9:.3f} GHz, alpha = {mode.alpha['metal']:.3f}, Q_c = {coupling.Q_c:.0f}")
```

The [Quickstart](docs/getting-started/quickstart.md) page explains each step and plots the results. It also explains
why, for a few fits in a hundred, `stderr` is `None` (lmfit's default `leastsq` method could not estimate the
uncertainties) and how to get them with `method="least_squares"`.

## Documentation

The documentation is in [`docs/`](docs/index.md) as an MkDocs site. Until it is hosted, build and browse it locally
(with the `docs` extra installed):

```bash
mkdocs serve
```

and open <http://127.0.0.1:8000>. It contains:

- **Getting started**: [installation](docs/getting-started/installation.md),
  [quickstart](docs/getting-started/quickstart.md), [using your own data](docs/getting-started/your-own-data.md) and
  the optional [tutorial datasets](docs/getting-started/tutorial-data.md).
- **Tutorials**: Jupyter notebooks in `docs/tutorials/` ([overview](docs/tutorials/index.md)) covering resonator
  fits, resonator finding, temperature sweeps, power sweeps, photon pulses, proximity-effect bilayers, planar
  resonators from a layout, photon response versus absorption position, and loaded feedlines. They run on simulated data or generated
  layouts.
- **Physics background**: derivations of every model, starting from an
  [MKID primer](docs/background/mkid-primer.md); the electromagnetic solver is described in
  [Electromagnetics of planar resonators](docs/background/em-solver.md).
- **How-to guides**: [data formats](docs/how-to/data-formats.md), [parallel processing](docs/how-to/parallel.md),
  [large datasets](docs/how-to/large-datasets.md) and [fitting tips](docs/how-to/fitting-tips.md).
- **API reference** generated from the docstrings.

The pages are Markdown, so you can also read them on GitHub or in an editor. Two things only work in the built site:
the API reference pages, which in the source are just `::: mkidtools.<module>` lines (use `help()` in Python
instead), and the boxed notes and collapsible examples, which appear as indented text starting with `!!!` or `???`.

## Credits and citing

Much of `mkidtools` builds on software by Nicholas Zobrist:
[mkidcalculator](https://github.com/zobristnicholas/mkidcalculator) (GPL-3.0), the basis of the IQ-mixer $S_{21}$
model, the analog-readout readers and most of the photon-pulse processing;
[loopfit](https://github.com/zobristnicholas/loopfit) (MIT), whose $S_{21}$ model and parameter names `mkidtools`
shares; and [superconductivity](https://github.com/zobristnicholas/superconductivity) (MIT), which several
superconductivity models follow or were checked against.

If you use `mkidtools` in published work, please cite it (see [`CITATION.cff`](CITATION.cff)) and the work it builds
on, in particular:

- J. Zmuidzinas, "Superconducting microresonators: physics and applications," *Annu. Rev. Condens. Matter Phys.*
  **3**, 169–214 (2012).
- N. Zobrist, "Improving the Resolving Power of Ultraviolet to Near-Infrared Microwave Kinetic Inductance
  Detectors," Ph.D. dissertation, University of California, Santa Barbara (2022).

The full list of references, with the modules that use each one, is in [docs/references.md](docs/references.md).

## License

`mkidtools` is licensed under the GNU General Public License v3.0 only (GPL-3.0-only); see [LICENSE](LICENSE). Parts
are adapted from GPL-3.0 and MIT-licensed code; [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) records their origin
and keeps their license notices.
