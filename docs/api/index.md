# API reference

This section is generated from the docstrings in the source code, so it always matches the installed version. Each
page starts with the module's own overview, then lists its functions and classes with their parameters, units,
return values and references.

If you are reading these files on GitHub or in an editor rather than on the built site, the pages below contain only
`::: mkidtools.<module>` directives. Build the site with `mkdocs serve` (see the README), or read the same text in
Python with `help()`, for example `import mkidtools.fitting; help(mkidtools.fitting.fit_s21)`.

| Page | Subpackage | Use it for |
|---|---|---|
| [Data containers](data.md) | `mkidtools.data` | `SweepData` (one S21 sweep) and `MultiPowerSweep` (one sweep at several powers): what every loader returns and every fit takes |
| [Loading data](io.md) | `mkidtools.io` | Reading VNA CSV and NPZ files, whole temperature and power sweep directories, and analog-readout (mkidcalculator-format) runs |
| [Fitting](fitting.md) | `mkidtools.fitting` | Fitting S21 sweeps (`fit_s21`, `fit_s21_many`), temperature sweeps (`fit_resonator_sweep`) and power sweeps (`fit_power_sweep`, `fit_power_sweep_ladder`) |
| [Physics models](models.md) | `mkidtools.models` | The model functions behind the fits: S21, nonlinearity, TLS, BCS gap, Mattis–Bardeen, readout heating, IQ inversion, Usadel proximity effect, CPW line parameters |
| [Electromagnetic solver](em.md) | `mkidtools.em` | Layouts (GDSII or generated), materials, exact rasterisation and conductor classification for the quasi-static resonator solver |
| [Pulse processing](pulses.md) | `mkidtools.pulses` | Turning analog-readout photon pulses into energies: coordinates, masks, templates, optimal filters, calibration, resolving power |
| [Finding resonators](resonator_id.md) | `mkidtools.resonator_id` | Locating resonators in wide feedline sweeps |
| [Simulated data](simulate.md) | `mkidtools.simulate` | Synthetic sweeps, power sweeps and analog runs with known parameters |
| [Tutorial datasets](datasets.md) | `mkidtools.datasets` | Locating the optional real datasets used by the tutorials |

The most common names are also importable from the top level, e.g. `from mkidtools import fit_s21, load_npz`.

Docstrings follow the NumPy convention. Physical quantities are in SI units unless the parameter description says
otherwise (temperatures in K, frequencies in Hz, powers in dBm).
