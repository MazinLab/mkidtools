# Contributing to mkidtools

Contributions from lab members are welcome: bug reports, fixes, new loaders, models and tutorials. This page explains
how the code is organized and the conventions it follows, so that the package stays usable by people who did not
write it.

## Workflow

1. Open an issue describing the bug or feature, unless the change is trivial.
2. Create a branch from `main` (`git switch -c fix-csv-loader`), make the change, and add tests.
3. Run the checks locally (below), then open a pull request. CI runs ruff, the test suite on Linux and macOS with
   Python 3.10 and 3.13, the tutorial notebooks, and a strict docs build.
4. Another lab member reviews and merges the pull request. Don't push directly to `main`.

Set up a development install with:

```bash
git clone <repository URL> && cd mkidtools
pip install -e ".[dev,docs]"
```

## Checks to run before a pull request

```bash
ruff check .                                   # lint (style, imports, common bugs)
pytest                                         # unit + integration tests (diagnostic tests are skipped)
pytest --nbmake docs/tutorials/                # the tutorial notebooks run top to bottom
mkdocs build --strict                          # docs build without broken links
```

If you changed a tutorial, re-execute it with `python tools/execute_notebooks.py` so the committed outputs match the
code. That script unsets `MKIDTOOLS_TUTORIAL_DATA`, so only the synthetic-data cells produce output; real-data
results must never be committed.

## Where code goes

| Directory | Contents |
|---|---|
| `src/mkidtools/models/` | Physics models as pure functions of physical parameters: S21, nonlinearity, TLS, BCS gap, Mattis–Bardeen, readout heating, IQ inversion, Usadel, CPW lines. **No lmfit here.** |
| `src/mkidtools/fitting/` | Fitting machinery (lmfit wrappers, parameter setup, initial guesses) built on `models/` |
| `src/mkidtools/io/` | File loaders. Metadata such as temperature and power comes from filenames or file headers |
| `src/mkidtools/em/` | Quasi-static electromagnetic solver for planar resonators: layouts and materials, grids and rasterisation, parametric shapes, the kinetic, capacitance and magnetic solvers, the mode solver, the coupling quality factor, response and pulse maps, quasiparticle trapping. Physics that has a closed form (e.g. CPW line parameters) goes in `models/` |
| `src/mkidtools/pulses/` | Photon-pulse processing: coordinates, masks, templates, optimal filters, calibration, resolving power |
| `src/mkidtools/resonator_id.py` | Finding resonators in wide frequency sweeps, separate from I/O |
| `src/mkidtools/simulate.py` | Synthetic data for tests, tutorials and checking fits |
| `docs/background/` | Physics derivations behind the models, in Markdown with LaTeX math |
| `docs/derivations/` | Computer-algebra (sympy) scripts that verify those derivations; the test suite runs them |

The public API is meant to be flat: anything a notebook user needs should be importable from `mkidtools` or from a
subpackage (`mkidtools.fitting`, `mkidtools.pulses`, ...), and exported in that package's `__all__`.

Don't add dataset-specific analysis scripts, data files, or results to this repository. Keep those in a separate
analysis repository that installs `mkidtools`.

## Code style

- **Docstrings:** NumPy style for every public function and class, with `Parameters`, `Returns` and, for physics
  functions, a `Notes` section explaining the physical meaning, plus `References` to the papers the formulas come
  from (add new references to `docs/references.md`).
- **Units:** document units for every physical quantity, e.g. `T : float — Bath temperature [K]`. Use SI units
  internally. Reduced (dimensionless) units are fine inside numerical kernels if the docstring says so.
- **Type hints** on all public signatures; use `numpy.typing.ArrayLike` and `NDArray` for arrays.
- **Formatting and lint:** ruff, line length 100 (configured in `pyproject.toml`).
- **Credit:** if you port or adapt code from another package, say so in the module docstring with a link, check its
  license is compatible with GPL-3.0, and add it to `THIRD_PARTY_NOTICES.md`.

Example:

```python
def mattis_bardeen_sigma(omega: float | NDArray, T: float, Delta: float, gamma: float) -> complex | NDArray:
    """
    Complex conductivity from Mattis-Bardeen theory with Dynes broadening.

    Parameters
    ----------
    omega : float or array_like
        Angular frequency [rad/s].
    T : float
        Temperature [K].
    Delta : float
        Superconducting gap energy [J].
    gamma : float
        Dynes broadening parameter [J]. Set to zero for ideal BCS.

    Returns
    -------
    sigma : complex or ndarray
        Complex conductivity sigma_1 + i*sigma_2, normalized to the normal-state conductivity.

    Notes
    -----
    Implements Eq. (X) of Mattis & Bardeen (1958), with Dynes broadening as in Dynes et al. (1978).

    References
    ----------
    .. [1] D. C. Mattis and J. Bardeen, Phys. Rev. 111, 412 (1958).
    """
```

## Tests

Tests use pytest markers:

- **`unit`**: fast, deterministic checks of single functions against analytic results, limiting cases (T → 0,
  T → T_c, Γ → 0), symmetries, and literature values.
- **`integration`**: end-to-end fits on synthetic data with known parameters; assert the fit recovers them within
  tolerance.
- **`diagnostic`**: make figures in `diagnostic_plots/` for a person to inspect. Skipped by default; run with
  `pytest -m diagnostic --diagnostic`. Never run in CI.
- **`realdata`**: need the tutorial datasets (`MKIDTOOLS_TUTORIAL_DATA`); skipped when they are absent, and in CI.

Property-based tests with `hypothesis` are encouraged for physical invariants (Q_i > 0, f_r decreasing with T,
chi-squared decreasing with noise, ...). Aim for coverage above 90% on new code
(`pytest --cov=mkidtools --cov-report=term-missing`).

## Releases

Version numbers follow semantic versioning. Record user-visible changes in `CHANGELOG.md` under "Unreleased" as part of
each pull request.
