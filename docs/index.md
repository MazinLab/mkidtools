# mkidtools

`mkidtools` is a Python package for analysing measurements of microwave kinetic inductance detectors (MKIDs). It
takes you from raw frequency sweeps and photon-pulse records to physical quantities: resonator quality factors,
the superconducting gap, the kinetic inductance fraction, two-level-system (TLS) loss, readout heating, and the
energy resolution of the detector.

## What is an MKID?

An MKID is a superconducting thin-film microwave resonator, typically at 4–8 GHz, whose resonant frequency
$f_\mathrm{r}$ and internal quality factor $Q_\mathrm{i}$ change when absorbed photons (or heat) break Cooper pairs,
because the broken pairs change the film's kinetic inductance and add quasiparticle loss. Many resonators with
slightly different frequencies can share one transmission line (the *feedline*), so a single readout line can
measure hundreds of pixels. The [MKID primer](background/mkid-primer.md) explains the physics in more detail.

## What mkidtools does

The package is organised around four measurement workflows, plus three supporting tools.

| Workflow | What you measure | What you get | Main functions |
|---|---|---|---|
| Single-resonator S21 fits | One frequency sweep of the transmission $S_{21}(f)$, from a vector network analyser (VNA) or an IQ-mixer readout | $f_\mathrm{r}$, $Q_\mathrm{i}$, the coupling quality factor $Q_\mathrm{c}$, asymmetry, and the nonlinearity parameter $a$, with uncertainties | `fit_s21`, `fit_s21_many` |
| Temperature sweeps | $f_\mathrm{r}$ and $Q_\mathrm{i}$ at several bath temperatures | The zero-temperature gap $\Delta_0$, the kinetic inductance fraction $\alpha$, Dynes broadening, TLS loss | `fit_resonator_sweep` |
| Power sweeps | Sweeps at several readout powers | Kinetic-inductance nonlinearity, TLS saturation, readout heating of quasiparticles | `fit_power_sweep`, `fit_power_sweep_ladder` |
| Photon pulses (analog readout) | Time-domain I/Q records of photon hits at known wavelengths, plus noise records | Pulse templates, optimal filters, energy calibration, and the resolving power $R = E/\Delta E$ | `mkidtools.pulses` (`reduce_pulse_file`) |

The supporting tools are:

- **Resonator finding.** `find_resonators` and `find_resonators_phase` locate the dips in a wide feedline sweep and
  cut out a window around each one for fitting.
- **Proximity-effect models.** `mkidtools.models.usadel_multilayer` solves the Usadel equations for
  superconducting multilayers (for example a superconductor on a normal metal), giving the critical temperature,
  the gap and the sheet impedance of a bilayer. See [Proximity effect](background/proximity-effect.md).
- **Electromagnetic modelling of planar resonators.** `mkidtools.em` takes a layout (GDSII or generated) and the
  films' sheet inductances, and computes in seconds the resonance frequency, the current density, the kinetic
  inductance fraction of each material, the coupling quality factor, and pulse shapes versus photon absorption
  position, including quasiparticle trapping in hybrid resonators. It can also infer a film's sheet inductance from
  a measured frequency, and compute the impedance of a feedline loaded by an array and its transmission ripple. See
  [Electromagnetics of planar resonators](background/em-solver.md) and Tutorials 7, 8 and 9.

Everything is tested on synthetic data from `mkidtools.simulate`, which generates sweeps and pulse runs with known
parameters. You can use the same generators to learn what each fit parameter does before you trust a fit on your
own data.

## Where to start

1. **[Installation](getting-started/installation.md):** set up a conda environment and install the package.
2. **[Quickstart](getting-started/quickstart.md):** fit a synthetic resonator and a synthetic temperature sweep in
   about ten minutes.
3. **[Tutorials](tutorials/index.md):** Jupyter notebooks that walk through each workflow in depth, from fitting
   one resonator to computing the energy resolution of a photon-counting detector.
4. **[Using your own data](getting-started/your-own-data.md):** load your VNA or analog-readout files and check
   them before fitting.

When you need more detail, the **Physics background** pages derive the models the fits use (start with the
[S21 resonator model](background/s21-model.md)), the **How-to guides** cover practical questions such as
[fitting tips](how-to/fitting-tips.md) and [parallel processing](how-to/parallel.md), and the
**API reference** documents every function. Unfamiliar terms are defined in the
[glossary](background/glossary.md).

## Credits

Much of `mkidtools` builds on software written by Nicholas Zobrist:
[mkidcalculator](https://github.com/zobristnicholas/mkidcalculator) (GPL-3.0), which is the basis of the S21 mixer
model, the analog-readout file readers and most of the photon-pulse processing;
[loopfit](https://github.com/zobristnicholas/loopfit) (MIT), whose S21 model and parameter names `mkidtools`
shares; and [superconductivity](https://github.com/zobristnicholas/superconductivity) (MIT), which several of the
superconductivity models follow or were checked against. The analog-readout files themselves are written by his
acquisition software [analogreadout](https://github.com/zobristnicholas/analogreadout). Because parts of
`mkidtools` derive from GPL-3.0 code, `mkidtools` is licensed under the GNU General Public License v3.0
(GPL-3.0-only). The file `THIRD_PARTY_NOTICES.md` in the repository records which parts came from where and keeps
the license notices. The papers and theses behind the models are listed on the [References](references.md) page;
[Relation to mkidcalculator](background/relation-to-mkidcalculator.md) compares the two packages in detail.
