# Tutorials

The tutorials are Jupyter notebooks. Each one teaches one MKID measurement workflow from start to finish. It
explains the physics first, then runs the analysis with `mkidtools`, and after every plot it says what to look at
and what it means. Each notebook ends with a short "Try it yourself" list of exercises and a list of references.

## The nine tutorials

| # | Notebook | What it covers |
|---|---|---|
| 1 | [Fitting a resonator](01_s21_resonator_fit.ipynb) | The notch-resonator S21 model and the readout-chain baseline. Fitting one frequency sweep with `fit_s21` to get the resonance frequency $f_\mathrm{r}$, the internal and coupling quality factors $Q_\mathrm{i}$ and $Q_\mathrm{c}$, and how to judge whether a fit is good. |
| 2 | [Finding resonators on a feedline](02_find_resonators.ipynb) | Locating many resonances in a wide sweep of a feedline, with cable delay, ripple and noise, using `mkidtools.resonator_id`. |
| 3 | [Temperature sweeps and the gap](03_temperature_sweep_gap.ipynb) | How $f_\mathrm{r}$ and $Q_\mathrm{i}$ change with bath temperature (Mattis–Bardeen quasiparticles plus two-level systems), and fitting a temperature sweep with `fit_resonator_sweep` to measure the superconducting gap and the kinetic-inductance fraction. |
| 4 | [Power sweeps and nonlinearity](04_power_sweep_nonlinearity.ipynb) | Stored energy and photon number versus readout power, kinetic-inductance nonlinearity and bifurcation, TLS saturation and readout heating. Per-power fits compared with a joint fit across powers (`fit_power_sweep`), model comparison by BIC (`fit_power_sweep_ladder`), profile-likelihood intervals, and why the input attenuation limits every fitted photon scale. |
| 5 | [Analog pulses to energy resolution](05_analog_pulses_energy_resolution.ipynb) | Analog (IQ-mixer) readout: from a resonator sweep, noise and photon pulses to an optimal filter, pulse-height histograms and the energy resolution. |
| 6 | [Proximity-effect bilayers](06_proximity_bilayer.ipynb) | A superconductor in contact with a normal metal or a lower-$T_\mathrm{c}$ superconductor, solved with the Usadel equation: the bilayer $T_\mathrm{c}$ versus thickness, the gap through the film, the minigap in the density of states, the role of the interface resistance, and the sheet kinetic inductance. |
| 7 | [Planar resonators from a layout](07_planar_resonator_em.ipynb) | The quasi-static electromagnetic solver `mkidtools.em`: from a layout (GDSII or generated) to a grid, then the resonance frequency, the current density and the kinetic-inductance fraction of each material; grid extrapolation, inferring a film's sheet inductance from a measured frequency, the active fraction of a hybrid resonator, the geometric inductance with the currents in the ground plane, and the coupling quality factor. |
| 8 | [Photon response versus absorption position](08_photon_response_position.ipynb) | The response of a resonator to a quasiparticle at each point of its layout, pulse shapes for every absorption point from one adjoint diffusion solve, matched-filter amplitudes and the pulse-height distribution for uniform illumination (devices read out without a microlens), and trapping from the high-gap metal of a hybrid resonator into its inductor. |
| 9 | [Loaded feedlines and transmission ripple](09_loaded_feedline.ipynb) | The feedline of a resonator array as a loaded line: the inductance and capacitance of every row from its layout with `em.loaded_line_parameters` (coupling arms, floating resonators, airbridges and crossovers), coupling arms sized for a constant $Q_\mathrm{c}$, the baseline $S_{21}$ from a transmission-line cascade, why the placement of the resonators, through the Bragg frequency of the impedance profile, decides whether the baseline ripples, and screening candidate placements with `models.reflection_screen`. |

## Suggested order

Start with **Tutorial 1**. Every other workflow builds on fitting a single resonance, and the later notebooks
assume you know what $f_\mathrm{r}$, $Q_\mathrm{i}$, $Q_\mathrm{c}$ and the nonlinearity parameter $a$ mean.

After that:

- **2** comes next if you are characterising a new device, because you have to find the resonators before you
  can measure them.
- **3** and **4** are the two standard resonator characterisations, versus temperature and versus readout power.
  They can be read in either order. Tutorial 4 uses the nonlinear fit from Tutorial 1 heavily.
- **5** is for detector work with an analog readout. It assumes Tutorial 1, including its section on the
  nonlinearity, and Tutorial 4, which explains the stored energy and the kinetic-inductance shift that Tutorial 5
  uses. Tutorial 3, which explains how quasiparticles change $f_\mathrm{r}$ and $Q_\mathrm{i}$, is useful
  background.
- **6** stands apart: it uses only the physics models, not measured sweeps. It is for designing or understanding
  bilayer films, and reads best after Tutorial 3.
- **7** also stands apart: it computes resonator properties from a layout, for designing resonators and for reading
  a film's sheet inductance off a measured frequency. It needs no other tutorial; Tutorial 3 explains what the
  kinetic-inductance fraction does to the temperature response.
- **8** follows Tutorial 7, and is for analysing photon data from devices without a microlens; Tutorial 5 explains
  the pulse processing whose amplitudes it predicts.
- **9** follows the first sections of Tutorial 7, and is for array design: it computes a feedline's impedance from
  the layout of its rows and the transmission ripple that the placement of the resonators causes.

## What you need to know

- Python with NumPy and Matplotlib at the level of a first data-analysis course.
- The basics of a microwave resonator: resonance frequency, quality factor, and transmission $S_{21}$.
- For the physics, the [MKID primer](../background/mkid-primer.md) is a good first read. Each notebook links the
  background pages it relies on, such as [the S21 model](../background/s21-model.md),
  [Mattis–Bardeen conductivity](../background/mattis-bardeen.md), [two-level systems](../background/tls.md),
  [readout heating](../background/readout-heating.md) and [the proximity effect](../background/proximity-effect.md).

## Running the tutorials

You can read the tutorials without running anything. The notebooks are stored with their outputs, so the plots and
numbers appear on this site and on GitHub.

To run them yourself, install `mkidtools` (see [Installation](../getting-started/installation.md), and its section
on [using mkidtools from Jupyter](../getting-started/installation.md#use-mkidtools-from-jupyter)), then start
JupyterLab from your clone of the repository:

```bash
conda activate mkidtools
jupyter lab docs/tutorials/
```

Open a notebook and choose **Run → Run All Cells**. Each notebook runs in under about five minutes on a laptop.
Change the numbers and run it again: that is the point of the exercises.

### Synthetic data, so they run anywhere

The tutorials generate their data with [`mkidtools.simulate`](../api/simulate.md). The simulated sweeps have
realistic noise, baselines and line shapes, and the true parameters are known. So every notebook can compare what a
fit recovers with the truth, and show what a failed fit looks like and how to fix it. No data files are needed.

### Optional sections on measured data

Several tutorials end with an optional section that repeats the analysis on measured data. These sections use the
lab's tutorial datasets: a VNA temperature and power sweep (`temperature_sweep`) and an analog-readout pulse run
(`analog_run`). They are not part of the repository. [Tutorial datasets](../getting-started/tutorial-data.md) explains
how to get them and how to set `MKIDTOOLS_TUTORIAL_DATA` so the notebooks find them. Without the data, those
sections print "Tutorial data not found" and the rest of the notebook runs normally.

## Notebooks and scripts

The notebooks are for learning and for small data: one resonator, one sweep, one short pulse run. For full
datasets, such as every resonator of a device at every temperature or many long pulse runs, use the scripts in the
repository's `examples/` folder as templates. Scripts run unattended, use all CPU cores safely, and save their results
to disk; see [Parallel processing](../how-to/parallel.md) and [Large datasets](../how-to/large-datasets.md).
