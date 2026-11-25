# Third-party notices

`mkidtools` is distributed under the GNU General Public License v3.0 (see [`LICENSE`](LICENSE)). Parts of it are
adapted from, or follow the conventions of, software written by Nicholas Zobrist. This file records where that code
came from and keeps the notices its licenses require.

## mkidcalculator (GPL-3.0)

<https://github.com/zobristnicholas/mkidcalculator>, Copyright (c) Nicholas Zobrist, licensed under the GNU General
Public License v3.0. Line references in `mkidtools` docstrings point at commit
[`b6cfda7`](https://github.com/zobristnicholas/mkidcalculator/tree/b6cfda7ad351d71f78b1a99483402d0ec5c39c84).

Adapted from mkidcalculator (code structure or expressions taken from it):

- `mkidtools.models.s21`: the IQ-mixer model and its inverse (`mixer`, `mixer_inverse`), the full S21 model and the
  loop calibration (`calibrate_iq`, equal to mkidcalculator's `S21.calibrate(center=False)`);
- `mkidtools.pulses.filters`: the 1-D/2-D optimal-filter construction (`make_filter_bank`, following
  `Pulse.make_filters`) and the noise-spectrum settings (`PSDAccumulator`, reproducing `Noise.compute_psd`);
- `mkidtools.pulses.metrics`: a vectorised port of the per-trace mask metrics and masks (`characterize_traces` and
  the `mask_*` methods);
- `mkidtools.pulses.template` and `mkidtools.pulses.reduce`: baseline removal, peak alignment and the two-pass
  template procedure (`Pulse.make_template`, `_average_pulses`), and `ReductionSettings.mkc()`;
- `mkidtools.pulses.coordinates.AnalyticCoordinates`: the analytic phase and dissipation
  (`S21.phase_and_dissipation(form='analytic')`);
- `mkidtools.pulses.loop`: the nonlinear-detuning solution `swenson_y_increasing` and the bias detuning
  `LoopParams.x_bias` (`S21.x`);
- `mkidtools.pulses.resolution`: the energy-calibration spline and its roots, and the KDE peak, FWHM and resolving
  power (the `adaptive=False` branch of mkidcalculator's KDE);
- `mkidtools.fitting.sweep_fit`: the parameterisation of the temperature fit (`scaled_alpha = tan(π(α − ½))`, the
  Dynes parameter fitted through its square root, the gap ratio fitted at fixed T_c).

Following mkidcalculator's conventions (independent code that reproduces its behaviour or uses the same formulas):

- `mkidtools.io.analog_readout`: reading the analog-readout file format the way mkidcalculator does (key names,
  units, the complex64 mean of the IQ offset, locating the pulse `.npy` file);
- `mkidtools.models.tls`: the TLS parameterisation (one F·tanδ amplitude, P_c in dB) and the TLS loss formula. The
  TLS frequency shift differs from mkidcalculator's by a constant term, −(F·tanδ/π)·ln 2π, which is absorbed by the
  reference frequency;
- `mkidtools.pulses.calibration`: the KDE kernel-width rule;
- `mkidtools.pulses.loop.LoopParams.from_mkc`: mkidcalculator's parameter names and units.

Because these parts derive from GPL-3.0 code, `mkidtools` as a whole is licensed under GPL-3.0.

## loopfit (MIT)

<https://github.com/zobristnicholas/loopfit>, commit
[`300216b`](https://github.com/zobristnicholas/loopfit/tree/300216b0212b57abb8a240a596887bbd14772bea). The baseline,
mixer, mixer inverse and calibration in `mkidtools.models.s21` (`baseline`, `mixer`, `mixer_inverse`,
`calibrate_iq`) are adapted from loopfit's `src/loopfit/ceres_fit.hpp`, and `mkidtools.fitting.s21_fit` uses its
parameter bounds for the mixer imbalance.

```
MIT License

Copyright (c) 2022 Nicholas Zobrist

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## superconductivity (MIT)

<https://github.com/zobristnicholas/superconductivity>, commit
[`1a87c7d`](https://github.com/zobristnicholas/superconductivity/tree/1a87c7dbc540652ead6e1803ecae243c5728c4ac).

- `mkidtools.models.conductivity` reimplements its Dynes-broadened Mattis–Bardeen conductivity
  (`complex_conductivity.dynes_integral` and the Dynes kernels), with the same reduced variables and quadrature
  recipe.
- `mkidtools.models.gap` follows its tabulated BCS gap (`gap_functions`).
- The multilayer Usadel solver and its conductivity (`mkidtools.models.usadel_multilayer`,
  `mkidtools.models.multilayer_conductivity`) were checked against its multilayer code during development. Their
  numerics are independent (Chebyshev collocation and Newton iteration).

```
MIT License

Copyright (c) 2022 Nicholas Zobrist

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## analogreadout (GPL-3.0)

<https://github.com/zobristnicholas/analogreadout> is the acquisition software that writes the analog-readout files
`mkidtools.io.analog_readout` reads. `mkidtools` reads that file format but contains no analogreadout code.
