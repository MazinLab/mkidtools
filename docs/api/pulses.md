# Pulse processing (`mkidtools.pulses`)

::: mkidtools.pulses
    options:
      members: false

## Reading pulses and the operating point

::: mkidtools.pulses.sources
    options:
      heading_level: 3

::: mkidtools.pulses.loop
    options:
      heading_level: 3

::: mkidtools.pulses.coordinates
    options:
      heading_level: 3

## Cuts, templates and filters

::: mkidtools.pulses.metrics
    options:
      heading_level: 3

::: mkidtools.pulses.selection
    options:
      heading_level: 3

::: mkidtools.pulses.template
    options:
      heading_level: 3

::: mkidtools.pulses.filters
    options:
      heading_level: 3

## Running a reduction

::: mkidtools.pulses.reduce
    options:
      heading_level: 3

::: mkidtools.pulses.refilter
    options:
      heading_level: 3

::: mkidtools.pulses.driver
    options:
      heading_level: 3

## Energy calibration and resolution

Two modules turn filter responses into energies and resolving powers. `mkidtools.pulses.calibration` is the fast
chain used in [tutorial 5](../tutorials/05_analog_pulses_energy_resolution.ipynb): `make_calibration` (linear,
quadratic, log-log or mkidcalculator's spline), `kde_fwhm_fast`, `bootstrap_R`, `noise_limited_R`, and the windowed
and leave-one-out estimators for measured data. `mkidtools.pulses.resolution` is the direct port of mkidcalculator:
`energy_calibration`, `resolving_power`, `bootstrap_resolving_power` and `noise_limited_resolving_power`. Both use
mkidcalculator's kernel density estimate, and for the same calibrated energies their line widths agree to better
than 0.2 %; `kde_fwhm_fast` is about 100 times faster. Use `calibration` for routine work and `resolution` to
reproduce an mkidcalculator analysis step by step.

::: mkidtools.pulses.readout
    options:
      heading_level: 3

::: mkidtools.pulses.calibration
    options:
      heading_level: 3

::: mkidtools.pulses.resolution
    options:
      heading_level: 3

::: mkidtools.pulses.lineshape
    options:
      heading_level: 3

::: mkidtools.pulses.prepulse
    options:
      heading_level: 3

## Utilities

::: mkidtools.pulses.averages
    options:
      heading_level: 3

::: mkidtools.pulses.synthetic
    options:
      heading_level: 3

