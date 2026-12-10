# Electromagnetic solver (`mkidtools.em`)

A quasi-static solver for planar thin-film resonators: layouts and materials, exact rasterisation on a uniform grid,
conductor classification, parametric test layouts, and the mode solver (resonance frequency, current density,
kinetic-inductance fractions, with or without the magnetic inductance), the coupling quality factor, and the per-period
line parameters of a loaded feedline. The physics and numerics are explained in the
[background page](../background/em-solver.md). GDSII input and output need the optional `gdstk` package
(`pip install "mkidtools[em]"`).

## Layouts and materials

::: mkidtools.em.layout
    options:
      heading_level: 3

## Grids, rasterisation and regions

::: mkidtools.em.grid
    options:
      heading_level: 3

## Parametric layouts

::: mkidtools.em.shapes
    options:
      heading_level: 3

## Mode solver

::: mkidtools.em.mode
    options:
      heading_level: 3

## Magnetic inductance and currents on all metal

::: mkidtools.em.magnetostatics
    options:
      heading_level: 3

## Response to quasiparticles

::: mkidtools.em.response
    options:
      heading_level: 3

## Diffusion and pulse maps

::: mkidtools.em.diffusion
    options:
      heading_level: 3

## Quasiparticle trapping in hybrid resonators

::: mkidtools.em.trapping
    options:
      heading_level: 3

## Coupling quality factor

::: mkidtools.em.coupling
    options:
      heading_level: 3

## Loaded feedlines

::: mkidtools.em.line
    options:
      heading_level: 3

## Kinetic-inductance operator

::: mkidtools.em.kinetic
    options:
      heading_level: 3

## Capacitance (method of moments)

::: mkidtools.em.electrostatics
    options:
      heading_level: 3

## Errors and warnings

::: mkidtools.em.errors
    options:
      heading_level: 3
