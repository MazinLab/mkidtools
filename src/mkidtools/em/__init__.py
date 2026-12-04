"""Quasi-static electromagnetic solver for superconducting thin-film resonators.

Given a layout (from GDS or :mod:`mkidtools.em.shapes`) and a sheet kinetic inductance for each
film, the solver computes the resonance frequency, the current density, and the kinetic-inductance
fraction of each material. It works on a uniform grid with an FFT-accelerated method of moments for
the capacitance. See ``docs/background/em-solver.md``.

This module provides the geometry layer: layouts and materials (:mod:`~mkidtools.em.layout`),
grids, exact rasterisation and conductor classification (:mod:`~mkidtools.em.grid`), and
parametric test layouts (:mod:`~mkidtools.em.shapes`).
"""

from mkidtools.em import shapes
from mkidtools.em.errors import ConvergenceError, GeometryError, GeometryWarning
from mkidtools.em.grid import (
    Grid,
    Lattice,
    Raster,
    Regions,
    classify,
    connected_components,
    corner_contacts,
    coverage,
    detect_lattice,
    rasterize,
)
from mkidtools.em.layout import Layout, Material, MaterialMap

__all__ = [
    "ConvergenceError",
    "GeometryError",
    "GeometryWarning",
    "Grid",
    "Lattice",
    "Layout",
    "Material",
    "MaterialMap",
    "Raster",
    "Regions",
    "classify",
    "connected_components",
    "corner_contacts",
    "coverage",
    "detect_lattice",
    "rasterize",
    "shapes",
]
