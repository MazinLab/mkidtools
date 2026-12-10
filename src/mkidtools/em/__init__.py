"""Quasi-static electromagnetic solver for superconducting thin-film resonators.

Given a layout (from GDS or :mod:`mkidtools.em.shapes`) and a sheet kinetic inductance for each
film, the solver computes the resonance frequency, the current density, and the kinetic-inductance
fraction of each material. It works on a uniform grid with an FFT-accelerated method of moments for
the capacitance. See ``docs/background/em-solver.md``.

Modules: layouts and materials (:mod:`~mkidtools.em.layout`); grids, exact rasterisation and
conductor classification (:mod:`~mkidtools.em.grid`); parametric test layouts
(:mod:`~mkidtools.em.shapes`); the kinetic-inductance operator (:mod:`~mkidtools.em.kinetic`); the
method-of-moments capacitance (:mod:`~mkidtools.em.electrostatics`); the magnetic inductance and
currents on all metal (:mod:`~mkidtools.em.magnetostatics`); the mode solver
(:mod:`~mkidtools.em.mode`); the response to quasiparticles and pulse shapes versus absorption
position (:mod:`~mkidtools.em.response`, :mod:`~mkidtools.em.diffusion`), including trapping in
hybrid resonators (:mod:`~mkidtools.em.trapping`); the coupling quality factor to a feedline
(:mod:`~mkidtools.em.coupling`); and the per-period line parameters of a loaded feedline
(:mod:`~mkidtools.em.line`).

Example
-------
>>> from mkidtools import em
>>> lay = em.shapes.lekid()
>>> mats = em.MaterialMap.uniform(em.Material(10e-12), ["metal"])
>>> mode = em.solve_layout(lay, mats, em.Substrate(11.45), h=2e-6,
...                        magnetics="first-order")[0]                    # doctest: +SKIP
>>> mode.f_r, mode.alpha                                                  # doctest: +SKIP
"""

from mkidtools.em import shapes
from mkidtools.em.coupling import (
    CouplingResult,
    FeedlineCrossSection,
    coupling_q,
    feedline_cross_section,
)
from mkidtools.em.diffusion import PulseMap, diffusion_laplacian, normal_state_diffusion
from mkidtools.em.electrostatics import CapacitanceSolver, ChargeSolution, Substrate
from mkidtools.em.errors import ConvergenceError, GeometryError, GeometryWarning
from mkidtools.em.grid import (
    Grid,
    Lattice,
    Raster,
    RasterBridge,
    Regions,
    classify,
    connected_components,
    corner_contacts,
    coverage,
    detect_lattice,
    rasterize,
)
from mkidtools.em.kinetic import KineticOperator, kinetic_operator, terminal_inductance
from mkidtools.em.layout import Bridge, Layout, Material, MaterialMap, find_bridges
from mkidtools.em.line import LoadedLine, loaded_line_parameters
from mkidtools.em.magnetostatics import CurrentSolution, InductanceSolver
from mkidtools.em.mode import (
    Extrapolation,
    ModeResult,
    ModeSolver,
    infer_sheet_inductance,
    richardson,
    solve_layout,
)
from mkidtools.em.response import FilmResponse, ResponseMap, response_map
from mkidtools.em.trapping import FilmTransport, TrappingPulseMap, trapping_rates

__all__ = [
    "Bridge",
    "CapacitanceSolver",
    "ChargeSolution",
    "ConvergenceError",
    "CouplingResult",
    "CurrentSolution",
    "Extrapolation",
    "FeedlineCrossSection",
    "FilmResponse",
    "FilmTransport",
    "GeometryError",
    "GeometryWarning",
    "Grid",
    "InductanceSolver",
    "KineticOperator",
    "Lattice",
    "Layout",
    "LoadedLine",
    "Material",
    "MaterialMap",
    "ModeResult",
    "ModeSolver",
    "PulseMap",
    "Raster",
    "RasterBridge",
    "Regions",
    "ResponseMap",
    "Substrate",
    "TrappingPulseMap",
    "classify",
    "connected_components",
    "corner_contacts",
    "coupling_q",
    "coverage",
    "detect_lattice",
    "diffusion_laplacian",
    "feedline_cross_section",
    "find_bridges",
    "infer_sheet_inductance",
    "kinetic_operator",
    "loaded_line_parameters",
    "normal_state_diffusion",
    "rasterize",
    "response_map",
    "richardson",
    "shapes",
    "solve_layout",
    "terminal_inductance",
    "trapping_rates",
]
