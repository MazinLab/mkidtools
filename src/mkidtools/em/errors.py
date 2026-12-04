"""Exceptions and warnings raised by :mod:`mkidtools.em`."""

from __future__ import annotations

__all__ = ["ConvergenceError", "GeometryError", "GeometryWarning"]


class GeometryError(ValueError):
    """The layout cannot be represented on the requested grid, or its regions are ill-defined.

    Raised, for example, when resonator (island) polygons do not fall on the grid lines, when a
    seed point is not on metal, or when the island and the feedline are the same conductor.
    """


class GeometryWarning(UserWarning):
    """A layout feature that the solver handles, but that may not be what was intended.

    Examples: metal cells touching only at a corner (no current can flow between them), or ground
    and feedline edges snapped to the grid.
    """


class ConvergenceError(RuntimeError):
    """An iterative solver did not reach its tolerance within the allowed iterations."""
