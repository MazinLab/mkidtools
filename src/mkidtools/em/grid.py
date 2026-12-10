"""Uniform grids, exact rasterisation of layouts, and classification of conductors.

The solver works on a uniform grid of rectangular cells (spacings ``hx``, ``hy``). Its accuracy
relies on the resonator's edges falling on grid lines, so that every cell is either full metal or
empty. Layouts drawn on a design lattice (for example 0.25 µm) satisfy this when the grid spacing
divides the lattice spacing. :func:`detect_lattice` finds that lattice.

:func:`rasterize` computes the exact area fraction of every cell covered by each layer's polygons,
then assigns materials with a :class:`~mkidtools.em.layout.MaterialMap`. :func:`classify` splits the
metal into the resonator (the *island*), the *feedline* and the *ground*, by connectivity from
marker points or by layer. Partially covered island cells are an error, because snapping the
resonator's edges changes its frequency. Partially covered ground and feedline cells are snapped,
and the change in metal area is reported.

Bridges of the layout (:class:`~mkidtools.em.layout.Bridge`) are rasterised into the cells of their
contacts and the grid faces their strap's current crosses (:class:`RasterBridge`); they add no
metal to the plane.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import scipy.ndimage as _ndi
from numpy.typing import NDArray

from mkidtools.em.errors import GeometryError, GeometryWarning
from mkidtools.em.layout import Bridge, Layout, Material, MaterialMap, _rectangle_bounds

__all__ = [
    "Grid",
    "Lattice",
    "Raster",
    "RasterBridge",
    "Regions",
    "classify",
    "connected_components",
    "corner_contacts",
    "coverage",
    "detect_lattice",
    "rasterize",
]

_EXACT = 1e-9  # tolerance (in cell units) for treating coordinates and fractions as exact


@dataclass(frozen=True)
class Grid:
    """A uniform grid of ``ny × nx`` rectangular cells.

    Attributes
    ----------
    x0, y0 : float
        Lower-left corner [m].
    hx, hy : float
        Cell sizes [m].
    nx, ny : int
        Number of cells along x and y. Arrays on the grid have shape ``(ny, nx)``.
    """

    x0: float
    y0: float
    hx: float
    hy: float
    nx: int
    ny: int

    def __post_init__(self) -> None:
        if self.hx <= 0 or self.hy <= 0 or self.nx < 1 or self.ny < 1:
            raise ValueError("grid spacings and sizes must be positive")

    @classmethod
    def covering(
        cls,
        bbox: tuple[float, float, float, float],
        hx: float,
        hy: float | None = None,
        *,
        origin: tuple[float, float] = (0.0, 0.0),
    ) -> Grid:
        """Smallest grid with lines at ``origin + n·h`` that contains ``bbox``.

        Parameters
        ----------
        bbox : (xmin, ymin, xmax, ymax)
            Region to cover [m].
        hx : float
            Cell width [m].
        hy : float, optional
            Cell height [m]; defaults to ``hx``.
        origin : (float, float), optional
            A point the grid lines pass through [m] (for example a lattice offset).
        """
        hy = hx if hy is None else hy
        xmin, ymin, xmax, ymax = bbox
        i0 = math.floor((xmin - origin[0]) / hx + _EXACT)
        i1 = math.ceil((xmax - origin[0]) / hx - _EXACT)
        j0 = math.floor((ymin - origin[1]) / hy + _EXACT)
        j1 = math.ceil((ymax - origin[1]) / hy - _EXACT)
        return cls(
            x0=origin[0] + i0 * hx,
            y0=origin[1] + j0 * hy,
            hx=float(hx),
            hy=float(hy),
            nx=max(1, i1 - i0),
            ny=max(1, j1 - j0),
        )

    @property
    def shape(self) -> tuple[int, int]:
        """Array shape ``(ny, nx)``."""
        return (self.ny, self.nx)

    @property
    def cell_area(self) -> float:
        """Area of one cell [m²]."""
        return self.hx * self.hy

    @property
    def x_edges(self) -> NDArray[np.float64]:
        """Grid-line x positions, length ``nx + 1`` [m]."""
        return self.x0 + self.hx * np.arange(self.nx + 1)

    @property
    def y_edges(self) -> NDArray[np.float64]:
        """Grid-line y positions, length ``ny + 1`` [m]."""
        return self.y0 + self.hy * np.arange(self.ny + 1)

    @property
    def x_centers(self) -> NDArray[np.float64]:
        """Cell-centre x positions, length ``nx`` [m]."""
        return self.x0 + self.hx * (np.arange(self.nx) + 0.5)

    @property
    def y_centers(self) -> NDArray[np.float64]:
        """Cell-centre y positions, length ``ny`` [m]."""
        return self.y0 + self.hy * (np.arange(self.ny) + 0.5)

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        """``(xmin, ymin, xmax, ymax)`` of the grid [m]."""
        return (self.x0, self.y0, self.x0 + self.nx * self.hx, self.y0 + self.ny * self.hy)

    def cell_index(self, x: float, y: float) -> tuple[int, int]:
        """Index ``(j, i)`` of the cell containing the point ``(x, y)`` [m].

        Raises
        ------
        GeometryError
            If the point is outside the grid.
        """
        i = math.floor((x - self.x0) / self.hx)
        j = math.floor((y - self.y0) / self.hy)
        if not (0 <= i < self.nx and 0 <= j < self.ny):
            raise GeometryError(f"point ({x:.4g}, {y:.4g}) m is outside the grid {self.bbox}")
        return j, i


@dataclass(frozen=True)
class Lattice:
    """The coarsest rectangular lattice containing every vertex of a layout.

    Attributes
    ----------
    hx, hy : float
        Lattice spacings [m].
    x_offset, y_offset : float
        A lattice point [m] (vertices are at ``offset + n·h``).
    """

    hx: float
    hy: float
    x_offset: float
    y_offset: float

    def grid(
        self,
        bbox: tuple[float, float, float, float],
        refine: int | tuple[int, int] = 1,
    ) -> Grid:
        """Grid aligned with the lattice, with spacing ``h/refine``, covering ``bbox`` [m]."""
        rx, ry = (refine, refine) if isinstance(refine, int) else refine
        if rx < 1 or ry < 1:
            raise ValueError("refine must be a positive integer")
        return Grid.covering(
            bbox, self.hx / rx, self.hy / ry, origin=(self.x_offset, self.y_offset)
        )

    def max_spacing_grid(
        self, bbox: tuple[float, float, float, float], h_max: float
    ) -> Grid:
        """Aligned grid whose spacings are the largest divisors ``h/n`` not exceeding ``h_max``."""
        rx = max(1, math.ceil(self.hx / h_max - _EXACT))
        ry = max(1, math.ceil(self.hy / h_max - _EXACT))
        return self.grid(bbox, (rx, ry))


def _axis_lattice(coords: NDArray, resolution: float) -> tuple[float, float]:
    q = np.unique(np.rint(coords / resolution).astype(np.int64))
    if q.size < 2:
        raise GeometryError("all vertices share one coordinate; cannot infer a lattice")
    step = int(np.gcd.reduce(np.diff(q)))
    offset = int(q[0] % step)
    # round away the float noise of step·resolution (e.g. 2.0000000000000003e-06)
    return float(f"{step * resolution:.12g}"), float(f"{offset * resolution:.12g}")


def detect_lattice(
    layout: Layout,
    layers: Iterable[str] | None = None,
    *,
    resolution: float = 1e-9,
) -> Lattice:
    """Find the coarsest lattice on which every vertex of the given layers lies.

    Parameters
    ----------
    layout : Layout
        The layout.
    layers : iterable of str, optional
        Layers to consider (default: all). Restrict this to the resonator's layers if the ground
        plane was drawn on a finer lattice.
    resolution : float, optional
        Coordinates are rounded to this precision first [m] (the GDS database unit, 1 nm by
        default).

    Returns
    -------
    Lattice

    Notes
    -----
    Per axis, the lattice spacing is the greatest common divisor of the differences between the
    distinct vertex coordinates (in units of ``resolution``).
    """
    v = layout.vertices(layers)
    if v.shape[0] == 0:
        raise GeometryError("no vertices on the requested layers")
    hx, ox = _axis_lattice(v[:, 0], resolution)
    hy, oy = _axis_lattice(v[:, 1], resolution)
    return Lattice(hx=hx, hy=hy, x_offset=ox, y_offset=oy)


# -- exact rasterisation ------------------------------------------------------------------------


def _snap(u: NDArray) -> NDArray:
    r = np.rint(u)
    return np.where(np.abs(u - r) < _EXACT, r, u)


def _accumulate(acc: NDArray, diff: NDArray, j: NDArray, i: NDArray, dv: NDArray, um: NDArray):
    """Add the pieces of one or more edges to the accumulators.

    A piece in cell row ``j``, crossing column ``i`` at mean abscissa ``um`` with signed height
    ``dv`` (grid units), adds ``−dv·(i + 1 − um)`` to cell ``(j, i)`` and ``−dv`` to every cell
    right of it (through ``diff``).
    """
    ny, nx = acc.shape
    w = -dv
    keep = (j >= 0) & (j < ny) & (i < nx)
    j, i, w, um = j[keep], i[keep], w[keep], um[keep]
    left = i < 0
    if np.any(left):
        np.add.at(diff, (j[left], np.zeros(left.sum(), dtype=np.int64)), w[left])
    j, i, w, um = j[~left], i[~left], w[~left], um[~left]
    np.add.at(acc, (j, i), w * (i + 1 - um))
    np.add.at(diff, (j, i + 1), w)


def _polygon_pieces_vertical(u0, v0, v1):
    """Pieces of vertical edges x = u0 from v0 to v1 (arrays), split at integer v."""
    vmin, vmax = np.minimum(v0, v1), np.maximum(v0, v1)
    sign = np.sign(v1 - v0)
    jlo = np.floor(vmin).astype(np.int64)
    jhi = np.ceil(vmax).astype(np.int64)
    counts = np.maximum(jhi - jlo, 0)
    e = np.repeat(np.arange(u0.size), counts)
    if e.size == 0:
        return (np.zeros(0, np.int64),) * 2 + (np.zeros(0),) * 2
    start = np.repeat(np.cumsum(counts) - counts, counts)
    j = jlo[e] + (np.arange(e.size) - start)
    overlap = np.minimum(vmax[e], j + 1) - np.maximum(vmin[e], j)
    i = np.floor(u0[e]).astype(np.int64)
    return j, i, overlap * sign[e], u0[e]


def _polygon_pieces_general(pu, pv, qu, qv):
    """Pieces of one slanted edge from (pu, pv) to (qu, qv), split at integer u and v."""
    du, dv = qu - pu, qv - pv
    ts = [0.0, 1.0]
    if du != 0:
        lo, hi = sorted((pu, qu))
        ks = np.arange(math.floor(lo) + 1, math.ceil(hi))
        ts.extend(((ks - pu) / du).tolist())
    lo, hi = sorted((pv, qv))
    ks = np.arange(math.floor(lo) + 1, math.ceil(hi))
    ts.extend(((ks - pv) / dv).tolist())
    t = np.unique(np.clip(ts, 0.0, 1.0))
    ta, tb = t[:-1], t[1:]
    tm = 0.5 * (ta + tb)
    um = pu + tm * du
    vm = pv + tm * dv
    return (
        np.floor(vm).astype(np.int64),
        np.floor(um).astype(np.int64),
        dv * (tb - ta),
        um,
    )


def coverage(polygons: Sequence[NDArray], grid: Grid) -> NDArray[np.float64]:
    """Exact area fraction of every grid cell covered by a set of polygons.

    Parameters
    ----------
    polygons : sequence of ndarray
        Simple polygons, each ``(N, 2)`` [m], either orientation. They should not overlap each
        other; overlaps count twice and are clipped to 1 with a :class:`GeometryWarning`.
    grid : Grid
        The grid.

    Returns
    -------
    ndarray, shape (ny, nx)
        Covered fraction of each cell, in [0, 1]. Parts of polygons outside the grid are ignored.

    Notes
    -----
    Signed-area accumulation (the method of scanline font rasterisers). With the polygon oriented
    counter-clockwise, every non-horizontal edge piece inside a cell row contributes ``−Δv`` times
    the fraction of the row to its right. Summing these contributions with a cumulative sum along
    each row gives the covered area exactly, at a cost proportional to the perimeter in cells plus
    the number of cells. Vertices within 1e-9 cell of a grid line are snapped onto it, so
    lattice-aligned layouts give fractions of exactly 0 or 1.
    """
    acc = np.zeros(grid.shape)
    diff = np.zeros((grid.ny, grid.nx + 1))
    for p in polygons:
        p = np.asarray(p, dtype=float)
        u = _snap((p[:, 0] - grid.x0) / grid.hx)
        v = _snap((p[:, 1] - grid.y0) / grid.hy)
        area2 = float(np.dot(u, np.roll(v, -1)) - np.dot(np.roll(u, -1), v))
        if area2 < 0:
            u, v = u[::-1], v[::-1]
        qu, qv = np.roll(u, -1), np.roll(v, -1)
        vertical = (u == qu) & (v != qv)
        if np.any(vertical):
            pieces = _polygon_pieces_vertical(u[vertical], v[vertical], qv[vertical])
            _accumulate(acc, diff, *pieces)
        for k in np.flatnonzero((u != qu) & (v != qv)):
            _accumulate(acc, diff, *_polygon_pieces_general(u[k], v[k], qu[k], qv[k]))
    cov = acc + np.cumsum(diff[:, : grid.nx], axis=1)
    cov[np.abs(cov) < _EXACT] = 0.0
    cov[np.abs(cov - 1.0) < _EXACT] = 1.0
    if cov.max(initial=0.0) > 1.0 + 1e-6:
        warnings.warn(
            "overlapping polygons on one layer: covered fraction exceeds 1 and was clipped; "
            "merge the layer's polygons first",
            GeometryWarning,
            stacklevel=2,
        )
    return np.clip(cov, 0.0, 1.0)


# -- rasters and regions ------------------------------------------------------------------------


@dataclass(eq=False)
class RasterBridge:
    """A :class:`~mkidtools.em.layout.Bridge` on a grid.

    Attributes
    ----------
    bridge : Bridge
        The bridge.
    contact_a, contact_b : tuple of ndarray
        ``(j, i)`` indices of the metal cells of each contact; the strap's current leaves the
        plane uniformly over ``contact_a`` and returns over ``contact_b``.
    axis : int
        Direction of the strap: 0 along x, 1 along y.
    overlay : tuple of ndarray
        ``(j, i, value)``: the strap's current for 1 A from a to b, as face currents [A] on the
        x-faces (``axis == 0``, array shape ``(ny, nx + 1)``) or y-faces (``(ny + 1, nx)``),
        between the two contacts' centres and spread uniformly over the strap's width.
    material : int
        Index of the strap's material in the raster's materials, or -1 for a fixed
        ``L_kinetic``.
    """

    bridge: Bridge
    contact_a: tuple[NDArray[np.intp], NDArray[np.intp]]
    contact_b: tuple[NDArray[np.intp], NDArray[np.intp]]
    axis: int
    overlay: tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.float64]]
    material: int

    def kinetic_inductance(self, L_s: NDArray) -> float:
        """The strap's kinetic inductance [H] for per-material sheet inductances ``L_s``."""
        if self.material < 0:
            return float(self.bridge.L_kinetic)
        return float(self.bridge.n_squares * L_s[self.material])


def _rasterize_bridges(
    bridges: Sequence[Bridge], grid: Grid, metal: NDArray, names: tuple[str, ...], threshold: float
) -> tuple[RasterBridge, ...]:
    out = []
    xc, yc = grid.x_centers, grid.y_centers
    for k, b in enumerate(bridges):
        cells = []
        for tag, poly in (("a", b.contact_a), ("b", b.contact_b)):
            m = (coverage([poly], grid) >= threshold) & metal
            if not m.any():
                raise GeometryError(
                    f"contact {tag} of bridge {k} (near {poly.mean(axis=0)} m) covers no metal "
                    "cell of the grid: it must land on metal inside the window"
                )
            cells.append(np.nonzero(m))
        ca = np.array([xc[cells[0][1]].mean(), yc[cells[0][0]].mean()])
        cb = np.array([xc[cells[1][1]].mean(), yc[cells[1][0]].mean()])
        d = cb - ca
        axis = 0 if abs(d[0]) >= abs(d[1]) else 1
        x0, y0, x1, y1 = _rectangle_bounds(b.strap)
        if axis == 1:
            cols = np.flatnonzero((xc >= x0) & (xc <= x1))
            if cols.size == 0:
                cols = np.array([int(np.argmin(np.abs(xc - 0.5 * (x0 + x1))))])
            lo, hi = sorted((ca[1], cb[1]))
            rows = np.flatnonzero((grid.y_edges > lo) & (grid.y_edges < hi))
            jj, ii = np.meshgrid(rows, cols, indexing="ij")
            val = np.full(jj.shape, np.sign(d[1]) / cols.size)
        else:
            rows = np.flatnonzero((yc >= y0) & (yc <= y1))
            if rows.size == 0:
                rows = np.array([int(np.argmin(np.abs(yc - 0.5 * (y0 + y1))))])
            lo, hi = sorted((ca[0], cb[0]))
            cols = np.flatnonzero((grid.x_edges > lo) & (grid.x_edges < hi))
            jj, ii = np.meshgrid(rows, cols, indexing="ij")
            val = np.full(jj.shape, np.sign(d[0]) / rows.size)
        if b.material is not None:
            if b.material not in names:
                raise GeometryError(f"bridge {k}: no material named {b.material!r} in the map")
            mat = names.index(b.material)
        else:
            mat = -1
        out.append(RasterBridge(b, cells[0], cells[1], axis, (jj.ravel(), ii.ravel(), val.ravel()),
                                mat))
    return tuple(out)


@dataclass
class Raster:
    """A layout rasterised on a grid, with materials assigned.

    Attributes
    ----------
    grid : Grid
        The grid.
    coverage : dict of str to ndarray
        Covered area fraction of each layer, shape ``(ny, nx)``.
    material : ndarray of int16
        Index into :attr:`materials` of each cell, ``-1`` for no metal.
    materials : tuple of Material
        Materials, in the order of the :class:`~mkidtools.em.layout.MaterialMap`.
    material_names : tuple of str
        Their names.
    partial : ndarray of bool
        Cells whose metal coverage is fractional (an edge crosses the cell).
    bridges : tuple of RasterBridge
        The layout's bridges on this grid (empty if none).
    """

    grid: Grid
    coverage: dict[str, NDArray[np.float64]]
    material: NDArray[np.int16]
    materials: tuple[Material, ...]
    material_names: tuple[str, ...]
    partial: NDArray[np.bool_]
    bridges: tuple[RasterBridge, ...] = ()

    @property
    def metal(self) -> NDArray[np.bool_]:
        """Cells assigned to some material."""
        return self.material >= 0

    def mask(self, expression: str, threshold: float = 0.5) -> NDArray[np.bool_]:
        """Cells where a layer expression holds, each layer counting where it covers at least
        ``threshold`` of the cell.

        Parameters
        ----------
        expression : str
            Layer names combined with ``&``, ``|``, ``-``, ``^``, ``~`` and parentheses, as in
            :class:`~mkidtools.em.layout.MaterialMap` (e.g. ``"via"`` or ``"metal & ind"``).
        threshold : float, optional
            Covered fraction above which a layer counts as present.
        """
        from mkidtools.em.layout import _compile_expression

        fn, used = _compile_expression(expression)
        missing = used - set(self.coverage)
        if missing:
            raise GeometryError(f"layers {sorted(missing)} are not in the raster")
        return np.asarray(fn({k: v >= threshold for k, v in self.coverage.items()}), dtype=bool)

    def sheet_inductance(self) -> NDArray[np.float64]:
        """Sheet kinetic inductance of every cell [H per square] (NaN where there is no metal)."""
        ls = np.array([m.L_s for m in self.materials] + [np.nan])
        return ls[self.material]


def rasterize(
    layout: Layout,
    grid: Grid,
    material_map: MaterialMap,
    *,
    threshold: float = 0.5,
) -> Raster:
    """Rasterise a layout and assign a material to every cell.

    Parameters
    ----------
    layout : Layout
        The layout.
    grid : Grid
        The grid.
    material_map : MaterialMap
        Rules mapping layer masks to materials.
    threshold : float, optional
        A layer counts as present in a cell when it covers at least this fraction of it.

    Returns
    -------
    Raster

    Raises
    ------
    GeometryError
        If a bridge's contact covers no metal cell, or names a material not in the map.
    """
    names = sorted(set(layout.layer_names) | material_map.layers)
    cov = {n: coverage(layout.polygons(n), grid) for n in names}
    masks = {n: c >= threshold for n, c in cov.items()}
    mat = material_map.evaluate(masks)
    full = np.zeros(grid.shape, dtype=bool)
    frac = np.zeros(grid.shape, dtype=bool)
    for c in cov.values():
        full |= c >= 1.0
        frac |= (c > 0.0) & (c < 1.0)
    return Raster(
        grid=grid,
        coverage=cov,
        material=mat,
        materials=material_map.materials,
        material_names=material_map.names,
        partial=frac & ~full,
        bridges=_rasterize_bridges(layout.bridges, grid, mat >= 0, material_map.names, threshold),
    )


_FOUR = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)


def connected_components(mask: NDArray[np.bool_]) -> tuple[NDArray[np.int32], int]:
    """Label the 4-connected components of a mask (cells sharing an edge).

    Parameters
    ----------
    mask : ndarray of bool

    Returns
    -------
    labels : ndarray of int32
        Component number of each cell, 0 outside the mask.
    n : int
        Number of components.
    """
    labels, n = _ndi.label(mask, structure=_FOUR)
    return labels.astype(np.int32), int(n)


def corner_contacts(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Cells that touch another cell of the mask only at a corner.

    Current cannot flow through a corner, so such contacts are open circuits in the solver even
    though they may look connected in the layout.

    Parameters
    ----------
    mask : ndarray of bool

    Returns
    -------
    ndarray of bool
        True at the lower-left cell of every 2 × 2 block that is metal on one diagonal and empty on
        the other.
    """
    m = np.asarray(mask, dtype=bool)
    a, b, c, d = m[:-1, :-1], m[:-1, 1:], m[1:, :-1], m[1:, 1:]
    bad = (a & d & ~b & ~c) | (b & c & ~a & ~d)
    out = np.zeros_like(m)
    out[:-1, :-1] = bad
    return out


@dataclass
class Regions:
    """The metal of a :class:`Raster` split into island, feedline and ground.

    Attributes
    ----------
    raster : Raster
        The raster these regions refer to.
    island : ndarray of bool
        The resonator: the metal that carries the mode's current.
    feedline : ndarray of bool
        The feedline centre conductor (empty if none was given).
    ground : ndarray of bool
        All other metal, held at zero potential.
    labels : ndarray of int32
        4-connected components of all metal.
    snapped_cells : int
        Number of partially covered ground or feedline cells that were snapped.
    snapped_area : float
        Estimated change of ground and feedline metal area from snapping [m²].
    """

    raster: Raster
    island: NDArray[np.bool_]
    feedline: NDArray[np.bool_]
    ground: NDArray[np.bool_]
    labels: NDArray[np.int32]
    snapped_cells: int
    snapped_area: float

    @property
    def grid(self) -> Grid:
        """The grid."""
        return self.raster.grid

    @property
    def conductors(self) -> NDArray[np.bool_]:
        """All metal (island, feedline and ground)."""
        return self.island | self.feedline | self.ground

    @property
    def bridges(self) -> tuple[RasterBridge, ...]:
        """The raster's bridges (straps above the plane between ground contacts)."""
        return self.raster.bridges

    def island_ground_contacts(self) -> int:
        """Number of cell faces where the island touches ground or feedline metal.

        Nonzero for resonators shorted to ground (for example a quarter-wave line), where the
        island was selected by layer rather than by connectivity.
        """
        other = self.ground | self.feedline
        isl = self.island
        n = np.count_nonzero(isl[:, :-1] & other[:, 1:])
        n += np.count_nonzero(other[:, :-1] & isl[:, 1:])
        n += np.count_nonzero(isl[:-1, :] & other[1:, :])
        n += np.count_nonzero(other[:-1, :] & isl[1:, :])
        return int(n)


def _as_points(seed) -> list[tuple[float, float]]:
    if seed is None:
        return []
    arr = np.asarray(seed, dtype=float)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("a seed is a point (x, y) or a sequence of points")
    return [(float(x), float(y)) for x, y in arr]


def _select(raster: Raster, labels: NDArray, seeds, layers, what: str) -> NDArray[np.bool_]:
    grid = raster.grid
    sel = np.zeros(grid.shape, dtype=bool)
    for x, y in _as_points(seeds):
        j, i = grid.cell_index(x, y)
        lab = labels[j, i]
        if lab == 0:
            raise GeometryError(f"{what} seed ({x:.4g}, {y:.4g}) m is not on metal")
        sel |= labels == lab
    for layer in layers or ():
        if layer not in raster.coverage:
            raise GeometryError(f"{what} layer {layer!r} is not in the raster")
        sel |= raster.coverage[layer] >= 0.5
    return sel & raster.metal


def classify(
    raster: Raster,
    *,
    island_seed=None,
    island_layers: Iterable[str] | None = None,
    feedline_seed=None,
    feedline_layers: Iterable[str] | None = None,
    allow_partial_island: bool = False,
) -> Regions:
    """Split the metal of a raster into island (resonator), feedline and ground.

    Parameters
    ----------
    raster : Raster
        From :func:`rasterize`.
    island_seed : (x, y) or sequence of points, optional
        Point(s) on the resonator [m]; the island is the union of their 4-connected metal
        components. The island may be left empty when a feedline is given: a bare or loaded
        line for :func:`~mkidtools.em.line.loaded_line_parameters` (the mode solver needs one).
    island_layers : iterable of str, optional
        Alternatively (or additionally), layers whose metal belongs to the island. Use this for
        resonators connected to ground (for example a shorted quarter-wave line drawn on its own
        layer).
    feedline_seed : (x, y) or sequence of points, optional
        Point(s) on the feedline centre conductor [m].
    feedline_layers : iterable of str, optional
        Layers whose metal belongs to the feedline.
    allow_partial_island : bool, optional
        Accept island cells that are only partly covered (snapping the resonator's edges to the
        grid). Off by default, because it shifts the resonance frequency by roughly the snapped
        fraction of the line widths.

    Returns
    -------
    Regions

    Raises
    ------
    GeometryError
        If a seed is not on metal, both the island and the feedline are empty, they overlap,
        island cells are partially covered (unless ``allow_partial_island``), or a bridge
        contact is not entirely on one piece of ground.

    Warns
    -----
    GeometryWarning
        For metal cells touching only at a corner, for island metal touching the edge of the grid,
        and when ground or feedline cells are snapped.
    """
    labels, _ = connected_components(raster.metal)
    island = _select(raster, labels, island_seed, island_layers, "island")
    feed = _select(raster, labels, feedline_seed, feedline_layers, "feedline")
    if not island.any() and not feed.any():
        raise GeometryError(
            "the island is empty: give island_seed or island_layers (or only a feedline, for "
            "loaded_line_parameters)"
        )
    if np.any(island & feed):
        raise GeometryError("the island and the feedline overlap (they are one conductor)")
    ground = raster.metal & ~island & ~feed

    bad = island & raster.partial
    if bad.any() and not allow_partial_island:
        jj, ii = np.nonzero(bad)
        g = raster.grid
        xs, ys = g.x_centers, g.y_centers
        box = (xs[ii.min()], ys[jj.min()], xs[ii.max()], ys[jj.max()])
        raise GeometryError(
            f"{bad.sum()} island cells are only partly covered (within x, y = "
            f"{box[0]:.4g}..{box[2]:.4g}, {box[1]:.4g}..{box[3]:.4g} m): the resonator's edges are "
            "not on the grid lines. Use a grid aligned with detect_lattice(layout), or pass "
            "allow_partial_island=True to snap them."
        )
    snap = (ground | feed) & raster.partial
    fill = np.zeros(raster.grid.shape)
    for c in raster.coverage.values():
        fill = np.maximum(fill, c)
    snapped_area = float(np.sum(np.abs(1.0 - fill[snap])) * raster.grid.cell_area)
    # partially covered cells that fell below the threshold are empty: count their lost area too
    lost = raster.partial & ~raster.metal
    snapped_area += float(np.sum(fill[lost]) * raster.grid.cell_area)
    n_snap = int(snap.sum() + lost.sum())
    if n_snap:
        warnings.warn(
            f"{n_snap} ground/feedline cells snapped to the grid (metal area changed by about "
            f"{snapped_area:.3g} m²)",
            GeometryWarning,
            stacklevel=2,
        )
    cc = corner_contacts(raster.metal)
    if cc.any():
        warnings.warn(
            f"{cc.sum()} places where metal cells touch only at a corner: current cannot flow "
            "there in the solver",
            GeometryWarning,
            stacklevel=2,
        )
    for k, rb in enumerate(raster.bridges):
        for tag, (jj, ii) in (("a", rb.contact_a), ("b", rb.contact_b)):
            if not ground[jj, ii].all():
                raise GeometryError(
                    f"contact {tag} of bridge {k} touches the island or the feedline: bridges must "
                    "join ground contacts"
                )
            if np.unique(labels[jj, ii]).size != 1:
                raise GeometryError(
                    f"contact {tag} of bridge {k} spans separate pieces of metal"
                )
    edge = np.zeros_like(island)
    edge[0, :] = edge[-1, :] = True
    edge[:, 0] = edge[:, -1] = True
    if np.any(island & edge):
        warnings.warn(
            "the island touches the edge of the grid; enlarge the window so the resonator is "
            "entirely inside it",
            GeometryWarning,
            stacklevel=2,
        )
    return Regions(
        raster=raster,
        island=island,
        feedline=feed,
        ground=ground,
        labels=labels,
        snapped_cells=n_snap,
        snapped_area=snapped_area,
    )
