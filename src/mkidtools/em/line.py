"""Per-period transmission-line parameters of a loaded feedline.

A feedline that passes resonators, coupling structures and bridges is a periodic (or nearly
periodic) loaded line. For a window that the feedline crosses from one edge to the opposite one,
:func:`loaded_line_parameters` splits the line into periods along its length and gives each one a
series inductance L, a shunt capacitance C, and from them an impedance ``Z = √(L/C)`` and phase
velocity ``v = p/√(LC)`` (p the period). They feed a transmission-line cascade
(:func:`mkidtools.models.cascade_s_parameters`) for the feedline's transmission away from the
resonances.

**Capacitance.** The method-of-moments electrostatics with the feedline at 1 V and the ground at
0 gives the charge on every feedline cell; summed over a period it is C. Resonator islands are
floating conductors: below their resonances they carry no net charge and take whatever potential
that needs. One solve with the islands grounded (σ₀) and one with each floating island at 1 V
(σᵢ) give the island charge matrix ``Q_ij`` and the floating potentials ``x = −Q⁻¹ Q₀``, so
``σ = σ₀ + Σ xᵢσᵢ``. The grounded-island capacitance is reported too; the two bracket the
off-resonance loading (floating holds below the resonances, grounded is the limit far above the
island's self-resonance, which the quasi-static picture does not reach). Islands that touch the
ground or the feedline are not floating and stay at their potential.

**Inductance.** A 1 A line current enters at one window edge with the 1-D thin-film profile of the
cross-section (:func:`~mkidtools.em.coupling.feedline_cross_section`) and leaves at the other; the
inductance solver completes it inside the window with the current of minimum energy, including the
return in the ground and the bridges' straps (:meth:`InductanceSolver.complete
<mkidtools.em.magnetostatics.InductanceSolver.complete>`). The energy, split by cell and bridge
(:meth:`~mkidtools.em.magnetostatics.InductanceSolver.energy_map`), summed over a period is L (the
solver's convention ``U = L I²``, with the factor ½ dropped on both sides). The magnetic energy of
a cell includes its interaction with all other currents, so the per-period values add up to the
total and a uniform line gives L′·p in every period.

Approximations: quasi-static (the period much shorter than a wavelength); the resonators are off
resonance (no frequency-dependent loading); each piece of ground keeps the share of the return
current that the cross-section at the window edge gives it, so grounds that are joined only by
bridges inside the window exchange current only through them. The window edges cut the line: the
first and last periods see the open ends of the feedline in the electrostatics and the imposed
profile in the magnetics, and are flagged as not ``interior``.

References
----------
- D. M. Pozar, *Microwave Engineering*, 4th ed. (Wiley, 2011), Sec. 8.1 (periodic structures).
- J. Gao, Ph.D. thesis, California Institute of Technology (2008), Ch. 3.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from mkidtools.em.coupling import FeedlineCrossSection, feedline_cross_section, line_current
from mkidtools.em.electrostatics import CapacitanceSolver, Substrate
from mkidtools.em.grid import Regions, connected_components
from mkidtools.em.magnetostatics import CurrentSolution, InductanceSolver

__all__ = ["LoadedLine", "loaded_line_parameters"]


@dataclass
class LoadedLine:
    """Per-period parameters of a feedline, from :func:`loaded_line_parameters`.

    Attributes
    ----------
    axis : int
        Direction of the feedline, as in :class:`~mkidtools.em.coupling.FeedlineCrossSection`:
        1 along x, 0 along y.
    period : float
        Length of a period [m].
    edges : ndarray, shape (n + 1,)
        Boundaries of the periods along the line [m].
    L : ndarray, shape (n,)
        Series inductance of every period [H].
    C : ndarray, shape (n,)
        Shunt capacitance of every period [F], with the islands floating (or grounded, with
        ``floating_islands=False``).
    C_grounded : ndarray, shape (n,)
        Shunt capacitance with all islands grounded [F].
    interior : ndarray of bool, shape (n,)
        False for the first and last periods, which the window edges distort.
    cross_section : FeedlineCrossSection
        The feedline's cross-section at the window edge (the unloaded line).
    island_potentials : ndarray
        Potential of every floating island for 1 V on the feedline [V] (empty when there are
        none or ``floating_islands=False``).
    currents : CurrentSolution
        The 1 A line current on all metal.
    sigma : ndarray, shape (ny, nx)
        Surface charge for 1 V on the feedline [C/m²].
    """

    axis: int
    period: float
    edges: NDArray[np.float64]
    L: NDArray[np.float64]
    C: NDArray[np.float64]
    C_grounded: NDArray[np.float64]
    interior: NDArray[np.bool_]
    cross_section: FeedlineCrossSection = field(repr=False)
    island_potentials: NDArray[np.float64] = field(repr=False)
    currents: CurrentSolution = field(repr=False)
    sigma: NDArray[np.float64] = field(repr=False)

    @property
    def centers(self) -> NDArray[np.float64]:
        """Centre of every period along the line [m]."""
        return 0.5 * (self.edges[:-1] + self.edges[1:])

    @property
    def Z(self) -> NDArray[np.float64]:
        """Impedance ``√(L/C)`` of every period [Ω]."""
        return np.sqrt(self.L / self.C)

    @property
    def phase_velocity(self) -> NDArray[np.float64]:
        """Phase velocity ``p/√(LC)`` of every period [m/s]."""
        return self.period / np.sqrt(self.L * self.C)

    @property
    def L_per_length(self) -> NDArray[np.float64]:
        """Inductance per length of every period [H/m]."""
        return self.L / self.period

    @property
    def C_per_length(self) -> NDArray[np.float64]:
        """Capacitance per length of every period [F/m]."""
        return self.C / self.period


def _period_bands(pos: NDArray, period: float, origin: float | None) -> tuple[NDArray, NDArray]:
    """Cell-index boundaries and positions of the whole periods inside the grid edges ``pos``."""
    h = pos[1] - pos[0]
    o = pos[0] if origin is None else float(origin)
    if period <= 0:
        raise ValueError("period must be positive")

    def off_grid(d: float) -> bool:
        return abs(d / h - round(d / h)) > 1e-6

    if off_grid(period) or off_grid(o - pos[0]):
        raise ValueError(
            "the period and its origin must lie on grid lines along the feedline (multiples of the "
            f"cell size {h:.4g} m from the grid edge)"
        )
    n_per = int(round(period / h))
    first = int(round((o - pos[0]) / h)) % n_per
    idx = np.arange(first, pos.size, n_per)
    if idx.size < 2:
        raise ValueError("the window holds no whole period")
    return idx, pos[idx]


def _floating_islands(regions: Regions) -> tuple[NDArray, list[int]]:
    """Island components and the labels of those that do not touch the ground or the feedline."""
    lab, n = connected_components(regions.island)
    tied = np.unique(regions.labels[regions.ground | regions.feedline])
    out = []
    for i in range(1, n + 1):
        sel = lab == i
        if not np.isin(regions.labels[sel][0], tied):
            out.append(i)
    return lab, out


def loaded_line_parameters(
    regions: Regions,
    substrate: Substrate,
    period: float,
    *,
    origin: float | None = None,
    L_s=None,
    floating_islands: bool = True,
    rtol: float = 1e-9,
    maxiter: int = 5000,
    workers: int | None = None,
) -> LoadedLine:
    """Series inductance and shunt capacitance of every period of a feedline.

    Parameters
    ----------
    regions : Regions
        With a feedline that crosses the window from one edge to the opposite one, with a run of
        ground on at least one side at both edges (``classify(..., feedline_seed=...)``). The
        island, if any, holds the resonators that load the line; it may be empty.
    substrate : Substrate
        The dielectric.
    period : float
        Length of a period along the line [m]; a multiple of the cell size along the line.
    origin : float, optional
        Position of one period boundary along the line [m], on a grid line; default the window
        edge. Only whole periods inside the window are returned.
    L_s : array_like, optional
        Sheet kinetic inductance per material [H per square]; default the materials' values.
    floating_islands : bool, optional
        Leave the islands floating (default; one extra electrostatic solve per island). With
        False ``C`` equals ``C_grounded``.
    rtol : float, optional
        Relative tolerance of the electrostatic and inductive solves.
    maxiter : int, optional
        Maximum CG iterations of each solve.
    workers : int, optional
        FFT threads.

    Returns
    -------
    LoadedLine

    Notes
    -----
    See the module notes for the method and approximations. The grid lines should follow the
    layout's lattice (:func:`~mkidtools.em.grid.detect_lattice`), and the window edges should cut
    the line where it is uniform, between bridges: a strap cut by the window edge is dropped, and
    the ground it joined may then fail to leave the window.

    References
    ----------
    - D. M. Pozar, *Microwave Engineering*, 4th ed. (Wiley, 2011), Sec. 8.1.
    """
    g = regions.grid
    xs = feedline_cross_section(regions, substrate.eps_eff)
    along = 1 if xs.axis == 1 else 0                  # array axis that runs along the line
    pos = g.x_edges if xs.axis == 1 else g.y_edges
    idx, edges = _period_bands(pos, period, origin)

    # -- capacitance: feedline at 1 V, ground at 0, islands floating ---------------------------
    cap = CapacitanceSolver(regions, substrate, workers=workers)
    A = g.cell_area
    feed = regions.feedline
    s0 = cap.solve(feed.astype(float), rtol=rtol, maxiter=maxiter).sigma
    sigma = s0
    x = np.zeros(0)
    if floating_islands:
        lab, ids = _floating_islands(regions)
        if ids:
            masks = [lab == i for i in ids]
            q0 = np.array([s0[m].sum() * A for m in masks])
            S = [cap.solve(m.astype(float), rtol=rtol, maxiter=maxiter).sigma for m in masks]
            Q = np.array([[S[j][m].sum() * A for j in range(len(ids))] for m in masks])
            x = np.linalg.solve(Q, -q0)
            sigma = s0 + sum(xi * si for xi, si in zip(x, S, strict=True))

    def per_period(v: NDArray) -> NDArray:
        return np.add.reduceat(v, idx[:-1])[: idx.size - 1] if v.size else v

    other = 1 - along
    q_line = (sigma * feed).sum(axis=other) * A
    qg_line = (s0 * feed).sum(axis=other) * A
    C = per_period(q_line[: idx[-1]])
    Cg = per_period(qg_line[: idx[-1]])

    # -- inductance: 1 A along the line, energy-minimising completion --------------------------
    ind = InductanceSolver(regions, substrate, L_s, darwin=False, workers=workers)
    jx, jy, jb = line_current(ind, regions, xs, return_bridges=True)
    cur = ind.complete(jx, jy, jb, rtol=rtol, maxiter=maxiter)
    cells, eb = ind.energy_map(cur.Ix, cur.Iy, cur.I_bridge)
    e_line = cells.sum(axis=other)
    L = per_period(e_line[: idx[-1]])
    if eb.size:
        coord = 0 if xs.axis == 1 else 1
        yb = np.array([0.5 * (rb.bridge.strap[:, coord].min() + rb.bridge.strap[:, coord].max())
                       for rb in regions.bridges])
        k = np.searchsorted(edges, yb, side="right") - 1
        ok = (k >= 0) & (k < L.size)
        np.add.at(L, k[ok], eb[ok])

    interior = np.ones(L.size, bool)
    interior[0] = interior[-1] = False
    return LoadedLine(
        axis=xs.axis,
        period=float(period),
        edges=np.asarray(edges, dtype=float),
        L=L,
        C=C,
        C_grounded=Cg,
        interior=interior,
        cross_section=xs,
        island_potentials=np.asarray(x, dtype=float),
        currents=cur,
        sigma=sigma,
    )
