"""Coupling quality factor of a resonator mode to its feedline.

A resonator couples to a feedline of characteristic impedance Z₀, matched in both directions, in
two ways (``docs/derivations/em_d1_qc.py``):

- **capacitive**: its mode induces a charge q_fl on the grounded feedline centre conductor, which
  injects a shunt current ``jω q_fl`` into the line;
- **inductive**: its current links a flux Φ_fl into the feedline circuit (centre conductor and its
  return in the ground), a series EMF ``jω Φ_fl``.

With ``c = φᵀCφ`` (twice the peak electric energy of the mode) and q_fl, Φ_fl for the same mode
amplitude,

    1/Q_c = (ω/2c) (Z₀ q_fl² + Φ_fl²/Z₀).

The radiated powers add for any relative phase, and in a resonator mode the two sources are 90°
apart, so the emission into the two directions is equal.

The flux is computed by reciprocity: drive 1 A along the feedline (its cross-section profile at the
window edges from the thin-film line solver, returning in the ground), and take its inductive
coupling to the mode's currents, ``Φ_fl = ω I_modeᵀ (L_k + M) i_line``. Because the mode's currents
minimise the energy for the mode's charges, the result does not depend on how ``i_line`` is
completed inside the window, only on its profile where it enters and leaves.

Where the return current flows matters for the inductive part. By default (``ground="tied"``) the
grounds on the two sides of the feedline are shorted to each other at the window edge, as by a
simulator's box walls or by crossovers on a chip: the mode's currents are then computed with the
ground joined there by an ideal conductor (``window_exchange="ground"``), they are stationary for
any return path, and the line current is driven on the centre strip alone. With ``ground="free"``
each piece of ground carries the return share the cross-section gives it, entering and leaving at
the window edges.

Bridges (crossovers and airbridges between ground contacts, :class:`~mkidtools.em.layout.Bridge`)
take part in both the mode's currents and the line's return: the ground pieces they join count as
one conductor for the return current, and their strap currents enter the flux.

Assumptions: the coupling region is much shorter than the wavelength on the line (the phase of the
line wave across it is neglected), and the line is matched beyond the window. Array effects
(hybridisation with neighbouring resonators, standing waves on the feedline) are not modelled; the
result is the bare, single-resonator Q_c.

References
----------
- J. Gao, Ph.D. thesis, California Institute of Technology (2008), Ch. 3.
- J. Zmuidzinas, Annu. Rev. Condens. Matter Phys. 3, 169 (2012).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.constants as _const
from numpy.typing import NDArray

from mkidtools.em.grid import Regions, connected_components
from mkidtools.models import cpw as _cpw

__all__ = ["CouplingResult", "FeedlineCrossSection", "coupling_q", "feedline_cross_section"]

MU0, EPS0 = _const.mu_0, _const.epsilon_0


@dataclass
class FeedlineCrossSection:
    """The feedline's cross-section where it leaves the window, as a 2-D transmission line.

    Attributes
    ----------
    axis : int
        Direction of the feedline: 1 for x (enters on the left, leaves on the right), 0 for y.
    conductors : list of (float, float, int)
        Metal runs along the window edge: (start, end, group) [m], group +1 for the feedline
        centre conductor and −1 for ground.
    sheet_inductance : list of float
        L_s of each run [H per square].
    L_per_length : float
        Inductance per length, kinetic plus geometric [H/m], from
        :func:`~mkidtools.models.cpw.thin_film_line_inductance`.
    C_per_length : float
        Capacitance per length on the semi-infinite substrate, ``ε_eff μ₀ε₀/L′_geo`` [F/m].
    Z0 : float
        Characteristic impedance √(L′/C′) [Ω].
    phase_velocity : float
        1/√(L′C′) [m/s].
    profile : LineInductance
        The 1-D solution: sheet current per ampere on the panels across the line.
    """

    axis: int
    conductors: list[tuple[float, float, int]]
    sheet_inductance: list[float]
    L_per_length: float
    C_per_length: float
    Z0: float
    phase_velocity: float
    profile: _cpw.LineInductance = field(repr=False)


def _runs(mask: NDArray) -> list[tuple[int, int]]:
    """Index ranges [a, b) of the True runs of a 1-D boolean array."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(np.int8))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True))


def feedline_cross_section(regions: Regions, eps_eff: float) -> FeedlineCrossSection:
    """Transmission-line parameters of the feedline from its cross-section at the window edge.

    Parameters
    ----------
    regions : Regions
        With a feedline (``classify(..., feedline_seed=...)``) that crosses the window from one
        edge to the opposite one.
    eps_eff : float
        Effective permittivity of the substrate interface, ``(1 + ε_r)/2``.

    Returns
    -------
    FeedlineCrossSection
    """
    g = regions.grid
    feed = regions.feedline
    if not feed.any():
        raise ValueError("the regions have no feedline: classify with feedline_seed")
    if feed[:, 0].any() and feed[:, -1].any():
        axis, pos = 1, g.y_edges

        def line(a):
            return a[:, 0]
    elif feed[0, :].any() and feed[-1, :].any():
        axis, pos = 0, g.x_edges

        def line(a):
            return a[0, :]
    else:
        raise ValueError("the feedline must cross the window from one edge to the opposite one")
    metal = line(regions.conductors)
    fl = line(feed)
    ls_map = regions.raster.sheet_inductance()
    ls_line = line(np.nan_to_num(ls_map))
    conductors, ls = [], []
    for a, b in _runs(metal):
        group = 1 if fl[a:b].any() else -1
        if group == 1 and not fl[a:b].all():
            raise ValueError("the feedline touches other metal at the window edge")
        conductors.append((float(pos[a]), float(pos[b]), group))
        ls.append(float(np.mean(ls_line[a:b])))
    if sum(c[2] == 1 for c in conductors) != 1 or not any(c[2] == -1 for c in conductors):
        raise ValueError("expected one feedline run and at least one ground run at the window edge")
    full = _cpw.thin_film_line_inductance(conductors, ls)
    geo = _cpw.thin_film_line_inductance(conductors, [0.0] * len(ls))
    C = eps_eff * MU0 * EPS0 / geo.total
    return FeedlineCrossSection(
        axis=axis,
        conductors=conductors,
        sheet_inductance=ls,
        L_per_length=full.total,
        C_per_length=C,
        Z0=float(np.sqrt(full.total / C)),
        phase_velocity=float(1.0 / np.sqrt(full.total * C)),
        profile=full,
    )


def _edge_currents(xs: FeedlineCrossSection, edges: NDArray) -> NDArray:
    """Current per cell along the window edge for 1 A on the feedline (cells between ``edges``)."""
    prof = xs.profile
    lo = prof.x - 0.5 * prof.width
    hi = prof.x + 0.5 * prof.width
    out = np.zeros(edges.size - 1)
    for k in range(out.size):
        a, b = edges[k], edges[k + 1]
        overlap = np.clip(np.minimum(hi, b) - np.maximum(lo, a), 0.0, None)
        out[k] = float(np.sum(prof.K * overlap))
    return out


def line_current(ind, regions: Regions, xs: FeedlineCrossSection, *, return_bridges: bool = False):
    """A 1 A transmission-line current through the window: in at one edge, out at the other.

    The current enters and leaves with the 1-D line profile, scaled per conductor so that every
    connected piece of metal (or group of pieces joined by bridges) carries the same current at
    both edges, and is completed inside the window by the kinetic-only distribution (any
    completion gives the same coupling, see the module notes).

    Parameters
    ----------
    ind : InductanceSolver
        Solver on ``regions``.
    regions : Regions
        The geometry.
    xs : FeedlineCrossSection
        The feedline's cross-section at the window edge.
    return_bridges : bool, optional
        Also return the bridge currents.

    Returns
    -------
    Ix, Iy : ndarray
        Face currents [A], including the faces on the window edges.
    I_bridge : ndarray
        Only with ``return_bridges``: the bridges' currents [A].
    """
    g = regions.grid
    labels, _ = connected_components(regions.conductors)
    net = getattr(ind, "_net", None)
    if net is not None:
        # pieces joined by bridges conserve the current together
        grp = np.zeros(int(labels.max()) + 1, np.int64)
        grp[1:] = net.group_of_comp + 1
        labels = grp[labels]
    prof = _edge_currents(xs, g.y_edges if xs.axis == 1 else g.x_edges)
    if xs.axis == 1:
        lab_in, lab_out = labels[:, 0], labels[:, -1]
    else:
        lab_in, lab_out = labels[0, :], labels[-1, :]
    i_in = prof.copy()
    if ind.window_exchange:
        # the ground exchanges current with the outside (box walls): the return is taken there,
        # and the flux does not depend on how (the mode's currents are stationary for it)
        feed_edge = regions.feedline[:, 0] if xs.axis == 1 else regions.feedline[0, :]
        i_in = np.where(feed_edge, i_in, 0.0)
    i_out = np.zeros_like(prof)
    for lab in np.unique(lab_in[lab_in > 0]):
        sel = lab_out == lab
        if not sel.any():
            raise ValueError("a conductor enters the window but does not leave it")
        # the exit side gets the same profile shape, scaled to the conductor's entry current
        shape = np.abs(prof[sel])
        if shape.sum() == 0:
            shape = np.ones(sel.sum())
        i_out[sel] = i_in[lab_in == lab].sum() * shape / shape.sum()
    q = np.zeros(g.shape)
    Ix = np.zeros((g.ny, g.nx + 1))
    Iy = np.zeros((g.ny + 1, g.nx))
    if xs.axis == 1:
        q[:, 0] += i_in
        q[:, -1] -= i_out
        Ix[:, 0] = i_in
        Ix[:, -1] = i_out
    else:
        q[0, :] += i_in
        q[-1, :] -= i_out
        Iy[0, :] = i_in
        Iy[-1, :] = i_out
    jx, jy, jb = ind.particular(q, return_bridges=True)
    jx[:, 0], jx[:, -1] = Ix[:, 0], Ix[:, -1]
    jy[0, :], jy[-1, :] = Iy[0, :], Iy[-1, :]
    return (jx, jy, jb) if return_bridges else (jx, jy)


@dataclass
class CouplingResult:
    """Coupling quality factor of a mode, from :func:`coupling_q`.

    Attributes
    ----------
    Q_c : float
        Coupling quality factor.
    Q_c_capacitive, Q_c_inductive : float
        The two contributions (``1/Q_c`` is their sum of inverses).
    q_feedline : float
        Charge induced on the feedline by the mode [C] (for its normalised potential).
    flux_feedline : float
        Flux the mode's current links into the feedline circuit [Wb] (same normalisation).
    Z0 : float
        Feedline impedance used [Ω].
    feedline : FeedlineCrossSection or None
        The cross-section, when Z₀ was computed from it.
    ground : str
        The ground treatment, ``"tied"`` or ``"free"``.
    """

    Q_c: float
    Q_c_capacitive: float
    Q_c_inductive: float
    q_feedline: float
    flux_feedline: float
    Z0: float
    feedline: FeedlineCrossSection | None = None
    ground: str = "tied"


def _inductance_for(mode, exchange):
    """The inductance solver for a ground treatment, and whether it is the mode's own."""
    from mkidtools.em.magnetostatics import InductanceSolver

    solver = mode._solver
    own = solver._inductance(mode.L_s)
    if own.window_exchange == exchange:
        return own, True
    cache = solver.__dict__.setdefault("_coupling_inductance", {})
    ind = cache.get(exchange)
    if ind is None:
        ind = InductanceSolver(
            solver.regions, solver.substrate, mode.L_s, darwin=solver.darwin,
            window_exchange=exchange, workers=solver.workers,
        )
        cache[exchange] = ind
    elif not np.array_equal(ind.L_s, mode.L_s):
        ind.set_sheet_inductance(mode.L_s)
    return ind, False


def coupling_q(mode, *, Z0: float | None = None, ground: str = "tied") -> CouplingResult:
    """Coupling quality factor of a resonator mode to its feedline.

    Parameters
    ----------
    mode : ModeResult
        A mode solved on regions with a feedline that crosses the window, with or without
        ``magnetics``.
    Z0 : float, optional
        Feedline impedance [Ω]; by default computed from the feedline's cross-section at the edge
        of the window (thin-film inductance, conformal capacitance on the substrate). In a
        simulation whose box is much shorter than a wavelength, pass the port impedance.
    ground : {"tied", "free"}, optional
        Where the feedline's return current can flow, which sets the inductive part.
        ``"tied"`` (default): the grounds on the two sides of the feedline are shorted to each
        other at the window edge, as by the walls of a simulator's box or by crossovers on a chip,
        and the return current takes whatever path costs least. ``"free"``: each piece of ground
        keeps the share of the return current that a uniform line gives it at the window edge (a
        single resonator on a long line whose grounds are joined only far away).

    Returns
    -------
    CouplingResult

    Notes
    -----
    ``1/Q_c = (ω/2c)(Z₀q_fl² + Φ_fl²/Z₀)``, see the module notes. The mode's currents on all
    metal, for its charges, are taken from the mode when it was solved with ``magnetics`` and the
    same ground treatment (``window_exchange="ground"`` for ``"tied"``), and computed here
    otherwise (about a second). Compared with full-wave simulations to about 30 % (see the
    background page).
    """
    if ground not in ("tied", "free"):
        raise ValueError("ground must be 'tied' or 'free'")
    solver = mode._solver
    regions = mode.regions
    if solver.window_exchange is True:
        raise ValueError(
            "window_exchange=True shorts the feedline's ends; use 'ground' to tie only the ground "
            "to the window edge"
        )
    ind, own = _inductance_for(mode, "ground" if ground == "tied" else False)
    xs = feedline_cross_section(regions, solver.substrate.eps_eff)
    z0 = xs.Z0 if Z0 is None else float(Z0)
    omega = float(np.sqrt(mode.omega2))
    if own and mode._faces is not None:
        Ix, Iy = mode._faces
        Ib = mode._bridges if mode._bridges is not None else np.zeros(0)
    else:
        cur = ind.currents(mode.sigma * regions.grid.cell_area)
        Ix, Iy, Ib = cur.Ix, cur.Iy, cur.I_bridge
    jx, jy, jb = line_current(ind, regions, xs, return_bridges=True)
    flux = omega * ind.energy_inner((Ix, Iy, Ib), (jx, jy, jb))      # unit-ω currents × ω
    q_fl = float(mode.q_feedline)
    c = float(mode.c)
    inv_c = omega * z0 * q_fl**2 / (2.0 * c)
    inv_l = omega * flux**2 / (2.0 * c * z0)
    return CouplingResult(
        Q_c=1.0 / (inv_c + inv_l),
        Q_c_capacitive=1.0 / inv_c if inv_c > 0 else np.inf,
        Q_c_inductive=1.0 / inv_l if inv_l > 0 else np.inf,
        q_feedline=q_fl,
        flux_feedline=flux,
        Z0=z0,
        feedline=xs if Z0 is None else None,
        ground=ground,
    )
