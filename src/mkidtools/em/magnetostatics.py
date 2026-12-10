"""Current distribution and inductive energy of all metal for given charges (magnetics).

For a quasi-static mode with fixed charges, the physical sheet current minimises the inductive
energy

    U = Σ_f L_k,f I_f² + Σ_ff′ I_f M_ff′ I_f′

over all currents on all metal (island, ground, feedline) whose divergence supplies the charges.
``L_k,f`` is the kinetic inductance of face f (two half cells in series) and ``M`` the free-space
partial inductance of the face elements. Splitting ``I = I₀ + Cᵀg``:

- ``I₀`` is any current with the right divergence: here the kinetic-only current on all metal,
  with current allowed to enter where the ground or the feedline is cut by the edge of the window;
- ``Cᵀg`` is divergence-free: ``g`` is a stream function on the grid nodes (cell corners), so the
  current through a face is the difference of ``g`` at its two ends. Nodes joined by a face that
  cannot carry current (vacuum, metal edge, window edge) share one value: the exterior has
  ``g = 0`` and every hole in the metal gets one free value, whose stationarity is the
  zero-fluxoid condition.

Minimising over ``g`` gives ``C(L_k + M)Cᵀ g = −C(L_k + M)I₀``, solved by conjugate gradients with
``M`` applied by FFT and a sparse factorisation of the kinetic part (plus M's self term) as
preconditioner. Discrete div·curl = 0 makes the split exact.

Units: currents are for unit angular frequency (``div I = q``); physical currents and energies
scale with ω and ω².

Bridges (straps above the plane between ground contacts, :class:`~mkidtools.em.layout.Bridge`) add
one current each, entering and leaving the plane at their contacts, with a lumped kinetic
inductance and the magnetic interaction of a sheet current along the strap at its height. Bridge
currents that close a loop add one unknown per loop to ``g``; see :mod:`mkidtools.em._bridges`.

The longitudinal (charge-carrying) part of the current also drives displacement currents in the
vacuum and the substrate. To the same order (Darwin) its magnetic energy is ``γ = (1 + ε_r²)/(1 +
ε_r)²`` times the free-space value (``docs/derivations/em_d2_darwin_gamma.py``). Because that part
is fixed by the charges, the correction is a constant ``(γ − 1)E_L`` with
``E_L = −(μ₀/4π) Σ_ij q_i q_j |r_i − r_j|``, which does not change the current distribution.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.constants as _const
import scipy.linalg as _la
import scipy.sparse as _sparse
import scipy.sparse.csgraph as _csgraph
import scipy.sparse.linalg as _spla
from numpy.typing import NDArray

from mkidtools.em._bridges import BridgeNetwork
from mkidtools.em._kernels import (
    cell_inverse_distance,
    distance_spectrum,
    inverse_distance_spectrum,
)
from mkidtools.em._ops import Convolution2D, fft_workers, pcg
from mkidtools.em.electrostatics import Substrate
from mkidtools.em.grid import Regions, connected_components

__all__ = ["CurrentSolution", "InductanceSolver"]

MU0: float = _const.mu_0


@dataclass
class CurrentSolution:
    """Sheet currents on all metal for given charges, at unit angular frequency.

    Attributes
    ----------
    Ix : ndarray, shape (ny, nx + 1)
        Current through the x-faces (vertical cell edges) in +x [A per (rad/s) of ω].
    Iy : ndarray, shape (ny + 1, nx)
        Current through the y-faces in +y.
    kinetic : ndarray
        Kinetic energy ``Σ L_k I²`` carried by each material [J per (rad/s)², with the factor ½
        dropped as everywhere in the solver].
    magnetic : float
        Free-space magnetic energy ``Iᵀ M I`` (same units).
    darwin : float
        Correction ``(γ − 1)E_L`` for the longitudinal current (same units).
    iterations : int
        Conjugate-gradient iterations of the stream-function solve.
    emf_x, emf_y : ndarray
        Inductive voltage ``(L_k I + M I)`` across every face (same shapes as Ix, Iy) [V per
        (rad/s)²], including the field of the bridges' currents; for the self-consistent mode
        update.
    I_bridge : ndarray
        Current of every bridge, from its contact a to contact b [A per (rad/s)] (empty without
        bridges).
    bridge_kinetic : float
        Kinetic energy of the bridges with a fixed ``L_kinetic`` (those with a material count in
        ``kinetic``).
    """

    Ix: NDArray[np.float64]
    Iy: NDArray[np.float64]
    kinetic: NDArray[np.float64]
    magnetic: float
    darwin: float
    iterations: int
    emf_x: NDArray[np.float64] = field(repr=False)
    emf_y: NDArray[np.float64] = field(repr=False)
    I_bridge: NDArray[np.float64] = field(default_factory=lambda: np.zeros(0))
    bridge_kinetic: float = 0.0

    @property
    def total(self) -> float:
        """Inductive energy ``Ũ`` at unit ω: kinetic + magnetic + Darwin correction."""
        return float(self.kinetic.sum() + self.bridge_kinetic + self.magnetic + self.darwin)


class InductanceSolver:
    """Energy-minimising currents on all metal of a :class:`~mkidtools.em.grid.Regions`.

    Parameters
    ----------
    regions : Regions
        Island, ground and feedline on a uniform grid. All of their metal carries current.
    substrate : Substrate
        Sets γ for the longitudinal-current correction.
    L_s : array_like, optional
        Sheet kinetic inductance per material [H per square]; default the materials' values.
        Zero (perfect screening) is allowed.
    darwin : bool, optional
        Include the ``(γ − 1)E_L`` correction (default).
    window_exchange : {False, "ground", True}, optional
        Let metal that reaches the edge of the window exchange current with the outside, an ideal
        conductor joining all such metal. Off by default: every conductor is then made neutral
        (its net charge, from field lines escaping past truncated ground, is removed uniformly),
        and window edges are ordinary metal edges. ``"ground"`` applies it to the ground only:
        this models the walls of a simulator's sample box where the ground plane touches them,
        which join otherwise separate ground pieces and give return currents a path at no
        inductive cost. ``True`` applies it to all metal at the edge, the feedline included,
        which shorts the feedline's ends to the ground. Either is wrong for metal that simply
        ends at the window edge, or for a ground that continues beyond it.
    workers : int, optional
        FFT threads.
    """

    def __init__(
        self,
        regions: Regions,
        substrate: Substrate,
        L_s=None,
        *,
        darwin: bool = True,
        window_exchange: bool = False,
        workers: int | None = None,
    ) -> None:
        if window_exchange not in (False, True, "ground"):
            raise ValueError("window_exchange must be False, True or 'ground'")
        self.regions = regions
        self.window_exchange = window_exchange
        self.substrate = substrate
        self.darwin = darwin
        g = regions.grid
        self.grid = g
        self.workers = fft_workers() if workers is None else int(workers)
        raster = regions.raster
        self.material_names = raster.material_names
        self.n_materials = len(raster.materials)
        self.metal = regions.conductors
        self.mat = np.where(self.metal, raster.material, -1)
        self._setup_faces()
        self._setup_nodes()
        self._setup_inductance()
        self._net = BridgeNetwork(self) if regions.bridges else None
        self._loops: NDArray | None = None
        self._T: tuple | None = None
        self.set_sheet_inductance(
            [m.L_s for m in raster.materials] if L_s is None else L_s
        )

    # -- geometry --------------------------------------------------------------------------------

    def _setup_faces(self) -> None:
        m = self.metal
        ny, nx = m.shape
        # x-faces (ny, nx + 1): face (j, i) between cells (j, i - 1) and (j, i)
        self.fx_mm = np.zeros((ny, nx + 1), bool)
        self.fx_mm[:, 1:-1] = m[:, :-1] & m[:, 1:]
        self.fx_cut = np.zeros((ny, nx + 1), bool)
        self.fx_cut[:, 0] = m[:, 0]
        self.fx_cut[:, -1] = m[:, -1]
        # y-faces (ny + 1, nx): face (j, i) between cells (j - 1, i) and (j, i)
        self.fy_mm = np.zeros((ny + 1, nx), bool)
        self.fy_mm[1:-1, :] = m[:-1, :] & m[1:, :]
        self.fy_cut = np.zeros((ny + 1, nx), bool)
        self.fy_cut[0, :] = m[0, :]
        self.fy_cut[-1, :] = m[-1, :]
        # cells: index, components and which components reach the window edge
        self.cell_index = np.full(m.shape, -1, np.int64)
        self.n_cells = int(m.sum())
        self.cell_index[m] = np.arange(self.n_cells)
        labels, nc = connected_components(m)
        self.cell_comp = labels[m] - 1
        edge = np.zeros_like(m)
        edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
        self.comp_open = np.zeros(nc, bool)
        if self.window_exchange:
            touching = m & edge
            if self.window_exchange == "ground":
                touching &= self.regions.ground
            self.comp_open[np.unique(labels[touching]) - 1] = True
            open_cell = np.zeros_like(m)
            open_cell[m] = self.comp_open[self.cell_comp]
            self.fx_cut[:, 0] &= open_cell[:, 0]
            self.fx_cut[:, -1] &= open_cell[:, -1]
            self.fy_cut[0, :] &= open_cell[0, :]
            self.fy_cut[-1, :] &= open_cell[-1, :]
        else:
            self.fx_cut[:] = False
            self.fy_cut[:] = False
        # faces that can carry solenoidal current: between two metal cells, and, with exchange,
        # from metal across the window edge into the outside conductor
        self.fx_sol = self.fx_mm | self.fx_cut
        self.fy_sol = self.fy_mm | self.fy_cut

    def _setup_nodes(self) -> None:
        """Union nodes joined by faces that carry no solenoidal current.

        Without window exchange the window perimeter is one class, the reference (g = 0). With
        it, metal contacts at the window edge split the perimeter into segments; every segment
        but the reference is a free class, so current can pass between contacts through the
        outside conductor.
        """
        ny, nx = self.metal.shape
        nid = np.arange((ny + 1) * (nx + 1)).reshape(ny + 1, nx + 1)
        # x-face (j, i): nodes (j, i) [bottom] and (j + 1, i) [top]
        a_x, b_x = nid[:-1, :], nid[1:, :]
        # y-face (j, i): nodes (j, i) [left] and (j, i + 1) [right]
        a_y, b_y = nid[:, :-1], nid[:, 1:]
        no_x, no_y = ~self.fx_sol, ~self.fy_sol
        rows = np.concatenate([a_x[no_x], a_y[no_y]])
        cols = np.concatenate([b_x[no_x], b_y[no_y]])
        nn = nid.size
        A = _sparse.coo_matrix((np.ones(rows.size), (rows, cols)), shape=(nn, nn))
        ncls, cls = _csgraph.connected_components(A, directed=False)
        exterior = cls[0]                      # the class of the window's corner node
        # renumber: exterior -> -1, others 0..n-1
        order = np.full(ncls, -1, np.int64)
        others = np.setdiff1d(np.arange(ncls), [exterior])
        order[others] = np.arange(others.size)
        self.node_class = order[cls].reshape(ny + 1, nx + 1)
        self.n_classes = int(others.size)
        # curl matrix: classes -> currents on solenoidal faces (x faces first, then y)
        nxf, nyf = int(self.fx_sol.sum()), int(self.fy_sol.sum())
        top, bot = self.node_class[1:, :][self.fx_sol], self.node_class[:-1, :][self.fx_sol]
        left, right = self.node_class[:, :-1][self.fy_sol], self.node_class[:, 1:][self.fy_sol]
        rx, ry = np.arange(nxf), nxf + np.arange(nyf)
        r = np.concatenate([rx, rx, ry, ry])
        c = np.concatenate([top, bot, left, right])
        v = np.concatenate([np.ones(nxf), -np.ones(nxf), np.ones(nyf), -np.ones(nyf)])
        keep = c >= 0
        self.Ct = _sparse.csr_matrix(
            (v[keep], (r[keep], c[keep])), shape=(nxf + nyf, self.n_classes)
        )
        self.n_fx, self.n_fy = nxf, nyf

    def _setup_inductance(self) -> None:
        g = self.grid
        ny, nx = self.metal.shape
        sx = MU0 / (4 * np.pi) * g.hx / g.hy
        sy = MU0 / (4 * np.pi) * g.hy / g.hx
        px = Convolution2D.padded_shape_for((ny, nx + 1))
        py = Convolution2D.padded_shape_for((ny + 1, nx))
        self._Mx = Convolution2D.from_spectrum(
            inverse_distance_spectrum(px, g.hx, g.hy, sx, self.workers),
            (ny, nx + 1),
            workers=self.workers,
        )
        self._My = Convolution2D.from_spectrum(
            inverse_distance_spectrum(py, g.hx, g.hy, sy, self.workers),
            (ny + 1, nx),
            workers=self.workers,
        )
        self.M_self_x = sx * float(cell_inverse_distance(np.array(0.0), np.array(0.0), g.hx, g.hy))
        self.M_self_y = sy * float(cell_inverse_distance(np.array(0.0), np.array(0.0), g.hx, g.hy))
        self._fx_any = self.fx_mm | self.fx_cut
        self._fy_any = self.fy_mm | self.fy_cut
        pc = Convolution2D.padded_shape_for((ny, nx))
        self._D = Convolution2D.from_spectrum(
            distance_spectrum(pc, g.hx, g.hy, self.workers), (ny, nx), workers=self.workers
        )

    # -- sheet inductance ------------------------------------------------------------------------

    def set_sheet_inductance(self, L_s) -> None:
        """Change the sheet inductances (per material, H/sq); refactors the preconditioner."""
        ls_mat = np.asarray(L_s, dtype=float)
        if ls_mat.shape != (self.n_materials,):
            raise ValueError("L_s must have one value per material")
        if np.any(ls_mat < 0):
            raise ValueError("L_s must be non-negative")
        self.L_s = ls_mat
        g = self.grid
        ls = np.where(self.metal, ls_mat[np.maximum(self.mat, 0)], 0.0)
        ny, nx = self.metal.shape
        # half-cell inductances of the faces (left/bottom half, right/top half)
        hx_l = np.zeros((ny, nx + 1))
        hx_r = np.zeros((ny, nx + 1))
        hx_l[:, 1:] = ls * (0.5 * g.hx / g.hy)
        hx_r[:, :-1] = ls * (0.5 * g.hx / g.hy)
        hy_b = np.zeros((ny + 1, nx))
        hy_t = np.zeros((ny + 1, nx))
        hy_b[1:, :] = ls * (0.5 * g.hy / g.hx)
        hy_t[:-1, :] = ls * (0.5 * g.hy / g.hx)
        self._hx_l, self._hx_r, self._hy_b, self._hy_t = hx_l, hx_r, hy_b, hy_t
        self.Lkx = np.where(self._fx_any, hx_l + hx_r, 0.0)
        self.Lky = np.where(self._fy_any, hy_b + hy_t, 0.0)
        # preconditioner: kinetic part plus the self term of M
        d = np.concatenate(
            [self.Lkx[self.fx_sol] + self.M_self_x, self.Lky[self.fy_sol] + self.M_self_y]
        )
        A = (self.Ct.T @ _sparse.diags(d) @ self.Ct).tocsc()
        self._pre = _spla.splu(A, permc_spec="COLAMD") if self.n_classes else None
        self._particular_lu = None
        if self._net is not None:
            self._net.set_sheet_inductance(ls_mat)
            self._loops = None
            self._T = None

    # -- operators -------------------------------------------------------------------------------

    def _faces_from_vec(self, v: NDArray) -> tuple[NDArray, NDArray]:
        Ix = np.zeros(self.fx_sol.shape)
        Iy = np.zeros(self.fy_sol.shape)
        Ix[self.fx_sol] = v[: self.n_fx]
        Iy[self.fy_sol] = v[self.n_fx :]
        return Ix, Iy

    def _vec_from_faces(self, Ix: NDArray, Iy: NDArray) -> NDArray:
        return np.concatenate([Ix[self.fx_sol], Iy[self.fy_sol]])

    def emf(
        self, Ix: NDArray, Iy: NDArray, Ib: NDArray | None = None
    ) -> tuple[NDArray, NDArray]:
        """Inductive voltage ``(L_k + M) I`` across every face carrying current.

        With bridge currents ``Ib``, the field of the straps' currents is included.
        """
        if Ib is None or self._net is None:
            ex = (self.Lkx * Ix + self._Mx(Ix)) * self._fx_any
            ey = (self.Lky * Iy + self._My(Iy)) * self._fy_any
            return ex, ey
        return self._emfs(Ix, Iy, Ib)[:2]

    def _emfs(self, Ix: NDArray, Iy: NDArray, Ib: NDArray):
        """Planar EMF (masked to the faces that carry current) and the EMF across every bridge."""
        net = self._net
        Ox, Oy = net.overlay(Ib)
        Dx, Dy = net.correction(Ib)
        Mx = self._Mx(Ix + Ox)
        My = self._My(Iy + Oy)
        ex = (self.Lkx * Ix + Mx - Dx) * self._fx_any
        ey = (self.Lky * Iy + My - Dy) * self._fy_any
        eb = net.overlay_dot(Mx, My) - net.correction_dot(Ix, Iy) + net.L * Ib
        return ex, ey, eb

    def energy_inner(self, a: tuple, b: tuple) -> float:
        """The inductive bilinear form ``aᵀ(L_k + M)b`` of two currents on all metal.

        Parameters
        ----------
        a, b : tuple
            ``(Ix, Iy)`` or ``(Ix, Iy, I_bridge)`` at unit angular frequency. Faces on the
            window edge count in ``M`` (a transmission-line current entering the window).

        Returns
        -------
        float
            ``Σ L_k I_a I_b + I_aᵀ M I_b`` with the bridges' kinetic and magnetic terms [J per
            (rad/s)², the factor ½ dropped]; ``ω`` times it is the flux one current links into
            the circuit of the other, per unit of it.
        """
        Ixa, Iya = a[0], a[1]
        Ixb, Iyb = b[0], b[1]
        if self._net is None:
            ex = self.Lkx * Ixb + self._Mx(Ixb)
            ey = self.Lky * Iyb + self._My(Iyb)
            return float(np.vdot(Ixa, ex) + np.vdot(Iya, ey))
        net = self._net
        Iba = a[2] if len(a) > 2 else np.zeros(net.n)
        Ibb = b[2] if len(b) > 2 else np.zeros(net.n)
        Ox, Oy = net.overlay(Ibb)
        Dx, Dy = net.correction(Ibb)
        Mx = self._Mx(Ixb + Ox)
        My = self._My(Iyb + Oy)
        val = np.vdot(Ixa, self.Lkx * Ixb + Mx - Dx) + np.vdot(Iya, self.Lky * Iyb + My - Dy)
        val += np.dot(Iba, net.overlay_dot(Mx, My) - net.correction_dot(Ixb, Iyb) + net.L * Ibb)
        return float(val)

    def _apply(self, gvec: NDArray) -> NDArray:
        Ix, Iy = self._faces_from_vec(self.Ct @ gvec)
        ex, ey = self.emf(Ix, Iy)
        return self.Ct.T @ self._vec_from_faces(ex, ey)

    # -- particular solution ---------------------------------------------------------------------

    def _particular_system(self):
        """Kinetic Laplacian over all metal, with zero-potential contacts at the window edge."""
        ny, nx = self.metal.shape
        idx = self.cell_index
        floor = max(self.L_s.max(), 1e-15) * 1e-3     # any positive L gives a particular solution
        Lx = np.maximum(self.Lkx, floor * self.grid.hx / self.grid.hy)
        Ly = np.maximum(self.Lky, floor * self.grid.hy / self.grid.hx)
        jj, ii = np.nonzero(self.fx_mm)
        a, b, G1 = idx[jj, ii - 1], idx[jj, ii], 1.0 / Lx[jj, ii]
        jj, ii = np.nonzero(self.fy_mm)
        a2, b2, G2 = idx[jj - 1, ii], idx[jj, ii], 1.0 / Ly[jj, ii]
        A_, B_, G = np.concatenate([a, a2]), np.concatenate([b, b2]), np.concatenate([G1, G2])
        diag_c = np.zeros(self.n_cells)
        jj, ii = np.nonzero(self.fx_cut)
        np.add.at(diag_c, idx[jj, np.where(ii == 0, 0, nx - 1)], 1.0 / Lx[jj, ii])
        jj, ii = np.nonzero(self.fy_cut)
        np.add.at(diag_c, idx[np.where(jj == 0, 0, ny - 1), ii], 1.0 / Ly[jj, ii])
        K = _sparse.csr_matrix(
            (np.concatenate([G, G, -G, -G, diag_c]),
             (np.concatenate([A_, B_, A_, B_, np.arange(self.n_cells)]),
              np.concatenate([A_, B_, B_, A_, np.arange(self.n_cells)]))),
            shape=(self.n_cells, self.n_cells),
        )
        pins = [int(np.flatnonzero(self.cell_comp == c)[0])
                for c in range(self.comp_open.size) if not self.comp_open[c]]
        keep = np.ones(self.n_cells, bool)
        keep[pins] = False
        lu = _spla.splu(K.tocsc()[keep][:, keep], permc_spec="COLAMD")
        return K, keep, lu, Lx, Ly

    def particular(self, q: NDArray, *, return_bridges: bool = False):
        """A current on all metal with ``div I = q`` (the kinetic-only distribution).

        Parameters
        ----------
        q : ndarray, shape (ny, nx)
            Charge of every cell [C] (zero off the metal). The net charge of every conductor is
            removed uniformly, except, with ``window_exchange``, for conductors that reach the
            window edge, which exchange current with the outside through it. Conductors joined by
            bridges are neutralised together.
        return_bridges : bool, optional
            Also return the bridge currents.

        Returns
        -------
        Ix, Iy : ndarray
            Face currents at unit angular frequency [A per (rad/s)].
        I_bridge : ndarray
            Only with ``return_bridges``: the bridges' currents (minimum norm; empty without
            bridges).
        """
        if self._particular_lu is None:
            self._particular_lu = self._particular_system()
        qv = np.asarray(q, dtype=float)[self.metal]
        if self._net is None:
            for c in np.flatnonzero(~self.comp_open):
                sel = self.cell_comp == c
                qv[sel] -= qv[sel].mean()
            Ib = np.zeros(0)
        else:
            qv = self._net.neutralise(qv)
            Ib = self._net.transfer(qv, self.cell_comp)
            qv = qv - self._net.injection(Ib, self.n_cells)
        Ix, Iy = self._faces_from_potential(self._planar_potential(qv))
        return (Ix, Iy, Ib) if return_bridges else (Ix, Iy)

    def _planar_potential(self, qv: NDArray) -> NDArray:
        """Kinetic potential on the metal cells for neutral per-conductor sources ``qv``."""
        K, keep, lu, Lx, Ly = self._particular_lu
        psi = np.zeros(self.n_cells)
        psi[keep] = lu.solve(qv[keep])
        r = qv - K @ psi
        for c in np.flatnonzero(~self.comp_open):
            sel = self.cell_comp == c
            r[sel] -= r[sel].mean()
        psi[keep] += lu.solve(r[keep])
        return psi

    def _faces_from_potential(self, psi: NDArray) -> tuple[NDArray, NDArray]:
        """Face currents ``(ψ_a − ψ_b)/L_f`` of a potential on the metal cells."""
        K, keep, lu, Lx, Ly = self._particular_lu
        P = np.zeros(self.metal.shape)
        P[self.metal] = psi
        ny, nx = self.metal.shape
        Ix = np.zeros((ny, nx + 1))
        Iy = np.zeros((ny + 1, nx))
        Ix[:, 1:-1] = (P[:, :-1] - P[:, 1:]) / np.where(self.fx_mm[:, 1:-1], Lx[:, 1:-1], np.inf)
        Iy[1:-1, :] = (P[:-1, :] - P[1:, :]) / np.where(self.fy_mm[1:-1, :], Ly[1:-1, :], np.inf)
        Ix[:, 0] = np.where(self.fx_cut[:, 0], -P[:, 0] / Lx[:, 0], 0.0)
        Ix[:, -1] = np.where(self.fx_cut[:, -1], P[:, -1] / Lx[:, -1], 0.0)
        Iy[0, :] = np.where(self.fy_cut[0, :], -P[0, :] / Ly[0, :], 0.0)
        Iy[-1, :] = np.where(self.fy_cut[-1, :], P[-1, :] / Ly[-1, :], 0.0)
        return Ix, Iy

    def _potential_adjoint(self, ex: NDArray, ey: NDArray) -> NDArray:
        """Adjoint of :meth:`_faces_from_potential`: ``s`` with ``Σ_f e_f I_f(ψ) = sᵀψ``."""
        K, keep, lu, Lx, Ly = self._particular_lu
        S = np.zeros(self.metal.shape)
        gx = np.where(self.fx_mm[:, 1:-1], ex[:, 1:-1] / Lx[:, 1:-1], 0.0)
        S[:, :-1] += gx
        S[:, 1:] -= gx
        gy = np.where(self.fy_mm[1:-1, :], ey[1:-1, :] / Ly[1:-1, :], 0.0)
        S[:-1, :] += gy
        S[1:, :] -= gy
        S[:, 0] -= np.where(self.fx_cut[:, 0], ex[:, 0] / Lx[:, 0], 0.0)
        S[:, -1] += np.where(self.fx_cut[:, -1], ex[:, -1] / Lx[:, -1], 0.0)
        S[0, :] -= np.where(self.fy_cut[0, :], ey[0, :] / Ly[0, :], 0.0)
        S[-1, :] += np.where(self.fy_cut[-1, :], ey[-1, :] / Ly[-1, :], 0.0)
        return S[self.metal]

    # -- bridge loops ----------------------------------------------------------------------------

    @property
    def n_loops(self) -> int:
        """Number of independent current loops through bridges (extra unknowns of the solve)."""
        return 0 if self._net is None else int(self._net.N.shape[1])

    def _loop_potentials(self) -> NDArray:
        """Kinetic potential of each loop's planar completion, shape (n_cells, n_loops)."""
        if self._loops is None:
            if self._particular_lu is None:
                self._particular_lu = self._particular_system()
            net = self._net
            P = np.empty((self.n_cells, self.n_loops))
            for k in range(self.n_loops):
                d = -net.injection(net.N[:, k], self.n_cells)
                P[:, k] = self._planar_potential(d)
            self._loops = P
        return self._loops

    def _unknowns_to_currents(self, x: NDArray):
        g, t = x[: self.n_classes], x[self.n_classes :]
        if self.n_classes:
            Ix, Iy = self._faces_from_vec(self.Ct @ g)
        else:
            Ix, Iy = np.zeros(self.fx_sol.shape), np.zeros(self.fy_sol.shape)
        if t.size:
            Lx, Ly = self._faces_from_potential(self._loop_potentials() @ t)
            Ix, Iy = Ix + Lx, Iy + Ly
        return Ix, Iy, self._net.N @ t

    def _gradient(self, Ix: NDArray, Iy: NDArray, Ib: NDArray) -> NDArray:
        """Half the energy gradient with respect to the unknowns (stream function, loops)."""
        ex, ey, eb = self._emfs(Ix, Iy, Ib)
        parts = []
        if self.n_classes:
            parts.append(self.Ct.T @ self._vec_from_faces(ex, ey))
        if self.n_loops:
            parts.append(self._loop_potentials().T @ self._potential_adjoint(ex, ey)
                         + self._net.N.T @ eb)
        return np.concatenate(parts) if parts else np.zeros(0)

    def _apply_bridged(self, x: NDArray) -> NDArray:
        return self._gradient(*self._unknowns_to_currents(x))

    def _loop_block(self):
        """Inverse of the loop block of the operator (dense, n_loops × n_loops)."""
        if self._T is None:
            k, n0 = self.n_loops, self.n_classes
            T = np.empty((k, k))
            e = np.zeros(n0 + k)
            for i in range(k):
                e[:] = 0.0
                e[n0 + i] = 1.0
                T[:, i] = self._apply_bridged(e)[n0:]
            T = 0.5 * (T + T.T)
            self._T = (_la.cho_factor(T),)
        return self._T[0]

    def _precondition_bridged(self, r: NDArray) -> NDArray:
        n0 = self.n_classes
        out = np.empty_like(r)
        if n0:
            out[:n0] = self._pre.solve(r[:n0])
        if self.n_loops:
            out[n0:] = _la.cho_solve(self._loop_block(), r[n0:])
        return out

    # -- the solve -------------------------------------------------------------------------------

    def kinetic_energy_map(self, Ix: NDArray, Iy: NDArray) -> NDArray:
        """Kinetic energy ``Σ L_half I²`` of every cell, splitting faces between half cells.

        Face (j, i) of the x-faces has its left half in cell (j, i − 1) and its right half in cell
        (j, i); likewise below/above for the y-faces. Cell (j, i) therefore collects the left half
        of x-face i + 1, the right half of x-face i, and the same for y.
        """
        return (
            (self._hx_l * Ix**2)[:, 1:]
            + (self._hx_r * Ix**2)[:, :-1]
            + (self._hy_b * Iy**2)[1:, :]
            + (self._hy_t * Iy**2)[:-1, :]
        ) * self.metal

    def kinetic_by_material(self, Ix: NDArray, Iy: NDArray) -> NDArray:
        """Kinetic energy of each material (see :meth:`kinetic_energy_map`)."""
        e = self.kinetic_energy_map(Ix, Iy)
        has = self.mat >= 0
        return np.bincount(self.mat[has], weights=e[has], minlength=self.n_materials)

    def darwin_energy(self, q: NDArray) -> float:
        """``(γ − 1)E_L`` for the charge distribution ``q`` (cells, C) at unit angular frequency."""
        if not self.darwin:
            return 0.0
        qv = np.asarray(q, dtype=float) * self.metal
        net = qv.sum()
        if net != 0.0:
            # put the image of the escaped flux on the outermost ground: the omitted outer plane
            g = self.regions.ground
            ring = np.zeros_like(g)
            ring[0, :] = ring[-1, :] = ring[:, 0] = ring[:, -1] = True
            sink = g & ring if np.any(g & ring) else (g if g.any() else self.metal)
            qv = qv - net * sink / sink.sum()
        E_L = -(MU0 / (4 * np.pi)) * float(np.vdot(qv, self._D(qv)))
        eps = self.substrate.eps_r
        gamma = (1 + eps**2) / (1 + eps) ** 2
        return (gamma - 1.0) * E_L

    def currents(
        self,
        q: NDArray,
        *,
        rtol: float = 1e-8,
        g0: NDArray | None = None,
        maxiter: int = 3000,
    ) -> CurrentSolution:
        """Energy-minimising currents for cell charges ``q`` (at unit angular frequency).

        Parameters
        ----------
        q : ndarray, shape (ny, nx)
            Charge of every metal cell [C].
        rtol : float, optional
            Relative tolerance of the stream-function solve (the energy error is about rtol²).
        g0 : ndarray, optional
            Warm start for the stream function.
        maxiter : int, optional
            Maximum CG iterations.

        Returns
        -------
        CurrentSolution
        """
        Ix0, Iy0, Ib0 = self.particular(q, return_bridges=True)
        return self._minimise(Ix0, Iy0, Ib0, rtol=rtol, g0=g0, maxiter=maxiter,
                              darwin=self.darwin_energy(q))

    def complete(
        self,
        Ix: NDArray,
        Iy: NDArray,
        I_bridge: NDArray | None = None,
        *,
        rtol: float = 1e-8,
        maxiter: int = 3000,
    ) -> CurrentSolution:
        """The energy-minimising current with the same sources as a given current.

        Adds the divergence-free current (stream function and bridge loops) that minimises the
        inductive energy, keeping the divergence in every cell and the currents through the window
        edge fixed. With a transmission-line current entering and leaving the window
        (:func:`~mkidtools.em.coupling.line_current`) this gives the line's current distribution,
        whose energy is its inductance.

        Parameters
        ----------
        Ix : ndarray, shape (ny, nx + 1)
            Currents through the x-faces [A], including the faces on the window edge.
        Iy : ndarray, shape (ny + 1, nx)
            Currents through the y-faces [A].
        I_bridge : ndarray, optional
            Currents of the bridges [A]; zero if omitted.
        rtol : float, optional
            Relative tolerance of the solve.
        maxiter : int, optional
            Maximum CG iterations.

        Returns
        -------
        CurrentSolution
            With ``darwin = 0``. ``total`` equals the sum of :meth:`energy_map`, which counts the
            kinetic energy of the half cells inside the window edge that the current crosses
            (:meth:`energy_inner` leaves it out without ``window_exchange``; it is the same for
            every completion).
        """
        nb = 0 if self._net is None else self._net.n
        Ib = np.zeros(nb) if I_bridge is None else np.asarray(I_bridge, dtype=float)
        if Ib.shape != (nb,):
            raise ValueError(f"I_bridge must have one value per bridge ({nb})")
        return self._minimise(np.asarray(Ix, dtype=float), np.asarray(Iy, dtype=float), Ib,
                              rtol=rtol, g0=None, maxiter=maxiter, darwin=0.0)

    def _minimise(self, Ix0, Iy0, Ib0, *, rtol, g0, maxiter, darwin) -> CurrentSolution:
        """Add the energy-minimising divergence-free current to ``(Ix0, Iy0, Ib0)``."""
        net = self._net
        if net is None:
            n = self.n_classes
            if n:
                ex0, ey0 = self.emf(Ix0, Iy0)
                b = -(self.Ct.T @ self._vec_from_faces(ex0, ey0))
                res = pcg(self._apply, b, x0=g0, precond=self._pre.solve, rtol=rtol,
                          maxiter=maxiter)
                x, its = res.x, res.iterations
                dIx, dIy = self._faces_from_vec(self.Ct @ x)
                Ix, Iy = Ix0 + dIx, Iy0 + dIy
            else:
                x, its = np.zeros(0), 0
                Ix, Iy = Ix0, Iy0
            Ib = np.zeros(0)
        else:
            n = self.n_classes + self.n_loops
            if n:
                b = -self._gradient(Ix0, Iy0, Ib0)
                x0 = g0 if g0 is not None and np.shape(g0) == (n,) else None
                res = pcg(self._apply_bridged, b, x0=x0, precond=self._precondition_bridged,
                          rtol=rtol, maxiter=maxiter)
                x, its = res.x, res.iterations
                dIx, dIy, dIb = self._unknowns_to_currents(x)
                Ix, Iy, Ib = Ix0 + dIx, Iy0 + dIy, Ib0 + dIb
            else:
                x, its = np.zeros(0), 0
                Ix, Iy, Ib = Ix0, Iy0, Ib0
        self.last_g = x
        return self._solution(Ix, Iy, Ib, its, darwin)

    def _solution(self, Ix, Iy, Ib, its, darwin) -> CurrentSolution:
        kin = self.kinetic_by_material(Ix, Iy)
        if self._net is None:
            ex, ey = self.emf(Ix, Iy)
            magnetic = float(np.vdot(Ix, self._Mx(Ix)) + np.vdot(Iy, self._My(Iy)))
            return CurrentSolution(
                Ix=Ix, Iy=Iy, kinetic=kin, magnetic=magnetic, darwin=darwin,
                iterations=its, emf_x=ex, emf_y=ey,
            )
        net = self._net
        ex, ey, _ = self._emfs(Ix, Iy, Ib)
        kb, kfix = net.kinetic(Ib, self.n_materials)
        Ox, Oy = net.overlay(Ib)
        Dx, Dy = net.correction(Ib)
        Tx, Ty = Ix + Ox, Iy + Oy
        magnetic = float(
            np.vdot(Tx, self._Mx(Tx)) + np.vdot(Ty, self._My(Ty))
            - 2.0 * (np.vdot(Ix, Dx) + np.vdot(Iy, Dy))
        )
        return CurrentSolution(
            Ix=Ix, Iy=Iy, kinetic=kin + kb, magnetic=magnetic, darwin=darwin,
            iterations=its, emf_x=ex, emf_y=ey, I_bridge=Ib, bridge_kinetic=kfix,
        )

    def energy_map(
        self, Ix: NDArray, Iy: NDArray, I_bridge: NDArray | None = None
    ) -> tuple[NDArray, NDArray]:
        """The inductive energy of a current, split between the cells and the bridges.

        Every cell gets its kinetic energy (:meth:`kinetic_energy_map`) and half of the magnetic
        energy ``I_f (M I)_f`` of each of its faces; a face on the window edge goes entirely to the
        cell inside. Every bridge gets its kinetic energy and the magnetic energy of its strap's
        current with all currents. The two parts sum to the kinetic plus magnetic energy of
        :class:`CurrentSolution` (no Darwin term).

        Parameters
        ----------
        Ix, Iy : ndarray
            Face currents [A] (shapes ``(ny, nx + 1)`` and ``(ny + 1, nx)``).
        I_bridge : ndarray, optional
            Bridge currents [A]; zero if omitted.

        Returns
        -------
        cells : ndarray, shape (ny, nx)
            Energy of every cell [J per (rad/s)², the factor ½ dropped as everywhere in the
            solver: for 1 A it is the inductance in H].
        bridges : ndarray, shape (n_bridges,)
            Energy of every bridge (same units).
        """
        net = self._net
        if net is None or I_bridge is None:
            Ib = np.zeros(0 if net is None else net.n)
        else:
            Ib = np.asarray(I_bridge, dtype=float)
        if net is None:
            Mx, My = self._Mx(Ix), self._My(Iy)
            fx, fy = Ix * Mx, Iy * My
            eb = np.zeros(0)
        else:
            Ox, Oy = net.overlay(Ib)
            Dx, Dy = net.correction(Ib)
            Mx, My = self._Mx(Ix + Ox), self._My(Iy + Oy)
            fx, fy = Ix * (Mx - Dx), Iy * (My - Dy)
            eb = net.L * Ib**2 + Ib * (net.overlay_dot(Mx, My) - net.correction_dot(Ix, Iy))
        cells = self.kinetic_energy_map(Ix, Iy)
        cells = cells + 0.5 * (fx[:, :-1] + fx[:, 1:]) + 0.5 * (fy[:-1, :] + fy[1:, :])
        cells[:, 0] += 0.5 * fx[:, 0]
        cells[:, -1] += 0.5 * fx[:, -1]
        cells[0, :] += 0.5 * fy[0, :]
        cells[-1, :] += 0.5 * fy[-1, :]
        return cells, eb
