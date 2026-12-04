"""Finite-volume operator for the kinetic sheet current of the island.

In a kinetic-inductance-dominated film the sheet current follows the potential gradient,
``jω L_s K = −∇φ``. On the grid, current flows through the faces between neighbouring island
cells. Between the centres of cells a and b it crosses half of each cell in series, so a face of
length ℓ, with half-cell lengths d_a/2 and d_b/2 along the current, has inductance

    L_f = (L_s,a d_a/2 + L_s,b d_b/2)/ℓ,

which also holds across a boundary between two materials. Where the island touches the ground
(a resonator shorted to ground), the face connects to zero potential through the island's half
cell alone; the ground is an ideal equipotential in this model. Charge conservation at every
cell, ``jω q = −Σ I_out``, then gives

    K φ = ω² q,     K = Σ_f (e_a − e_b)(e_a − e_b)ᵀ/L_f + Σ_contacts e_a e_aᵀ/L_c  [1/H],

a weighted graph Laplacian. For a floating island the constant potential is in its null space.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as _sparse
import scipy.sparse.linalg as _spla
from numpy.typing import NDArray

from mkidtools.em.grid import Grid, Regions, connected_components

__all__ = ["KineticOperator", "kinetic_operator", "terminal_inductance"]


def _internal_faces(mask: NDArray, ls: NDArray, index: NDArray, hx: float, hy: float):
    """Faces between neighbouring cells of ``mask``: node indices, axis, half-cell inductances."""
    out = []
    # x-faces: (j, i) -> (j, i + 1); length hy, half lengths hx/2
    m = mask[:, :-1] & mask[:, 1:]
    jj, ii = np.nonzero(m)
    out.append((index[jj, ii], index[jj, ii + 1], np.zeros(jj.size, np.int8),
                ls[jj, ii] * (0.5 * hx / hy), ls[jj, ii + 1] * (0.5 * hx / hy), jj, ii + 1))
    # y-faces: (j, i) -> (j + 1, i); length hx, half lengths hy/2
    m = mask[:-1, :] & mask[1:, :]
    jj, ii = np.nonzero(m)
    out.append((index[jj, ii], index[jj + 1, ii], np.ones(jj.size, np.int8),
                ls[jj, ii] * (0.5 * hy / hx), ls[jj + 1, ii] * (0.5 * hy / hx), jj + 1, ii))
    return [np.concatenate(parts) for parts in zip(*out, strict=True)]


def _contact_faces(
    mask: NDArray, other: NDArray, ls: NDArray, index: NDArray, hx: float, hy: float
):
    """Faces from cells of ``mask`` to neighbouring cells of ``other``.

    Returns node, axis (0 = x, 1 = y), direction (+1 when the other cell is on the +x or +y
    side), half-cell inductance, the face's location in the staggered face arrays (x-faces
    ``(ny, nx + 1)``, y-faces ``(ny + 1, nx)``), and the other cell's coordinates.
    """
    ny, nx = mask.shape
    parts = []
    for axis, dj, di in ((0, 0, 1), (0, 0, -1), (1, 1, 0), (1, -1, 0)):
        nb = np.zeros_like(other)
        # nb[j, i] = other[j + dj, i + di]
        nb[max(0, -dj): ny - max(0, dj), max(0, -di): nx - max(0, di)] = other[
            max(0, dj): ny - max(0, -dj), max(0, di): nx - max(0, -di)
        ]
        jj, ii = np.nonzero(mask & nb)
        h_half = 0.5 * hx / hy if axis == 0 else 0.5 * hy / hx
        sign = dj + di
        fj = jj + (1 if dj > 0 else 0)
        fi = ii + (1 if di > 0 else 0)
        n = jj.size
        parts.append((index[jj, ii], np.full(n, axis, np.int8), np.full(n, sign, np.int8),
                      ls[jj, ii] * h_half, fj, fi, jj + dj, ii + di))
    return [np.concatenate(p) for p in zip(*parts, strict=True)]


@dataclass
class KineticOperator:
    """The kinetic stiffness ``K`` of the island and the geometry behind it.

    Use :func:`kinetic_operator` to build one.

    Attributes
    ----------
    grid : Grid
        The grid.
    index : ndarray of int, shape (ny, nx)
        Node number of each island cell (row-major order), ``-1`` elsewhere.
    n : int
        Number of island cells (nodes).
    K : scipy.sparse.csr_matrix
        Stiffness matrix [1/H].
    component : ndarray of int
        Connected component (4-connectivity) of each node.
    floating : ndarray of bool
        For each component: True if it does not touch ground (its constant potential is a null
        vector of ``K``).
    material : ndarray of int
        Material index of each node.
    """

    grid: Grid
    index: NDArray[np.int64]
    n: int
    K: _sparse.csr_matrix
    component: NDArray[np.int64]
    floating: NDArray[np.bool_]
    material: NDArray[np.int64]
    # internal faces
    fa: NDArray[np.int64] = field(repr=False)
    fb: NDArray[np.int64] = field(repr=False)
    f_axis: NDArray[np.int8] = field(repr=False)
    f_ha: NDArray[np.float64] = field(repr=False)
    f_hb: NDArray[np.float64] = field(repr=False)
    f_j: NDArray[np.int64] = field(repr=False)
    f_i: NDArray[np.int64] = field(repr=False)
    # contact faces to ground
    ca: NDArray[np.int64] = field(repr=False)
    c_axis: NDArray[np.int8] = field(repr=False)
    c_sign: NDArray[np.int8] = field(repr=False)
    c_h: NDArray[np.float64] = field(repr=False)
    c_j: NDArray[np.int64] = field(repr=False)
    c_i: NDArray[np.int64] = field(repr=False)
    c_oj: NDArray[np.int64] = field(repr=False)
    c_oi: NDArray[np.int64] = field(repr=False)
    _lu: object = field(default=None, repr=False)
    _keep: NDArray | None = field(default=None, repr=False)

    @property
    def n_components(self) -> int:
        """Number of connected components of the island."""
        return int(self.floating.size)

    def node_mask(self, component: int) -> NDArray[np.bool_]:
        """Boolean vector selecting the nodes of one component."""
        return self.component == component

    def _factor(self) -> None:
        pins = [int(np.flatnonzero(self.component == c)[0])
                for c in range(self.n_components) if self.floating[c]]
        keep = np.ones(self.n, dtype=bool)
        keep[pins] = False
        Kc = self.K.tocsc()[keep][:, keep]
        self._keep = keep
        self._lu = _spla.splu(Kc.tocsc(), permc_spec="COLAMD")

    def solve(self, q: NDArray) -> NDArray:
        """Solve ``K x = q`` (``q`` must have zero sum on every floating component).

        The solution of a floating component is fixed by setting its first node to zero; callers
        remove the resulting constant offset as they need.

        Parameters
        ----------
        q : ndarray, shape (n,) or (n, m)
            Right-hand side(s).

        Returns
        -------
        ndarray
            Solution(s), same shape as ``q``.
        """
        if self._lu is None:
            self._factor()
        q = np.asarray(q, dtype=float)
        x = np.zeros_like(q)
        x[self._keep] = self._lu.solve(q[self._keep])
        # One step of iterative refinement on the full system. Dropping the pinned node's
        # equation leaves it with the sum of all the other rows' rounding residuals, a spurious
        # point charge that would otherwise limit the eigen-residual (to ~1e-5 on hybrids).
        r = self.neutralise(q - self.K @ x)
        x[self._keep] += self._lu.solve(r[self._keep])
        return x

    def neutralise(self, q: NDArray) -> NDArray:
        """Remove the net value of ``q`` on each floating component (consistent right-hand side)."""
        q = np.array(q, dtype=float, copy=True)
        for c in np.flatnonzero(self.floating):
            sel = self.component == c
            q[sel] -= q[sel].mean(axis=0)
        return q

    def face_drops(self, phi: NDArray) -> tuple[NDArray, NDArray]:
        """Potential drops across internal faces (``φ_a − φ_b``) and contact faces (``φ_a``)."""
        return phi[self.fa] - phi[self.fb], phi[self.ca]

    def node_energy(self, phi: NDArray) -> NDArray:
        """Each node's share of ``φᵀKφ`` [V²/H].

        A face's term ``(Δφ)²/L_f`` is split between its two half cells in proportion to their
        inductances, so the sum over a material's nodes is its kinetic energy (up to the common
        factor ``1/ω²``). Contact faces count fully to the island node.
        """
        dphi, phic = self.face_drops(phi)
        Lf = self.f_ha + self.f_hb
        e = dphi**2 / Lf
        out = np.zeros(self.n)
        np.add.at(out, self.fa, e * self.f_ha / Lf)
        np.add.at(out, self.fb, e * self.f_hb / Lf)
        np.add.at(out, self.ca, phic**2 / self.c_h)
        return out

    def current_density(self, phi: NDArray, omega: float) -> tuple[NDArray, NDArray]:
        """Cell-centred sheet current density for island potential ``phi`` at frequency ``omega``.

        Parameters
        ----------
        phi : ndarray, shape (n,)
            Island potential [V].
        omega : float
            Angular frequency [rad/s].

        Returns
        -------
        Kx, Ky : ndarray, shape (ny, nx)
            Amplitude of the sheet current density [A/m] (the current lags φ by 90°; the phase
            factor −j is dropped), NaN outside the island.
        """
        g = self.grid
        dphi, phic = self.face_drops(phi)
        Ix = np.zeros((g.ny, g.nx + 1))
        Iy = np.zeros((g.ny + 1, g.nx))
        I_int = dphi / (omega * (self.f_ha + self.f_hb))
        I_con = self.c_sign * phic / (omega * self.c_h)
        x_int, y_int = self.f_axis == 0, self.f_axis == 1
        Ix[self.f_j[x_int], self.f_i[x_int]] = I_int[x_int]
        Iy[self.f_j[y_int], self.f_i[y_int]] = I_int[y_int]
        x_con, y_con = self.c_axis == 0, self.c_axis == 1
        Ix[self.c_j[x_con], self.c_i[x_con]] = I_con[x_con]
        Iy[self.c_j[y_con], self.c_i[y_con]] = I_con[y_con]
        Kx = 0.5 * (Ix[:, :-1] + Ix[:, 1:]) / g.hy
        Ky = 0.5 * (Iy[:-1, :] + Iy[1:, :]) / g.hx
        out = self.index < 0
        Kx[out] = np.nan
        Ky[out] = np.nan
        return Kx, Ky


def _build(mask, other, ls, grid: Grid, material) -> KineticOperator:
    index = np.full(grid.shape, -1, dtype=np.int64)
    n = int(mask.sum())
    index[mask] = np.arange(n)
    fa, fb, f_axis, f_ha, f_hb, f_j, f_i = _internal_faces(mask, ls, index, grid.hx, grid.hy)
    ca, c_axis, c_sign, c_h, c_j, c_i, c_oj, c_oi = _contact_faces(
        mask, other, ls, index, grid.hx, grid.hy
    )
    if np.any(f_ha + f_hb <= 0) or np.any(c_h <= 0):
        raise ValueError("every island material needs a positive sheet inductance L_s")
    G = 1.0 / (f_ha + f_hb)
    rows = np.concatenate([fa, fb, fa, fb, ca])
    cols = np.concatenate([fa, fb, fb, fa, ca])
    vals = np.concatenate([G, G, -G, -G, 1.0 / c_h])
    K = _sparse.csr_matrix((vals, (rows, cols)), shape=(n, n))
    labels, nc = connected_components(mask)
    component = labels[mask].astype(np.int64) - 1
    floating = np.ones(nc, dtype=bool)
    floating[np.unique(component[ca])] = False
    return KineticOperator(
        grid=grid, index=index, n=n, K=K, component=component, floating=floating,
        material=np.asarray(material[mask], dtype=np.int64),
        fa=fa, fb=fb, f_axis=f_axis, f_ha=f_ha, f_hb=f_hb, f_j=f_j, f_i=f_i,
        ca=ca, c_axis=c_axis, c_sign=c_sign, c_h=c_h, c_j=c_j, c_i=c_i, c_oj=c_oj, c_oi=c_oi,
    )


def kinetic_operator(regions: Regions, L_s: NDArray | None = None) -> KineticOperator:
    """Build the kinetic stiffness of the island of ``regions``.

    Parameters
    ----------
    regions : Regions
        From :func:`~mkidtools.em.grid.classify`.
    L_s : array_like, optional
        Sheet inductance of each material [H per square], in the order of
        ``regions.raster.materials``; defaults to the materials' own values.

    Returns
    -------
    KineticOperator
    """
    raster = regions.raster
    ls_mat = np.array([m.L_s for m in raster.materials] if L_s is None else L_s, dtype=float)
    if ls_mat.shape != (len(raster.materials),):
        raise ValueError("L_s must have one value per material")
    ls = np.where(raster.material >= 0, ls_mat[np.maximum(raster.material, 0)], 0.0)
    other = regions.ground | regions.feedline
    return _build(regions.island, other, ls, raster.grid, raster.material)


def terminal_inductance(
    regions_or_raster,
    path: NDArray,
    terminal_a: NDArray,
    terminal_b: NDArray,
    L_s: NDArray | None = None,
) -> float:
    """Kinetic inductance between two ideal terminals through a conductor.

    Parameters
    ----------
    regions_or_raster : Regions or Raster
        Supplies the grid, the materials and their sheet inductances.
    path : ndarray of bool, shape (ny, nx)
        Cells of the conductor between the terminals.
    terminal_a, terminal_b : ndarray of bool
        Cells of the two terminals (ideal equipotentials, no kinetic inductance), touching
        ``path``.
    L_s : array_like, optional
        Sheet inductance per material [H per square]; default the materials' values. Pass all
        ones to count squares.

    Returns
    -------
    float
        Inductance [H] (the number of squares when ``L_s`` is one).
    """
    raster = getattr(regions_or_raster, "raster", regions_or_raster)
    ls_mat = np.array([m.L_s for m in raster.materials] if L_s is None else L_s, dtype=float)
    ls = np.where(raster.material >= 0, ls_mat[np.maximum(raster.material, 0)], 1.0)
    path = np.asarray(path, dtype=bool) & ~terminal_a & ~terminal_b
    op = _build(path, terminal_a | terminal_b, ls, raster.grid, np.where(path, 0, -1))
    # Dirichlet: 1 on terminal A, 0 on terminal B
    side_a = np.asarray(terminal_a, dtype=bool)[op.c_oj, op.c_oi]
    if not side_a.any() or side_a.all():
        raise ValueError("the path must touch both terminals")
    if np.any(op.floating):
        raise ValueError("every part of the path must connect to a terminal")
    rhs = np.zeros(op.n)
    np.add.at(rhs, op.ca[side_a], 1.0 / op.c_h[side_a])
    x = _spla.spsolve(op.K.tocsc(), rhs)
    current = float(np.sum((1.0 - x[op.ca[side_a]]) / op.c_h[side_a]))
    return 1.0 / current
