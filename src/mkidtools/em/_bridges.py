"""Bridges in the inductance solve: bookkeeping for the magnetostatics solver.

A bridge carries a current ``I_b`` that leaves the planar metal uniformly over its contact ``a``
and returns over contact ``b``. With bridges the planar current obeys

    div I_p = q − Σ_b I_b (w_a,b − w_b,b),

with ``w`` the contacts' injection weights (each summing to one). Summed over a closed conductor
(one that does not exchange current with the outside at the window edge) the planar divergence
vanishes, so the bridge currents must carry each conductor's net charge:

    B I = Q,    B[c, b] = [a_b ∈ c] − [b_b ∈ c],

over the closed conductors c. Conductors joined by bridges form a group, which is made neutral as
a whole (one conductor in the solver without bridges); conductors that exchange current with the
outside all join one "outside" group, which is not neutralised.

A particular current takes the minimum-norm solution of ``B I = Q`` and completes it in the plane
with the kinetic-only current. The homogeneous currents are the planar stream function plus one
loop per null vector ``n`` of ``B``: bridge currents ``N t`` with the kinetic-only planar current
that closes them (the bridges whose ends are already connected, in the plane or through other
bridges). Because a kinetic-only current is the gradient of a potential over the face
inductances, it is orthogonal, in the kinetic inner product, to every divergence-free planar
current; so the loop and stream-function unknowns are nearly decoupled.

The strap's magnetic interaction is that of its overlay current (uniform along the footprint, see
:class:`~mkidtools.em.grid.RasterBridge`) at its height ``z``: with other straps at the same
height it uses the in-plane partial inductance, and with the planar currents the in-plane one
minus a short-range correction (:func:`~mkidtools.em._kernels.height_correction_stencil`), kept on
a patch around each strap.
"""

from __future__ import annotations

import numpy as np
import scipy.constants as _const
import scipy.linalg as _la
import scipy.signal as _signal
from numpy.typing import NDArray

from mkidtools.em._kernels import height_correction_stencil

MU0: float = _const.mu_0

#: Radius of the height-correction stencil, in units of the strap height. The correction falls off
#: as z²/(2ρ³); truncating it at R drops about z/(2R) of it (1 % at 50).
HEIGHT_RADIUS: float = 50.0


class BridgeNetwork:
    """Bridge bookkeeping on the cells and faces of an inductance solver.

    Parameters
    ----------
    ind : InductanceSolver
        The solver, with its faces, cell indices and components set up.
    """

    def __init__(self, ind) -> None:
        reg = ind.regions
        g = reg.grid
        self.bridges = reg.bridges
        nb = len(self.bridges)
        self.n = nb
        self.shape = g.shape
        idx = ind.cell_index
        comp = ind.cell_comp
        n_comp = ind.comp_open.size
        self.ia, self.ib, self.wa, self.wb = [], [], [], []
        ca, cb = np.empty(nb, np.int64), np.empty(nb, np.int64)
        for k, rb in enumerate(self.bridges):
            a = idx[rb.contact_a]
            b = idx[rb.contact_b]
            self.ia.append(a)
            self.ib.append(b)
            self.wa.append(1.0 / a.size)
            self.wb.append(1.0 / b.size)
            ca[k], cb[k] = comp[a[0]], comp[b[0]]
        # incidence over the closed conductors that bridges touch
        closed = sorted({int(c) for c in np.concatenate([ca, cb]) if not ind.comp_open[c]})
        row = {c: r for r, c in enumerate(closed)}
        B = np.zeros((len(closed), nb))
        for k in range(nb):
            if ca[k] in row:
                B[row[ca[k]], k] += 1.0
            if cb[k] in row:
                B[row[cb[k]], k] -= 1.0
        self.B = B
        self.closed = np.array(closed, dtype=np.int64)
        self.B_pinv = np.linalg.pinv(B) if B.shape[0] else np.zeros((nb, 0))
        self.N = _la.null_space(B) if B.shape[0] else np.eye(nb)
        # groups of conductors joined by bridges; every open conductor joins the outside node
        parent = np.arange(n_comp + 1)

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def node(c):
            return n_comp if ind.comp_open[c] else int(c)

        for c in range(n_comp):
            if ind.comp_open[c]:
                parent[find(c)] = find(n_comp)
        for k in range(nb):
            ra, rb_ = find(node(ca[k])), find(node(cb[k]))
            if ra != rb_:
                parent[ra] = rb_
        roots = np.array([find(c) for c in range(n_comp)], dtype=np.int64)
        outside = find(n_comp)
        _, self.group_of_comp = np.unique(roots, return_inverse=True)
        self.group_open = np.zeros(self.group_of_comp.max() + 1 if n_comp else 0, bool)
        self.group_open[self.group_of_comp[roots == outside]] = True
        self.cell_group = self.group_of_comp[comp]
        # overlay currents and their height corrections
        self.axis = np.array([rb.axis for rb in self.bridges], dtype=np.int8)
        self.material = np.array([rb.material for rb in self.bridges], dtype=np.int64)
        self.height = np.array([rb.bridge.height for rb in self.bridges], dtype=float)
        scale = (
            MU0 / (4 * np.pi) * g.hx / g.hy,          # x-face elements
            MU0 / (4 * np.pi) * g.hy / g.hx,          # y-face elements
        )
        face_shape = ((g.ny, g.nx + 1), (g.ny + 1, g.nx))
        self.face_shape = face_shape
        self.patches: list[tuple[int, int, NDArray] | None] = []
        stencils: dict[float, NDArray] = {}
        for rb in self.bridges:
            z = rb.bridge.height
            j, i, v = rb.overlay
            if z == 0.0 or j.size == 0:
                self.patches.append(None)
                continue
            if z not in stencils:
                stencils[z] = height_correction_stencil(g.hx, g.hy, z, HEIGHT_RADIUS * z)
            st = stencils[z]
            nj, ni = (st.shape[0] - 1) // 2, (st.shape[1] - 1) // 2
            j0, i0 = int(j.min()), int(i.min())
            dense = np.zeros((int(j.max()) - j0 + 1, int(i.max()) - i0 + 1))
            dense[j - j0, i - i0] = v
            full = scale[rb.axis] * _signal.fftconvolve(dense, st, mode="full")
            # clip to the face array
            fj0, fi0 = j0 - nj, i0 - ni
            ny_f, nx_f = face_shape[rb.axis]
            sj0, si0 = max(0, -fj0), max(0, -fi0)
            ej, ei = min(full.shape[0], ny_f - fj0), min(full.shape[1], nx_f - fi0)
            self.patches.append((fj0 + sj0, fi0 + si0, np.ascontiguousarray(full[sj0:ej, si0:ei])))
        self.L = np.zeros(nb)

    # -- inductances -----------------------------------------------------------------------------

    def set_sheet_inductance(self, L_s: NDArray) -> None:
        """Update the straps' kinetic inductances for per-material sheet inductances ``L_s``."""
        self.L = np.array([rb.kinetic_inductance(L_s) for rb in self.bridges], dtype=float)

    def kinetic(self, Ib: NDArray, n_materials: int) -> tuple[NDArray, float]:
        """Kinetic energy ``L I²`` of the straps: per material, and of fixed-inductance straps."""
        e = self.L * Ib**2
        by_mat = self.material >= 0
        per = np.bincount(self.material[by_mat], weights=e[by_mat], minlength=n_materials)
        return per, float(e[~by_mat].sum())

    # -- charges and injections ------------------------------------------------------------------

    def neutralise(self, qv: NDArray) -> NDArray:
        """Remove the net charge of every closed group of conductors, uniformly over its cells."""
        grp = self.cell_group
        s = np.bincount(grp, weights=qv, minlength=self.group_open.size)
        n = np.bincount(grp, minlength=self.group_open.size)
        mean = np.where(self.group_open, 0.0, s / np.maximum(n, 1))
        return qv - mean[grp]

    def transfer(self, qv: NDArray, cell_comp: NDArray) -> NDArray:
        """Bridge currents carrying each closed conductor's net charge (minimum norm)."""
        if self.closed.size == 0:
            return np.zeros(self.n)
        Q = np.bincount(cell_comp, weights=qv, minlength=int(cell_comp.max()) + 1)[self.closed]
        return self.B_pinv @ Q

    def injection(self, Ib: NDArray, n_cells: int) -> NDArray:
        """``Σ_b I_b (w_a,b − w_b,b)`` on the metal cells."""
        d = np.zeros(n_cells)
        for k in range(self.n):
            d[self.ia[k]] += Ib[k] * self.wa[k]
            d[self.ib[k]] -= Ib[k] * self.wb[k]
        return d

    # -- overlay currents ------------------------------------------------------------------------

    def overlay(self, Ib: NDArray) -> tuple[NDArray, NDArray]:
        """The straps' currents as face arrays (x-faces, y-faces) [A]."""
        out = [np.zeros(self.face_shape[0]), np.zeros(self.face_shape[1])]
        for k, rb in enumerate(self.bridges):
            j, i, v = rb.overlay
            out[rb.axis][j, i] += Ib[k] * v
        return out[0], out[1]

    def overlay_dot(self, Fx: NDArray, Fy: NDArray) -> NDArray:
        """``Σ_faces overlay_b · F`` for every strap (its EMF from a face field F)."""
        F = (Fx, Fy)
        out = np.empty(self.n)
        for k, rb in enumerate(self.bridges):
            j, i, v = rb.overlay
            out[k] = float(np.dot(v, F[rb.axis][j, i]))
        return out

    def correction(self, Ib: NDArray) -> tuple[NDArray, NDArray]:
        """``Δ O I_b``: the height correction of the straps' partial inductance to every face."""
        out = [np.zeros(self.face_shape[0]), np.zeros(self.face_shape[1])]
        for k, p in enumerate(self.patches):
            if p is None or Ib[k] == 0.0:
                continue
            j0, i0, a = p
            out[self.axis[k]][j0:j0 + a.shape[0], i0:i0 + a.shape[1]] += Ib[k] * a
        return out[0], out[1]

    def correction_dot(self, Ix: NDArray, Iy: NDArray) -> NDArray:
        """``(Δ O_b)ᵀ I_p`` for every strap."""
        F = (Ix, Iy)
        out = np.zeros(self.n)
        for k, p in enumerate(self.patches):
            if p is None:
                continue
            j0, i0, a = p
            out[k] = float(np.vdot(a, F[self.axis[k]][j0:j0 + a.shape[0], i0:i0 + a.shape[1]]))
        return out
