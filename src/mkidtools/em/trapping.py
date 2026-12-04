"""Quasiparticle trapping in hybrid resonators: pulses from photons absorbed in either film.

A hybrid resonator joins a low-gap film L (the inductor, which responds) to a high-gap film H
(capacitor, contacts). A photon absorbed in H makes ``N_H = ηE/Δ_H`` quasiparticles there. They
diffuse in H (``D_H``) and are lost at a rate ``1/τ_H``; those that reach a contact with L cross
into it, relax towards the L gap edge and come out as ``g`` quasiparticles in L (downconversion
gain). Quasiparticles in L sit below Δ_H and cannot return into H: at an L|H boundary they are
reflected, and they are confined to the L film, where they diffuse (``D_L``), are lost (``1/τ_L``)
and shift the resonance as in :mod:`mkidtools.em.diffusion`.

The two populations, ``N = (N_H, N_L)`` per cell, obey ``dN/dt = −B N`` with a sparse, non-symmetric
rate matrix B:

- diffusion within each film between neighbouring cells where it is present (``D/h²``);
- loss ``1/τ`` of each film;
- transfer from H to L in a contact cell, where both films are present and in contact (e.g. a via
  through the resist between them): rate ``1/(t_H/v_t + t_H²/2D_H)`` per H quasiparticle, with
  ``v_t`` the interface transmission velocity and ``t_H`` the H film thickness, feeding ``g`` times
  as many L quasiparticles;
- optionally, transfer across a lateral face from an H-only to an L-only cell (an edge contact, as
  in layouts that draw the two films side by side): rate ``1/(h(h/2D_H + 1/v_t))``, diffusion to the
  face in series with the interface.

With the response per quasiparticle ``q`` of each population (from
:func:`~mkidtools.em.response.response_map`), the pulse from an absorption in cell r₀ is
``R(t; r₀) = N₀ qᵀ e^{−Bt} δ_{r₀} = N₀ [e^{−Bᵀt} q](r₀)``: one adjoint solve gives every absorption
point. ``e^{−Bᵀt}q`` is computed by shift-and-invert Arnoldi (one sparse factorisation of
``I + γBᵀ``), checked a posteriori by enlarging the basis.

The model is linear: it leaves out recombination between quasiparticles (quadratic in density),
energy-dependent diffusion during relaxation, the proximity effect in contacts (an intermediate
gap that can weaken trapping), and phonon-mediated transfer.

References
----------
- N. E. Booth, Appl. Phys. Lett. 50, 293 (1987).
- A. G. Kozorezov et al., Phys. Rev. B 61, 11807 (2000).
- B. A. Mazin et al., Appl. Phys. Lett. 89, 222507 (2006).
- J. van den Eshof and M. Hochbruck, SIAM J. Sci. Comput. 27, 1438 (2006).
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as _la
import scipy.sparse as _sparse
import scipy.sparse.linalg as _spla
from numpy.typing import ArrayLike, NDArray

from mkidtools.em.diffusion import _PulseEvaluation
from mkidtools.em.errors import ConvergenceError
from mkidtools.em.grid import Grid
from mkidtools.em.response import ResponseMap

__all__ = ["FilmTransport", "TrappingPulseMap", "trapping_rates"]


@dataclass(frozen=True)
class FilmTransport:
    """Quasiparticle transport in one film.

    Parameters
    ----------
    D : float
        Quasiparticle diffusion constant [m²/s] (see
        :func:`~mkidtools.em.diffusion.normal_state_diffusion` for an upper bound).
    tau : float, optional
        Quasiparticle lifetime against linear loss [s]; infinite by default.
    """

    D: float
    tau: float = np.inf

    def __post_init__(self) -> None:
        if not self.D > 0:
            raise ValueError("D must be positive")
        if not self.tau > 0:
            raise ValueError("tau must be positive")


def trapping_rates(
    grid: Grid,
    high: NDArray,
    low: NDArray,
    transport_high: FilmTransport,
    transport_low: FilmTransport,
    *,
    gain: float,
    contacts: NDArray | None = None,
    lateral: bool = False,
    interface_velocity: float = np.inf,
    thickness_high: float | None = None,
) -> tuple[_sparse.csr_matrix, NDArray, NDArray]:
    """Rate matrix B of the two quasiparticle populations, ``dN/dt = −B N``.

    Parameters
    ----------
    grid : Grid
        The grid.
    high, low : ndarray of bool, shape (ny, nx)
        Cells where the high-gap and the low-gap film are present (both in a bilayer cell).
    transport_high, transport_low : FilmTransport
        Diffusion and loss in each film.
    gain : float
        Quasiparticles produced in L per quasiparticle transferred from H.
    contacts : ndarray of bool, optional
        Cells where the two films touch (within ``high & low``); none by default.
    lateral : bool, optional
        Also transfer across faces between H-only and L-only cells.
    interface_velocity : float, optional
        Interface transmission velocity v_t [m/s]; infinite (perfectly transparent) by default.
    thickness_high : float, optional
        H film thickness [m], needed for contacts.

    Returns
    -------
    B : scipy.sparse.csr_matrix
        Rates [1/s] on the stacked numbers ``(N_H, N_L)``.
    index_high, index_low : ndarray of int, shape (ny, nx)
        Row of each cell's H and L population (−1 where absent).
    """
    high = np.asarray(high, bool)
    low = np.asarray(low, bool)
    if not gain > 0:
        raise ValueError("gain must be positive")
    if not interface_velocity > 0:
        raise ValueError("interface_velocity must be positive")
    nH, nL = int(high.sum()), int(low.sum())
    iH = np.full(grid.shape, -1, np.int64)
    iL = np.full(grid.shape, -1, np.int64)
    iH[high] = np.arange(nH)
    iL[low] = nH + np.arange(nL)
    rows: list[NDArray] = []
    cols: list[NDArray] = []
    vals: list[NDArray] = []

    def add(r: NDArray, c: NDArray, v) -> None:
        rows.append(np.asarray(r, np.int64).ravel())
        cols.append(np.asarray(c, np.int64).ravel())
        vals.append(np.broadcast_to(np.asarray(v, float), np.shape(r)).ravel())

    hx2, hy2 = grid.hx**2, grid.hy**2
    for idx, present, tr in ((iH, high, transport_high), (iL, low, transport_low)):
        fx = present[:, :-1] & present[:, 1:]
        fy = present[:-1, :] & present[1:, :]
        for a, b, rate in (
            (idx[:, :-1][fx], idx[:, 1:][fx], tr.D / hx2),
            (idx[:-1, :][fy], idx[1:, :][fy], tr.D / hy2),
        ):
            add(a, a, rate)
            add(b, b, rate)
            add(a, b, -rate)
            add(b, a, -rate)
        if np.isfinite(tr.tau):
            r = idx[present]
            add(r, r, 1.0 / tr.tau)
    inv_vt = 0.0 if np.isinf(interface_velocity) else 1.0 / interface_velocity
    if contacts is not None:
        c = np.asarray(contacts, bool) & high & low
        if c.any():
            if thickness_high is None or not thickness_high > 0:
                raise ValueError("contacts need the H film thickness")
            t = float(thickness_high)
            k = 1.0 / (t * inv_vt + t * t / (2.0 * transport_high.D))
            add(iH[c], iH[c], k)
            add(iL[c], iH[c], -gain * k)
    if lateral:
        h_only, l_only = high & ~low, low & ~high
        DH = transport_high.D
        for h, axis_pairs in (
            (grid.hx, ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:, 1:], np.s_[:, :-1]))),
            (grid.hy, ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[1:, :], np.s_[:-1, :]))),
        ):
            k = 1.0 / (h * (h / (2.0 * DH) + inv_vt))
            for sa, sb in axis_pairs:
                m = h_only[sa] & l_only[sb]
                a, b = iH[sa][m], iL[sb][m]
                add(a, a, k)
                add(b, a, -gain * k)
    n = nH + nL
    B = _sparse.coo_matrix(
        (np.concatenate(vals) if vals else np.zeros(0),
         (np.concatenate(rows) if rows else np.zeros(0, np.int64),
          np.concatenate(cols) if cols else np.zeros(0, np.int64))),
        shape=(n, n),
    ).tocsr()
    return B, iH, iL


class _ShiftInvertArnoldi:
    """Shift-and-invert Arnoldi approximation of ``e^{−tA}q`` for A with spectrum in Re ≥ 0."""

    def __init__(self, A: _sparse.spmatrix, q: NDArray, gamma: float, max_dim: int) -> None:
        self.gamma = float(gamma)
        n = A.shape[0]
        self._lu = _spla.splu((_sparse.identity(n, format="csc") + gamma * A).tocsc(),
                              permc_spec="COLAMD")
        self.qnorm = float(np.linalg.norm(q))
        self._V = np.zeros((n, max_dim + 1), order="F")
        self._H = np.zeros((max_dim + 1, max_dim))
        self._k = 0
        self.exhausted = self.qnorm == 0.0
        if not self.exhausted:
            self._V[:, 0] = q / self.qnorm

    @property
    def k(self) -> int:
        return self._k

    @property
    def V(self) -> NDArray:
        return self._V[:, : self._k]

    def extend(self, steps: int) -> None:
        for _ in range(steps):
            k = self._k
            if self.exhausted or k + 1 >= self._V.shape[1]:
                return
            w = self._lu.solve(self._V[:, k])
            B = self._V[:, : k + 1]
            h = np.zeros(k + 1)
            for _ in range(2):                          # Gram–Schmidt, twice
                c = B.T @ w
                w -= B @ c
                h += c
            self._H[: k + 1, k] = h
            b = float(np.linalg.norm(w))
            self._k = k + 1
            if b <= 1e-13 * max(1.0, float(np.abs(h).max())):
                self.exhausted = True                   # invariant subspace
                return
            self._H[k + 1, k] = b
            self._V[:, k + 1] = w / b

    def coefficients(self, t: ArrayLike, k: int | None = None) -> NDArray:
        """``C`` with ``e^{−tA}q ≈ V[:, :k] C`` for each t (columns)."""
        k = self._k if k is None else k
        t = np.atleast_1d(np.asarray(t, dtype=float))
        if k == 0:
            return np.zeros((0, t.size))
        Hk = self._H[:k, :k]
        theta, W = _la.eig(Hk)
        theta = np.where(np.abs(theta) < 1e-300, 1e-300, theta)
        lam = (1.0 / theta - 1.0) / self.gamma                 # eigenvalues of A
        lam = np.where(lam.real < 0, 1j * lam.imag, lam)       # round-off below zero
        try:
            cond = np.linalg.cond(W)
        except np.linalg.LinAlgError:
            cond = np.inf
        if cond < 1e8:
            b = np.linalg.solve(W, np.eye(k)[:, 0])
            C = W @ (np.exp(-np.outer(lam, t)) * b[:, None])
            return self.qnorm * C.real
        # non-normal small matrix: matrix exponential per time
        M = (np.linalg.solve(Hk, np.eye(k)) - np.eye(k)) / self.gamma
        return self.qnorm * np.stack([_la.expm(-ti * M)[:, 0] for ti in t], axis=1)


@dataclass
class TrappingPulseMap(_PulseEvaluation):
    """Pulse shapes in a hybrid resonator for photons absorbed in either film.

    Parameters
    ----------
    response : ResponseMap
        From :func:`~mkidtools.em.response.response_map` with *both* films in ``films`` (their
        gaps and thicknesses are needed; the high-gap film's own response is usually small but
        is kept).
    transport : mapping of str to FilmTransport
        Diffusion and loss of the two films, by material name. The film with the smaller gap
        (``FilmResponse.Delta0``) is the trap.
    gain : float
        Quasiparticles produced in the low-gap film per quasiparticle transferred into it. A
        quasiparticle entering at about Δ_H relaxes to Δ_L; its phonons can break further pairs only
        if ``Δ_H > 3Δ_L``, and energy conservation bounds the gain by ``Δ_H/Δ_L``, so
        ``1 ≤ g ≤ Δ_H/Δ_L``; phonons escaping into the substrate keep it well below the bound. Not
        well known for a given pair of films: treat it as a fit parameter.
    interface_velocity : float, optional
        Interface transmission velocity v_t [m/s]; infinite (transparent) by default.
    layers : mapping of str to str, optional
        For each film, a layer expression for where it is present (e.g. ``{"HfTa": "ind",
        "NbN": "metal"}``), so that cells where both are present (overlaps) hold both
        populations. By default each cell holds only the material the layout's material map
        assigned it.
    contacts : str or ndarray of bool, optional
        Where overlapping films touch: a layer expression (e.g. ``"via"``, for contacts opened
        through the resist between them) or a cell mask. Default: every overlap. Overlaps outside
        the contacts (for example air bridges) exchange no quasiparticles.
    lateral_contacts : bool, optional
        Also transfer across faces between H-only and L-only cells. Default: True without
        ``layers`` (the films are drawn side by side), False with them.
    t_range : (float, float), optional
        Times [s] over which the result must be accurate.
    rtol : float, optional
        Relative accuracy of ``e^{−Bᵀt}q`` over ``t_range``.
    max_dim : int, optional
        Largest Krylov basis.
    domain : {"island", "all"}, optional
        Cells of the island (default) or all metal of the two films.

    Notes
    -----
    A photon absorbed in a cell creates quasiparticles in the film the material map assigned to
    that cell, ``N = ηE/Δ`` of that film. Results are per quasiparticle created unless a photon
    energy is given.
    """

    response: ResponseMap
    transport: Mapping[str, FilmTransport]
    gain: float
    interface_velocity: float = np.inf
    layers: Mapping[str, str] | None = None
    contacts: str | NDArray | None = None
    lateral_contacts: bool | None = None
    t_range: tuple[float, float] = (1e-9, 1e-3)
    rtol: float = 1e-6
    max_dim: int = 400
    domain: str = "island"
    low: str = field(init=False)
    high: str = field(init=False)
    _B: _sparse.csr_matrix = field(init=False, repr=False)
    _krylov: dict = field(init=False, repr=False)

    def __post_init__(self) -> None:
        r = self.response
        names = r.regions.raster.material_names
        films = list(self.transport)
        if len(films) != 2:
            raise ValueError("transport must give exactly two films (high-gap and low-gap)")
        for f in films:
            if f not in r.films:
                raise ValueError(f"film {f!r} is not in the response map's films")
            if f not in names:
                raise KeyError(f"no material named {f!r}; materials are {names}")
        self.low, self.high = sorted(films, key=lambda f: r.films[f].Delta0)
        fL, fH = r.films[self.low], r.films[self.high]
        if not fH.Delta0 > fL.Delta0:
            raise ValueError("the two films must have different gaps")
        if not self.gain > 0:
            raise ValueError("gain must be positive")
        ratio = fH.Delta0 / fL.Delta0
        if self.gain > ratio * (1 + 1e-9):
            warnings.warn(
                f"gain {self.gain:g} exceeds the energy bound Δ_H/Δ_L = {ratio:.3g}", stacklevel=2,
            )
        elif self.gain > 1 + 1e-9 and ratio < 3:
            warnings.warn(
                f"gain {self.gain:g} > 1 although Δ_H/Δ_L = {ratio:.3g} < 3: the relaxation "
                "phonons cannot break pairs in the low-gap film", stacklevel=2,
            )
        t0, t1 = self.t_range
        if not 0 < t0 < t1:
            raise ValueError("t_range must satisfy 0 < t_min < t_max")
        raster, reg = r.regions.raster, r.regions
        if self.layers is None:
            present = {f: raster.material == names.index(f) for f in films}
        else:
            present = {f: raster.mask(self.layers[f]) & raster.metal for f in films}
        if self.domain == "island":
            dom = reg.island
        elif self.domain == "all":
            dom = raster.metal
        else:
            raise ValueError("domain must be 'island' or 'all'")
        present = {f: m & dom for f, m in present.items()}
        if self.layers is None:
            contacts = None
        elif self.contacts is None:
            contacts = present[self.high] & present[self.low]
        elif isinstance(self.contacts, str):
            contacts = raster.mask(self.contacts)
        else:
            contacts = np.asarray(self.contacts, bool)
        lateral = (self.layers is None) if self.lateral_contacts is None else self.lateral_contacts
        self._B, iH, iL = trapping_rates(
            reg.grid, present[self.high], present[self.low],
            self.transport[self.high], self.transport[self.low], gain=self.gain,
            contacts=contacts, lateral=lateral, interface_velocity=self.interface_velocity,
            thickness_high=fH.thickness,
        )
        self._present = present
        # absorption: in the film the material map assigned to the cell
        mat = np.where(raster.metal, raster.material, -1)
        absorb = np.full(reg.grid.shape, -1, np.int64)
        for f, idx in ((self.high, iH), (self.low, iL)):
            sel = (mat == names.index(f)) & present[f]
            absorb[sel] = idx[sel]
        self._mask = absorb >= 0
        if not self._mask.any():
            raise ValueError("no cell of the domain holds either film")
        self._index = np.full(reg.grid.shape, -1, np.int64)
        self._index[self._mask] = np.arange(int(self._mask.sum()))
        self._absorb_rows = absorb[self._mask]
        self._rows = {self.high: iH, self.low: iL}
        self._krylov = {}
        self._arnoldi("frequency")

    # -- the adjoint ------------------------------------------------------------------------------

    def _response_vector(self, quantity: str) -> NDArray:
        """Response per quasiparticle of each population in each cell.

        ``q_f = c_f w s_f``: the cell's share ``w`` of the inductive energy (from the response
        map), the share ``s_f`` of the film in it (1 for one film; ``L_other/(L_H + L_L)`` in an
        overlap, where the films carry the current in parallel), and the film's own response per
        quasiparticle per unit energy share, ``c_f = −S₂/(4N₀Δ₀At)`` (frequency) or
        ``S₁/(2N₀Δ₀At)`` (dissipation). In single-film cells this is the response map's value.
        """
        r = self.response
        raster = r.regions.raster
        names = raster.material_names
        A = r.regions.grid.cell_area
        ls = {f: raster.materials[names.index(f)].L_s for f in self._rows}
        both = self._present[self.high] & self._present[self.low]
        q = np.zeros(self._B.shape[0])
        for f, idx in self._rows.items():
            other = self.low if f == self.high else self.high
            film = r.films[f]
            per = 1.0 / (2.0 * film.N0 * film.Delta0 * A * film.thickness)
            c = -0.5 * film.S2 * per if quantity == "frequency" else film.S1 * per
            total = ls[f] + ls[other]
            share = np.where(both, ls[other] / total if total > 0 else 0.5, 1.0)
            sel = idx >= 0
            q[idx[sel]] = c * r.weight[sel] * share[sel]
        return q

    def _arnoldi(self, quantity: str) -> _ShiftInvertArnoldi:
        if quantity not in ("frequency", "dissipation"):
            raise ValueError("quantity must be 'frequency' or 'dissipation'")
        if quantity not in self._krylov:
            t0, t1 = self.t_range
            ar = _ShiftInvertArnoldi(self._B.T.tocsc(), self._response_vector(quantity),
                                     gamma=np.sqrt(t0 * t1), max_dim=self.max_dim)
            self._converge(ar, t0, t1)
            self._krylov[quantity] = ar
        return self._krylov[quantity]

    def _converge(self, ar: _ShiftInvertArnoldi, t0: float, t1: float) -> None:
        probes = np.geomspace(t0, t1, 9)
        ar.extend(20)
        while True:
            if ar.exhausted:
                return
            k = ar.k
            y1 = ar.V @ ar.coefficients(probes, k)
            y0 = ar.V[:, : k - 8] @ ar.coefficients(probes, k - 8)
            err = np.linalg.norm(y1 - y0, axis=0) / np.maximum(np.linalg.norm(y1, axis=0), 1e-300)
            if np.all(err < self.rtol):
                return
            if k >= self.max_dim:
                raise ConvergenceError(
                    f"Krylov basis reached {k} vectors with error {err.max():.1e}; widen max_dim "
                    "or narrow t_range"
                )
            ar.extend(10)

    def _factors(self, t: NDArray, quantity: str, rows: NDArray | None) -> tuple[NDArray, NDArray]:
        ar = self._arnoldi(quantity)
        sel = self._absorb_rows if rows is None else self._absorb_rows[rows]
        return ar.V[sel], ar.coefficients(t)

    # -- steady state -----------------------------------------------------------------------------

    def trapped_quasiparticles(self) -> NDArray[np.float64]:
        """Quasiparticles that reach the low-gap film, per quasiparticle created in each cell.

        For a cell of the high-gap film, ``g`` times the probability that a quasiparticle created
        there crosses into the low-gap film before it is lost; 1 for a cell of the low-gap film.
        Computed from one sparse solve of the steady state.

        Returns
        -------
        ndarray, shape (ny, nx)
            NaN outside the domain.
        """
        B = self._B.tocsr()
        iH = self._rows[self.high]
        nH = int((iH >= 0).sum())
        BHH = B[:nH, :nH]
        out_rate = -np.asarray(B[nH:, :nH].sum(axis=0)).ravel()    # g × transfer rate, per H qp
        u = _spla.spsolve(BHH.T.tocsc(), out_rate) if nH else np.zeros(0)
        res = np.full(self.response.weight.shape, np.nan)
        res[self._present[self.low]] = 1.0
        hm = self._present[self.high]
        names = self.response.regions.raster.material_names
        mat = self.response.regions.raster.material
        absorbing_high = hm & (mat == names.index(self.high))
        res[absorbing_high] = u[iH[absorbing_high]]
        return res
