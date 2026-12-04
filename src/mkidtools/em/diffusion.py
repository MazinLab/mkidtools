"""Quasiparticle diffusion and pulse shapes versus photon absorption position.

A photon absorbed at r₀ creates ``N = ηE/Δ₀`` quasiparticles there. They diffuse in the film
(diffusion constant D, no flux through the film's edges) and are lost at a uniform rate 1/τ
(recombination, trapping; linear). With the per-cell responsivity ``q`` of
:func:`~mkidtools.em.response.response_map`, the resonance shift after a time t is

    R(t; r₀) = N e^{−t/τ} qᵀ e^{−DtL} δ_{r₀} = N e^{−t/τ} [e^{−DtL} q](r₀),

where ``L`` is the finite-volume Laplacian of the film (weights 1/hx² and 1/hy² on the faces
between neighbouring cells). L is symmetric, so evolving the responsivity map ``q`` once (the
adjoint problem) gives the pulse for every absorption position at once.

``e^{−sL}q`` is computed by the shift-and-invert Lanczos method: one sparse factorisation of
``I + γL`` builds an orthonormal basis V and a small tridiagonal matrix in which the exponential is
evaluated for any s. Its accuracy is uniform over a wide range of s and independent of the mesh
(van den Eshof & Hochbruck 2006); it is checked a posteriori by enlarging the basis. Pulse shapes,
snapshots, matched-filter amplitudes and amplitude histograms for uniform illumination are then
small matrix products. Because s = Dt, a different diffusion constant needs no new factorisation.

Not included here (later releases): quasiparticle trapping between films of different gap,
energy-dependent diffusion during relaxation, density-dependent recombination, and the readout's
own response time (the resonator ring-down).

References
----------
- J. van den Eshof and M. Hochbruck, SIAM J. Sci. Comput. 27, 1438 (2006).
- S. B. Kaplan et al., Phys. Rev. B 14, 4854 (1976).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.constants as _const
import scipy.linalg as _la
import scipy.sparse as _sparse
import scipy.sparse.linalg as _spla
from numpy.typing import ArrayLike, NDArray

from mkidtools.em.errors import ConvergenceError
from mkidtools.em.grid import Grid, connected_components
from mkidtools.em.response import ResponseMap

__all__ = ["PulseMap", "diffusion_laplacian", "normal_state_diffusion"]


def normal_state_diffusion(rho_n: float, N0: float) -> float:
    """Electron diffusion constant of the normal state from the Einstein relation.

    Parameters
    ----------
    rho_n : float
        Normal-state resistivity [Ω m].
    N0 : float
        Single-spin density of states at the Fermi level [J⁻¹ m⁻³].

    Returns
    -------
    float
        ``D_N = 1/(2e²N₀ρ_n)`` [m²/s]. Quasiparticles near the gap edge diffuse more slowly than
        this, by roughly √(1 − (Δ/E)²) (Kaplan et al. 1976).
    """
    return 1.0 / (2.0 * _const.e**2 * N0 * rho_n)


def diffusion_laplacian(mask: NDArray, grid: Grid) -> tuple[_sparse.csr_matrix, NDArray]:
    """Finite-volume Laplacian of the cells of ``mask`` with no flux through its edges.

    Parameters
    ----------
    mask : ndarray of bool, shape (ny, nx)
        Cells of the film.
    grid : Grid
        The grid.

    Returns
    -------
    L : scipy.sparse.csr_matrix
        Symmetric positive semidefinite, ``(LN)_a = Σ_b w_ab (N_a − N_b)`` over neighbours, with
        ``w = 1/hx²`` across x-faces and ``1/hy²`` across y-faces [1/m²]; ``dN/dt = −D L N``.
    index : ndarray of int, shape (ny, nx)
        Row of each cell of ``mask`` (``-1`` elsewhere).
    """
    m = np.asarray(mask, dtype=bool)
    idx = np.full(m.shape, -1, np.int64)
    n = int(m.sum())
    idx[m] = np.arange(n)
    pairs = []
    sel = m[:, :-1] & m[:, 1:]
    jj, ii = np.nonzero(sel)
    pairs.append((idx[jj, ii], idx[jj, ii + 1], np.full(jj.size, 1.0 / grid.hx**2)))
    sel = m[:-1, :] & m[1:, :]
    jj, ii = np.nonzero(sel)
    pairs.append((idx[jj, ii], idx[jj + 1, ii], np.full(jj.size, 1.0 / grid.hy**2)))
    a = np.concatenate([p[0] for p in pairs])
    b = np.concatenate([p[1] for p in pairs])
    w = np.concatenate([p[2] for p in pairs])
    L = _sparse.csr_matrix(
        (np.concatenate([w, w, -w, -w]),
         (np.concatenate([a, b, a, b]), np.concatenate([a, b, b, a]))),
        shape=(n, n),
    )
    return L, idx


class _ShiftInvertLanczos:
    """Shift-and-invert Lanczos approximation of ``e^{−sL}q`` for symmetric PSD ``L``."""

    def __init__(self, L: _sparse.spmatrix, q: NDArray, gamma: float, max_dim: int) -> None:
        self.gamma = float(gamma)
        n = L.shape[0]
        self._lu = _spla.splu((_sparse.identity(n, format="csc") + gamma * L).tocsc(),
                              permc_spec="COLAMD")
        self.qnorm = float(np.linalg.norm(q))
        self._V = np.zeros((n, max_dim + 1), order="F")
        self.alpha: list[float] = []
        self.beta: list[float] = []
        self.exhausted = self.qnorm == 0.0
        if not self.exhausted:
            self._V[:, 0] = q / self.qnorm

    @property
    def k(self) -> int:
        return len(self.alpha)

    @property
    def V(self) -> NDArray:
        """Orthonormal basis, shape (n, k)."""
        return self._V[:, : self.k]

    def extend(self, steps: int) -> None:
        for _ in range(steps):
            k = self.k
            if self.exhausted or k + 1 >= self._V.shape[1]:
                return
            v = self._V[:, k]
            w = self._lu.solve(v)
            a = float(v @ w)
            w -= a * v
            if k:
                w -= self.beta[-1] * self._V[:, k - 1]
            B = self._V[:, : k + 1]
            for _ in range(2):                      # full reorthogonalisation
                w -= B @ (B.T @ w)
            self.alpha.append(a)
            b = float(np.linalg.norm(w))
            if b <= 1e-13:
                self.exhausted = True               # invariant subspace: exact from here on
                return
            self.beta.append(b)
            self._V[:, k + 1] = w / b

    def coefficients(self, s: ArrayLike, k: int | None = None) -> NDArray:
        """``C`` with ``e^{−sL}q ≈ V[:, :k] C`` for each s (columns)."""
        k = self.k if k is None else k
        s = np.atleast_1d(np.asarray(s, dtype=float))
        if k == 0:
            return np.zeros((0, s.size))
        off = self.beta[: k - 1]
        T = np.diag(self.alpha[:k]) + np.diag(off, 1) + np.diag(off, -1)
        theta, U = _la.eigh(T)
        theta = np.clip(theta, 1e-300, 1.0)
        lam = np.maximum((1.0 / theta - 1.0) / self.gamma, 0.0)       # eigenvalues of L
        return self.qnorm * (U @ (np.exp(-np.outer(lam, s)) * U[0, :, None]))


class _PulseEvaluation:
    """Pulse shapes, snapshots and filter outputs from an adjoint solution ``values = V C(t)``.

    Subclasses set ``response``, ``_mask`` (cells where a photon can be absorbed), ``_index`` (the
    position of each of those cells in the domain order, −1 elsewhere) and implement
    ``_factors(t, quantity, rows)``, which returns ``(V_rows, C)`` with the response per
    quasiparticle for an absorption in domain cells ``rows`` (all if None) at times ``t`` equal
    to ``V_rows @ C``.
    """

    response: ResponseMap
    _mask: NDArray
    _index: NDArray

    def _factors(self, t: NDArray, quantity: str, rows: NDArray | None) -> tuple[NDArray, NDArray]:
        raise NotImplementedError

    def _count(self, photon_energy: float | None, efficiency: float, rows: NDArray) -> NDArray:
        """Quasiparticles per absorption for domain cells ``rows`` (1 without a photon energy)."""
        if photon_energy is None:
            return np.ones(rows.size)
        r = self.response
        names = r.regions.raster.material_names
        mat = r._material[self._mask][rows]
        out = np.zeros(rows.size)
        for name, film in r.films.items():
            n_qp = film.quasiparticles_per_photon(photon_energy, efficiency)
            out[mat == names.index(name)] = n_qp
        return out

    def pulse(
        self,
        x: float,
        y: float,
        t: ArrayLike,
        *,
        quantity: str = "frequency",
        photon_energy: float | None = None,
        efficiency: float = 0.57,
    ) -> NDArray[np.float64]:
        """Response versus time to an absorption at ``(x, y)`` [m].

        Parameters
        ----------
        x, y : float
            Absorption point [m].
        t : array_like
            Times after absorption [s].
        quantity : {"frequency", "dissipation"}
            ``δf/f`` or ``δ(1/Q)``.
        photon_energy : float, optional
            Photon energy [J]; without it the result is per quasiparticle created.
        efficiency : float, optional
            Pair-breaking efficiency η.

        Returns
        -------
        ndarray
            The response at each time (zero if the point is not in the diffusion domain).
        """
        if quantity not in ("frequency", "dissipation"):
            raise ValueError("quantity must be 'frequency' or 'dissipation'")
        t = np.asarray(t, dtype=float)
        j, i = self.response.regions.grid.cell_index(x, y)
        row = self._index[j, i]
        if row < 0:
            return np.zeros(t.shape)
        rows = np.array([row], np.int64)
        V, C = self._factors(t.ravel(), quantity, rows)
        out = (V @ C)[0] * self._count(photon_energy, efficiency, rows)[0]
        return out.reshape(t.shape)

    def snapshot(self, t: float, *, photon_energy: float | None = None,
                 efficiency: float = 0.57) -> NDArray[np.float64]:
        """``δf/f`` at time ``t`` [s] for an absorption in each cell (NaN outside the domain)."""
        V, C = self._factors(np.array([float(t)]), "frequency", None)
        vals = V @ C[:, 0]
        rows = np.arange(vals.size, dtype=np.int64)
        vals = vals * self._count(photon_energy, efficiency, rows)
        out = np.full(self.response.weight.shape, np.nan)
        out[self._mask] = vals
        return out

    def mean_pulse(self, t: ArrayLike, region: NDArray | None = None, *,
                   photon_energy: float | None = None,
                   efficiency: float = 0.57) -> NDArray[np.float64]:
        """Average ``δf/f`` pulse for uniform illumination of ``region``, per quasiparticle or,
        with ``photon_energy``, per photon."""
        t = np.asarray(t, dtype=float)
        rows = np.flatnonzero(self._region(region))
        V, C = self._factors(t, "frequency", rows)
        n = self._count(photon_energy, efficiency, rows)
        return (n @ V / rows.size) @ C

    def _region(self, region: NDArray | None) -> NDArray[np.bool_]:
        reg = self.response.regions.island if region is None else np.asarray(region, dtype=bool)
        sel = (reg & self._mask)[self._mask]
        if not sel.any():
            raise ValueError("the illuminated region contains no responding cells")
        return sel

    def apply_filter(self, t: ArrayLike, weights: ArrayLike, *, photon_energy: float | None = None,
                     efficiency: float = 0.57) -> NDArray[np.float64]:
        """``Σ_k weights_k R(t_k; r₀)`` for an absorption in each cell, per quasiparticle or, with
        ``photon_energy``, per photon.

        Any linear estimator of the pulse (an optimal filter for measured noise, the least-squares
        amplitude over a time window, a pulse integral) has this form.

        Parameters
        ----------
        t : array_like
            Sample times after absorption [s].
        weights : array_like
            Filter weights on ``t``, e.g. ``C⁻¹T/(TᵀC⁻¹T)`` for a generalised-least-squares
            amplitude with noise covariance C and template T.

        Returns
        -------
        ndarray, shape (ny, nx)
            The filter output for a hit in each cell (NaN outside the diffusion domain).
        """
        t = np.asarray(t, dtype=float)
        h = np.asarray(weights, dtype=float)
        if h.shape != t.shape:
            raise ValueError("weights must have the shape of t")
        V, C = self._factors(t, "frequency", None)
        vals = V @ (C @ h)
        vals = vals * self._count(photon_energy, efficiency, np.arange(vals.size, dtype=np.int64))
        out = np.full(self.response.weight.shape, np.nan)
        out[self._mask] = vals
        return out

    def filtered_amplitude(
        self,
        t: ArrayLike,
        *,
        template: ArrayLike | None = None,
        region: NDArray | None = None,
        photon_energy: float | None = None,
        efficiency: float = 0.57,
    ) -> NDArray[np.float64]:
        """Matched-filter amplitude of the pulse from an absorption in each cell (white noise).

        Parameters
        ----------
        t : array_like
            Time grid of the filter [s] (non-uniform allowed; trapezoidal weights).
        template : array_like, optional
            Filter template on ``t``; default the mean pulse for uniform illumination of
            ``region``, so that the average amplitude over the region is about 1.
        region : ndarray of bool, optional
            Illuminated cells for the default template; default the island.
        photon_energy, efficiency : float, optional
            Count the pulses per photon of this energy, ``N = ηE/Δ`` of the film absorbing it,
            instead of per quasiparticle. This matters where the films differ (hybrids).

        Returns
        -------
        ndarray, shape (ny, nx)
            ``∫T R dt / ∫T² dt`` for each cell: the pulse height in units of the template's, as
            an optimal filter would report it if every pulse had the template's shape. NaN
            outside the diffusion domain.
        """
        t = np.asarray(t, dtype=float)
        w = np.zeros_like(t)
        dt = np.diff(t)
        w[:-1] += 0.5 * dt
        w[1:] += 0.5 * dt
        if template is None:
            T = self.mean_pulse(t, region, photon_energy=photon_energy, efficiency=efficiency)
        else:
            T = np.asarray(template, dtype=float)
        return self.apply_filter(t, w * T / float(np.sum(w * T * T)),
                                 photon_energy=photon_energy, efficiency=efficiency)

    def amplitude_histogram(
        self,
        t: ArrayLike,
        *,
        region: NDArray | None = None,
        template: ArrayLike | None = None,
        bins: int | ArrayLike = 60,
        photon_energy: float | None = None,
        efficiency: float = 0.57,
    ) -> tuple[NDArray, NDArray]:
        """Distribution of matched-filter amplitudes for uniform illumination of ``region``.

        Parameters
        ----------
        t, template, photon_energy, efficiency
            See :meth:`filtered_amplitude`.
        region : ndarray of bool, optional
            Illuminated cells; default the island. Photons absorbed where nothing responds are
            not counted.
        bins : int or array_like
            Histogram bins.

        Returns
        -------
        density, edges : ndarray
            Probability density of the amplitude (area-weighted) and the bin edges.
        """
        amp = self.filtered_amplitude(t, template=template, region=region,
                                      photon_energy=photon_energy, efficiency=efficiency)
        sel = (self.response.regions.island if region is None else np.asarray(region, bool))
        vals = amp[sel & self._mask]
        return np.histogram(vals, bins=bins, density=True)


@dataclass
class PulseMap(_PulseEvaluation):
    """Pulse shapes for photons absorbed anywhere in a film, from one adjoint diffusion solve.

    Parameters
    ----------
    response : ResponseMap
        From :func:`~mkidtools.em.response.response_map`; its responding cells are the diffusion
        domain (quasiparticles created elsewhere do not respond).
    D : float
        Quasiparticle diffusion constant [m²/s], the same in all responding films.
    tau : float, optional
        Quasiparticle lifetime [s] (uniform loss); infinite by default.
    t_range : (float, float), optional
        Times [s] over which the result must be accurate. Times outside it are allowed but less
        accurate.
    rtol : float, optional
        Relative accuracy of ``e^{−DtL}q`` over ``t_range``.
    max_dim : int, optional
        Largest Krylov basis.
    domain : {"island", "all"}, optional
        Diffuse in the parts of the responding films that touch the island (default), or in all
        of them. Film that does not touch the island (for example a ground plane of the same
        material around a floating resonator) cannot exchange quasiparticles with it, and its own
        response is small; leaving it out keeps the problem small.

    Notes
    -----
    Results are per absorbed *quasiparticle* unless a photon energy is given, in which case
    ``N = ηE/Δ₀`` of the film at the absorption point.
    """

    response: ResponseMap
    D: float
    tau: float = np.inf
    t_range: tuple[float, float] = (1e-8, 1e-3)
    rtol: float = 1e-6
    max_dim: int = 400
    domain: str = "island"
    _krylov: _ShiftInvertLanczos = field(init=False, repr=False)
    _index: NDArray = field(init=False, repr=False)
    _mask: NDArray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.D > 0:
            raise ValueError("D must be positive")
        if not self.tau > 0:
            raise ValueError("tau must be positive")
        t0, t1 = self.t_range
        if not 0 < t0 < t1:
            raise ValueError("t_range must satisfy 0 < t_min < t_max")
        r = self.response
        if self.domain == "island":
            labels, _ = connected_components(r.responding)
            keep = np.unique(labels[r.regions.island & r.responding])
            self._mask = np.isin(labels, keep[keep > 0])
        elif self.domain == "all":
            self._mask = r.responding.copy()
        else:
            raise ValueError("domain must be 'island' or 'all'")
        if not self._mask.any():
            raise ValueError("no responding film touches the island")
        L, self._index = diffusion_laplacian(self._mask, r.regions.grid)
        q = r.frequency[self._mask]
        s0, s1 = self.D * t0, self.D * t1
        self._krylov = _ShiftInvertLanczos(L, q, gamma=np.sqrt(s0 * s1), max_dim=self.max_dim)
        self._converge(s0, s1)
        ratios = {f.S1 / f.S2 for f in r.films.values()}
        if len(ratios) > 1:
            raise NotImplementedError(
                "films with different S1/S2 need separate frequency and dissipation solves"
            )
        self._beta_inv = float(ratios.pop())           # δ(1/Q) = −2 (S1/S2) δf/f, cell by cell

    def _converge(self, s0: float, s1: float) -> None:
        kr = self._krylov
        probes = np.geomspace(s0, s1, 9)
        kr.extend(20)
        while True:
            if kr.exhausted:
                return
            k = kr.k
            y1 = kr.V @ kr.coefficients(probes, k)
            y0 = kr.V[:, : k - 8] @ kr.coefficients(probes, k - 8)
            err = np.linalg.norm(y1 - y0, axis=0) / np.maximum(np.linalg.norm(y1, axis=0), 1e-300)
            if np.all(err < self.rtol):
                return
            if k >= self.max_dim:
                raise ConvergenceError(
                    f"Krylov basis reached {k} vectors with error {err.max():.1e}; widen max_dim "
                    "or narrow t_range"
                )
            kr.extend(10)

    # -- evaluation -------------------------------------------------------------------------------

    def _factors(self, t: NDArray, quantity: str, rows: NDArray | None) -> tuple[NDArray, NDArray]:
        kr = self._krylov
        C = kr.coefficients(self.D * t) * np.exp(-t / self.tau)[None, :]
        if quantity == "dissipation":
            C = -2.0 * self._beta_inv * C
        V = kr.V if rows is None else kr.V[rows]
        return V, C
