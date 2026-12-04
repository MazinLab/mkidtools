"""Resonant modes of a kinetic-inductance-dominated planar resonator.

The island's potential φ, the charges it induces (``q = Cφ``, from the method of moments with
ground and feedline at zero potential) and the kinetic sheet current (``jωL_s K = −∇φ``) give the
generalized eigenproblem

    K φ = ω² C φ,

with ``K`` the kinetic stiffness (:mod:`mkidtools.em.kinetic`) and ``C`` the island's Maxwell
capacitance matrix, applied implicitly. Magnetic (geometric) inductance is not included yet: all
inductance is kinetic, so the kinetic-inductance fractions of the materials sum to one.

Algorithm
---------
Inexact block inverse iteration with Rayleigh–Ritz on the pencil (K, C):

1. ``Y = K⁻¹ C X`` (one sparse factorisation of K, reused), made C-orthogonal to the constant
   potential of every floating component (charge neutrality of a floating island);
2. ``C Y`` by conjugate gradients on the method of moments, warm-started, with a tolerance tied to
   the current eigen-residual;
3. Rayleigh–Ritz on span(Y), giving eigenvalue estimates and the next block X.

Iteration stops when the eigen-residual ``‖x − λK⁻¹Cx‖_K/‖x‖_K`` of every requested mode is below
``tol``; the eigenvalue is then accurate to about ``tol²``. Because C does not depend on the sheet
inductances, the vectors from a solve span a subspace in which modes for other sheet inductances
can be found by Rayleigh–Ritz alone (:meth:`ModeResult.with_sheet_inductance`).
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as _la
from numpy.typing import NDArray

from mkidtools.em.electrostatics import CapacitanceSolver, Substrate
from mkidtools.em.errors import ConvergenceError
from mkidtools.em.grid import Lattice, Regions, classify, detect_lattice, rasterize
from mkidtools.em.kinetic import KineticOperator, kinetic_operator
from mkidtools.em.layout import Layout, MaterialMap

__all__ = [
    "Extrapolation",
    "ModeResult",
    "ModeSolver",
    "infer_sheet_inductance",
    "richardson",
    "solve_layout",
]


@dataclass
class ModeResult:
    """One resonant mode of the island.

    Attributes
    ----------
    f_r : float
        Resonance frequency [Hz].
    omega2 : float
        Eigenvalue ω² [rad²/s²].
    phi : ndarray, shape (n,)
        Island potential, normalised to ``max|φ| = 1`` [V], one value per island cell in the
        order of ``kinetic.index``.
    q : ndarray, shape (n,)
        Island charges for this potential [C].
    sigma : ndarray, shape (ny, nx)
        Surface charge density on all conductors [C/m²].
    c : float
        ``φᵀCφ`` [F·V²], twice the peak electric energy.
    q_feedline, q_ground : float
        Charge induced on the feedline and on the ground [C].
    material_names : tuple of str
    L_s : ndarray
        Sheet inductance of each material used [H per square].
    kinetic_energy : dict of str to float
        Fraction of the kinetic energy carried by each material.
    alpha : dict of str to float
        Kinetic-inductance fraction of each material, ``E_m/U_L`` (equal to ``kinetic_energy``
        while magnetic inductance is not modelled).
    Q_ref : float
        Reference charge ``Σ|q|/2`` [C] (the electrode charge of a two-electrode resonator).
    C_eff, L_eff : float
        ``Q_ref²/c`` [F] and ``1/(ω²C_eff)`` [H], so that ``f_r = 1/(2π√(L_eff C_eff))``.
    N_sq : dict of str to float
        Effective squares of each material, ``α_m L_eff/L_s,m``.
    crowding : dict of str to float
        ``A_m Σ e²/A / (Σ e)²`` over each material's cells, with ``e`` the kinetic energy per
        cell: 1 for uniform current density, larger when the current crowds.
    residual : float
        Final eigen-residual.
    iterations : int
        Outer iterations.
    mode_index : int
        0 for the fundamental.
    regions : Regions
        The geometry.
    """

    f_r: float
    omega2: float
    phi: NDArray[np.float64]
    q: NDArray[np.float64]
    sigma: NDArray[np.float64]
    c: float
    q_feedline: float
    q_ground: float
    material_names: tuple[str, ...]
    L_s: NDArray[np.float64]
    kinetic_energy: dict[str, float]
    alpha: dict[str, float]
    Q_ref: float
    C_eff: float
    L_eff: float
    N_sq: dict[str, float]
    crowding: dict[str, float]
    residual: float
    iterations: int
    mode_index: int
    regions: Regions = field(repr=False)
    _solver: ModeSolver = field(repr=False)
    _kin: KineticOperator = field(repr=False)

    @property
    def h(self) -> float:
        """Cell size ``√(hx·hy)`` [m]."""
        g = self.regions.grid
        return float(np.sqrt(g.hx * g.hy))

    def potential_map(self) -> NDArray[np.float64]:
        """Island potential on the grid [V], NaN off the island."""
        out = np.full(self.regions.grid.shape, np.nan)
        out[self.regions.island] = self.phi
        return out

    def current_density(self, *, per_reference_current: bool = True) -> tuple[NDArray, NDArray]:
        """Cell-centred sheet current density ``(Kx, Ky)``, NaN off the island.

        Parameters
        ----------
        per_reference_current : bool, optional
            Divide by the reference current ``I_ref = ω Q_ref`` (default), giving [1/m]: for a
            lumped resonator, the current density per ampere in the inductor. Otherwise [A/m]
            for the normalised potential.
        """
        omega = np.sqrt(self.omega2)
        Kx, Ky = self._kin.current_density(self.phi, omega)
        if per_reference_current:
            iref = omega * self.Q_ref
            Kx, Ky = Kx / iref, Ky / iref
        return Kx, Ky

    def current_magnitude(self, *, per_reference_current: bool = True) -> NDArray[np.float64]:
        """``|K|`` on the grid, see :meth:`current_density`."""
        Kx, Ky = self.current_density(per_reference_current=per_reference_current)
        return np.hypot(Kx, Ky)

    def kinetic_energy_density(self) -> NDArray[np.float64]:
        """Kinetic energy per unit area of each island cell, normalised to integrate to 1 [1/m²]."""
        e = self._kin.node_energy(self.phi)
        out = np.full(self.regions.grid.shape, np.nan)
        out[self.regions.island] = e / (e.sum() * self.regions.grid.cell_area)
        return out

    def with_sheet_inductance(
        self, L_s: Mapping[str, float], *, tol: float | None = None
    ) -> ModeResult:
        """The same mode with some materials' sheet inductances changed.

        Parameters
        ----------
        L_s : mapping of str to float
            New sheet inductance [H per square] for each material to change.
        tol : float, optional
            Eigen-residual tolerance; default that of the original solve.

        Returns
        -------
        ModeResult

        Notes
        -----
        The capacitance does not depend on L_s, so the new mode is first sought by Rayleigh–Ritz
        in the subspace of the original solve, and the residual is checked without any
        method-of-moments solve. Only if that fails does the solver iterate further.
        """
        new = self.L_s.copy()
        for name, value in L_s.items():
            if name not in self.material_names:
                raise KeyError(f"no material named {name!r}")
            new[self.material_names.index(name)] = float(value)
        res = self._solver.solve(n_modes=self.mode_index + 1, L_s=new, tol=tol)
        return res[self.mode_index]


class ModeSolver:
    """Eigenmode solver for one geometry; caches what does not depend on the sheet inductances.

    Parameters
    ----------
    regions : Regions
        From :func:`~mkidtools.em.grid.classify`.
    substrate : Substrate
        The dielectric.
    workers : int, optional
        FFT threads.
    """

    def __init__(self, regions: Regions, substrate: Substrate, *, workers: int | None = None):
        self.regions = regions
        self.substrate = substrate
        self.cap = CapacitanceSolver(regions, substrate, workers=workers)
        self.material_names = regions.raster.material_names
        self.L_s0 = np.array([m.L_s for m in regions.raster.materials], dtype=float)
        self._kin_cache: dict[tuple, KineticOperator] = {}
        kin = self._kinetic(self.L_s0)
        self.n = kin.n
        self._island = regions.island
        self._E: NDArray | None = None       # indicator vectors of floating components
        self._U: NDArray | None = None       # C applied to them
        self._S: NDArray | None = None       # mutual capacitance matrix between them
        self._basis: tuple[NDArray, NDArray, NDArray] | None = None   # (B, CB, sigma_B)
        self.tol = 1e-7

    # -- pieces ----------------------------------------------------------------------------------

    def _kinetic(self, L_s: NDArray) -> KineticOperator:
        key = tuple(np.round(L_s, 30))
        if key not in self._kin_cache:
            if len(self._kin_cache) > 4:
                self._kin_cache.pop(next(iter(self._kin_cache)))
            self._kin_cache[key] = kinetic_operator(self.regions, L_s)
        return self._kin_cache[key]

    def _apply_C(self, X: NDArray, sigma0: NDArray | None, rtol: float):
        """Charges ``CX`` [C] and surface charge densities for each column of X (potentials)."""
        n, m = X.shape
        CX = np.empty((n, m))
        sig = np.empty((m,) + self._island.shape)
        A = self.cap.cell_area
        for k in range(m):
            V = np.zeros(self._island.shape)
            V[self._island] = X[:, k]
            sol = self.cap.solve(V, x0=None if sigma0 is None else sigma0[k], rtol=rtol)
            sig[k] = sol.sigma
            CX[:, k] = sol.sigma[self._island] * A
        return CX, sig

    def _deflation(self, kin: KineticOperator) -> None:
        if self._E is not None:
            return
        floating = np.flatnonzero(kin.floating)
        if floating.size:
            E = np.stack([kin.component == c for c in floating], axis=1).astype(float)
        else:
            E = np.zeros((self.n, 0))
        if E.shape[1]:
            U, _ = self._apply_C(E, None, rtol=1e-11)
            S = E.T @ U
            S = 0.5 * (S + S.T)
        else:
            U, S = E, np.zeros((0, 0))
        self._E, self._U, self._S = E, U, S

    def _project(self, Y: NDArray) -> NDArray:
        """Make the columns of Y C-orthogonal to each floating component's constant potential."""
        if self._E.shape[1] == 0:
            return Y
        coef = np.linalg.solve(self._S, self._U.T @ Y)
        return Y - self._E @ coef

    @staticmethod
    def _knorm(kin: KineticOperator, X: NDArray) -> NDArray:
        """K-norm of each column. Constants of floating components are in the null space of K,
        but in floating point K annihilates them only to rounding; the solves leave large
        offsets, so remove each floating component's mean first (exact in exact arithmetic,
        and it removes a rounding floor of ~1e-5 in the eigen-residual)."""
        Xc = kin.neutralise(X)
        return np.sqrt(np.maximum(np.einsum("ij,ij->j", Xc, kin.K @ Xc), 0.0))

    def _rayleigh_ritz(self, K, B: NDArray, CB: NDArray, sB: NDArray):
        """Ritz pairs of (K, C) in span(B), with B orthonormalised in the C inner product."""
        Cs = B.T @ CB
        Cs = 0.5 * (Cs + Cs.T)
        w, V = np.linalg.eigh(Cs)
        # the blocks of a converged iteration are nearly parallel: drop directions whose
        # C-norm is below 1e-4 of the largest, which would only amplify the CG noise in CB
        keep = w > 1e-8 * w.max()
        T = V[:, keep] / np.sqrt(w[keep])
        B, CB = B @ T, CB @ T
        sB = np.tensordot(T.T, sB, axes=1)
        Ks = B.T @ (K @ B)
        Ks = 0.5 * (Ks + Ks.T)
        lam, Z = _la.eigh(Ks)
        return lam, B @ Z, CB @ Z, np.tensordot(Z.T, sB, axes=1)

    # -- the solve -------------------------------------------------------------------------------

    def solve(
        self,
        n_modes: int = 1,
        *,
        L_s: Sequence[float] | NDArray | None = None,
        tol: float | None = None,
        max_iter: int = 60,
        seed: int = 0,
    ) -> list[ModeResult]:
        """Lowest ``n_modes`` resonant modes.

        Parameters
        ----------
        n_modes : int, optional
            Number of modes.
        L_s : array_like, optional
            Sheet inductance of each material [H per square]; default the materials' values.
        tol : float, optional
            Eigen-residual tolerance (default 1e-7, or that of the previous solve).
        max_iter : int, optional
            Maximum outer iterations.
        seed : int, optional
            Seed of the random starting block.

        Returns
        -------
        list of ModeResult
            Sorted by frequency.

        Raises
        ------
        ConvergenceError
            If the eigen-residual does not reach ``tol`` within ``max_iter`` iterations.
        """
        if tol is not None:
            self.tol = float(tol)
        tol = self.tol
        L_s = self.L_s0 if L_s is None else np.asarray(L_s, dtype=float)
        kin = self._kinetic(L_s)
        self._deflation(kin)
        K = kin.K
        m = min(n_modes + 1, self.n)
        t0 = time.perf_counter()

        if self._basis is not None and self._basis[0].shape[1] >= m:
            # Rayleigh-Ritz in the subspace of earlier solves (C is independent of L_s)
            lam, X, CX, sX = self._rayleigh_ritz(K, *self._basis)
            lam, X, CX, sX = lam[:m], X[:, :m], CX[:, :m], sX[:m]
        else:
            rng = np.random.default_rng(seed)
            Q0 = kin.neutralise(rng.standard_normal((self.n, m)))
            Y = self._project(kin.solve(Q0))
            Y /= self._knorm(kin, Y)
            CY, sY = self._apply_C(Y, None, rtol=1e-4)
            lam, X, CX, sX = self._rayleigh_ritz(K, Y, CY, sY)
        res = np.inf
        it = 0
        while True:
            Ynew = kin.solve(kin.neutralise(CX))
            r = self._knorm(kin, X - Ynew * lam) / self._knorm(kin, X)
            res = float(np.max(r[:n_modes]))
            if res < tol:
                break
            if it >= max_iter:
                raise ConvergenceError(
                    f"mode solver did not converge in {max_iter} iterations "
                    f"(eigen-residual {res:.2e} > {tol:.1e})"
                )
            it += 1
            Y = self._project(Ynew)
            scale = self._knorm(kin, Y)
            Y /= scale
            # The CG stops on the potential residual; inverting P amplifies it at high
            # wavenumbers, so the charge error is larger by the grid's wavenumber range (~100).
            rtol = float(np.clip(1e-3 * res, 1e-12, 1e-4))
            # warm start: Y ≈ X/λ, so σ(Y) ≈ σ(X)/(λ·scale)
            sig0 = sX / (lam * scale)[:, None, None]
            CY, sY = self._apply_C(Y, sig0, rtol=rtol)
            lam, X, CX, sX = self._rayleigh_ritz(K, Y, CY, sY)
            lam, X, CX, sX = lam[:m], X[:, :m], CX[:, :m], sX[:m]
        # keep the final block as the basis for later re-solves: it is exact for a change of a
        # single material's L_s, and earlier blocks (computed with looser CG tolerances) would
        # only degrade the charges of the Ritz vectors
        self._basis = (X, CX, sX)
        self.last_solve_time = time.perf_counter() - t0
        return [
            self._result(kin, L_s, lam[i], X[:, i], CX[:, i], sX[i], float(r[i]), it, i)
            for i in range(n_modes)
        ]

    def _result(self, kin, L_s, lam, x, cx, sx, res, it, idx) -> ModeResult:
        s = 1.0 / np.max(np.abs(x))
        if x[np.argmax(np.abs(x))] < 0:
            s = -s
        phi, q, sigma = x * s, cx * s, sx * s
        c = float(phi @ q)
        A = self.cap.cell_area
        names = self.material_names
        e = kin.node_energy(phi)
        etot = e.sum()
        frac, crowd, nsq = {}, {}, {}
        Q_ref = 0.5 * float(np.sum(np.abs(q)))
        C_eff = Q_ref**2 / c
        L_eff = 1.0 / (lam * C_eff)
        for k, name in enumerate(names):
            sel = kin.material == k
            em_ = float(e[sel].sum())
            frac[name] = em_ / etot
            if sel.any() and em_ > 0:
                crowd[name] = float(sel.sum() * np.sum(e[sel] ** 2) / em_**2)
            else:
                crowd[name] = float("nan")
            nsq[name] = frac[name] * L_eff / L_s[k] if L_s[k] > 0 else float("nan")
        return ModeResult(
            f_r=float(np.sqrt(lam) / (2 * np.pi)),
            omega2=float(lam),
            phi=phi,
            q=q,
            sigma=sigma,
            c=c,
            q_feedline=float(sigma[self.regions.feedline].sum() * A),
            q_ground=float(sigma[self.regions.ground].sum() * A),
            material_names=names,
            L_s=np.array(L_s, dtype=float),
            kinetic_energy=frac,
            alpha=dict(frac),
            Q_ref=Q_ref,
            C_eff=C_eff,
            L_eff=L_eff,
            N_sq=nsq,
            crowding=crowd,
            residual=res,
            iterations=it,
            mode_index=idx,
            regions=self.regions,
            _solver=self,
            _kin=kin,
        )


@dataclass(frozen=True)
class Extrapolation:
    """Result of :func:`richardson`.

    Attributes
    ----------
    value : float
        Extrapolated value at h → 0.
    order : float
        Convergence order used (fitted or given).
    error : float
        Difference between the extrapolated value and the finest-grid value (a conservative
        error estimate for the finest grid).
    """

    value: float
    order: float
    error: float


def richardson(
    h: Sequence[float], values: Sequence[float], order: float | None = 1.0
) -> Extrapolation:
    """Richardson extrapolation of a quantity computed on grids of decreasing cell size.

    Parameters
    ----------
    h : sequence of float
        Cell sizes [m], at least two, distinct.
    values : sequence of float
        The quantity on each grid.
    order : float or None, optional
        Assumed convergence order p, with error ∝ h^p. The default 1 suits resonance frequencies
        and capacitances, whose error is set by the 1/√distance charge singularity at conductor
        edges. ``None`` fits p from three or more grids (the three finest are used).

    Returns
    -------
    Extrapolation
    """
    h = np.asarray(h, dtype=float)
    v = np.asarray(values, dtype=float)
    if h.size != v.size or h.size < 2:
        raise ValueError("need at least two (h, value) pairs")
    o = np.argsort(h)[::-1]                 # coarse to fine
    h, v = h[o], v[o]
    if order is None:
        if h.size < 3:
            raise ValueError("fitting the order needs at least three grids")
        h3, v3 = h[-3:], v[-3:]
        r1, r2 = h3[0] / h3[1], h3[1] / h3[2]
        d1, d2 = v3[1] - v3[0], v3[2] - v3[1]
        if d1 == 0 or d2 == 0 or d1 * d2 < 0 or abs(r1 - r2) > 1e-9 * r1:
            raise ValueError(
                "cannot fit an order: need equal refinement ratios and monotone values"
            )
        p = float(np.log(d1 / d2) / np.log(r1))
    else:
        p = float(order)
    r = h[-2] / h[-1]
    val = v[-1] + (v[-1] - v[-2]) / (r**p - 1.0)
    return Extrapolation(value=float(val), order=p, error=float(val - v[-1]))


def infer_sheet_inductance(
    result: ModeResult,
    f_measured: float,
    material: str | None = None,
    *,
    rtol: float = 1e-10,
    max_iter: int = 30,
) -> tuple[float, ModeResult]:
    """Sheet inductance of one material that reproduces a measured resonance frequency.

    Parameters
    ----------
    result : ModeResult
        A solved mode.
    f_measured : float
        Target resonance frequency [Hz].
    material : str, optional
        Material whose L_s to adjust; required when there is more than one.
    rtol : float, optional
        Relative tolerance on the frequency.
    max_iter : int, optional
        Maximum iterations.

    Returns
    -------
    L_s : float
        The sheet inductance [H per square].
    mode : ModeResult
        The mode at that sheet inductance.

    Notes
    -----
    Uses ``∂ln f/∂ln L_s,m = −α_m/2`` (Hellmann–Feynman): ``L ← L (f/f_meas)^{2/α_m}``, with each
    step a Rayleigh–Ritz re-solve (:meth:`ModeResult.with_sheet_inductance`). For a single
    material with all inductance kinetic, one step is exact.
    """
    names = result.material_names
    if material is None:
        if len(names) != 1:
            raise ValueError(f"several materials {names}: say which one to adjust")
        material = names[0]
    if material not in names:
        raise KeyError(f"no material named {material!r}")
    k = names.index(material)
    mode = result
    Ls = float(result.L_s[k])
    for _ in range(max_iter):
        a = mode.alpha[material]
        if a <= 0:
            raise ValueError(f"material {material!r} carries no kinetic energy; cannot tune f_r")
        Ls = Ls * (mode.f_r / f_measured) ** (2.0 / a)
        mode = mode.with_sheet_inductance({material: Ls})
        if abs(mode.f_r / f_measured - 1.0) < rtol:
            return Ls, mode
    warnings.warn("infer_sheet_inductance did not reach rtol", RuntimeWarning, stacklevel=2)
    return Ls, mode


def solve_layout(
    layout: Layout,
    material_map: MaterialMap,
    substrate: Substrate,
    h: float,
    *,
    window: tuple[float, float, float, float] | None = None,
    island_seed=None,
    island_layers=None,
    feedline_seed=None,
    feedline_layers=None,
    lattice: Lattice | None = None,
    n_modes: int = 1,
    allow_partial_island: bool = False,
    tol: float = 1e-7,
) -> list[ModeResult]:
    """Rasterise, classify and solve a layout in one call.

    Parameters
    ----------
    layout : Layout
        The layout.
    material_map : MaterialMap
        Materials of the layers.
    substrate : Substrate
        The dielectric.
    h : float
        Largest allowed cell size [m]; the grid uses the largest divisor of the layout lattice
        that does not exceed it.
    window : (xmin, ymin, xmax, ymax), optional
        Region to model [m]; default the layout's bounding box.
    island_seed, island_layers, feedline_seed, feedline_layers
        See :func:`~mkidtools.em.grid.classify`. Seeds default to the layout markers
        ``"island"`` and ``"feedline"`` when no island layers are given.
    lattice : Lattice, optional
        Default :func:`~mkidtools.em.grid.detect_lattice` of the layout.
    n_modes : int, optional
        Number of modes.
    allow_partial_island : bool, optional
        See :func:`~mkidtools.em.grid.classify`.
    tol : float, optional
        Eigen-residual tolerance.

    Returns
    -------
    list of ModeResult
    """
    lattice = detect_lattice(layout) if lattice is None else lattice
    box = layout.bbox() if window is None else window
    grid = lattice.max_spacing_grid(box, h)
    raster = rasterize(layout, grid, material_map)
    if island_seed is None and island_layers is None:
        island_seed = layout.markers.get("island")
    if feedline_seed is None and feedline_layers is None:
        feedline_seed = layout.markers.get("feedline")
    regions = classify(
        raster,
        island_seed=island_seed,
        island_layers=island_layers,
        feedline_seed=feedline_seed,
        feedline_layers=feedline_layers,
        allow_partial_island=allow_partial_island,
    )
    return ModeSolver(regions, substrate).solve(n_modes, tol=tol)
