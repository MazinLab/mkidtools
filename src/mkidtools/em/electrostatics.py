"""Capacitance of the island by the method of moments on a uniform grid.

The conductors are zero-thickness sheets on the surface of a semi-infinite substrate. Each cell
carries a uniform surface charge density σ, and the potential at the centre of cell i is
``φ_i = Σ_j P_ij σ_j`` with ``P_ij = ∫_cell j dA′ / (4πε₀ε_eff |r_i − r′|)`` and
``ε_eff = (1 + ε_r)/2`` (exact for this geometry). The kernel is translation-invariant, so ``P``
is applied by FFT convolution, and ``Pσ = V`` is solved by conjugate gradients with the inverse
continuum symbol as preconditioner.

Ground and feedline cells are held at zero potential; the island cells at a prescribed pattern φ.
The island charges ``q = σ·A`` for a given φ define the island's Maxwell capacitance matrix
``C`` implicitly (the Schur complement of ``P⁻¹``), without ever forming it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from mkidtools.em._kernels import potential_kernel_spectrum, potential_precond_spectrum
from mkidtools.em._ops import Convolution2D, PCGResult, fft_workers, pcg
from mkidtools.em.grid import Regions

__all__ = ["CapacitanceSolver", "ChargeSolution", "Substrate"]


@dataclass(frozen=True)
class Substrate:
    """The dielectric below the films.

    Parameters
    ----------
    eps_r : float
        Relative permittivity of a semi-infinite isotropic substrate. For a uniaxial substrate
        such as c-axis-normal sapphire use ``√(ε_inplane ε_normal)``
        (:func:`mkidtools.models.cpw.uniaxial_substrate`).

    Notes
    -----
    Zero-thickness conductors on the surface of a semi-infinite substrate see exactly the
    electrostatics of a homogeneous medium with ``ε_eff = (1 + ε_r)/2``. Finite substrate
    thickness and the sample box are not modelled yet.
    """

    eps_r: float

    def __post_init__(self) -> None:
        if not self.eps_r >= 1.0:
            raise ValueError(f"eps_r must be at least 1, got {self.eps_r}")

    @property
    def eps_eff(self) -> float:
        """Effective permittivity ``(1 + ε_r)/2`` of conductors on the substrate surface."""
        return 0.5 * (1.0 + self.eps_r)


@dataclass
class ChargeSolution:
    """Surface charge for a prescribed island potential (from :meth:`CapacitanceSolver.solve`).

    Attributes
    ----------
    sigma : ndarray, shape (ny, nx)
        Surface charge density on all conductor cells [C/m²] (zero elsewhere).
    residual : ndarray, shape (ny, nx)
        CG residual ``V − Pσ`` on the conductor cells [V].
    iterations : int
        CG iterations.
    energy : float
        Second-order estimate of ``Σ V·q = φᵀCφ`` [F·V²]: ``A(Vᵀσ + σᵀr)``.
    """

    sigma: NDArray[np.float64]
    residual: NDArray[np.float64]
    iterations: int
    energy: float


class CapacitanceSolver:
    """Method-of-moments electrostatics of the conductors of a :class:`~mkidtools.em.grid.Regions`.

    Parameters
    ----------
    regions : Regions
        Island, feedline and ground cells on a uniform grid.
    substrate : Substrate
        The dielectric.
    workers : int, optional
        FFT threads.
    """

    def __init__(self, regions: Regions, substrate: Substrate, *, workers: int | None = None):
        g = regions.grid
        self.regions = regions
        self.substrate = substrate
        self.mask = regions.conductors
        self.island = regions.island
        self.cell_area = g.cell_area
        w = fft_workers() if workers is None else int(workers)
        padded = Convolution2D.padded_shape_for(g.shape)
        eps = substrate.eps_eff
        self._P = Convolution2D.from_spectrum(
            potential_kernel_spectrum(padded, g.hx, g.hy, eps, w), g.shape, workers=w
        )
        self._M = Convolution2D.from_spectrum(
            potential_precond_spectrum(padded, g.hx, g.hy, eps), g.shape, workers=w
        )
        self.n_matvec = 0

    def potential(self, sigma: NDArray) -> NDArray:
        """Potential ``Pσ`` on the conductor cells [V] (zero elsewhere)."""
        self.n_matvec += 1
        return self._P(sigma) * self.mask

    def _precond(self, r: NDArray) -> NDArray:
        return self._M(r) * self.mask

    def solve(
        self,
        V: NDArray,
        *,
        x0: NDArray | None = None,
        rtol: float = 1e-9,
        maxiter: int = 2000,
    ) -> ChargeSolution:
        """Surface charge for a given potential on every conductor cell.

        Parameters
        ----------
        V : ndarray, shape (ny, nx)
            Potential [V]; used on conductor cells only.
        x0 : ndarray, optional
            Warm start for σ [C/m²].
        rtol : float, optional
            Relative CG tolerance on the potential residual.
        maxiter : int, optional
            Maximum CG iterations.

        Returns
        -------
        ChargeSolution

        Raises
        ------
        ConvergenceError
            If CG does not converge.
        """
        V = np.asarray(V, dtype=float) * self.mask
        res: PCGResult = pcg(
            self.potential, V, x0=x0, precond=self._precond, rtol=rtol, maxiter=maxiter
        )
        energy = self.cell_area * (float(np.vdot(V, res.x)) + float(np.vdot(res.x, res.residual)))
        return ChargeSolution(res.x, res.residual, res.iterations, energy)
