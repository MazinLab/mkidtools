"""Local response of a resonator mode to quasiparticles: where in the layout a photon counts.

Quasiparticles change a film's sheet impedance locally. To first order, the mode's frequency and
loss change by the inductive energy each cell carries:

    δf/f = −½ Σ_r (δL_s/L_s)(r) w(r),     δ(1/Q) = Σ_r (δR_s/ωL_s)(r) w(r),

with ``w(r) = e_kin(r)/U`` the cell's kinetic energy over the mode's total inductive energy
(``Σ_r w = α`` of the responding films). For a thin film in the local limit (Gao et al. 2008),
``δL_s/L_s = S₂ x_qp`` and ``δR_s/ωL_s = S₁ x_qp``, with ``x_qp = n_qp/(2N₀Δ₀)``. One quasiparticle
in a cell of area A and film thickness t has ``n_qp = 1/(At)``, so

    d(δf/f)/dN = −S₂ w/(4N₀Δ₀At),     d(δ(1/Q))/dN = S₁ w/(2N₀Δ₀At).

Spread uniformly over a film of volume V this gives back ``δf/f = −(α/2)S₂ x_qp``. The map shows
how much a photon absorbed at each point would shift the resonance before the quasiparticles
diffuse: the basis of :mod:`mkidtools.em.diffusion` and of analysing devices illuminated without a
microlens.

References
----------
- J. Gao et al., J. Low Temp. Phys. 151, 557 (2008).
- J. Zmuidzinas, Annu. Rev. Condens. Matter Phys. 3, 169 (2012).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from mkidtools.em.grid import Regions

__all__ = ["FilmResponse", "ResponseMap", "response_map"]


@dataclass(frozen=True)
class FilmResponse:
    """Quasiparticle response of one film at the operating point.

    Parameters
    ----------
    thickness : float
        Film thickness [m].
    N0 : float
        Single-spin density of states at the Fermi level [J⁻¹ m⁻³].
    Delta0 : float
        Superconducting gap [J].
    S1, S2 : float
        Dissipation and frequency response coefficients (``δ(1/Q) = αS₁x_qp``,
        ``δf/f = −(α/2)S₂x_qp``); see :mod:`mkidtools.models.mb_response`.
    """

    thickness: float
    N0: float
    Delta0: float
    S1: float
    S2: float

    def __post_init__(self) -> None:
        for name in ("thickness", "N0", "Delta0", "S1", "S2"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive")

    @classmethod
    def from_temperature(
        cls,
        thickness: float,
        N0: float,
        Delta0: float,
        T: float,
        f: float,
        *,
        method: str = "boltzmann",
    ) -> FilmResponse:
        """Response coefficients for thermal-shaped quasiparticles at temperature ``T`` [K].

        Parameters
        ----------
        thickness, N0, Delta0 : float
            As for the class [m, J⁻¹ m⁻³, J].
        T : float
            Bath (or effective quasiparticle) temperature [K].
        f : float
            Resonance frequency [Hz].
        method : {"boltzmann", "gao"}
            :func:`~mkidtools.models.mb_response.boltzmann_response_coefficients` (exact
            Mattis–Bardeen integrals; use it for low-gap films where ħω/Δ is not small) or
            :func:`~mkidtools.models.mb_response.gao_response_coefficients`.
        """
        from mkidtools.models import mb_response

        if method == "boltzmann":
            S1, S2 = mb_response.boltzmann_response_coefficients(T, Delta0, f)
        elif method == "gao":
            S1, S2 = mb_response.gao_response_coefficients(T, Delta0, f)
        else:
            raise ValueError("method must be 'boltzmann' or 'gao'")
        return cls(thickness=thickness, N0=N0, Delta0=Delta0, S1=float(S1), S2=float(S2))

    def quasiparticles_per_photon(self, energy: float, efficiency: float = 0.57) -> float:
        """Quasiparticles made by absorbing ``energy`` [J]: ``η E/Δ₀`` (η ≈ 0.57 in thin films)."""
        return efficiency * energy / self.Delta0


@dataclass
class ResponseMap:
    """Per-cell response of a mode to quasiparticles, from :func:`response_map`.

    Attributes
    ----------
    regions : Regions
        The geometry.
    weight : ndarray, shape (ny, nx)
        Share of the mode's inductive energy in each cell's kinetic inductance, ``e_kin/U``
        (dimensionless; zero outside the responding films).
    frequency : ndarray, shape (ny, nx)
        ``d(δf/f)/dN``: fractional frequency shift per quasiparticle placed in the cell (negative).
    dissipation : ndarray, shape (ny, nx)
        ``d(δ(1/Q))/dN``: change of the inverse internal quality factor per quasiparticle.
    responding : ndarray of bool
        Cells of the responding films.
    films : dict of str to FilmResponse
        The responding films.
    alpha : float
        Kinetic-inductance fraction of the responding films, ``Σ weight``.
    """

    regions: Regions
    weight: NDArray[np.float64]
    frequency: NDArray[np.float64]
    dissipation: NDArray[np.float64]
    responding: NDArray[np.bool_]
    films: dict[str, FilmResponse]
    alpha: float
    _material: NDArray[np.int64] = field(repr=False)

    def uniform(self, n_qp: float) -> tuple[float, float]:
        """``(δf/f, δ(1/Q))`` for ``n_qp`` quasiparticles per unit volume [m⁻³] everywhere in the
        responding films (e.g. thermal quasiparticles)."""
        A = self.regions.grid.cell_area
        t = self._thickness_map()
        N = n_qp * A * t
        return float(np.sum(self.frequency * N)), float(np.sum(self.dissipation * N))

    def _thickness_map(self) -> NDArray[np.float64]:
        names = self.regions.raster.material_names
        th = np.zeros(self.weight.shape)
        for name, film in self.films.items():
            th[self._material == names.index(name)] = film.thickness
        return th

    def per_photon(self, energy: float, efficiency: float = 0.57) -> tuple[NDArray, NDArray]:
        """Instantaneous ``(δf/f, δ(1/Q))`` maps for a photon of ``energy`` [J] absorbed in each
        cell, before the quasiparticles move (``N = ηE/Δ₀`` of the film there)."""
        names = self.regions.raster.material_names
        n = np.zeros(self.weight.shape)
        for name, film in self.films.items():
            n_qp = film.quasiparticles_per_photon(energy, efficiency)
            n[self._material == names.index(name)] = n_qp
        return self.frequency * n, self.dissipation * n


def response_map(mode, films: Mapping[str, FilmResponse]) -> ResponseMap:
    """Response of a solved mode to quasiparticles in each cell.

    Parameters
    ----------
    mode : ModeResult
        From :class:`~mkidtools.em.mode.ModeSolver` or :func:`~mkidtools.em.mode.solve_layout`.
        With ``magnetics``, the weights use the full inductive energy (geometric inductance and
        ground included); without, all inductance is kinetic and only the island counts.
    films : mapping of material name to FilmResponse
        The films whose quasiparticles shift the resonance (for a hybrid resonator, only the
        low-gap film). Materials not listed do not respond.

    Returns
    -------
    ResponseMap
    """
    regions = mode.regions
    names = regions.raster.material_names
    for name in films:
        if name not in names:
            raise KeyError(f"no material named {name!r}; materials are {names}")
    e = np.asarray(mode._cell_energy, dtype=float)
    total_kin = e.sum()
    scale = sum(mode.alpha.values()) / total_kin          # e/U = (e/Σe)·Σα
    weight_all = e * scale
    mat = np.where(regions.conductors, regions.raster.material, -1)
    A = regions.grid.cell_area
    weight = np.zeros_like(weight_all)
    freq = np.zeros_like(weight_all)
    diss = np.zeros_like(weight_all)
    responding = np.zeros(weight_all.shape, dtype=bool)
    for name, film in films.items():
        sel = mat == names.index(name)
        responding |= sel
        weight[sel] = weight_all[sel]
        per = 1.0 / (2.0 * film.N0 * film.Delta0 * A * film.thickness)     # x_qp of one qp
        freq[sel] = -0.5 * film.S2 * weight_all[sel] * per
        diss[sel] = film.S1 * weight_all[sel] * per
    return ResponseMap(
        regions=regions,
        weight=weight,
        frequency=freq,
        dissipation=diss,
        responding=responding,
        films=dict(films),
        alpha=float(weight.sum()),
        _material=mat,
    )
