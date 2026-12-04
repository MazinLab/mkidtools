"""Tests for mkidtools.em.response and mkidtools.em.diffusion."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import scipy.constants as const
import scipy.linalg as la

from mkidtools import em
from mkidtools.em import Grid, Layout, Material, MaterialMap, shapes
from mkidtools.em.diffusion import (
    PulseMap,
    _ShiftInvertLanczos,
    diffusion_laplacian,
    normal_state_diffusion,
)
from mkidtools.em.electrostatics import Substrate
from mkidtools.em.response import FilmResponse, ResponseMap, response_map
from mkidtools.em.shapes import rectangle
from mkidtools.models import mb_response

SUB = Substrate(11.45)
UM = 1e-6
DELTA = 1.764 * const.k * 0.4
FILM = FilmResponse(thickness=40e-9, N0=3.6e46, Delta0=DELTA, S1=0.7, S2=1.8)


@pytest.fixture(scope="module")
def lekid_mode():
    lay = shapes.lekid()
    mm = MaterialMap.uniform(Material(10e-12, name="Hf"), ["metal"])
    return em.solve_layout(lay, mm, SUB, 2 * UM, magnetics="first-order")[0]


# -- response maps ------------------------------------------------------------------------------


@pytest.mark.unit
def test_uniform_quasiparticles_give_the_standard_response(lekid_mode):
    rm = response_map(lekid_mode, {"Hf": FILM})
    assert rm.alpha == pytest.approx(lekid_mode.alpha["Hf"], rel=1e-12)
    assert np.all(rm.frequency <= 0) and np.all(rm.dissipation >= 0)
    assert rm.dissipation == pytest.approx(-2 * FILM.S1 / FILM.S2 * rm.frequency)
    n_qp = 1e20                                       # per m^3
    x = n_qp / (2 * FILM.N0 * FILM.Delta0)
    df, dq = rm.uniform(n_qp)
    assert df == pytest.approx(-0.5 * rm.alpha * FILM.S2 * x, rel=1e-12)
    assert dq == pytest.approx(rm.alpha * FILM.S1 * x, rel=1e-12)
    E = 1.0 * const.e
    f_map, _ = rm.per_photon(E)
    j, i = rm.regions.grid.cell_index(*lekid_mode.regions.raster.grid.bbox[:2])
    assert f_map[rm.responding].sum() == pytest.approx(
        rm.frequency[rm.responding].sum() * FILM.quasiparticles_per_photon(E), rel=1e-12
    )
    with pytest.raises(KeyError):
        response_map(lekid_mode, {"nope": FILM})


@pytest.mark.unit
def test_film_response_construction():
    f = FilmResponse.from_temperature(40e-9, 3.6e46, DELTA, 0.1, 5e9)
    S1, S2 = mb_response.boltzmann_response_coefficients(0.1, DELTA, 5e9)
    assert pytest.approx((S1, S2)) == (f.S1, f.S2)
    g = FilmResponse.from_temperature(40e-9, 3.6e46, DELTA, 0.1, 5e9, method="gao")
    assert pytest.approx(mb_response.gao_response_coefficients(0.1, DELTA, 5e9)) == (g.S1, g.S2)
    assert f.quasiparticles_per_photon(1.0 * const.e, 0.6) == pytest.approx(0.6 * const.e / DELTA)
    with pytest.raises(ValueError):
        FilmResponse.from_temperature(40e-9, 3.6e46, DELTA, 0.1, 5e9, method="x")
    with pytest.raises(ValueError):
        FilmResponse(0.0, 1e46, DELTA, 1.0, 1.0)


@pytest.mark.unit
def test_normal_state_diffusion():
    rho, N0 = 1e-6, 1e47
    assert normal_state_diffusion(rho, N0) == pytest.approx(1 / (2 * const.e**2 * N0 * rho))


# -- the Krylov exponential ---------------------------------------------------------------------


def _small_domain():
    mask = np.zeros((12, 30), bool)
    mask[2:10, 1:29] = True
    mask[5:7, 10:20] = False
    return mask, Grid(0.0, 0.0, 1e-6, 0.5e-6, 30, 12)


@pytest.mark.unit
def test_shift_invert_lanczos_matches_dense_exponential():
    mask, g = _small_domain()
    L, _ = diffusion_laplacian(mask, g)
    assert abs(L - L.T).max() == 0
    q = np.random.default_rng(0).standard_normal(L.shape[0])
    s = np.geomspace(1e-15, 1e-9, 7)
    kr = _ShiftInvertLanczos(L, q, gamma=np.sqrt(1e-15 * 1e-9), max_dim=200)
    kr.extend(60)
    Y = kr.V @ kr.coefficients(s)
    Ld = L.toarray()
    for k, si in enumerate(s):
        exact = la.expm(-si * Ld) @ q
        assert np.linalg.norm(Y[:, k] - exact) < 1e-8 * np.linalg.norm(exact)
    # conservation: the constant vector does not decay
    ones = np.ones(L.shape[0])
    kr1 = _ShiftInvertLanczos(L, ones, gamma=1e-12, max_dim=50)
    kr1.extend(10)
    assert kr1.V @ kr1.coefficients([1e-9])[:, 0] == pytest.approx(ones)


def _strip_response(nx=200, h=1 * UM, q_fn=None):
    """A ResponseMap on a one-cell-wide strip, with a chosen responsivity."""
    lay = Layout({"m": [rectangle(0, 0, nx * h, h)]})
    g = Grid.covering((-h, -h, (nx + 1) * h, 2 * h), h)
    r = em.rasterize(lay, g, MaterialMap.uniform(Material(1e-12, name="F"), ["m"]))
    reg = em.classify(r, island_seed=(nx * h / 2, h / 2))
    x = g.x_centers[None, :] * np.ones(g.shape)
    q = np.where(reg.island, q_fn(x), 0.0)
    mat = np.where(reg.conductors, r.material, -1)
    return ResponseMap(regions=reg, weight=np.abs(q), frequency=q, dissipation=-2 * 0.7 / 1.8 * q,
                       responding=reg.island.copy(), films={"F": FILM}, alpha=1.0, _material=mat)


@pytest.mark.unit
def test_diffusion_on_a_strip_matches_the_neumann_series():
    """Probability that a walker started at x0 is in the left half of [0, ℓ] (no-flux ends):
    1/2 + Σ (2/nπ) sin(nπ/2) cos(nπ x0/ℓ) e^{−D (nπ/ℓ)² t}."""
    nx, h, D = 200, 1 * UM, 1e-3
    length = nx * h
    rm = _strip_response(nx, h, lambda x: (x < length / 2).astype(float))
    pm = PulseMap(rm, D=D, t_range=(1e-9, 1e-4), rtol=1e-9)
    t = np.geomspace(1e-8, 1e-4, 9)
    for x0 in (30.5 * h, 95.5 * h, 150.5 * h):
        R = pm.pulse(x0, h / 2, t)
        n = np.arange(1, 4000)
        series = 0.5 + np.sum(
            (2 / (n * np.pi))[:, None] * np.sin(n * np.pi / 2)[:, None]
            * np.cos(n * np.pi * x0 / length)[:, None]
            * np.exp(-D * (n * np.pi / length)[:, None] ** 2 * t[None, :]),
            axis=0,
        )
        assert pytest.approx(series, abs=2e-3) == R


@pytest.mark.unit
def test_adjoint_pulse_equals_forward_diffusion_and_tau_and_photon_scaling(lekid_mode):
    rm = response_map(lekid_mode, {"Hf": FILM})
    pm = PulseMap(rm, D=5e-4, tau=20e-6, rtol=1e-8)
    assert pm._mask.sum() == rm.regions.island.sum()        # the island only, by default
    t = np.array([0.0, 1e-7, 1e-6, 1e-5])
    g = rm.regions.grid
    j, i = np.unravel_index(np.argmin(np.where(rm.regions.island, rm.frequency, 0.0)), g.shape)
    x, y = g.x_centers[i], g.y_centers[j]                   # the most responsive island cell
    assert rm.regions.island[j, i]
    R = pm.pulse(x, y, t)
    assert R[0] == pytest.approx(rm.frequency[j, i], rel=1e-6)
    # forward: diffuse one quasiparticle from (j, i) and project on the responsivity
    L, idx = diffusion_laplacian(pm._mask, rm.regions.grid)
    q = rm.frequency[pm._mask]
    e0 = np.zeros(L.shape[0])
    e0[idx[j, i]] = 1.0
    Ld = L.toarray()
    for k, tk in enumerate(t):
        fwd = q @ (la.expm(-pm.D * tk * Ld) @ e0) * np.exp(-tk / pm.tau)
        assert R[k] == pytest.approx(fwd, rel=1e-6, abs=1e-12 * abs(R[0]))
    pm_inf = PulseMap(rm, D=5e-4)
    assert pm.pulse(x, y, t) == pytest.approx(pm_inf.pulse(x, y, t) * np.exp(-t / 20e-6), rel=1e-6)
    E = 1.0 * const.e
    n_qp = FILM.quasiparticles_per_photon(E)
    assert pm.pulse(x, y, t, photon_energy=E) == pytest.approx(R * n_qp)
    assert pm.pulse(x, y, t, quantity="dissipation") == pytest.approx(-2 * FILM.S1 / FILM.S2 * R)
    assert np.all(pm.pulse(-30 * UM, -30 * UM, t) == 0)      # in the ground: outside the domain
    with pytest.raises(ValueError):
        pm.pulse(x, y, t, quantity="phase")


@pytest.mark.unit
def test_long_times_spread_over_the_island_and_amplitudes(lekid_mode):
    rm = response_map(lekid_mode, {"Hf": FILM})
    pm = PulseMap(rm, D=5e-4, t_range=(1e-8, 1e-2))
    late = pm.snapshot(5e-3)
    isl = rm.regions.island
    assert np.nanstd(late[isl]) < 1e-3 * abs(np.nanmean(late[isl]))
    assert np.nanmean(late[isl]) == pytest.approx(rm.frequency[isl].mean(), rel=1e-4)
    t = np.geomspace(1e-8, 1e-4, 200)
    amp = pm.filtered_amplitude(t)
    assert np.nanmean(amp[isl]) == pytest.approx(1.0, rel=0.05)
    # photons absorbed in the meander give larger pulses than in the capacitor fingers
    y = rm.regions.grid.y_centers[:, None] * np.ones(rm.regions.grid.shape)
    meander = isl & (y < 56 * UM)
    capacitor = isl & (y > 60 * UM)
    assert np.nanmean(amp[meander]) > 2 * np.nanmean(amp[capacitor])
    # the generic linear filter: a pulse integral equals the sum of the pulses on the grid
    j, i = np.argwhere(isl)[0]
    xg, yg = rm.regions.grid.x_centers[i], rm.regions.grid.y_centers[j]
    tt = np.linspace(0, 1e-5, 50)
    assert pm.apply_filter(tt, np.ones_like(tt))[j, i] == pytest.approx(pm.pulse(xg, yg, tt).sum())
    with pytest.raises(ValueError):
        pm.apply_filter(tt, np.ones(3))
    dens, edges = pm.amplitude_histogram(t, bins=40)
    assert np.sum(dens * np.diff(edges)) == pytest.approx(1.0)
    everything = PulseMap(rm, D=5e-4, domain="all")
    assert everything._mask.sum() > pm._mask.sum()
    with pytest.raises(ValueError):
        PulseMap(rm, D=5e-4, domain="ground")
    with pytest.raises(ValueError):
        PulseMap(rm, D=-1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError):
            pm.mean_pulse(t, region=np.zeros_like(isl))
