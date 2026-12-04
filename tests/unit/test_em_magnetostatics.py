"""Tests for mkidtools.em.magnetostatics: energy-minimising currents on all metal."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import scipy.constants as const

from mkidtools import em
from mkidtools.em import Grid, Layout, Material, MaterialMap, shapes
from mkidtools.em._kernels import cell_inverse_distance
from mkidtools.em.electrostatics import Substrate
from mkidtools.em.magnetostatics import InductanceSolver
from mkidtools.em.shapes import rectangle

SUB = Substrate(11.45)
MU0 = const.mu_0
UM = 1e-6


def _lekid_regions(h=2 * UM):
    lay = shapes.lekid(inductor_layer="ind", overlap=2 * UM)
    mm = MaterialMap(
        [("HfTa", "ind"), ("NbN", "metal")], {"HfTa": Material(18e-12), "NbN": Material(1.5e-12)}
    )
    g = em.detect_lattice(lay).max_spacing_grid(lay.bbox(), h)
    r = em.rasterize(lay, g, mm)
    return em.classify(r, island_seed=lay.markers["island"], feedline_seed=lay.markers["feedline"])


def _divergence(Ix, Iy):
    return Ix[:, 1:] - Ix[:, :-1] + Iy[1:, :] - Iy[:-1, :]


@pytest.mark.unit
def test_currents_carry_the_charges_and_curl_part_is_divergence_free():
    reg = _lekid_regions()
    ind = InductanceSolver(reg, SUB)
    rng = np.random.default_rng(0)
    q = rng.standard_normal(reg.grid.shape) * reg.conductors
    # make every conductor neutral, as the solver does
    labels, n = em.connected_components(reg.conductors)
    for c in range(1, n + 1):
        sel = labels == c
        q[sel] -= q[sel].mean()
    cur = ind.currents(q, rtol=1e-10)
    div = _divergence(cur.Ix, cur.Iy)
    assert np.abs(div - q)[reg.conductors].max() < 1e-9 * np.abs(q).max()
    assert np.abs(div[~reg.conductors]).max() == 0
    g = rng.standard_normal(ind.n_classes)
    Ix, Iy = ind._faces_from_vec(ind.Ct @ g)
    assert np.abs(_divergence(Ix, Iy)).max() < 1e-12 * np.abs(g).max()
    assert cur.kinetic.sum() > 0 and cur.magnetic > 0


@pytest.mark.unit
def test_partial_inductance_is_symmetric_positive_definite_and_matches_direct_sum():
    lay = Layout({"m": [rectangle(0, 0, 6 * UM, 4 * UM)]})
    g = Grid.covering(lay.bbox(), 1 * UM, 0.5 * UM)
    r = em.rasterize(lay, g, MaterialMap.uniform(Material(1e-12), ["m"]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")          # the plate fills the window
        reg = em.classify(r, island_seed=(3 * UM, 2 * UM))
    ind = InductanceSolver(reg, SUB)
    rng = np.random.default_rng(1)
    a, b = rng.standard_normal(ind.fx_mm.shape), rng.standard_normal(ind.fx_mm.shape)
    Ma, Mb = ind._Mx(a), ind._Mx(b)
    assert np.vdot(a, Mb) == pytest.approx(np.vdot(b, Ma), rel=1e-12)
    assert np.vdot(a, Ma) > 0
    # direct sum for the x-faces: (μ0/4π)(hx/hy)∫cell 1/r
    ny, nx1 = a.shape
    jj, ii = np.meshgrid(np.arange(ny), np.arange(nx1), indexing="ij")
    k = 7
    j0, i0 = 2, 3
    kern = (MU0 / (4 * np.pi)) * (g.hx / g.hy) * cell_inverse_distance(
        (ii - i0) * g.hx, (jj - j0) * g.hy, g.hx, g.hy
    )
    assert Ma[j0, i0] == pytest.approx(float(np.sum(kern * a)), rel=1e-10)
    del k


@pytest.mark.unit
def test_long_strip_geometric_inductance_matches_rosa_formula():
    """A uniform current along a zero-thickness strip, l ≫ w: L = (μ0 l/2π)(ln(2l/w) + 1/2)."""
    length, w, h = 400 * UM, 4 * UM, 0.5 * UM
    lay = Layout({"m": [rectangle(0, 0, length, w)]})
    g = Grid.covering((-h, -h, length + h, w + h), h)
    r = em.rasterize(lay, g, MaterialMap.uniform(Material(1e-6), ["m"]))   # kinetic: uniform I
    reg = em.classify(r, island_seed=(length / 2, w / 2))
    ind = InductanceSolver(reg, SUB, darwin=False)
    q = np.zeros(g.shape)
    cols = np.flatnonzero(reg.island.any(axis=0))
    first, last = reg.island[:, cols[0]].astype(float), reg.island[:, cols[-1]].astype(float)
    q[:, cols[0]] = first / first.sum()                  # +1 C at one end, -1 C at the other
    q[:, cols[-1]] = -last / last.sum()
    cur = ind.currents(q, rtol=1e-10)
    l_eff = length - h                       # the current ramps up over half a cell at each end
    expected = MU0 * l_eff / (2 * np.pi) * (np.log(2 * l_eff / w) + 0.5)
    assert cur.magnetic == pytest.approx(expected, rel=0.01)


@pytest.mark.unit
def test_darwin_energy_of_a_charge_dipole():
    """Two charges ±q at distance d: E_L = (μ0/4π)·2q²(d − D₀) with D₀ the cell self-distance,
    and the correction is (γ − 1)E_L."""
    h = 1 * UM
    lay = Layout({"m": [rectangle(0, 0, h, h), rectangle(60 * UM, 0, 61 * UM, h)]})
    g = Grid.covering((-h, -h, 62 * UM, 2 * h), h)
    r = em.rasterize(lay, g, MaterialMap.uniform(Material(1e-12), ["m"]))
    m = r.metal
    reg = em.grid.Regions(raster=r, island=m, feedline=np.zeros_like(m), ground=np.zeros_like(m),
                          labels=m.astype(np.int32), snapped_cells=0, snapped_area=0.0)
    ind = InductanceSolver(reg, SUB)
    q = np.zeros(g.shape)
    jj, ii = np.nonzero(m)
    q[jj[0], ii[0]], q[jj[1], ii[1]] = 1.0, -1.0
    d = 60 * UM
    D0 = 0.5214054331647207 * h
    gamma = (1 + SUB.eps_r**2) / (1 + SUB.eps_r) ** 2
    expected = (gamma - 1) * (MU0 / (4 * np.pi)) * 2 * (d - D0)
    assert ind.darwin_energy(q) == pytest.approx(expected, rel=1e-4)
    assert InductanceSolver(reg, SUB, darwin=False).darwin_energy(q) == 0.0


@pytest.mark.unit
def test_kinetic_energy_splits_between_materials_in_series():
    lay = Layout(
        {"a": [rectangle(0, 0, 20 * UM, 2 * UM)], "b": [rectangle(20 * UM, 0, 60 * UM, 2 * UM)]}
    )
    g = Grid.covering((-1 * UM, -1 * UM, 61 * UM, 3 * UM), 1 * UM)
    mm = MaterialMap([("A", "a"), ("B", "b")], {"A": Material(3e-6), "B": Material(1e-6)})
    reg = em.classify(em.rasterize(lay, g, mm), island_seed=(10 * UM, 1 * UM))
    ind = InductanceSolver(reg, SUB)
    q = np.zeros(g.shape)
    cols = np.flatnonzero(reg.island.any(axis=0))
    q[:, cols[0]] = reg.island[:, cols[0]].astype(float) / 2
    q[:, cols[-1]] = -reg.island[:, cols[-1]].astype(float) / 2
    cur = ind.currents(q)
    ka, kb = cur.kinetic
    # current ramps over the end half cells; the interface face splits in half
    la, lb = 20 - 0.5, 40 - 0.5
    assert ka / kb == pytest.approx(3 * la / (1 * lb), rel=1e-3)
    assert ind.kinetic_energy_map(cur.Ix, cur.Iy).sum() == pytest.approx(cur.kinetic.sum())


@pytest.mark.unit
def test_zero_sheet_inductance_and_errors():
    reg = _lekid_regions()
    ind = InductanceSolver(reg, SUB, L_s=[18e-12, 0.0])       # perfectly screening NbN
    q = np.zeros(reg.grid.shape)
    q[reg.island] = np.linspace(-1, 1, reg.island.sum())
    cur = ind.currents(q)
    assert cur.kinetic[1] == 0.0 and cur.magnetic > 0
    with pytest.raises(ValueError):
        ind.set_sheet_inductance([1e-12])
    with pytest.raises(ValueError):
        ind.set_sheet_inductance([1e-12, -1e-12])


@pytest.mark.unit
def test_window_exchange_allows_net_charge():
    lay = shapes.cpw_line(60 * UM, 10 * UM, 6 * UM, 10 * UM)
    g = em.detect_lattice(lay).max_spacing_grid(lay.bbox(), 2 * UM)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reg = em.classify(em.rasterize(lay, g, MaterialMap.uniform(Material(5e-12), ["metal"])),
                          island_seed=(0.0, 0.0))
    ind = InductanceSolver(reg, SUB, window_exchange=True)
    q = reg.island.astype(float)                               # net charge on the centre strip
    cur = ind.currents(q)
    div = _divergence(cur.Ix, cur.Iy)
    assert np.abs(div - q)[reg.conductors].max() < 1e-9


def _hole_setup(closed):
    lay = shapes.lekid(closed_cutout=closed)
    mm = MaterialMap.uniform(Material(10e-12, name="Hf"), ["metal"])
    from mkidtools.em.mode import ModeSolver

    g = em.detect_lattice(lay).max_spacing_grid(lay.bbox(), 2 * UM)
    reg = em.classify(
        em.rasterize(lay, g, mm), island_seed=lay.markers["island"],
        feedline_seed=lay.markers["feedline"],
    )
    mode = ModeSolver(reg, SUB, magnetics="first-order").solve(1)[0]
    ind = mode._solver._ind
    cur = ind.currents(mode.sigma * g.cell_area, rtol=1e-10)
    # a node in the cutout, between the resonator and the ground (cutout corner at the origin)
    j = int(round((5 * UM - g.y0) / g.hy))
    i = int(round((5 * UM - g.x0) / g.hx))
    return reg, mode, ind, cur, int(ind.node_class[j, i])


@pytest.mark.unit
def test_ground_ring_carries_a_zero_fluxoid_circulating_current():
    """In a closed cutout the cutout is a hole: its stream-function value is free, it carries a net
    circulating current, and stationarity makes the fluxoid around the ring vanish. With the
    cutout open into the feedline slot there is no such unknown."""
    _, _, _, _, h_open = _hole_setup(False)
    assert h_open == -1                     # part of the exterior: no circulation possible
    reg, mode, ind, cur, h = _hole_setup(True)
    assert h >= 0
    ring = ind.last_g[h]                    # net current around the cutout, unit-ω units
    assert abs(ring) > 0.01 * mode.Q_ref
    # discrete fluxoid around the hole: Σ (L_k I + M I) along the ring = C_hᵀ e = 0
    e = ind._vec_from_faces(cur.emf_x, cur.emf_y)
    col = ind.Ct[:, h].toarray().ravel()
    assert abs(col @ e) < 1e-6 * np.sum(np.abs(col * e))
    # the two side strips of the ring carry equal and opposite current
    g = reg.grid
    rows = np.flatnonzero(reg.island.any(axis=1))
    jmid = int(rows.mean())
    cols = np.flatnonzero(reg.island.any(axis=0))
    left = (np.arange(g.nx) < cols[0]) & reg.ground[jmid]
    right = (np.arange(g.nx) > cols[-1]) & reg.ground[jmid]
    i_left, i_right = cur.Iy[jmid, left].sum(), cur.Iy[jmid, right].sum()
    assert i_left * i_right < 0
    assert abs(i_left + i_right) < 0.1 * abs(i_left)
