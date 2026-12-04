"""Tests for mkidtools.em._kernels and mkidtools.em.electrostatics."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import scipy.constants as const

from mkidtools import em
from mkidtools.em import Grid, Layout, Material, MaterialMap, shapes
from mkidtools.em._kernels import cell_inverse_distance
from mkidtools.em.electrostatics import CapacitanceSolver, Substrate
from mkidtools.em.grid import Regions
from mkidtools.em.mode import richardson
from mkidtools.em.shapes import rectangle
from mkidtools.models import cpw

mp = pytest.importorskip("mpmath")


@pytest.mark.unit
@pytest.mark.parametrize(
    "X,Y,hx,hy",
    [
        (0, 0, 1.0, 1.0), (0.7, 0.2, 1.0, 0.5), (5, -3, 0.3, 1.0), (63, 1, 1.0, 1.0),
        (65, 0, 1.0, 1.0), (100, 70, 0.3, 1.0), (3000, 1000, 1.0, 1.0),
    ],
)
def test_cell_kernel_matches_quadrature(X, Y, hx, hy):
    mp.mp.dps = 30
    X, Y, hx, hy = (mp.mpf(v) for v in (X, Y, hx, hy))
    exact = mp.quad(
        lambda y: mp.quad(lambda x: 1 / mp.sqrt((X - x) ** 2 + (Y - y) ** 2), [-hx / 2, 0, hx / 2]),
        [-hy / 2, 0, hy / 2],
    )
    val = cell_inverse_distance(np.array(float(X)), np.array(float(Y)), float(hx), float(hy))
    assert float(val) == pytest.approx(float(exact), rel=1e-9)


def _regions_for(mask, raster, island=None, ground=None):
    island = mask if island is None else island
    ground = np.zeros_like(mask) if ground is None else ground
    return Regions(raster=raster, island=island, feedline=np.zeros_like(mask), ground=ground,
                   labels=mask.astype(np.int32), snapped_cells=0, snapped_area=0.0)


@pytest.mark.unit
def test_disk_capacitance():
    """An isolated disk of radius a has C = 8ε₀ε a."""
    a = 20e-6
    th = np.linspace(0, 2 * np.pi, 2000, endpoint=False)
    lay = Layout({"m": [np.c_[a * np.cos(th), a * np.sin(th)]]})
    h = 0.25e-6
    g = Grid.covering((-a - 2 * h, -a - 2 * h, a + 2 * h, a + 2 * h), h)
    r = em.rasterize(lay, g, MaterialMap.uniform(Material(1e-12), ["m"]))
    mask = r.coverage["m"] >= 0.5
    cs = CapacitanceSolver(_regions_for(mask, r), Substrate(3.0))
    sol = cs.solve(mask.astype(float), rtol=1e-10)
    C = sol.sigma.sum() * g.cell_area
    assert pytest.approx(8 * const.epsilon_0 * 2.0 * a, rel=3e-3) == C


@pytest.mark.unit
def test_long_cpw_capacitance_per_length_converges_to_conformal_map():
    """With wide ground planes (100 µm here) little flux escapes past them, and the 3-D
    method of moments converges, at first order in h, to the 2-D conformal-map C′."""
    w, s, gw, eps = 10e-6, 6e-6, 100e-6, 11.45
    exact = cpw.cpw_capacitance_per_length(w, s, eps, ground_width=gw)
    lay = shapes.cpw_line(1600e-6, w, s, gw)
    vals, hs = [], []
    for h in (2e-6, 1e-6):
        g = em.detect_lattice(lay).max_spacing_grid(lay.bbox(), h)
        r = em.rasterize(lay, g, MaterialMap.uniform(Material(1e-12), ["metal"]))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")            # the line runs through the window edges
            reg = em.classify(r, island_seed=(0.0, 0.0))
        sol = CapacitanceSolver(reg, Substrate(eps)).solve(reg.island.astype(float), rtol=1e-10)
        mid = np.abs(g.x_centers) < 200e-6
        q = (sol.sigma * g.cell_area)[:, mid][reg.island[:, mid]].sum()
        vals.append(q / (mid.sum() * g.hx))
        hs.append(h)
    assert richardson(hs, vals).value == pytest.approx(exact, rel=2e-3)


@pytest.mark.unit
def test_maxwell_matrix_is_symmetric_and_energy_estimate_is_second_order():
    lay = Layout({"m": [rectangle(0, 0, 10, 4), rectangle(12, 0, 22, 4)]})
    g = Grid.covering((-4, -4, 26, 8), 0.5)
    r = em.rasterize(lay, g, MaterialMap.uniform(Material(1e-12), ["m"]))
    mask = r.coverage["m"] >= 0.5
    left = mask & (g.x_centers[None, :] < 11)
    cs = CapacitanceSolver(_regions_for(mask, r), Substrate(1.0))
    s1 = cs.solve(left.astype(float), rtol=1e-12)
    s2 = cs.solve((mask & ~left).astype(float), rtol=1e-12)
    q21 = s1.sigma[mask & ~left].sum()
    q12 = s2.sigma[left].sum()
    assert q21 == pytest.approx(q12, rel=1e-8)
    assert q21 < 0
    # from a zero start CG keeps xᵀr = 0, so Vᵀσ is already stationary; the correction σᵀr
    # matters for warm starts, which is how the mode solver calls it
    rng = np.random.default_rng(0)
    x0 = s1.sigma * (1 + 0.05 * rng.standard_normal(s1.sigma.shape))
    loose = cs.solve(left.astype(float), x0=x0, rtol=1e-3)
    first = g.cell_area * float(np.vdot(left.astype(float), loose.sigma))
    err1 = abs(first - s1.energy)
    err2 = abs(loose.energy - s1.energy)
    assert err2 < 0.1 * err1


@pytest.mark.unit
def test_substrate():
    assert Substrate(11.45).eps_eff == pytest.approx(6.225)
    with pytest.raises(ValueError):
        Substrate(0.5)
