"""Tests for mkidtools.em.kinetic: the finite-volume kinetic-inductance operator."""

from __future__ import annotations

import numpy as np
import pytest

from mkidtools import em
from mkidtools.em import Grid, Layout, Material, MaterialMap, shapes
from mkidtools.em.kinetic import kinetic_operator, terminal_inductance
from mkidtools.em.mode import richardson
from mkidtools.em.shapes import rectangle


def _squares(layout, grid, materials=None, rules=None):
    mm = (
        MaterialMap.uniform(Material(1.0), layout.layer_names)
        if rules is None
        else MaterialMap(rules, materials)
    )
    r = em.rasterize(layout, grid, mm)
    cov = r.coverage
    path = np.zeros(grid.shape, bool)
    for name in layout.layer_names:
        if name not in ("A", "B"):
            path |= cov[name] >= 0.5
    return terminal_inductance(r, path, cov["A"] >= 0.5, cov["B"] >= 0.5)


@pytest.mark.unit
@pytest.mark.parametrize("hx,hy", [(1.0, 1.0), (0.5, 0.5), (0.5, 1.0)])
def test_straight_strip_has_length_over_width_squares(hx, hy):
    L, W = 40.0, 4.0
    lay = Layout(
        {
            "path": [rectangle(0, 0, L, W)],
            "A": [rectangle(-2, -1, 0, W + 1)],
            "B": [rectangle(L, -1, L + 2, W + 1)],
        }
    )
    g = Grid.covering(lay.bbox(), hx, hy)
    assert _squares(lay, g) == pytest.approx(L / W, rel=1e-12)


@pytest.mark.unit
def test_two_material_series_strip_is_exact():
    lay = Layout(
        {
            "a": [rectangle(0, 0, 10, 2)],
            "b": [rectangle(10, 0, 30, 2)],
            "A": [rectangle(-1, 0, 0, 2)],
            "B": [rectangle(30, 0, 31, 2)],
        }
    )
    mats = {"X": Material(3.0), "Y": Material(0.5), "T": Material(1.0)}
    rules = [("X", "a"), ("Y", "b"), ("T", "A | B")]
    g = Grid.covering(lay.bbox(), 1.0)
    assert _squares(lay, g, mats, rules) == pytest.approx(3.0 * 10 / 2 + 0.5 * 20 / 2, rel=1e-12)


@pytest.mark.unit
def test_right_angle_corner_squares_converge():
    """An L-bend counts its corner square as about 0.56 squares. The re-entrant corner limits
    the convergence to order 4/3 (current density ~ r^(-1/3))."""
    w, a = 1.0, 6.0
    vals, hs = [], []
    for n in (10, 20, 40):
        lay = Layout(
            {
                "path": [rectangle(0, 0, w, a + w), rectangle(w, a, a + w, a + w)],
                "A": [rectangle(0, -1, w, 0)],
                "B": [rectangle(a + w, a, a + w + 1, a + w)],
            }
        )
        g = Grid.covering(lay.bbox(), w / n)
        vals.append(_squares(lay, g) - 2 * a / w)
        hs.append(w / n)
    d1, d2 = vals[0] - vals[1], vals[1] - vals[2]
    assert np.log2(d1 / d2) == pytest.approx(4 / 3, abs=0.1)
    corner = richardson(hs, vals, order=4 / 3).value
    assert corner == pytest.approx(0.5587, abs=1.5e-3)


def _lekid_regions(h=2e-6, **kw):
    lay = shapes.lekid(**kw)
    hybrid = "inductor_layer" in kw
    if hybrid:
        mm = MaterialMap(
            [("HfTa", kw["inductor_layer"]), ("NbN", "metal")],
            {"HfTa": Material(18e-12), "NbN": Material(1.5e-12)},
        )
    else:
        mm = MaterialMap.uniform(Material(10e-12, name="Hf"), ["metal"])
    g = em.detect_lattice(lay).max_spacing_grid(lay.bbox(), h)
    r = em.rasterize(lay, g, mm)
    return em.classify(r, island_seed=lay.markers["island"], feedline_seed=lay.markers["feedline"])


@pytest.mark.unit
def test_operator_is_a_weighted_laplacian_on_floating_islands():
    reg = _lekid_regions(inductor_layer="ind", overlap=2e-6)
    kin = kinetic_operator(reg)
    K = kin.K
    assert abs(K - K.T).max() == 0
    assert np.abs(K @ np.ones(kin.n)).max() < 1e-12 * K.diagonal().max()
    assert kin.n_components == 1 and kin.floating.tolist() == [True]
    rng = np.random.default_rng(0)
    phi = rng.standard_normal(kin.n)
    e = kin.node_energy(phi)
    assert e.sum() == pytest.approx(phi @ (K @ phi), rel=1e-12)
    q = kin.neutralise(rng.standard_normal(kin.n))
    x = kin.solve(q)
    assert np.linalg.norm(K @ x - q) < 1e-9 * np.linalg.norm(q)


@pytest.mark.unit
def test_shorted_island_has_contacts_and_uniform_current():
    q = shapes.quarter_wave_cpw(100e-6, 10e-6, 6e-6, 20e-6)
    mm = MaterialMap.uniform(Material(10e-12), ["resonator", "ground"])
    g = em.detect_lattice(q).max_spacing_grid(q.bbox(), 1e-6)
    reg = em.classify(em.rasterize(q, g, mm), island_layers=["resonator"])
    kin = kinetic_operator(reg)
    assert kin.ca.size == 10 and not kin.floating.any()
    # a potential rising linearly from the short drives a uniform current along -x (down the
    # gradient), K = -dφ/dx/(ω L_s); at the open end the cell-centred value halves, because the
    # face beyond the last cell carries no current
    x = g.x_centers[None, :].repeat(g.ny, 0)[reg.island]
    Kx, Ky = kin.current_density(x, omega=1.0)
    cols = np.flatnonzero(reg.island.any(axis=0))
    inner = reg.island.copy()
    inner[:, cols[-1]] = False
    assert np.nanstd(Kx[inner]) < 1e-9 * np.nanmean(np.abs(Kx[inner]))
    assert np.nanmean(Kx[inner]) == pytest.approx(-1.0 / 10e-12, rel=1e-12)
    assert np.nanmax(np.abs(Ky)) < 1e-9 * np.nanmax(np.abs(Kx))
    assert np.nanmean(Kx[:, cols[-1]][reg.island[:, cols[-1]]]) == pytest.approx(-0.5 / 10e-12)


@pytest.mark.unit
def test_kinetic_errors():
    reg = _lekid_regions()
    with pytest.raises(ValueError, match="one value per material"):
        kinetic_operator(reg, L_s=[1e-12, 2e-12])
    with pytest.raises(ValueError, match="positive sheet inductance"):
        kinetic_operator(reg, L_s=[0.0])
    lay = Layout(
        {
            "path": [rectangle(0, 0, 4, 1)],
            "A": [rectangle(-1, 0, 0, 1)],
            "B": [rectangle(9, 0, 10, 1)],
        }
    )
    g = Grid.covering(lay.bbox(), 1.0)
    with pytest.raises(ValueError, match="touch both"):
        _squares(lay, g)
