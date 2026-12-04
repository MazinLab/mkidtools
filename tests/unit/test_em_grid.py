"""Tests for mkidtools.em.grid: grids, lattices, exact rasterisation and classification."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.spatial import ConvexHull

from mkidtools import em
from mkidtools.em import GeometryError, GeometryWarning, Grid, Layout, Material, MaterialMap, shapes
from mkidtools.em.shapes import rectangle

UM = 1e-6


def _poly_area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


@pytest.mark.unit
def test_grid_covering_and_indexing():
    g = Grid.covering((0.3, -0.2, 2.1, 1.0), 0.5, origin=(0.25, 0.0))
    assert g.x0 == pytest.approx(0.25) and g.y0 == pytest.approx(-0.5)
    assert g.bbox[2] >= 2.1 and g.bbox[3] >= 1.0
    assert g.shape == (g.ny, g.nx) and g.cell_area == 0.25
    assert g.x_edges.size == g.nx + 1 and g.y_centers.size == g.ny
    assert g.cell_index(0.26, -0.49) == (0, 0)
    with pytest.raises(GeometryError):
        g.cell_index(10.0, 0.0)
    with pytest.raises(ValueError):
        Grid(0, 0, 0.0, 1.0, 3, 3)


@pytest.mark.unit
def test_detect_lattice_on_shapes_and_offsets():
    lay = shapes.lekid()
    lat = em.detect_lattice(lay)
    assert (lat.hx, lat.hy, lat.x_offset, lat.y_offset) == (2e-6, 2e-6, 0.0, 0.0)
    moved = lay.translated(0.25e-6, 0.5e-6)
    lat2 = em.detect_lattice(moved)
    assert lat2.hx == 2e-6 and lat2.x_offset == pytest.approx(0.25e-6)
    assert lat2.y_offset == pytest.approx(0.5e-6)
    g = lat2.max_spacing_grid(moved.bbox(), 0.6e-6)
    assert g.hx == pytest.approx(0.5e-6)
    assert lat2.grid(moved.bbox(), (2, 4)).hy == pytest.approx(0.5e-6)
    with pytest.raises(ValueError):
        lat2.grid(moved.bbox(), 0)
    with pytest.raises(GeometryError):
        em.detect_lattice(Layout())


@pytest.mark.unit
def test_coverage_aligned_rectangle_is_exact_and_orientation_free():
    g = Grid(0.0, 0.0, 1.0, 0.5, 10, 10)
    p = rectangle(2.0, 1.0, 5.0, 3.5)
    c = em.coverage([p], g)
    assert set(np.unique(c)) == {0.0, 1.0}
    assert c.sum() * g.cell_area == pytest.approx(3.0 * 2.5)
    assert np.array_equal(c, em.coverage([p[::-1]], g))


@pytest.mark.unit
def test_coverage_partial_and_clipped():
    g = Grid(0.0, 0.0, 1.0, 1.0, 4, 4)
    tri = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])      # half of cell (0, 0)
    c = em.coverage([tri], g)
    assert c[0, 0] == pytest.approx(0.5) and c.sum() == pytest.approx(0.5)
    big = rectangle(-3.0, -3.0, 2.5, 1.5)
    c = em.coverage([big], g)
    assert c.sum() == pytest.approx(2.5 * 1.5)
    assert c[1, 2] == pytest.approx(0.25)
    with pytest.warns(GeometryWarning, match="overlapping"):
        c = em.coverage([rectangle(0, 0, 2, 2), rectangle(1, 1, 3, 3)], g)
    assert c.max() == 1.0


@pytest.mark.unit
@given(
    n=st.integers(3, 9),
    seed=st.integers(0, 10_000),
    hx=st.floats(0.3, 2.0),
    hy=st.floats(0.3, 2.0),
)
@settings(max_examples=60, deadline=None)
def test_coverage_conserves_area_of_convex_polygons(n, seed, hx, hy):
    rng = np.random.default_rng(seed)
    pts = np.array([20.0, 20.0]) + rng.uniform(-6.0, 6.0, (n + 3, 2))
    hull = ConvexHull(pts)
    p = pts[hull.vertices]                    # a convex (hence simple) polygon
    g = Grid(0.0, 0.0, hx, hy, int(np.ceil(40 / hx)), int(np.ceil(40 / hy)))
    c = em.coverage([p], g)
    assert c.min() >= 0.0 and c.max() <= 1.0
    assert c.sum() * g.cell_area == pytest.approx(_poly_area(p), rel=1e-10)


def _hybrid():
    lay = shapes.lekid(inductor_layer="ind", overlap=1e-6)
    mm = MaterialMap(
        [("HfTa", "ind"), ("NbN", "metal")], {"HfTa": Material(18e-12), "NbN": Material(1.5e-12)}
    )
    return lay, mm


@pytest.mark.unit
def test_rasterize_assigns_materials_first_match():
    lay, mm = _hybrid()
    g = em.detect_lattice(lay).max_spacing_grid(lay.bbox(), 1e-6)
    r = em.rasterize(lay, g, mm)
    ls = r.sheet_inductance()
    ind = r.coverage["ind"] >= 0.5
    assert np.all(r.material[ind] == 0) and np.all(ls[ind] == 18e-12)
    assert np.all(np.isnan(ls[~r.metal]))
    assert not r.partial.any()
    # union area equals the metal area of the single-layer version
    single = shapes.lekid()
    rs = em.rasterize(single, g, MaterialMap.uniform(Material(1e-12), ["metal"]))
    assert np.array_equal(rs.metal, r.metal)


@pytest.mark.unit
def test_classify_lekid_regions():
    lay, mm = _hybrid()
    g = em.detect_lattice(lay).max_spacing_grid(lay.bbox(), 1e-6)
    r = em.rasterize(lay, g, mm)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        reg = em.classify(
            r, island_seed=lay.markers["island"], feedline_seed=lay.markers["feedline"]
        )
    assert reg.island.any() and reg.feedline.any() and reg.ground.any()
    assert not np.any(reg.island & reg.ground)
    assert np.array_equal(reg.conductors, r.metal)
    assert reg.island_ground_contacts() == 0
    labels, n = em.connected_components(reg.island)
    assert n == 1
    assert reg.snapped_cells == 0 and reg.grid is g


@pytest.mark.unit
def test_classify_errors():
    lay, mm = _hybrid()
    g = em.detect_lattice(lay).max_spacing_grid(lay.bbox(), 1e-6)
    r = em.rasterize(lay, g, mm)
    with pytest.raises(GeometryError, match="not on metal"):
        em.classify(r, island_seed=(lay.bbox()[0] + 41e-6, 1e-6))
    with pytest.raises(GeometryError, match="empty"):
        em.classify(r)
    with pytest.raises(GeometryError, match="overlap"):
        em.classify(r, island_seed=lay.markers["island"], feedline_seed=lay.markers["island"])
    with pytest.raises(GeometryError, match="layer"):
        em.classify(r, island_layers=["nope"])


@pytest.mark.unit
def test_classify_partial_island_and_snapped_ground():
    lay = shapes.lekid()
    mm = MaterialMap.uniform(Material(1e-12), ["metal"])
    g = Grid.covering(lay.bbox(), 1.5e-6, origin=(0.25e-6, 0.0))   # off the 2 µm lattice
    r = em.rasterize(lay, g, mm)
    with pytest.raises(GeometryError, match="partly covered"):
        em.classify(r, island_seed=lay.markers["island"], feedline_seed=lay.markers["feedline"])
    with pytest.warns(GeometryWarning):
        reg = em.classify(
            r,
            island_seed=lay.markers["island"],
            feedline_seed=lay.markers["feedline"],
            allow_partial_island=True,
        )
    assert reg.snapped_cells > 0 and reg.snapped_area > 0


@pytest.mark.unit
def test_classify_layer_island_with_short_and_edge_warning():
    q = shapes.quarter_wave_cpw(200e-6, 10e-6, 6e-6, 20e-6)
    mm = MaterialMap.uniform(Material(5e-12), ["resonator", "ground"])
    g = em.detect_lattice(q).max_spacing_grid(q.bbox(), 2e-6)
    r = em.rasterize(q, g, mm)
    reg = em.classify(r, island_layers=["resonator"])
    assert reg.island_ground_contacts() == 5            # 10 µm short at 2 µm spacing
    # a window that cuts the resonator warns
    s = shapes.strip(20e-6, 2e-6)
    gs = Grid.covering((-5e-6, -1e-6, 5e-6, 1e-6), 1e-6)
    rs = em.rasterize(s, gs, MaterialMap.uniform(Material(1e-12), ["metal"]))
    with pytest.warns(GeometryWarning, match="edge of the grid"):
        em.classify(rs, island_seed=(0.0, 0.0))


@pytest.mark.unit
def test_connected_components_and_corner_contacts():
    m = np.array([[1, 0, 0], [0, 1, 1], [0, 0, 0]], dtype=bool)
    labels, n = em.connected_components(m)
    assert n == 2 and labels[0, 0] != labels[1, 1]
    cc = em.corner_contacts(m)
    assert cc.sum() == 1 and cc[0, 0]
    lay = Layout({"m": [rectangle(0, 0, 1, 1), rectangle(1, 1, 2, 2)]})
    g = Grid(-1.0, -1.0, 1.0, 1.0, 4, 4)
    r = em.rasterize(lay, g, MaterialMap.uniform(Material(1e-12), ["m"]))
    with pytest.warns(GeometryWarning, match="corner"):
        reg = em.classify(r, island_seed=(0.5, 0.5))
    assert reg.island.sum() == 1
