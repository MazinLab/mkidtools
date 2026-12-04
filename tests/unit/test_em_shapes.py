"""Tests for mkidtools.em.shapes: parametric layouts."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from mkidtools import em
from mkidtools.em import Material, MaterialMap, shapes

UM = 1e-6


@pytest.mark.unit
def test_elementary_shapes():
    s = shapes.strip(20 * UM, 2 * UM)
    assert s.area("metal") == pytest.approx(40 * UM**2) and s.markers["island"] == (0.0, 0.0)
    p = shapes.square_plate(10 * UM, layer="top")
    assert p.area("top") == pytest.approx(100 * UM**2)
    closed = shapes.washer(20 * UM, 60 * UM)
    assert closed.area("metal") == pytest.approx((3600 - 400) * UM**2)
    slit = shapes.washer(20 * UM, 60 * UM, slit=4 * UM)
    assert slit.area("metal") == pytest.approx((3600 - 400 - 4 * 20) * UM**2)
    with pytest.raises(ValueError):
        shapes.washer(60 * UM, 20 * UM)
    with pytest.raises(ValueError):
        shapes.washer(20 * UM, 60 * UM, slit=30 * UM)
    with pytest.raises(ValueError):
        shapes.strip(-1.0, 1.0)
    with pytest.raises(ValueError):
        shapes.rectangle(0, 0, 0, 1)


def _regions(lay, mm, h, pad=0.0, **kw):
    x0, y0, x1, y1 = lay.bbox()
    box = (x0 - pad, y0 - pad, x1 + pad, y1 + pad)
    g = em.detect_lattice(lay).max_spacing_grid(box, h)
    return em.classify(em.rasterize(lay, g, mm), **kw)


@pytest.mark.unit
def test_washer_hole_and_slit_topology():
    mm = MaterialMap.uniform(Material(1e-12), ["metal"])
    closed = _regions(
        shapes.washer(20 * UM, 60 * UM), mm, 2 * UM, pad=4 * UM, island_seed=(0.0, -20 * UM)
    )
    holes, n_holes = em.connected_components(~closed.island)
    assert n_holes == 2                       # outside and the hole
    slit = shapes.washer(20 * UM, 60 * UM, slit=4 * UM)
    reg = _regions(slit, mm, 2 * UM, pad=4 * UM, island_seed=slit.markers["island"])
    assert em.connected_components(~reg.island)[1] == 1   # the slit joins hole and outside


@pytest.mark.unit
def test_cpw_line_and_quarter_wave():
    mm = MaterialMap.uniform(Material(1e-12), ["metal"])
    line = shapes.cpw_line(100 * UM, 10 * UM, 6 * UM, 20 * UM)
    g = em.detect_lattice(line).max_spacing_grid(line.bbox(), 2 * UM)
    r = em.rasterize(line, g, mm)
    assert em.connected_components(r.metal)[1] == 3
    q = shapes.quarter_wave_cpw(300 * UM, 10 * UM, 6 * UM, 20 * UM, end_gap=10 * UM)
    assert q.area("resonator") == pytest.approx(300 * 10 * UM**2)
    mmq = MaterialMap.uniform(Material(1e-12), ["resonator", "ground"])
    reg = _regions(q, mmq, 2 * UM, island_layers=["resonator"])
    assert em.connected_components(reg.conductors)[1] == 1   # shorted: one conductor


@pytest.mark.unit
def test_lekid_topology_and_lattice():
    lay = shapes.lekid()
    assert em.detect_lattice(lay).hx == 2e-6
    mm = MaterialMap.uniform(Material(10e-12), ["metal"])
    reg = _regions(
        lay, mm, 1 * UM, island_seed=lay.markers["island"], feedline_seed=lay.markers["feedline"]
    )
    assert em.connected_components(reg.island)[1] == 1
    assert reg.island_ground_contacts() == 0
    # the island and the feedline are separate conductors with a gap of coupler_gap
    lab = reg.labels
    assert lab[reg.island].max() != lab[reg.feedline].max()
    # in the hybrid layout the legs move from "metal" to the inductor layer
    hyb = shapes.lekid(inductor_layer="ind")
    assert hyb.area("metal") + hyb.area("ind") == pytest.approx(lay.area("metal"))
    mh = MaterialMap.uniform(Material(10e-12), ["metal"])
    gh = em.detect_lattice(hyb).max_spacing_grid(hyb.bbox(), 1 * UM)
    rh = em.rasterize(hyb, gh, mh)
    jj, ii = gh.cell_index(*hyb.markers["island"])
    assert not rh.metal[jj, ii]


@pytest.mark.unit
def test_lekid_hybrid_overlap_pads():
    lay = shapes.lekid(inductor_layer="ind", overlap=1 * UM, n_legs=5)
    ind = lay.area("ind")
    n_legs, lw = 5, 2 * UM
    # each leg end is covered by a 1 µm x line_width pad on "metal"
    mm = MaterialMap([("M", "metal")], {"M": Material(1e-12)})
    g = em.detect_lattice(lay).max_spacing_grid(lay.bbox(), 0.5 * UM)
    r = em.rasterize(lay, g, mm)
    over = (r.coverage["ind"] >= 0.5) & (r.coverage["metal"] >= 0.5)
    assert over.sum() * g.cell_area == pytest.approx(2 * n_legs * 1 * UM * lw)
    assert ind == pytest.approx(n_legs * lw * (lay.bbox(["ind"])[2] - lay.bbox(["ind"])[0]))


@pytest.mark.unit
def test_lekid_validation():
    with pytest.raises(ValueError, match="odd"):
        shapes.lekid(n_legs=4)
    with pytest.raises(ValueError, match="overlap"):
        shapes.lekid(overlap=1e-6)
    with pytest.raises(ValueError, match="narrow"):
        shapes.lekid(finger_length=4e-6, n_legs=3)
    with pytest.raises(ValueError, match="coupler_length"):
        shapes.lekid(coupler_length=1e-3)
    with pytest.raises(ValueError):
        shapes.lekid(n_fingers=1)
    with pytest.raises(ValueError):
        shapes.lekid(margin=0.0)
    assert np.isfinite(shapes.lekid(n_legs=1).area("metal"))


@pytest.mark.unit
def test_lekid_closed_cutout_encloses_the_resonator():
    mm = MaterialMap.uniform(Material(10e-12), ["metal"])
    holes = {}
    for closed in (False, True):
        lay = shapes.lekid(closed_cutout=closed)
        seeds = {"island_seed": lay.markers["island"], "feedline_seed": lay.markers["feedline"]}
        reg = _regions(lay, mm, 2 * UM, **seeds)
        lab, n = em.connected_components(~reg.conductors)
        edge = np.zeros_like(lab, dtype=bool)
        edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
        holes[closed] = [c for c in range(1, n + 1) if not np.any(lab[edge] == c)]
    assert len(holes[False]) == 0           # the cutout opens into the feedline's slot
    assert len(holes[True]) == 1            # a ground ring surrounds the resonator
    with pytest.raises(ValueError):
        shapes.lekid(closed_cutout=True, closing_width=0.0)


@pytest.mark.unit
@pytest.mark.parametrize("n_legs", [1, 4, 5])
def test_lekid_double_meander(n_legs):
    """The doubled meander joins the two electrodes and nothing else does: without it the island
    falls in two. Its metal is the two strands of every leg plus the turns."""
    sg, lw = 0.5e-6, 2e-6
    lay = shapes.lekid(double_meander=True, n_legs=n_legs, strand_gap=sg)
    mm = MaterialMap.uniform(Material(1e-12), ["metal"])
    g = em.detect_lattice(lay).max_spacing_grid(lay.bbox(), sg)
    with warnings.catch_warnings():
        warnings.simplefilter("error")             # no overlapping polygons, no snapped cells
        reg = em.classify(em.rasterize(lay, g, mm), island_seed=lay.markers["island"],
                          feedline_seed=lay.markers["feedline"])
    assert em.connected_components(reg.island)[1] == 1
    y_bus = lay.markers["island"][1] - 3e-6         # lower edge of the bottom bus (6 µm wide)
    below = g.y_centers[:, None] < y_bus
    assert em.connected_components(reg.island & ~below)[1] == 2
    leg = 100e-6 + 2e-6 - 2 * 2e-6                    # finger_length + finger_gap - 2 line_gap
    area = (reg.island & below).sum() * g.cell_area
    strands = 2 * n_legs * leg * lw
    assert strands < area < strands + (n_legs + 2) * 12e-12   # turns and stubs: a few µm² each


@pytest.mark.unit
def test_lekid_double_meander_validation():
    with pytest.raises(ValueError, match="odd"):
        shapes.lekid(n_legs=4)
    shapes.lekid(n_legs=4, double_meander=True)
    with pytest.raises(ValueError, match="overlap"):
        shapes.lekid(double_meander=True, inductor_layer="ind", overlap=3e-6)
    with pytest.raises(ValueError, match="strand_gap"):
        shapes.lekid(double_meander=True, strand_gap=0.0)
    with pytest.raises(ValueError, match="leg_length"):
        shapes.lekid(leg_length=40e-6)
    with pytest.raises(ValueError, match="leg_length"):
        shapes.lekid(double_meander=True, leg_length=200e-6)
    # a compact inductor, centred under the capacitor
    lay = shapes.lekid(double_meander=True, n_legs=8, leg_length=36e-6, strand_gap=1e-6)
    xs = np.concatenate([p[:, 0] for p in lay.polygons("metal")])
    y_bus = lay.markers["island"][1] - 3e-6
    ind = [p for p in lay.polygons("metal") if p[:, 1].max() <= y_bus + 1e-12 and p[:, 1].min() > 0]
    x_ind = np.concatenate([p[:, 0] for p in ind])
    assert x_ind.min() == pytest.approx(59e-6) and x_ind.max() == pytest.approx(95e-6)
    assert xs.min() < x_ind.min()
