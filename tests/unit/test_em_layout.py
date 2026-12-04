"""Tests for mkidtools.em.layout: layouts, GDS input/output, materials and material maps."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.constants as const

from mkidtools.em import Layout, Material, MaterialMap
from mkidtools.em.shapes import rectangle

UM = 1e-6


@pytest.mark.unit
def test_layout_basics():
    lay = Layout(
        {"a": [rectangle(0, 0, 2 * UM, 1 * UM)], "b": [rectangle(5 * UM, 5 * UM, 6 * UM, 8 * UM)]},
        markers={"island": (1 * UM, 0.5 * UM)},
    )
    assert lay.layer_names == ["a", "b"]
    assert lay.area("a") == pytest.approx(2 * UM**2)
    assert lay.area("missing") == 0.0
    assert lay.bbox() == pytest.approx((0, 0, 6 * UM, 8 * UM))
    assert lay.bbox(["a"]) == pytest.approx((0, 0, 2 * UM, 1 * UM))
    assert lay.vertices().shape == (8, 2)
    moved = lay.translated(1 * UM, -1 * UM)
    assert moved.bbox() == pytest.approx((1 * UM, -1 * UM, 7 * UM, 7 * UM))
    assert moved.markers["island"] == pytest.approx((2 * UM, -0.5 * UM))
    other = Layout({"a": [rectangle(10 * UM, 0, 11 * UM, 1 * UM)]}, markers={"x": (0, 0)})
    both = lay.merged(other)
    assert len(both.polygons("a")) == 2 and set(both.markers) == {"island", "x"}
    assert "a: 1" in repr(lay)


@pytest.mark.unit
def test_layout_polygon_validation():
    lay = Layout()
    closed = [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]
    lay.add("m", closed)
    assert lay.polygons("m")[0].shape == (4, 2)
    with pytest.raises(ValueError):
        lay.add("m", [[0, 0], [1, 1]])
    with pytest.raises(ValueError):
        lay.add("m", [[0, 0], [1, 0], [2, 0]])
    with pytest.raises(ValueError):
        Layout().bbox()


@pytest.mark.unit
def test_material_basics():
    m = Material(10e-12, name="Hf")
    assert m.pearl_length == pytest.approx(2 * 10e-12 / const.mu_0)
    assert m == Material(10e-12)          # the name does not take part in equality
    with pytest.raises(ValueError):
        Material(-1e-12)
    with pytest.raises(ValueError):
        Material(1e-12, R_s=np.nan)


@pytest.mark.unit
def test_material_from_normal_state_and_mattis_bardeen():
    Tc, R_sq = 10.0, 20.0
    delta = 1.764 * const.k * Tc
    m0 = Material.from_normal_state(R_sq, delta)
    assert m0.L_s == pytest.approx(const.hbar * R_sq / (np.pi * delta))
    mT = Material.from_normal_state(R_sq, delta, T=0.5 * Tc)
    assert mT.L_s == pytest.approx(m0.L_s / np.tanh(delta / (2 * const.k * 0.5 * Tc)))
    # low T and hf << gap: Mattis-Bardeen reduces to hbar R/(pi Delta)
    mb = Material.from_mattis_bardeen(R_sq, 0.05 * Tc, Tc, 1e9)
    assert mb.L_s == pytest.approx(m0.L_s, rel=2e-3)
    assert 0 <= mb.R_s < 1e-6 * R_sq


@pytest.mark.unit
def test_material_from_sheet_impedance_duck_typed():
    class Sheet:
        omega = 2 * np.pi * 5e9
        Z_thin = complex(1e-3, 2 * np.pi * 5e9 * 3e-12)
        Z_sym = complex(2e-3, 2 * np.pi * 5e9 * 4e-12)
        Z_shunt = complex(-1e-9, 2 * np.pi * 5e9 * 5e-12)

    assert Material.from_sheet_impedance(Sheet()).L_s == pytest.approx(3e-12)
    assert Material.from_sheet_impedance(Sheet(), which="sym").R_s == pytest.approx(2e-3)
    assert Material.from_sheet_impedance(Sheet(), which="shunt").R_s == 0.0


@pytest.mark.unit
def test_material_map_expressions_and_order():
    a = np.array([[1, 1, 0, 0]], dtype=bool)
    b = np.array([[0, 1, 1, 0]], dtype=bool)
    masks = {"a": a, "b": b}
    mats = {"X": Material(1e-12), "Y": Material(2e-12), "Z": Material(3e-12)}
    m = MaterialMap([("X", "a & b"), ("Y", "a | b")], mats)
    assert m.evaluate(masks).tolist() == [[1, 0, 1, -1]]
    assert m.layers == {"a", "b"}
    assert MaterialMap([("X", "a - b")], mats).evaluate(masks).tolist() == [[0, -1, -1, -1]]
    assert MaterialMap([("X", "a ^ b")], mats).evaluate(masks).tolist() == [[0, -1, 0, -1]]
    assert MaterialMap([("X", "~(a | b)")], mats).evaluate(masks).tolist() == [[-1, -1, -1, 0]]
    cal = MaterialMap([("Z", lambda mk: mk["a"])], mats)
    assert cal.evaluate(masks).tolist() == [[0, 0, -1, -1]] and cal.names == ("Z",)
    uni = MaterialMap.uniform(Material(1e-12, name="Nb"), ["a", "b"])
    assert uni.names == ("Nb",) and uni.evaluate(masks).tolist() == [[0, 0, 0, -1]]


@pytest.mark.unit
def test_material_map_errors():
    mats = {"X": Material(1e-12)}
    for bad in ("a + b", "f(a)", "a and b", "1"):
        with pytest.raises(ValueError):
            MaterialMap([("X", bad)], mats)
    with pytest.raises(KeyError):
        MaterialMap([("Q", "a")], mats)
    with pytest.raises(KeyError):
        MaterialMap([("X", "c")], mats).evaluate({"a": np.zeros((1, 1), bool)})
    with pytest.raises(TypeError):
        MaterialMap([("X", 3)], mats)
    with pytest.raises(ValueError):
        MaterialMap([], mats)


@pytest.mark.unit
def test_gds_round_trip(tmp_path):
    pytest.importorskip("gdstk")
    lay = Layout(
        {
            "metal": [rectangle(0, 0, 10 * UM, 2 * UM), rectangle(4 * UM, 0, 12 * UM, 2 * UM)],
            "ind": [rectangle(0, 5 * UM, 3 * UM, 6 * UM)],
        }
    )
    path = tmp_path / "t.gds"
    lay.to_gds(path, {"metal": 10, "ind": (30, 2)})
    back = Layout.from_gds(path, {"metal": 10, "ind": (30, 2), "none": 99})
    # overlapping rectangles are merged into one polygon on writing and reading
    assert len(back.polygons("metal")) == 1
    assert back.area("metal") == pytest.approx(24 * UM**2, rel=1e-9)
    assert back.area("ind") == pytest.approx(3 * UM**2, rel=1e-9)
    assert back.polygons("none") == []
    clipped = Layout.from_gds(path, {"metal": 10}, window=(1 * UM, -1 * UM, 6 * UM, 1 * UM))
    assert clipped.area("metal") == pytest.approx(5 * UM**2, rel=1e-9)
    nm = Layout.from_gds(path, {"metal": 10}, unit=1e-9)
    assert nm.area("metal") == pytest.approx(24e-18, rel=1e-9)
    assert Layout.from_gds(path, {"metal": 10}, cell="TOP").area("metal") > 0
    with pytest.raises(ValueError):
        Layout.from_gds(path, {"metal": 10}, cell="NOPE")


@pytest.mark.unit
def test_gds_requires_single_top_cell(tmp_path):
    gdstk = pytest.importorskip("gdstk")
    lib = gdstk.Library()
    for name in ("A", "B"):
        lib.new_cell(name).add(gdstk.rectangle((0, 0), (1, 1), layer=1))
    path = tmp_path / "two.gds"
    lib.write_gds(str(path))
    with pytest.raises(ValueError, match="top-level"):
        Layout.from_gds(path, {"m": 1})
    assert Layout.from_gds(path, {"m": 1}, cell="B").area("m") == pytest.approx(1e-12)
