"""Tests for mkidtools.em.mode: the kinetic-inductance mode solver."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg as la

from mkidtools import em
from mkidtools.em import ConvergenceError, Grid, Layout, Material, MaterialMap, shapes
from mkidtools.em.electrostatics import Substrate
from mkidtools.em.kinetic import kinetic_operator
from mkidtools.em.mode import (
    ModeSolver,
    infer_sheet_inductance,
    richardson,
    solve_layout,
)
from mkidtools.em.shapes import rectangle
from mkidtools.models import cpw

SUB = Substrate(11.45)
UM = 1e-6


def _dumbbell(two_materials=False, shorted=False):
    """Two pads joined by a thin strip, inside a ground ring (a tiny lumped resonator)."""
    layers = {
        "pad": [rectangle(0, 0, 4 * UM, 4 * UM), rectangle(12 * UM, 0, 16 * UM, 4 * UM)],
        "strip": [rectangle(4 * UM, 1 * UM, 12 * UM, 2 * UM)],
        "gnd": [
            rectangle(-4 * UM, -4 * UM, 20 * UM, -2 * UM),
            rectangle(-4 * UM, 6 * UM, 20 * UM, 8 * UM),
            rectangle(-4 * UM, -2 * UM, -2 * UM, 6 * UM),
            rectangle(18 * UM, -2 * UM, 20 * UM, 6 * UM),
        ],
    }
    if shorted:
        layers["pad"][1] = rectangle(12 * UM, 0, 18 * UM, 4 * UM)   # right pad touches the ring
    lay = Layout(layers, markers={"island": (2 * UM, 2 * UM)})
    if two_materials:
        mm = MaterialMap(
            [("A", "strip"), ("B", "pad | gnd")], {"A": Material(20e-12), "B": Material(2e-12)}
        )
    else:
        mm = MaterialMap.uniform(Material(10e-12), ["pad", "strip", "gnd"])
    g = Grid.covering(lay.bbox(), 1 * UM)
    r = em.rasterize(lay, g, mm)
    if shorted:
        return em.classify(r, island_layers=["pad", "strip"])
    return em.classify(r, island_seed=lay.markers["island"])


def _dense_lowest(regions):
    ms = ModeSolver(regions, SUB)
    kin = kinetic_operator(regions)
    C, _ = ms._apply_C(np.eye(kin.n), None, rtol=1e-13)
    C = 0.5 * (C + C.T)
    w = la.eigh(kin.K.toarray(), C, eigvals_only=True)
    w = w[w > 1e-6 * w.max()]                   # drop the constant mode of a floating island
    return w[:2], ms


@pytest.mark.unit
@pytest.mark.parametrize("two_materials,shorted", [(False, False), (True, False), (False, True)])
def test_iterative_solver_matches_dense_generalized_eigensolve(two_materials, shorted):
    reg = _dumbbell(two_materials, shorted)
    exact, ms = _dense_lowest(reg)
    modes = ms.solve(2, tol=1e-9)
    for i in range(2):
        assert modes[i].omega2 == pytest.approx(exact[i], rel=1e-9)
    assert modes[0].f_r < modes[1].f_r
    if not shorted:
        assert abs(modes[0].q.sum()) < 1e-9 * np.abs(modes[0].q).sum()    # floating: neutral


def _lekid(h=2 * UM, hybrid=False, **kw):
    if hybrid:
        lay = shapes.lekid(inductor_layer="ind", overlap=2 * UM, **kw)
        mm = MaterialMap(
            [("HfTa", "ind"), ("NbN", "metal")],
            {"HfTa": Material(18e-12), "NbN": Material(1.5e-12)},
        )
    else:
        lay = shapes.lekid(**kw)
        mm = MaterialMap.uniform(Material(10e-12, name="Hf"), ["metal"])
    return lay, mm


@pytest.mark.unit
def test_quarter_wave_cpw_matches_transmission_line():
    """KI-only λ/4 CPW: f = 1/(4ℓ√(L′C′)) with L′ = L_s/w and the conformal C′; two lengths cancel
    the end corrections, Richardson removes the O(h) charge-singularity error."""
    w, s, gw, Ls = 10 * UM, 6 * UM, 100 * UM, 10e-12
    Cp = cpw.cpw_capacitance_per_length(w, s, SUB.eps_r, ground_width=gw)
    mm = MaterialMap.uniform(Material(Ls), ["resonator", "ground"])
    ratios, second = [], []
    for h in (2 * UM, 1 * UM):
        f = []
        for length in (300 * UM, 450 * UM):
            q = shapes.quarter_wave_cpw(length, w, s, gw)
            g = em.detect_lattice(q).max_spacing_grid(q.bbox(), h)
            reg = em.classify(em.rasterize(q, g, mm), island_layers=["resonator"])
            modes = ModeSolver(reg, SUB).solve(2 if h == 2 * UM else 1)
            f.append(modes[0].f_r)
            if len(modes) > 1:
                second.append(modes[1].f_r / modes[0].f_r)
        root_lc = (1 / f[1] - 1 / f[0]) / (4 * 150 * UM)
        ratios.append(root_lc / np.sqrt(Ls / w * Cp))
    assert richardson([2 * UM, 1 * UM], ratios).value == pytest.approx(1.0, abs=2e-3)
    for r in second:                                       # 3λ/4 mode
        assert r == pytest.approx(3.0, rel=0.02)


@pytest.mark.unit
def test_lekid_results_are_consistent():
    lay, mm = _lekid()
    modes = solve_layout(lay, mm, SUB, 2 * UM)
    m = modes[0]
    assert 5e9 < m.f_r < 12e9
    assert m.alpha == {"Hf": pytest.approx(1.0)}
    assert m.f_r == pytest.approx(1 / (2 * np.pi * np.sqrt(m.L_eff * m.C_eff)), rel=1e-12)
    assert m.N_sq["Hf"] == pytest.approx(m.L_eff / 10e-12, rel=1e-12)
    assert m.residual < 1e-7
    # the feedline sees a small induced charge of opposite sign to the coupling bar's electrode
    assert 0 < abs(m.q_feedline) < 0.05 * m.Q_ref
    Kmag = m.current_magnitude()
    assert np.all(np.isnan(Kmag[~m.regions.island]))
    e = m.kinetic_energy_density()
    assert np.nansum(e) * m.regions.grid.cell_area == pytest.approx(1.0)
    assert m.potential_map()[m.regions.island] == pytest.approx(m.phi)


@pytest.mark.unit
def test_single_material_scaling_is_exact_without_new_solves():
    lay, mm = _lekid()
    m = solve_layout(lay, mm, SUB, 2 * UM)[0]
    solver = m._solver
    before = solver.cap.n_matvec
    m2 = m.with_sheet_inductance({"Hf": 40e-12})
    assert solver.cap.n_matvec == before           # Rayleigh-Ritz only
    assert m2.f_r == pytest.approx(m.f_r / 2, rel=1e-9)
    Ls, m3 = infer_sheet_inductance(m, 5e9)
    assert m3.f_r == pytest.approx(5e9, rel=1e-9)
    assert Ls == pytest.approx(10e-12 * (m.f_r / 5e9) ** 2, rel=1e-8)
    with pytest.raises(KeyError):
        m.with_sheet_inductance({"nope": 1e-12})


@pytest.mark.unit
def test_hybrid_alpha_is_hellmann_feynman_and_uniform_hybrid_equals_single():
    lay, mm = _lekid(hybrid=True)
    m = solve_layout(lay, mm, SUB, 2 * UM)[0]
    assert sum(m.alpha.values()) == pytest.approx(1.0)
    assert m.alpha["HfTa"] > 0.9
    eps = 1e-3
    fp = m.with_sheet_inductance({"HfTa": 18e-12 * (1 + eps)}).f_r
    fm = m.with_sheet_inductance({"HfTa": 18e-12 * (1 - eps)}).f_r
    alpha_fd = -2 * np.log(fp / fm) / np.log((1 + eps) / (1 - eps))
    assert alpha_fd == pytest.approx(m.alpha["HfTa"], rel=1e-5)
    # both materials at the single-material value reproduce the single-material layout
    uni = m.with_sheet_inductance({"HfTa": 10e-12, "NbN": 10e-12})
    lay1, mm1 = _lekid()
    single = solve_layout(lay1, mm1, SUB, 2 * UM)[0]
    assert uni.f_r == pytest.approx(single.f_r, rel=1e-8)
    Ls, tuned = infer_sheet_inductance(m, 0.9 * m.f_r, "HfTa")
    assert tuned.f_r == pytest.approx(0.9 * m.f_r, rel=1e-9)
    assert Ls > 18e-12
    with pytest.raises(ValueError, match="several materials"):
        infer_sheet_inductance(m, 5e9)


@pytest.mark.unit
def test_mode_solver_convergence_error():
    reg = _dumbbell()
    with pytest.raises(ConvergenceError):
        ModeSolver(reg, SUB).solve(1, max_iter=0, tol=1e-14)


@pytest.mark.unit
def test_richardson():
    h = [4.0, 2.0, 1.0]
    assert richardson(h[:2], [1 + 2 * 4, 1 + 2 * 2]).value == pytest.approx(1.0)
    e = richardson(h, [1 + x**2 for x in h], order=None)
    assert e.order == pytest.approx(2.0) and e.value == pytest.approx(1.0)
    assert e.error == pytest.approx(1.0 - 2.0)
    with pytest.raises(ValueError):
        richardson([1.0], [1.0])
    with pytest.raises(ValueError):
        richardson([2.0, 1.0], [1.0, 2.0], order=None)
    with pytest.raises(ValueError):
        richardson([4.0, 2.0, 1.0], [1.0, 2.0, 1.5], order=None)


# -- magnetics ---------------------------------------------------------------------------------


@pytest.mark.unit
def test_quarter_wave_cpw_with_magnetics_matches_thin_film_line():
    """With magnetics, L′ is the full thin-film value: kinetic (centre and ground) plus the screened
    geometric inductance, from the 1-D Pearl-film solver."""
    w, s, gw, Ls = 10 * UM, 6 * UM, 100 * UM, 10e-12
    Cp = cpw.cpw_capacitance_per_length(w, s, SUB.eps_r, ground_width=gw)
    Lp = cpw.cpw_inductance_per_length(w, s, Ls, ground_width=gw).total
    mm = MaterialMap.uniform(Material(Ls), ["resonator", "ground"])
    ratios = []
    for h in (2 * UM, 1 * UM):
        f = []
        for length in (300 * UM, 450 * UM):
            q = shapes.quarter_wave_cpw(length, w, s, gw)
            g = em.detect_lattice(q).max_spacing_grid(q.bbox(), h)
            reg = em.classify(em.rasterize(q, g, mm), island_layers=["resonator"])
            m = ModeSolver(reg, SUB, magnetics="first-order").solve(1)[0]
            assert m.f_r < m.f_r_kinetic
            f.append(m.f_r)
        ratios.append((1 / f[1] - 1 / f[0]) / (4 * 150 * UM) / np.sqrt(Lp * Cp))
    assert richardson([2 * UM, 1 * UM], ratios).value == pytest.approx(1.0, abs=4e-3)


@pytest.mark.unit
def test_magnetics_energy_bookkeeping_and_hellmann_feynman():
    lay, mm = _lekid()
    m = solve_layout(lay, mm, SUB, 2 * UM, magnetics="first-order")[0]
    assert 0.8 < m.alpha["Hf"] < 0.99
    assert sum(m.alpha.values()) + m.magnetic_fraction == pytest.approx(1.0, rel=1e-12)
    assert m.L_geo == pytest.approx(m.magnetic_fraction * m.L_eff, rel=1e-12)
    assert m.f_r == pytest.approx(1 / (2 * np.pi * np.sqrt(m.L_eff * m.C_eff)), rel=1e-12)
    assert m.f_r < m.f_r_kinetic
    # single material, charges fixed: d ln f / d ln L_s = -α/2 exactly (envelope theorem)
    eps = 1e-3
    fp = m.with_sheet_inductance({"Hf": 10e-12 * (1 + eps)}).f_r
    fm = m.with_sheet_inductance({"Hf": 10e-12 * (1 - eps)}).f_r
    alpha_fd = -2 * np.log(fp / fm) / np.log((1 + eps) / (1 - eps))
    assert alpha_fd == pytest.approx(m.alpha["Hf"], rel=1e-5)
    # the current map now covers the ground too
    Kmag = m.current_magnitude()
    assert np.all(np.isfinite(Kmag[m.regions.ground]))
    e = m.kinetic_energy_density()
    assert np.nansum(e) * m.regions.grid.cell_area == pytest.approx(1.0)
    # a very kinetic film: almost no geometric share
    big = m.with_sheet_inductance({"Hf": 10e-9})
    assert big.magnetic_fraction < 1e-3


@pytest.mark.unit
def test_hybrid_self_consistent_alpha_and_variational_bound():
    lay, mm = _lekid(hybrid=True)
    first = solve_layout(lay, mm, SUB, 2 * UM, magnetics="first-order")[0]
    sc = solve_layout(lay, mm, SUB, 2 * UM, magnetics="self-consistent")[0]
    # a floating island: the self-consistent frequency is (slightly) below the first-order bound
    assert sc.f_r <= first.f_r * (1 + 1e-9)
    assert sc.f_r == pytest.approx(first.f_r, rel=1e-4)
    eps = 1e-3
    fp = sc.with_sheet_inductance({"HfTa": 18e-12 * (1 + eps)}).f_r
    fm = sc.with_sheet_inductance({"HfTa": 18e-12 * (1 - eps)}).f_r
    alpha_fd = -2 * np.log(fp / fm) / np.log((1 + eps) / (1 - eps))
    assert alpha_fd == pytest.approx(sc.alpha["HfTa"], rel=2e-4)
    assert sc.alpha["NbN"] > 0                  # NbN island and ground carry kinetic energy
    Ls, tuned = infer_sheet_inductance(first, 0.95 * first.f_r, "HfTa")
    assert tuned.f_r == pytest.approx(0.95 * first.f_r, rel=1e-9)


@pytest.mark.unit
def test_bad_magnetics_option():
    reg = _dumbbell()
    with pytest.raises(ValueError, match="magnetics"):
        ModeSolver(reg, SUB, magnetics="full")
    with pytest.raises(ValueError, match="magnetics"):
        ModeSolver(reg, SUB).solve(1, magnetics="yes")
