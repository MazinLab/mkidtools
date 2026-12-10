"""Tests for mkidtools.em.line: per-period parameters of a loaded feedline."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from mkidtools import em
from mkidtools.em import Bridge, Layout, Material, MaterialMap, shapes
from mkidtools.em.errors import GeometryError
from mkidtools.em.magnetostatics import InductanceSolver
from mkidtools.em.shapes import rectangle
from mkidtools.models import cascade_s_parameters

SUB = em.Substrate(11.45)
UM = 1e-6
LS = 10e-12
MM = MaterialMap.uniform(Material(LS), ["metal"])
P = 30.0                      # period [µm]
NP = 10                       # periods in the window
HL = P * NP / 2               # half length of the line [µm]
XC = -HL + P * (np.arange(NP) + 0.5)


def R(x0, y0, x1, y1):
    return rectangle(x0 * UM, y0 * UM, x1 * UM, y1 * UM)


def _cpw(*, s=20.0, top=None, extra=None, bridges=(), transpose=False):
    """A CPW along x (w = 10, gap s, grounds 30 µm wide) over the whole window."""
    a, b = 5.0, 5.0 + s
    c = b + 30.0
    rects = [(-HL, -a, HL, a), (-HL, -c, HL, -b)]
    rects += [(-HL, b, HL, c)] if top is None else top
    if transpose:
        rects = [(y0, x0, y1, x1) for x0, y0, x1, y1 in rects]
    layers = {"metal": [R(*r) for r in rects]}
    layers.update(extra or {})
    return Layout(layers, bridges=bridges)


def _regions(lay, mm=MM, h=1.0, **kw):
    g = em.Grid.covering(lay.bbox(), h * UM, h * UM, origin=(0.0, 0.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return em.classify(em.rasterize(lay, g, mm), feedline_seed=(0.0, 0.0), **kw)


@pytest.fixture(scope="module")
def bare():
    return em.loaded_line_parameters(_regions(_cpw()), SUB, P * UM)


@pytest.fixture(scope="module")
def islands():
    """Floating 8 × 8 µm islands in the upper gap, one per period."""
    lay = _cpw(extra={"isl": [R(x - 4, 11, x + 4, 19) for x in XC]})
    mm = MaterialMap([("m", "metal | isl")], {"m": Material(LS)})
    reg = _regions(lay, mm, island_seed=[(x * UM, 15 * UM) for x in XC])
    return em.loaded_line_parameters(reg, SUB, P * UM)


# -- a uniform line ----------------------------------------------------------------------------


@pytest.mark.unit
def test_uniform_cpw_matches_its_cross_section():
    """Interior periods of a uniform CPW give L′p and C′p of the 2-D cross-section: L to 0.3 %
    at h = 1 µm; the MoM capacitance converges about linearly in h (1.6 % low at 1 µm)."""
    err = {}
    for h in (2.0, 1.0):
        lay = shapes.cpw_line(2 * HL * UM, 10 * UM, 6 * UM, 30 * UM)
        ll = em.loaded_line_parameters(_regions(lay, h=h), SUB, P * UM)
        xs = ll.cross_section
        assert ll.axis == 1 and ll.L.size == NP
        np.testing.assert_allclose(ll.edges, (-HL + P * np.arange(NP + 1)) * UM, atol=1e-12)
        assert ll.interior.tolist() == [False] + [True] * (NP - 2) + [False]
        inner = slice(2, -2)
        np.testing.assert_allclose(ll.L[inner], xs.L_per_length * ll.period, rtol=3e-3)
        err[h] = np.abs(ll.C[inner] / (xs.C_per_length * ll.period) - 1).max()
        np.testing.assert_allclose(ll.Z[inner], np.sqrt(ll.L[inner] / ll.C[inner]))
        np.testing.assert_allclose(ll.phase_velocity[inner] * np.sqrt(ll.L * ll.C)[inner],
                                   ll.period)
    assert err[1.0] < 0.025
    assert err[1.0] < 0.6 * err[2.0]


@pytest.mark.unit
def test_line_along_y_gives_the_same_parameters(bare):
    ll = em.loaded_line_parameters(_regions(_cpw(transpose=True)), SUB, P * UM)
    assert ll.axis == 0
    np.testing.assert_allclose(ll.L, bare.L, rtol=1e-8)
    np.testing.assert_allclose(ll.C, bare.C, rtol=1e-6)


@pytest.mark.unit
def test_period_energies_add_up_to_the_total():
    """Per-period L sums to the solver's energy; with L_s = 0 that is the bilinear form
    energy_inner of the line current with itself."""
    reg = _regions(_cpw())
    ll = em.loaded_line_parameters(reg, SUB, P * UM, L_s=[0.0])
    cur = ll.currents
    assert ll.L.sum() == pytest.approx(cur.total, rel=1e-12)
    ind = InductanceSolver(reg, SUB, [0.0], darwin=False)
    assert ind.energy_inner((cur.Ix, cur.Iy), (cur.Ix, cur.Iy)) == pytest.approx(cur.total,
                                                                                  rel=1e-10)
    # an origin half a period in leaves half periods at both ends out
    half = em.loaded_line_parameters(reg, SUB, P * UM, origin=-(HL - P / 2) * UM, L_s=[0.0])
    assert half.L.size == NP - 1
    assert half.L.sum() < cur.total
    np.testing.assert_allclose(half.edges[0], (-HL + P / 2) * UM)


@pytest.mark.unit
def test_current_minimises_the_energy(bare):
    """Any divergence-free addition raises the energy of the completed line current."""
    reg = _regions(_cpw())
    ind = InductanceSolver(reg, SUB, darwin=False)
    cur = bare.currents
    e0 = ind.energy_inner((cur.Ix, cur.Iy), (cur.Ix, cur.Iy))
    rng = np.random.default_rng(0)
    gvec = rng.standard_normal(ind.n_classes) * 1e-3
    dx, dy = ind._faces_from_vec(ind.Ct @ gvec)
    e1 = ind.energy_inner((cur.Ix + dx, cur.Iy + dy), (cur.Ix + dx, cur.Iy + dy))
    assert e1 > e0
    # first order vanishes: the cross term is negligible next to the second-order term
    cross = ind.energy_inner((cur.Ix, cur.Iy), (dx, dy))
    assert abs(cross) < 1e-6 * ind.energy_inner((dx, dy), (dx, dy))


# -- loaded lines ------------------------------------------------------------------------------


@pytest.mark.unit
def test_floating_islands_load_between_bare_and_grounded(bare, islands):
    assert np.all(islands.C > bare.C)
    assert np.all(islands.C_grounded > islands.C)
    np.testing.assert_allclose(bare.C_grounded, bare.C)            # no islands: no difference
    assert islands.island_potentials.shape == (NP,)
    assert np.all((islands.island_potentials > 0) & (islands.island_potentials < 1))
    # the loading is periodic: mirror-symmetric, and the same in the interior periods
    np.testing.assert_allclose(islands.C, islands.C[::-1], rtol=1e-6)
    dC = (islands.C - bare.C)[2:-2]
    np.testing.assert_allclose(dC, dC.mean(), rtol=1e-2)
    # islands barely touch the inductance (their screening currents only)
    np.testing.assert_allclose(islands.L, bare.L, rtol=1e-3)


@pytest.mark.unit
def test_grounded_islands_option_and_islands_tied_to_ground(islands):
    lay = _cpw(extra={"isl": [R(x - 4, 11, x + 4, 19) for x in XC]})
    mm = MaterialMap([("m", "metal | isl")], {"m": Material(LS)})
    reg = _regions(lay, mm, island_seed=[(x * UM, 15 * UM) for x in XC])
    g = em.loaded_line_parameters(reg, SUB, P * UM, floating_islands=False)
    np.testing.assert_allclose(g.C, islands.C_grounded, rtol=1e-8)
    assert g.island_potentials.size == 0
    # stubs drawn on their own layer but touching the ground are not floating
    stubs = {"stub": [R(x - 4, 15, x + 4, 25) for x in XC]}
    mm = MaterialMap([("m", "metal | stub")], {"m": Material(LS)})
    reg = _regions(_cpw(extra=stubs), mm, island_layers=["stub"])
    t = em.loaded_line_parameters(reg, SUB, P * UM)
    assert t.island_potentials.size == 0
    np.testing.assert_allclose(t.C, t.C_grounded)


# -- bridges -----------------------------------------------------------------------------------


def _xover(x, c, L_b):
    """A crossover at x joining the bottom and top grounds over the centre strip (2 µm high)."""
    return Bridge(R(x - 4, -c + 8, x + 4, -c + 16), R(x - 4, c - 16, x + 4, c - 8),
                  R(x - 2, -c + 12, x + 2, c - 12), 2 * UM, L_kinetic=L_b)


def _setback_line(L_b):
    """CPW (gap 6 µm) whose top ground is set back to a 20 µm gap over the middle 100 µm, with
    crossovers at x = ±75 µm (none for L_b None): the return redistributes between the grounds
    through the crossovers."""
    c = 41.0
    top = [(-HL, 11, -50, c), (-50, 25, 50, c), (50, 11, HL, c)]
    br = [] if L_b is None else [_xover(-75, c, L_b), _xover(75, c, L_b)]
    return em.loaded_line_parameters(_regions(_cpw(s=6, top=top, bridges=br)), SUB, P * UM)


@pytest.mark.unit
def test_crossovers_lower_the_inductance_monotonically():
    none = _setback_line(None)
    vals = [_setback_line(L_b) for L_b in (1e-6, 1e-9, 1e-10, 0.0)]
    tot = [v.L.sum() for v in vals]
    assert tot[0] == pytest.approx(none.L.sum(), rel=1e-5)     # a huge L_b is no bridge
    assert np.all(np.diff([none.L.sum()] + tot) < 0)
    assert tot[-1] < 0.998 * none.L.sum()
    # the two crossovers carry one loop current, out through one and back through the other
    ib = vals[-1].currents.I_bridge
    assert ib[0] == pytest.approx(-ib[1], rel=1e-8) and abs(ib[0]) > 0.02
    # stationarity: dL/dL_b = Σ I_b² (the first-order change of the currents does not count)
    eps = 1e-12
    d = (_setback_line(eps).L.sum() - tot[-1]) / eps
    assert d == pytest.approx(np.sum(ib**2), rel=2e-2)


# -- errors and the mode solver ----------------------------------------------------------------


@pytest.mark.unit
def test_errors():
    reg = _regions(_cpw())
    with pytest.raises(ValueError, match="grid lines"):
        em.loaded_line_parameters(reg, SUB, 30.5 * UM)
    with pytest.raises(ValueError, match="no whole period"):
        em.loaded_line_parameters(reg, SUB, 400 * UM)
    with pytest.raises(GeometryError, match="no island"):
        em.ModeSolver(reg, SUB)
    lay = _cpw()
    g = em.Grid.covering(lay.bbox(), UM, UM)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ras = em.rasterize(lay, g, MM)
        with pytest.raises(GeometryError, match="island is empty"):
            em.classify(ras)


@pytest.mark.unit
def test_cascade_of_a_uniform_line_is_nearly_matched(bare):
    """The interior periods of a uniform line, cascaded between ports at their own impedance,
    hardly reflect."""
    inner = slice(1, -1)
    z = bare.Z[inner]
    f = np.linspace(1e9, 8e9, 15)
    S = cascade_s_parameters(f, z, bare.period, bare.phase_velocity[inner], Z0=float(z.mean()))
    assert np.abs(S[:, 0, 0]).max() < 0.01
