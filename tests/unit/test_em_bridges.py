"""Tests for bridges (straps above the plane between ground contacts) in mkidtools.em."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy import integrate

from mkidtools import em
from mkidtools.em import Bridge, Layout, Material, MaterialMap, find_bridges, shapes
from mkidtools.em._kernels import cell_inverse_distance, cell_inverse_distance_at_height
from mkidtools.em.coupling import coupling_q, feedline_cross_section, line_current
from mkidtools.em.electrostatics import Substrate
from mkidtools.em.errors import GeometryError
from mkidtools.em.magnetostatics import InductanceSolver
from mkidtools.em.shapes import rectangle

SUB = Substrate(11.45)
UM = 1e-6


def R(x0, y0, x1, y1):
    return rectangle(x0 * UM, y0 * UM, x1 * UM, y1 * UM)


def _quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


# -- two blocks joined by a strip and/or a bridge -------------------------------------------


def _blocks(*, strip: bool, bridges=(), ls_strip=1e-9, ls_block=1e-16):
    """Blocks A (0..20) and B (60..80) of low-L_s metal, optionally joined by a 10-square strip
    of high-L_s metal (20..60 × 8..12); an island far away (the solver needs one)."""
    layers = {"lo": [R(0, 0, 20, 20), R(60, 0, 80, 20)], "isl": [R(100, 100, 104, 104)]}
    if strip:
        layers["hi"] = [R(20, 8, 60, 12)]
    lay = Layout(layers, bridges=bridges)
    mm = MaterialMap([("hi", "hi"), ("lo", "lo | isl")],
                     {"hi": Material(ls_strip), "lo": Material(ls_block)})
    g = em.Grid.covering((0.0, 0.0, 104 * UM, 104 * UM), 1 * UM, 1 * UM)
    ras = em.rasterize(lay, g, mm)
    return _quiet(em.classify, ras, island_seed=(102 * UM, 102 * UM))


def _block_charges(reg, Q=1.0):
    """+Q spread over block A, −Q over block B (zero elsewhere)."""
    xc = reg.grid.x_centers[None, :] * np.ones(reg.grid.shape)
    yc = reg.grid.y_centers[:, None] * np.ones(reg.grid.shape)
    a = reg.ground & (xc < 20 * UM) & (yc < 20 * UM)
    b = reg.ground & (xc > 60 * UM) & (xc < 80 * UM) & (yc < 20 * UM)
    return Q * (a / a.sum() - b / b.sum())


def _side_bridge(**kw):
    """A bridge from block A to block B over a strap above them (not over any metal)."""
    return Bridge(R(4, 4, 12, 16), R(68, 4, 76, 16), R(8, 24, 72, 30), 0.0, **kw)


@pytest.mark.unit
def test_bridge_and_strip_share_the_current_by_their_kinetic_inductances():
    """With kinetic inductance dominating, the current divides between the strip (10 squares)
    and the bridge (5 squares) as 1/L: the bridge takes 2/3, and the energy is Q²·L₁L₂/(L₁ + L₂)."""
    ls = 1e-9
    for br in (_side_bridge(material="hi", n_squares=5.0), _side_bridge(L_kinetic=5 * ls)):
        reg = _blocks(strip=True, bridges=[br], ls_strip=ls)
        ind = InductanceSolver(reg, SUB, darwin=False)
        assert ind.n_loops == 1
        cur = ind.currents(_block_charges(reg), rtol=1e-11)
        assert cur.I_bridge[0] == pytest.approx(2 / 3, rel=2e-3)
        kin = cur.kinetic.sum() + cur.bridge_kinetic
        assert kin == pytest.approx(10 * 5 / 15 * ls, rel=2e-3)
        assert cur.magnetic < 2e-2 * kin            # a ~60 µm loop: tens of pH
        if br.material is not None:
            assert cur.bridge_kinetic == 0.0       # counted in its material
        else:
            assert cur.bridge_kinetic == pytest.approx(5 * ls * (2 / 3) ** 2, rel=5e-3)


@pytest.mark.unit
def test_divergence_with_bridges_matches_the_charges():
    reg = _blocks(strip=True, bridges=[_side_bridge(L_kinetic=3e-9)], ls_strip=1e-9)
    ind = InductanceSolver(reg, SUB)
    cur = ind.currents(_block_charges(reg), rtol=1e-11)
    div = cur.Ix[:, 1:] - cur.Ix[:, :-1] + cur.Iy[1:, :] - cur.Iy[:-1, :]
    inj = np.zeros(reg.grid.shape)
    rb = reg.bridges[0]
    inj[rb.contact_a] += cur.I_bridge[0] / rb.contact_a[0].size
    inj[rb.contact_b] -= cur.I_bridge[0] / rb.contact_b[0].size
    q = _block_charges(reg)
    # 1e-8: the kinetic solve's own floor for this 1e7 contrast of sheet inductances (the same
    # without the bridge)
    assert np.abs(div + inj - q)[reg.conductors].max() < 1e-8 * np.abs(q).max()


@pytest.mark.unit
def test_very_large_bridge_inductance_is_no_bridge():
    q_reg = _blocks(strip=True)
    q = _block_charges(q_reg)
    ref = InductanceSolver(q_reg, SUB).currents(q, rtol=1e-11)
    reg = _blocks(strip=True, bridges=[_side_bridge(L_kinetic=1e3)])
    cur = InductanceSolver(reg, SUB).currents(q, rtol=1e-11)
    assert abs(cur.I_bridge[0]) < 1e-9
    assert cur.total == pytest.approx(ref.total, rel=1e-7)


@pytest.mark.unit
def test_bridge_alone_carries_the_charge_between_separate_conductors():
    """Without the strip the blocks are separate conductors: the bridge joins them into one group
    (made neutral together), and carries the whole charge transfer."""
    reg = _blocks(strip=False, bridges=[_side_bridge(L_kinetic=2e-9)])
    ind = InductanceSolver(reg, SUB, darwin=False)
    assert ind.n_loops == 0                      # a tree: no loop, the transfer is fixed
    cur = ind.currents(_block_charges(reg), rtol=1e-11)
    assert cur.I_bridge[0] == pytest.approx(1.0, rel=1e-9)
    # net charge on one block is shared with the other through the bridge, not removed per block
    q = np.zeros(reg.grid.shape)
    q[reg.bridges[0].contact_a] = 1.0
    Ix, Iy, Ib = ind.particular(q, return_bridges=True)
    assert Ib[0] == pytest.approx(0.5 * q.sum(), rel=1e-9)


@pytest.mark.unit
def test_bridge_in_the_plane_reproduces_a_drawn_strip():
    """A bridge at height 0 whose strap lies where a strip would be drawn, with the same squares,
    stores about the same energy as the drawn strip (the overlay extends into the contacts)."""
    ls = 1e-12
    drawn = _blocks(strip=True, ls_strip=ls, ls_block=1e-15)
    q = _block_charges(drawn)
    e_drawn = InductanceSolver(drawn, SUB).currents(q, rtol=1e-11).total
    br = find_bridges([R(16, 8, 64, 12)], [R(16, 8, 20, 12), R(60, 8, 64, 12)], height=0.0,
                      material="hi")
    assert br[0].n_squares == pytest.approx(10.0)
    bridged = _blocks(strip=False, bridges=br, ls_strip=ls, ls_block=1e-15)
    cur = InductanceSolver(bridged, SUB).currents(q, rtol=1e-11)
    assert cur.I_bridge[0] == pytest.approx(1.0, rel=1e-9)
    assert cur.total == pytest.approx(e_drawn, rel=0.05)
    # raising the strap weakens its coupling to the blocks' currents, continuously from z = 0
    lifted = [Bridge(b.contact_a, b.contact_b, b.strap, 1e-9, material="hi", n_squares=10.0)
              for b in br]
    cur_z = InductanceSolver(_blocks(strip=False, bridges=lifted, ls_strip=ls, ls_block=1e-15),
                             SUB).currents(q, rtol=1e-11)
    assert cur_z.total == pytest.approx(cur.total, rel=1e-3)


# -- the lekid with a strap across its open cutout ---------------------------------------------


MM = MaterialMap.uniform(Material(10e-12, name="Hf"), ["metal"])


def _lekid_strap(**kw):
    """A strap from the left ground arm to the right one across the cutout's opening (the broken
    rail below the feedline), 2 µm above the plane."""
    return Bridge(R(-10, 116, -2, 122), R(156, 116, 164, 122), R(-10, 116, 164, 122), 2 * UM, **kw)


def _lekid_mode(bridges=(), window_exchange=False):
    lay = shapes.lekid()
    lay = Layout({n: lay.polygons(n) for n in lay.layer_names}, markers=lay.markers,
                 bridges=bridges)
    return em.solve_layout(lay, MM, SUB, 2 * UM, magnetics="first-order",
                           window_exchange=window_exchange)[0]


@pytest.mark.unit
def test_operator_is_symmetric_and_the_solution_minimises_the_energy():
    mode = _lekid_mode([_lekid_strap(L_kinetic=50e-12)])
    ind = mode._solver._ind
    assert ind.n_loops == 1
    n = ind.n_classes + ind.n_loops
    rng = np.random.default_rng(1)
    x, y = rng.standard_normal(n), rng.standard_normal(n)
    assert x @ ind._apply_bridged(y) == pytest.approx(y @ ind._apply_bridged(x), rel=1e-9)
    cur = ind.currents(mode.sigma * mode.regions.grid.cell_area, rtol=1e-11)
    sol = (cur.Ix, cur.Iy, cur.I_bridge)
    U = cur.kinetic.sum() + cur.bridge_kinetic + cur.magnetic
    assert ind.energy_inner(sol, sol) == pytest.approx(U, rel=1e-10)
    for _ in range(3):
        dx, dy, db = ind._unknowns_to_currents(1e-3 * rng.standard_normal(n) * np.abs(cur.Ix).max())
        pert = (cur.Ix + dx, cur.Iy + dy, cur.I_bridge + db)
        assert ind.energy_inner(pert, pert) > U


@pytest.mark.unit
def test_strap_across_the_broken_rail_weakens_inductive_coupling_monotonically():
    base = coupling_q(_lekid_mode(), ground="free")
    huge = coupling_q(_lekid_mode([_lekid_strap(L_kinetic=1e3)]), ground="free")
    assert huge.Q_c_inductive == pytest.approx(base.Q_c_inductive, rel=1e-5)
    assert huge.Q_c_capacitive == pytest.approx(base.Q_c_capacitive, rel=1e-12)
    qind = [coupling_q(_lekid_mode([_lekid_strap(L_kinetic=L)]), ground="free").Q_c_inductive
            for L in (1e-9, 100e-12, 0.0)]
    assert base.Q_c_inductive < qind[0] < qind[1] < qind[2]
    assert qind[2] > 1.5 * base.Q_c_inductive


@pytest.mark.unit
def test_line_current_with_bridges_is_conserved():
    mode = _lekid_mode([_lekid_strap(L_kinetic=50e-12)])
    reg, ind = mode.regions, mode._solver._ind
    xs = feedline_cross_section(reg, SUB.eps_eff)
    jx, jy, jb = line_current(ind, reg, xs, return_bridges=True)
    div = jx[:, 1:] - jx[:, :-1] + jy[1:, :] - jy[:-1, :]
    rb = reg.bridges[0]
    div[rb.contact_a] += jb[0] / rb.contact_a[0].size
    div[rb.contact_b] -= jb[0] / rb.contact_b[0].size
    assert np.abs(div).max() < 1e-9
    assert jx[:, 0][reg.feedline[:, 0]].sum() == pytest.approx(1.0, rel=1e-6)


@pytest.mark.unit
def test_bridge_energy_counts_in_alpha_and_bridge_fraction():
    by_mat = _lekid_mode([_lekid_strap(material="Hf", n_squares=20.0)])
    fixed = _lekid_mode([_lekid_strap(L_kinetic=20 * 10e-12)])
    assert by_mat.f_r == pytest.approx(fixed.f_r, rel=1e-9)
    assert by_mat.bridge_fraction == 0.0 and fixed.bridge_fraction > 0
    assert by_mat.alpha["Hf"] == pytest.approx(fixed.alpha["Hf"] + fixed.bridge_fraction, rel=1e-9)
    for m in (by_mat, fixed):
        total = sum(m.alpha.values()) + m.magnetic_fraction + m.bridge_fraction
        assert total == pytest.approx(1.0, rel=1e-12)
        assert m.bridge_currents.shape == (1,)


@pytest.mark.unit
def test_tied_grounds_with_bridges():
    """With the ground tied to the window walls the bridged arms are open conductors: the strap
    forms a loop through the outside and still runs."""
    mode = _lekid_mode([_lekid_strap(L_kinetic=50e-12)], window_exchange="ground")
    r = coupling_q(mode, ground="tied")
    assert np.isfinite(r.Q_c) and mode._solver._ind.n_loops == 1


# -- geometry ---------------------------------------------------------------------------------


@pytest.mark.unit
def test_height_kernel_matches_quadrature():
    hx, hy = 0.25 * UM, 0.5 * UM
    for X, Y, z in [(0.0, 0.0, 1 * UM), (0.3 * UM, -0.7 * UM, 0.4 * UM), (3 * UM, 2 * UM, 1 * UM)]:
        def f(y, x, X=X, Y=Y, z=z):
            return 1 / np.sqrt((X - x) ** 2 + (Y - y) ** 2 + z**2)

        num, _ = integrate.dblquad(f, -hx / 2, hx / 2, -hy / 2, hy / 2, epsabs=0, epsrel=1e-11)
        exact = float(cell_inverse_distance_at_height(X, Y, hx, hy, z))
        assert exact == pytest.approx(num, rel=1e-9)
    X, Y = np.meshgrid(np.arange(-3, 4) * hx, np.arange(-3, 4) * hy)
    assert np.allclose(cell_inverse_distance_at_height(X, Y, hx, hy, 0.0),
                       cell_inverse_distance(X, Y, hx, hy), rtol=1e-12)


@pytest.mark.unit
def test_find_bridges_and_layout_plumbing():
    straps = [R(0, 0, 8, 56), R(100, 0, 156, 8)]
    contacts = [R(1.5, 2, 6.5, 17), R(1.5, 39, 6.5, 54), R(102, 1.5, 117, 6.5),
                R(139, 1.5, 154, 6.5)]
    br = find_bridges(straps, contacts, height=1 * UM, material="HfTa")
    assert [b.n_squares for b in br] == pytest.approx([22 / 8, 22 / 8])
    lay = Layout({"m": [R(0, 0, 1, 1)]}, bridges=br)
    t = lay.translated(5 * UM, 0.0)
    assert len(t.bridges) == 2 and t.bridges[0].strap[:, 0].min() == pytest.approx(5 * UM)
    assert len(lay.merged(t).bridges) == 4 and "bridges=2" in repr(lay)
    al = br[0].with_kinetic_inductance(0.0)
    assert al.L_kinetic == 0.0 and al.material is None
    with pytest.raises(ValueError, match="expected 2"):
        find_bridges([R(0, 0, 8, 56)], contacts[:1], height=0.0, material="x")
    with pytest.raises(ValueError, match="either"):
        find_bridges(straps, contacts, height=0.0)
    with pytest.raises(ValueError, match="rectangle"):
        Bridge(R(0, 0, 1, 1), R(2, 0, 3, 1), np.array([[0, 0], [1e-6, 0], [0, 1e-6]]), 0.0,
               L_kinetic=0.0)
    with pytest.raises(ValueError, match="either"):
        Bridge(R(0, 0, 1, 1), R(2, 0, 3, 1), R(0, 0, 3, 1), 0.0)
    with pytest.raises(ValueError, match="height"):
        Bridge(R(0, 0, 1, 1), R(2, 0, 3, 1), R(0, 0, 3, 1), -1.0, L_kinetic=0.0)


@pytest.mark.unit
def test_bridge_contact_errors():
    with pytest.raises(GeometryError, match="covers no metal"):
        _blocks(strip=True, bridges=[Bridge(R(30, 30, 34, 34), R(68, 4, 76, 16), R(30, 30, 72, 34),
                                            0.0, L_kinetic=0.0)])
    with pytest.raises(GeometryError, match="material"):
        _blocks(strip=True, bridges=[_side_bridge(material="nope", n_squares=1.0)])
    # a contact on the island
    with pytest.raises(GeometryError, match="island or the feedline"):
        _blocks(strip=True, bridges=[Bridge(R(100, 100, 104, 104), R(68, 4, 76, 16),
                                            R(70, 8, 102, 12), 0.0, L_kinetic=0.0)])
