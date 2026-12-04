"""Tests for mkidtools.em.coupling: the coupling quality factor."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from mkidtools import em
from mkidtools.em import Material, MaterialMap, shapes
from mkidtools.em.coupling import coupling_q, feedline_cross_section, line_current
from mkidtools.em.electrostatics import Substrate
from mkidtools.models import cpw

SUB = Substrate(11.45)
UM = 1e-6
MM = MaterialMap.uniform(Material(10e-12, name="Hf"), ["metal"])


@pytest.fixture(scope="module")
def lekid_mode():
    return em.solve_layout(shapes.lekid(), MM, SUB, 2 * UM, magnetics="first-order")[0]


@pytest.mark.unit
def test_feedline_cross_section_matches_cpw_formulas():
    w, s, gw = 10 * UM, 6 * UM, 30 * UM
    lay = shapes.cpw_line(100 * UM, w, s, gw)
    g = em.detect_lattice(lay).max_spacing_grid(lay.bbox(), 2 * UM)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reg = em.classify(em.rasterize(lay, g, MM), feedline_seed=(0.0, 0.0),
                          island_layers=[], island_seed=(0.0, 5 * UM + s + 1 * UM))
    xs = feedline_cross_section(reg, SUB.eps_eff)
    C = cpw.cpw_capacitance_per_length(w, s, SUB.eps_r, ground_width=gw)
    L = cpw.cpw_inductance_per_length(w, s, 10e-12, ground_width=gw).total
    assert xs.axis == 1
    assert xs.C_per_length == pytest.approx(C, rel=1e-4)
    assert xs.L_per_length == pytest.approx(L, rel=1e-3)
    assert pytest.approx(np.sqrt(L / C), rel=1e-3) == xs.Z0


@pytest.mark.unit
def test_line_current_is_conserved_and_carries_one_ampere(lekid_mode):
    reg = lekid_mode.regions
    ind = lekid_mode._solver._ind
    xs = feedline_cross_section(reg, SUB.eps_eff)
    jx, jy = line_current(ind, reg, xs)
    div = jx[:, 1:] - jx[:, :-1] + jy[1:, :] - jy[:-1, :]
    assert np.abs(div).max() < 1e-9
    feed_in = jx[:, 0][reg.feedline[:, 0]].sum()
    assert feed_in == pytest.approx(1.0, rel=1e-6)
    assert jx[:, 0].sum() == pytest.approx(0.0, abs=1e-9)          # the return in the ground
    assert jx[:, -1][reg.feedline[:, -1]].sum() == pytest.approx(1.0, rel=1e-6)


@pytest.mark.unit
def test_flux_does_not_depend_on_the_interior_completion(lekid_mode):
    """The mode's currents minimise the energy for its charges, so adding any divergence-free
    current inside the window to the line current leaves the linked flux unchanged."""
    reg = lekid_mode.regions
    ind = lekid_mode._solver._ind
    xs = feedline_cross_section(reg, SUB.eps_eff)
    jx, jy = line_current(ind, reg, xs)
    Ix, Iy = lekid_mode._faces

    def flux(ax, ay):
        return np.vdot(Ix, ind.Lkx * ax + ind._Mx(ax)) + np.vdot(Iy, ind.Lky * ay + ind._My(ay))

    rng = np.random.default_rng(0)
    dx, dy = ind._faces_from_vec(ind.Ct @ rng.standard_normal(ind.n_classes))
    scale = np.abs(jx).max()
    assert flux(jx + scale * dx, jy + scale * dy) == pytest.approx(flux(jx, jy), rel=1e-7, abs=0)


@pytest.mark.unit
def test_coupling_q_bookkeeping_and_scaling(lekid_mode):
    r = coupling_q(lekid_mode)
    assert 1 / r.Q_c == pytest.approx(1 / r.Q_c_capacitive + 1 / r.Q_c_inductive)
    omega = 2 * np.pi * lekid_mode.f_r
    assert r.Q_c_capacitive == pytest.approx(
        2 * lekid_mode.c / (omega * r.q_feedline**2 * r.Z0), rel=1e-12
    )
    assert r.feedline is not None and 20 < r.Z0 < 200
    r50 = coupling_q(lekid_mode, Z0=50.0)
    assert r50.feedline is None
    assert r50.Q_c_capacitive == pytest.approx(r.Q_c_capacitive * r.Z0 / 50.0)
    assert r50.Q_c_inductive == pytest.approx(r.Q_c_inductive * 50.0 / r.Z0)
    # a wider coupling gap weakens the capacitive coupling
    far = em.solve_layout(shapes.lekid(coupler_gap=8 * UM), MM, SUB, 2 * UM,
                          magnetics="first-order")[0]
    assert coupling_q(far).Q_c_capacitive > 2 * r.Q_c_capacitive
    # a kinetic-only mode works too (its currents on all metal are computed here)
    ki = em.solve_layout(shapes.lekid(), MM, SUB, 2 * UM)[0]
    rk = coupling_q(ki)
    assert np.isfinite(rk.Q_c) and rk.q_feedline == pytest.approx(r.q_feedline, rel=1e-6)


@pytest.mark.unit
def test_closed_cutout_weakens_both_couplings(lekid_mode):
    """With the cutout open into the slot, the coupling bar faces the feedline (and, untied, the
    lower ground's return current detours around the resonator); closing the cutout weakens both."""
    closed = em.solve_layout(shapes.lekid(closed_cutout=True), MM, SUB, 2 * UM,
                             magnetics="first-order")[0]
    ro, rc = coupling_q(lekid_mode), coupling_q(closed)
    assert rc.Q_c_capacitive > 10 * ro.Q_c_capacitive
    assert rc.Q_c_inductive > 2 * ro.Q_c_inductive


@pytest.mark.unit
def test_coupling_errors():
    lay = shapes.lekid()
    g = em.detect_lattice(lay).max_spacing_grid(lay.bbox(), 2 * UM)
    reg = em.classify(em.rasterize(lay, g, MM), island_seed=lay.markers["island"])
    with pytest.raises(ValueError, match="feedline"):
        feedline_cross_section(reg, SUB.eps_eff)


@pytest.mark.unit
def test_ground_tied_to_the_window_edge():
    """With the ground joined at the window edge (a simulator's box walls), the line current's
    return path inside the window does not matter: the flux is the same with no ground return at
    all as with the cross-section's return profile in each ground piece."""
    from mkidtools.em.coupling import _edge_currents
    from mkidtools.em.magnetostatics import InductanceSolver

    mode = em.solve_layout(shapes.lekid(), MM, SUB, 2 * UM, magnetics="first-order",
                           window_exchange="ground")[0]
    reg, ind = mode.regions, mode._solver._ind
    assert ind.window_exchange == "ground"
    xs = feedline_cross_section(reg, SUB.eps_eff)
    jx, jy = line_current(ind, reg, xs)
    assert np.abs(jx[:, 0][~reg.feedline[:, 0]]).max() == 0          # no ground return at the edge
    Ix, Iy = mode._faces

    def flux(ax, ay):
        return np.vdot(Ix, ind.Lkx * ax + ind._Mx(ax)) + np.vdot(Iy, ind.Lky * ay + ind._My(ay))

    # a return in the ground: the edge profile in, each ground piece's share out, solved inside
    prof = _edge_currents(xs, reg.grid.y_edges)
    gnd = reg.ground[:, 0]
    q = np.zeros(reg.grid.shape)
    q[:, 0] = np.where(gnd, prof, 0.0)
    q[:, -1] = -np.where(reg.ground[:, -1], prof, 0.0)
    closed = InductanceSolver(reg, SUB)          # completes it inside each ground piece
    rx, ry = closed.particular(q)
    rx[:, 0], rx[:, -1] = q[:, 0], -q[:, -1]
    div = rx[:, 1:] - rx[:, :-1] + ry[1:, :] - ry[:-1, :]
    assert np.abs(div).max() < 1e-9 and rx[:, 0].sum() == pytest.approx(-1.0, rel=1e-6)
    assert abs(flux(rx, ry)) < 1e-6 * abs(flux(jx, jy))      # stationary: the return links none
    assert flux(jx + rx, jy + ry) == pytest.approx(flux(jx, jy), rel=1e-6, abs=0)
    r = coupling_q(mode)
    assert np.isfinite(r.Q_c) and r.ground == "tied"
    # the mode itself barely notices, and either ground treatment gives the same Q_c whichever
    # way the mode was solved (coupling_q recomputes the currents when they differ)
    free = em.solve_layout(shapes.lekid(), MM, SUB, 2 * UM, magnetics="first-order")[0]
    assert mode.f_r == pytest.approx(free.f_r, rel=1e-3)
    assert coupling_q(free).Q_c_inductive == pytest.approx(r.Q_c_inductive, rel=2e-3)
    rf = coupling_q(mode, ground="free")
    rff = coupling_q(free, ground="free")
    assert rff.Q_c_inductive == pytest.approx(rf.Q_c_inductive, rel=2e-3)
    # here the untied return current runs around the open cutout: much stronger coupling
    assert rf.Q_c_inductive < 0.6 * r.Q_c_inductive
    assert rf.Q_c_capacitive == pytest.approx(r.Q_c_capacitive, rel=1e-12)


@pytest.mark.unit
def test_window_exchange_values():
    lay = shapes.lekid()
    with pytest.raises(ValueError, match="window_exchange"):
        em.solve_layout(lay, MM, SUB, 2 * UM, window_exchange="walls")
    shorted = em.solve_layout(lay, MM, SUB, 2 * UM, magnetics="first-order",
                              window_exchange=True)[0]
    with pytest.raises(ValueError, match="shorts"):
        coupling_q(shorted)
    with pytest.raises(ValueError, match="ground must"):
        coupling_q(em.solve_layout(lay, MM, SUB, 2 * UM)[0], ground="walls")
