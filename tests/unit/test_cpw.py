"""Tests for mkidtools.models.cpw: conformal-mapping CPW formulas and the thin-film line solver."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.special as sp
from hypothesis import given, settings
from hypothesis import strategies as st

from mkidtools.models import cpw

MU0, EPS0 = cpw.MU0, cpw.EPS0
C_LIGHT = 1.0 / np.sqrt(MU0 * EPS0)


@pytest.mark.unit
def test_elliptic_ratio_reciprocal_and_symmetric_point():
    for k in (1e-6, 0.1, 0.4545, 0.9, 1 - 1e-9):
        kp = np.sqrt((1 - k) * (1 + k))
        assert cpw.elliptic_ratio(k) * cpw.elliptic_ratio(kp, k) == pytest.approx(1.0, rel=1e-12)
    assert cpw.elliptic_ratio(1 / np.sqrt(2)) == pytest.approx(1.0, rel=1e-14)
    with pytest.raises(ValueError):
        cpw.elliptic_ratio(1.0)


@pytest.mark.unit
def test_modulus_limits():
    w, s = 10e-6, 6e-6
    k, kp = cpw.cpw_modulus(w, s)
    assert k == pytest.approx(5 / 11) and kp == pytest.approx(np.sqrt(1 - (5 / 11) ** 2))
    # finite ground tends to infinite ground; Ghione-Naldi form
    a, b, g = 5e-6, 11e-6, 30e-6
    c = b + g
    kg, _ = cpw.cpw_modulus(w, s, ground_width=g)
    assert kg == pytest.approx((a / b) * np.sqrt((1 - b**2 / c**2) / (1 - a**2 / c**2)))
    assert cpw.cpw_modulus(w, s, ground_width=1.0)[0] == pytest.approx(k, rel=1e-9)
    # thick substrates tend to the semi-infinite modulus
    for kind in ("finite", "backed"):
        assert cpw.cpw_modulus(w, s, substrate=kind, thickness=1.0)[0] == pytest.approx(k, rel=1e-8)
    with pytest.raises(ValueError):
        cpw.cpw_modulus(w, s, substrate="finite")
    with pytest.raises(ValueError):
        cpw.cpw_modulus(w, s, substrate="nonsense", thickness=1e-3)


@pytest.mark.unit
def test_capacitance_forms():
    w, s, er = 10e-6, 6e-6, 11.45
    k, kp = cpw.cpw_modulus(w, s)
    semi = cpw.cpw_capacitance_per_length(w, s, er)
    expected = 2 * EPS0 * (1 + er) * sp.ellipk(k**2) / sp.ellipk(kp**2)
    assert semi == pytest.approx(expected, rel=1e-12)
    for kind in ("finite", "backed"):
        thick = cpw.cpw_capacitance_per_length(w, s, er, substrate=kind, thickness=0.1)
        assert thick == pytest.approx(semi, rel=1e-6)
    # a finite slab of vacuum is just vacuum
    vac = cpw.cpw_capacitance_per_length(w, s, 1.0, substrate="finite", thickness=20e-6)
    assert vac == pytest.approx(4 * EPS0 * cpw.elliptic_ratio(k, kp), rel=1e-12)
    # a thin substrate lowers C (no backplane) or raises it (backplane)
    assert cpw.cpw_capacitance_per_length(w, s, er, substrate="finite", thickness=5e-6) < semi
    assert cpw.cpw_capacitance_per_length(w, s, er, substrate="backed", thickness=5e-6) > semi


@pytest.mark.unit
def test_geometric_inductance_is_tem_dual_of_vacuum_capacitance():
    w, s = 10e-6, 6e-6
    L = cpw.cpw_geometric_inductance_per_length(w, s)
    C_vac = cpw.cpw_capacitance_per_length(w, s, 1.0)
    assert L * C_vac == pytest.approx(1 / C_LIGHT**2, rel=1e-12)
    k, kp = cpw.cpw_modulus(w, s)
    assert pytest.approx(MU0 / 4 / cpw.elliptic_ratio(k, kp), rel=1e-12) == L
    # a backplane lowers the inductance (image currents)
    assert cpw.cpw_geometric_inductance_per_length(w, s, substrate="backed", thickness=5e-6) < L


@pytest.mark.unit
@pytest.mark.parametrize(
    "w,s,g", [(10e-6, 6e-6, 100e-6), (2e-6, 1e-6, 30e-6), (1e-6, 20e-6, 300e-6)]
)
def test_thin_film_solver_perfect_screening_matches_conformal_map(w, s, g):
    exact = cpw.cpw_geometric_inductance_per_length(w, s, ground_width=g)
    res = cpw.cpw_inductance_per_length(w, s, 0.0, ground_width=g)
    assert res.total == pytest.approx(exact, rel=5e-5)
    assert res.kinetic == 0.0


@pytest.mark.unit
def test_thin_film_solver_uniform_current_limit():
    w, s, g, Ls = 10e-6, 6e-6, 100e-6, 1e-6     # Pearl length ~ 1.6 m: current uniform
    res = cpw.cpw_inductance_per_length(w, s, Ls, ground_width=g)
    assert res.kinetic == pytest.approx(Ls * (1 / w + 1 / (2 * g)), rel=1e-6)
    assert res.kinetic_fraction == pytest.approx(1.0, abs=1e-5)


@pytest.mark.unit
def test_thin_film_solver_small_pearl_length_log_coefficient():
    """For Λ → 0 the kinetic inductance is L_s [b/(4aK(k)²(b−a))] ln(1/Λ) + const."""
    w, s = 10e-6, 6e-6
    a, b = w / 2, w / 2 + s
    coef = b / (4 * a * sp.ellipk((a / b) ** 2) ** 2 * (b - a))
    vals = []
    for lam_over_a in (1e-5, 1e-4):
        Ls = lam_over_a * a * MU0 / 2
        res = cpw.cpw_inductance_per_length(w, s, Ls, ground_width=1000 * (w + 2 * s))
        vals.append(res.kinetic / Ls)
    slope = (vals[0] - vals[1]) / np.log(10)
    assert slope == pytest.approx(coef, rel=5e-3)


@pytest.mark.unit
def test_thin_film_solver_current_normalisation_and_symmetry():
    res = cpw.cpw_inductance_per_length(10e-6, 6e-6, 2e-12, ground_width=50e-6)
    sig = res.conductor == 1
    assert np.sum(res.K[sig] * res.width[sig]) == pytest.approx(1.0, rel=1e-12)
    assert np.sum(res.K[~sig] * res.width[~sig]) == pytest.approx(-1.0, rel=1e-12)
    # centre-strip current is even in x
    xs, Ks = res.x[sig], res.K[sig]
    assert np.interp(-xs[::-1], xs, Ks) == pytest.approx(Ks[::-1], rel=1e-6)
    assert res.geometric + res.kinetic == pytest.approx(res.total)


@pytest.mark.unit
def test_thin_film_solver_validation():
    with pytest.raises(ValueError):
        cpw.thin_film_line_inductance([(0, 1e-6, 1)], 1e-12)
    with pytest.raises(ValueError):
        cpw.thin_film_line_inductance([(0, 1e-6, 1), (2e-6, 3e-6, 2)], 1e-12)
    with pytest.raises(ValueError):
        cpw.thin_film_line_inductance([(0, 1e-6, 1), (3e-6, 2e-6, -1)], 1e-12)
    with pytest.raises(ValueError):
        cpw.thin_film_line_inductance([(0, 1e-6, 1), (2e-6, 3e-6, -1)], -1e-12)


@pytest.mark.unit
@given(
    w=st.floats(1e-6, 30e-6),
    s=st.floats(1e-6, 30e-6),
    Ls=st.floats(1e-13, 1e-10),
)
@settings(max_examples=25, deadline=None)
def test_kinetic_inductance_only_adds_inductance(w, s, Ls):
    g = 20 * (w + 2 * s)
    geo = cpw.cpw_geometric_inductance_per_length(w, s, ground_width=g)
    res = cpw.cpw_inductance_per_length(w, s, Ls, ground_width=g)
    assert res.total > geo * (1 - 1e-4)
    assert 0 < res.kinetic_fraction < 1
    # more kinetic inductance: more total inductance, and at least as much magnetic inductance
    # (the current spreads away from the edges, away from the energy-minimising Meissner state)
    res2 = cpw.cpw_inductance_per_length(w, s, 2 * Ls, ground_width=g)
    assert res2.total > res.total
    assert res2.geometric >= res.geometric * (1 - 1e-6)


@pytest.mark.unit
def test_uniaxial_and_line_helpers():
    eps, t = cpw.uniaxial_substrate(9.3, 11.5, 430e-6)
    assert eps == pytest.approx(np.sqrt(9.3 * 11.5))
    assert t == pytest.approx(430e-6 * np.sqrt(9.3 / 11.5))
    assert cpw.uniaxial_substrate(9.3, 11.5)[1] is None
    L, C = 4e-7, 1.6e-10
    assert cpw.line_impedance(L, C) == pytest.approx(50.0)
    assert cpw.phase_velocity(L, C) == pytest.approx(1 / np.sqrt(L * C))
    assert cpw.quarter_wave_frequency(5e-3, L, C) == pytest.approx(1 / (4 * 5e-3 * np.sqrt(L * C)))


@pytest.mark.unit
@pytest.mark.parametrize(
    "s_um,Lm_gao,g_gao",
    [(0.6, 0.52e-6, 1.8e6), (1.5, 0.49e-6, 0.74e6), (3.0, 0.47e-6, 0.39e6), (6.0, 0.46e-6, 0.2e6)],
)
def test_thin_film_cpw_matches_gao_2008_fig_3_9(s_um, Lm_gao, g_gao):
    """Gao (2008) Fig. 3.9: L = L_m + g L_s fitted to Chang's variational code for 20 nm films,
    centre strip : gap = 3 : 2, L_s = 0..2.5 pH/sq. The legend gives two significant figures."""
    w = s_um * 1e-6
    gap = w * 2 / 3
    Ls = np.linspace(0.1e-12, 2.5e-12, 9)
    gw = 20 * (w + 2 * gap)
    L = [cpw.cpw_inductance_per_length(w, gap, x, ground_width=gw).total for x in Ls]
    g, Lm = np.polyfit(Ls, L, 1)
    assert Lm == pytest.approx(Lm_gao, rel=0.035)
    assert g == pytest.approx(g_gao, rel=0.03)
    # the fitted intercept exceeds the perfect-conductor inductance: it absorbs field penetration
    assert Lm > cpw.cpw_geometric_inductance_per_length(w, gap, ground_width=20 * (w + 2 * gap))
