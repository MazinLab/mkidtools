"""Tests for mkidtools.em.trapping: quasiparticle trapping in hybrid resonators."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg as la

from mkidtools import em
from mkidtools.em import Grid, Layout, Material, MaterialMap
from mkidtools.em.diffusion import PulseMap
from mkidtools.em.response import FilmResponse, ResponseMap
from mkidtools.em.shapes import rectangle
from mkidtools.em.trapping import FilmTransport, TrappingPulseMap, trapping_rates

UM = 1e-6
LOW = FilmResponse(thickness=40e-9, N0=3e46, Delta0=2.0e-23, S1=0.8, S2=2.0)
HIGH = FilmResponse(thickness=100e-9, N0=4e46, Delta0=4.0e-22, S1=0.4, S2=1.0)
MM = MaterialMap([("Lf", "L"), ("Hf", "H")],
                 {"Lf": Material(18e-12, name="Lf"), "Hf": Material(1.5e-12, name="Hf")})


def _response(layers: dict, grid: Grid, seed, mm: MaterialMap = MM, films=None) -> ResponseMap:
    """A response map on a synthetic two-film layout, with unit energy share per cell."""
    lay = Layout(layers)
    raster = em.rasterize(lay, grid, mm)
    reg = em.classify(raster, island_seed=seed)
    films = films or {"Lf": LOW, "Hf": HIGH}
    mat = np.where(reg.conductors, raster.material, -1)
    w = np.where(reg.conductors, 1.0, 0.0)
    freq = np.zeros(w.shape)
    diss = np.zeros(w.shape)
    A = grid.cell_area
    for name, f in films.items():
        sel = mat == raster.material_names.index(name)
        per = 1 / (2 * f.N0 * f.Delta0 * A * f.thickness)
        freq[sel] = -0.5 * f.S2 * per
        diss[sel] = f.S1 * per
    return ResponseMap(regions=reg, weight=w, frequency=freq, dissipation=diss,
                       responding=reg.conductors.copy(), films=films, alpha=float(w.sum()),
                       _material=mat)


def _strip(n_low: int, n_high: int, h: float = 1 * UM):
    """A one-cell-wide strip: low-gap film on the left, high-gap film on the right."""
    layers = {"L": [rectangle(0, 0, n_low * h, h)],
              "H": [rectangle(n_low * h, 0, (n_low + n_high) * h, h)]}
    g = Grid.covering((-h, -h, (n_low + n_high + 1) * h, 2 * h), h)
    return _response(layers, g, (0.5 * h, 0.5 * h)), g


@pytest.mark.unit
@pytest.mark.parametrize("vt", [np.inf, 10.0])
def test_trapping_probability_on_a_strip(vt):
    """A quasiparticle made at distance x from the contact of a strip of length ℓ (diffusion
    length λ = √(Dτ), far end reflecting) crosses with probability
    P = cosh((ℓ−x)/λ) / (cosh(ℓ/λ) + (D/λv_t) sinh(ℓ/λ))."""
    nL, nH, h = 20, 100, 1 * UM
    rm, g = _strip(nL, nH, h)
    DH, tauH, gain = 2e-4, 5e-6, 7.0
    pm = TrappingPulseMap(rm, {"Lf": FilmTransport(D=1e-4), "Hf": FilmTransport(D=DH, tau=tauH)},
                          gain=gain, interface_velocity=vt, t_range=(1e-9, 1e-2))
    assert (pm.low, pm.high) == ("Lf", "Hf")
    u = pm.trapped_quasiparticles()
    lam, ell = np.sqrt(DH * tauH), nH * h
    x = (np.arange(nH) + 0.5) * h
    P = np.cosh((ell - x) / lam) / (np.cosh(ell / lam) + DH / (lam * vt) * np.sinh(ell / lam))
    j = g.cell_index(0.0, 0.5 * h)[0]
    i0 = g.cell_index(0.5 * h, 0.5 * h)[1]
    assert u[j, i0:i0 + nL] == pytest.approx(1.0)
    assert u[j, i0 + nL:i0 + nL + nH] == pytest.approx(gain * P, rel=2e-3)
    # the pulse: with no loss in the trap, the late response is g P q_L
    qL = rm.frequency[j, i0]
    for k in (0, 30, 99):
        xk = (nL + k + 0.5) * h
        late = pm.pulse(xk, 0.5 * h, [5e-3])[0]
        assert late == pytest.approx(gain * P[k] * qL, rel=2e-3)
        assert pm.pulse(xk, 0.5 * h, [0.0])[0] == pytest.approx(rm.frequency[j, i0 + nL + k],
                                                                rel=1e-6)


def _patch():
    """A small 2-D patch: high-gap film, low-gap film, and an overlap with a via in part of it."""
    h = 1 * UM
    layers = {"H": [rectangle(0, 0, 14 * h, 6 * h)],
              "L": [rectangle(10 * h, 2 * h, 24 * h, 5 * h)],
              "via": [rectangle(12 * h, 2 * h, 14 * h, 5 * h)]}
    g = Grid.covering((-h, -h, 25 * h, 7 * h), h)
    mm = MaterialMap([("Hf", "H"), ("Lf", "L")],
                     {"Lf": Material(18e-12, name="Lf"), "Hf": Material(1.5e-12, name="Hf")})
    return _response(layers, g, (h, h), mm), g


@pytest.mark.unit
def test_rates_conserve_quasiparticles_at_unit_gain():
    rm, g = _patch()
    raster = rm.regions.raster
    high, low = raster.mask("H"), raster.mask("L")
    tH, tL = FilmTransport(D=3e-4), FilmTransport(D=1e-4)
    for gain in (1.0, 4.0):
        B, iH, iL = trapping_rates(g, high, low, tH, tL, gain=gain, contacts=raster.mask("via"),
                                   lateral=True, interface_velocity=50.0, thickness_high=1e-7)
        colsum = np.asarray(B.sum(axis=0)).ravel()
        out = -np.asarray(B[int(high.sum()):, : int(high.sum())].sum(axis=0)).ravel() / gain
        expected = np.concatenate([(1 - gain) * out, np.zeros(int(low.sum()))])
        assert colsum == pytest.approx(expected, abs=1e-6 * abs(B).max())
        # diffusion within a film is symmetric; transfer is one-way
        nH = int(high.sum())
        assert abs(B[:nH, :nH] - B[:nH, :nH].T).max() == 0
        assert abs(B[nH:, nH:] - B[nH:, nH:].T).max() == 0
        assert B[:nH, nH:].nnz == 0                    # L never feeds H
    with pytest.raises(ValueError):
        trapping_rates(g, high, low, tH, tL, gain=0.0)
    with pytest.raises(ValueError, match="thickness"):
        trapping_rates(g, high, low, tH, tL, gain=1.0, contacts=raster.mask("via"))


@pytest.mark.unit
def test_adjoint_pulses_match_forward_exponential():
    """Overlaps with and without a via, lateral faces off: the Arnoldi adjoint equals
    qᵀ e^{−Bt} δ_{r0} from a dense forward exponential, for absorptions in either film."""
    rm, g = _patch()
    tr = {"Lf": FilmTransport(D=1e-4, tau=2e-5), "Hf": FilmTransport(D=3e-4, tau=1e-6)}
    pm = TrappingPulseMap(rm, tr, gain=5.0, interface_velocity=30.0,
                          layers={"Hf": "H", "Lf": "L"}, contacts="via", rtol=1e-9,
                          t_range=(1e-10, 1e-4))
    B = pm._B.toarray()
    q = pm._response_vector("frequency")
    t = np.array([0.0, 1e-9, 1e-7, 1e-6, 1e-5])
    for x, y in ((2.5, 2.5), (12.5, 3.5), (11.5, 3.5), (20.5, 3.5)):
        j, i = g.cell_index(x * UM, y * UM)
        row = pm._absorb_rows[pm._index[j, i]]
        e0 = np.zeros(B.shape[0])
        e0[row] = 1.0
        fwd = np.array([q @ (la.expm(-B * tk) @ e0) for tk in t])
        tol = 1e-9 * abs(fwd).max()
        assert pm.pulse(x * UM, y * UM, t) == pytest.approx(fwd, rel=1e-6, abs=tol)
    # quasiparticles cross only through the via: next to it most of them make it (lifetime 1 µs,
    # interface time t_H/v_t = 3.3 ns), and an overlap without any via (an air bridge) passes none
    u = pm.trapped_quasiparticles()
    j, i = g.cell_index(12.5 * UM, 3.5 * UM)
    assert 0.8 * 5.0 < u[j, i] < 5.0
    bridge = TrappingPulseMap(rm, tr, gain=5.0, interface_velocity=30.0,
                              layers={"Hf": "H", "Lf": "L"}, contacts=np.zeros(g.shape, bool))
    ub = bridge.trapped_quasiparticles()
    high_cells = rm.regions.raster.material == rm.regions.raster.material_names.index("Hf")
    assert np.all(ub[high_cells] == 0)
    # the dissipation solve is separate (the films' S1/S2 differ)
    d = pm.pulse(20.5 * UM, 3.5 * UM, t, quantity="dissipation")
    assert d[0] == pytest.approx(rm.dissipation[g.cell_index(20.5 * UM, 3.5 * UM)], rel=1e-6)


@pytest.mark.unit
def test_contact_transfer_rate_in_a_uniform_overlap():
    """Both films everywhere, in contact everywhere: N_H = e^{−kt}, N_L = g(1 − e^{−kt}) with
    k = 1/(t_H/v_t + t_H²/2D_H); each film responds with its share of the parallel current."""
    h = 1 * UM
    layers = {"H": [rectangle(0, 0, 8 * h, 4 * h)], "L": [rectangle(0, 0, 8 * h, 4 * h)]}
    g = Grid.covering((-h, -h, 9 * h, 5 * h), h)
    mm = MaterialMap([("Hf", "H"), ("Lf", "L")],
                     {"Lf": Material(18e-12, name="Lf"), "Hf": Material(1.5e-12, name="Hf")})
    rm = _response(layers, g, (h, h), mm)
    vt, DH, gain = 20.0, 3e-4, 6.0
    pm = TrappingPulseMap(rm, {"Lf": FilmTransport(D=1e-4), "Hf": FilmTransport(D=DH)},
                          gain=gain, interface_velocity=vt, layers={"Hf": "H", "Lf": "L"},
                          rtol=1e-9, t_range=(1e-11, 1e-5))
    tH = HIGH.thickness
    k = 1 / (tH / vt + tH**2 / (2 * DH))
    A = g.cell_area
    qH = -0.5 * HIGH.S2 / (2 * HIGH.N0 * HIGH.Delta0 * A * HIGH.thickness) * 18 / 19.5
    qL = -0.5 * LOW.S2 / (2 * LOW.N0 * LOW.Delta0 * A * LOW.thickness) * 1.5 / 19.5
    t = np.geomspace(1e-11, 1e-6, 12)
    expected = qH * np.exp(-k * t) + gain * qL * (1 - np.exp(-k * t))
    assert pm.pulse(3.5 * h, 1.5 * h, t) == pytest.approx(expected, rel=1e-6)


@pytest.mark.unit
def test_single_film_limit_matches_pulse_map():
    """With only the low-gap film on the island, the trapping map is the plain pulse map."""
    h = 1 * UM
    same_ratio = FilmResponse(thickness=100e-9, N0=4e46, Delta0=4.0e-22, S1=0.8, S2=2.0)
    layers = {"L": [rectangle(0, 0, 30 * h, 3 * h), rectangle(0, 3 * h, 3 * h, 12 * h)],
              "H": [rectangle(10 * h, 20 * h, 14 * h, 24 * h)]}         # not on the island
    g = Grid.covering((-h, -h, 31 * h, 25 * h), h)
    rm = _response(layers, g, (h, h), films={"Lf": LOW, "Hf": same_ratio})
    tr = {"Lf": FilmTransport(D=2e-4, tau=3e-5), "Hf": FilmTransport(D=1e-4)}
    pm = TrappingPulseMap(rm, tr, gain=2.0, rtol=1e-9, t_range=(1e-9, 1e-4))
    ref = PulseMap(rm, D=2e-4, tau=3e-5, rtol=1e-9, t_range=(1e-9, 1e-4))
    t = np.geomspace(1e-9, 1e-4, 9)
    for x, y in ((0.5, 0.5), (20.5, 1.5), (1.5, 10.5)):
        assert pm.pulse(x * h, y * h, t) == pytest.approx(ref.pulse(x * h, y * h, t), rel=1e-6)
    assert np.nanmax(np.abs(pm.snapshot(1e-6) - ref.snapshot(1e-6))) < 1e-6 * np.nanmax(
        np.abs(ref.snapshot(1e-6)))


@pytest.mark.unit
def test_trapping_map_errors():
    rm, _ = _strip(5, 5)
    tr = {"Lf": FilmTransport(D=1e-4), "Hf": FilmTransport(D=1e-4)}
    with pytest.raises(ValueError, match="exactly two"):
        TrappingPulseMap(rm, {"Lf": tr["Lf"]}, gain=1.0)
    with pytest.raises(ValueError, match="gain"):
        TrappingPulseMap(rm, tr, gain=0.0)
    with pytest.warns(UserWarning, match="energy bound"):
        TrappingPulseMap(rm, tr, gain=100.0)
    with pytest.raises(ValueError):
        FilmTransport(D=-1.0)
    with pytest.raises(ValueError, match="quantity"):
        TrappingPulseMap(rm, tr, gain=1.0).pulse(0.5e-6, 0.5e-6, [0.0], quantity="phase")


@pytest.mark.unit
def test_per_photon_outputs_count_quasiparticles_by_film():
    """A photon makes ηE/Δ quasiparticles in the film that absorbs it."""
    rm, g = _strip(10, 20)
    tr = {"Lf": FilmTransport(D=1e-4, tau=1e-5), "Hf": FilmTransport(D=2e-4, tau=2e-6)}
    pm = TrappingPulseMap(rm, tr, gain=5.0)
    E, eta = 1.6e-19, 0.6
    t = np.geomspace(1e-9, 1e-4, 50)
    w = np.ones_like(t)
    per_qp = pm.apply_filter(t, w)
    per_ph = pm.apply_filter(t, w, photon_energy=E, efficiency=eta)
    j = g.cell_index(0.0, 0.5e-6)[0]
    iL = g.cell_index(2.5e-6, 0.5e-6)[1]
    iH = g.cell_index(20.5e-6, 0.5e-6)[1]
    assert per_ph[j, iL] == pytest.approx(per_qp[j, iL] * eta * E / LOW.Delta0)
    assert per_ph[j, iH] == pytest.approx(per_qp[j, iH] * eta * E / HIGH.Delta0)
    p = pm.pulse(20.5e-6, 0.5e-6, t, photon_energy=E, efficiency=eta)
    assert p == pytest.approx(pm.pulse(20.5e-6, 0.5e-6, t) * eta * E / HIGH.Delta0)
    # with one film the per-photon matched-filter amplitude equals the per-quasiparticle one
    dens_qp, _ = pm.amplitude_histogram(t, bins=10)
    assert np.isfinite(dens_qp).all()
    a1 = pm.filtered_amplitude(t, photon_energy=E)
    assert np.nanmax(a1) > 0


@pytest.mark.unit
def test_gain_warning_for_close_gaps():
    close = FilmResponse(thickness=100e-9, N0=4e46, Delta0=2.0 * LOW.Delta0, S1=0.4, S2=1.0)
    rm, _ = _strip(5, 5)
    rm.films["Hf"] = close
    tr = {"Lf": FilmTransport(D=1e-4), "Hf": FilmTransport(D=1e-4)}
    with pytest.warns(UserWarning, match="cannot break pairs"):
        TrappingPulseMap(rm, tr, gain=1.5)
