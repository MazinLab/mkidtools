"""Benchmark the mkidtools.em mode solver against its runtime targets.

Run with ``python tools/bench_em.py`` (add ``--fine`` for the h = 0.25 µm case). Not part of the
test suite: timings depend on the machine and on the number of FFT threads
(``MKIDTOOLS_FFT_WORKERS``).

Cases, on the default lumped-element resonator of ``em.shapes.lekid`` (a ~234 µm cell):

1. kinetic-inductance mode at h = 1 µm and 0.5 µm, plus Richardson extrapolation (target ≤ 10 s);
2. the same at h = 0.25 µm (target ≤ 30 s, with ``--fine``);
3. points of an L_s sweep after the first solve, on the hybrid variant (target ≤ 1 s each);
4. the magnetic inductance on top of a kinetic-only solve at h = 0.5 µm.
"""

from __future__ import annotations

import argparse
import os
import time
import warnings

from mkidtools import em
from mkidtools.em._ops import fft_workers


def _regions(layout, mm, h):
    grid = em.detect_lattice(layout).max_spacing_grid(layout.bbox(), h)
    raster = em.rasterize(layout, grid, mm)
    return em.classify(
        raster, island_seed=layout.markers["island"], feedline_seed=layout.markers["feedline"]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fine", action="store_true", help="also run h = 0.25 µm")
    args = parser.parse_args()
    warnings.simplefilter("ignore", em.GeometryWarning)
    sub = em.Substrate(11.45)
    print(f"FFT threads: {fft_workers()}  (CPU cores: {os.cpu_count()})")

    lay = em.shapes.lekid()
    mm = em.MaterialMap.uniform(em.Material(10e-12, name="Hf"), ["metal"])
    rows = []
    fs, hs = [], []
    t_pair = 0.0
    for h in (1e-6, 0.5e-6) + ((0.25e-6,) if args.fine else ()):
        t0 = time.perf_counter()
        reg = _regions(lay, mm, h)
        mode = em.ModeSolver(reg, sub).solve(1)[0]
        dt = time.perf_counter() - t0
        if h >= 0.5e-6:
            t_pair += dt
        fs.append(mode.f_r)
        hs.append(h)
        rows.append((f"single, h = {h * 1e6:g} µm", dt, f"{reg.island.sum()} island cells, "
                     f"f = {mode.f_r / 1e9:.4f} GHz, {mode.iterations} iterations"))
    ext = em.richardson(hs[:2], fs[:2])
    rows.append(("single, h = 1 + 0.5 µm + Richardson", t_pair,
                 f"f = {ext.value / 1e9:.4f} GHz (target ≤ 10 s)"))

    solver = em.ModeSolver(_regions(lay, mm, 0.5e-6), sub)
    solver.solve(1)
    for mag in ("first-order", "self-consistent"):
        t0 = time.perf_counter()
        m = solver.solve(1, magnetics=mag)[0]
        rows.append((f"single, h = 0.5 µm, magnetics {mag}", time.perf_counter() - t0,
                     f"f = {m.f_r / 1e9:.4f} GHz, α = {m.alpha['Hf']:.4f} "
                     "(re-solve; kinetic-only modes cached)"))

    hyb = em.shapes.lekid(inductor_layer="ind", overlap=2e-6)
    mmh = em.MaterialMap(
        [("HfTa", "ind"), ("NbN", "metal")],
        {"HfTa": em.Material(18e-12), "NbN": em.Material(1.5e-12)},
    )
    t0 = time.perf_counter()
    mode = em.ModeSolver(_regions(hyb, mmh, 0.5e-6), sub).solve(1)[0]
    rows.append(("hybrid, h = 0.5 µm, first solve", time.perf_counter() - t0,
                 f"f = {mode.f_r / 1e9:.4f} GHz, α_HfTa = {mode.alpha['HfTa']:.4f}"))
    for ls in (14e-12, 16e-12, 20e-12, 22e-12):
        t0 = time.perf_counter()
        m = mode.with_sheet_inductance({"HfTa": ls})
        rows.append((f"hybrid sweep point L_s = {ls * 1e12:g} pH/sq", time.perf_counter() - t0,
                     f"f = {m.f_r / 1e9:.4f} GHz, {m.iterations} extra iterations (target ≤ 1 s)"))

    width = max(len(r[0]) for r in rows)
    for name, dt, note in rows:
        print(f"{name:<{width}}  {dt:7.2f} s   {note}")


if __name__ == "__main__":
    main()
