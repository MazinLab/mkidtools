"""Write GDS files and predictions for validating mkidtools.em against a full-wave simulator.

Run with ``python tools/export_em_validation_cases.py [--out DIR] [--quick]``. Needs the ``em``
extra (``gdstk``). For every case it writes ``<case>.gds`` and adds to ``predictions.json`` and
``README.md`` in ``DIR`` (default ``em_validation_cases/``, ignored by git):

- the GDS layer of each film and its sheet kinetic inductance [pH/sq];
- the substrate and the simulation set-up the predictions assume;
- the predicted resonance frequency, Q_c with its capacitive and inductive parts, α per material
  and the feedline Z₀, from two grids and their Richardson extrapolation.

The cases are parametric lumped-element resonators from :func:`mkidtools.em.shapes.lekid`, chosen so
that the comparison separates the physics:

- ``lekid_open``: the cutout opens into the feedline's slot (strong inductive coupling), at two
  sheet inductances (the frequency ratio checks α);
- ``lekid_open_gap8``: the same with an 8 µm coupling gap (weaker capacitive coupling);
- ``lekid_closed``: a ground strip closes the cutout (much weaker inductive coupling);
- ``lekid_double``: a doubled (bifilar) meander, whose legs carry equal and opposite currents;
- ``lekid_hybrid``: a two-film resonator (the active α).

The ground of every case reaches the edge of the layout on all four sides. The main predictions
assume it is shorted to the simulator's box walls there (grounds tied, the default of
``coupling_q``; the mode is solved with ``window_exchange="ground"``) and that the feedline ends
in matched ports of ``PORT_OHMS``. Q_c for a ground that is not connected
outside the layout is listed too: it differs because the inductive coupling depends on where the
feedline's return current can flow.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

from mkidtools import em

EPS_R = 11.45                      # silicon at low temperature
UM = 1e-6
GROUND = 160 * UM
PORT_OHMS = 50.0

CASES = {
    "lekid_open": {
        "shape": {},
        "films": [{"10 pH/sq": {"metal": 10.0}}, {"5 pH/sq": {"metal": 5.0}}],
        "note": "cutout open into the feedline's slot; coupling bar 4 µm from the feedline",
    },
    "lekid_open_gap8": {
        "shape": {"coupler_gap": 8 * UM},
        "films": [{"10 pH/sq": {"metal": 10.0}}],
        "note": "as lekid_open with an 8 µm coupling gap",
    },
    "lekid_closed": {
        "shape": {"closed_cutout": True},
        "films": [{"10 pH/sq": {"metal": 10.0}}],
        "note": "a 4 µm ground strip closes the cutout between the coupling bar and the feedline",
    },
    "lekid_double": {
        "shape": {"double_meander": True, "n_legs": 8, "leg_length": 36 * UM, "strand_gap": 1 * UM,
                  "n_fingers": 44},
        "films": [{"10 pH/sq": {"metal": 10.0}}],
        "note": "compact doubled (bifilar) meander, 8 pairs of 36 µm legs with strands 1 µm apart, "
                "below a bus cut between its terminals; 44-finger capacitor",
    },
    "lekid_hybrid": {
        "shape": {"inductor_layer": "ind", "overlap": 2 * UM},
        "films": [{"18/1.5 pH/sq": {"ind": 18.0, "metal": 1.5}}],
        "note": "inductor legs on layer 2 (low-gap film), everything else on layer 1",
    },
}
GDS_LAYERS = {"metal": 1, "ind": 2}


def _materials(films: dict[str, float]) -> em.MaterialMap:
    if set(films) == {"metal"}:
        return em.MaterialMap.uniform(em.Material(films["metal"] * 1e-12, name="metal"), ["metal"])
    # the inductor film wins where the two layers overlap
    rules = [(name, name) for name in ("ind", "metal") if name in films]
    return em.MaterialMap(rules, {k: em.Material(v * 1e-12, name=k) for k, v in films.items()})


def _predict(layout: em.Layout, films: dict[str, float], hs: tuple[float, ...]) -> dict:
    sub = em.Substrate(EPS_R)
    rows = []
    for h in hs:
        t0 = time.perf_counter()
        walls = em.solve_layout(layout, _materials(films), sub, h, magnetics="first-order",
                                window_exchange="ground")[0]
        c = em.coupling_q(walls, Z0=PORT_OHMS)                       # grounds tied (default)
        cf = em.coupling_q(walls, Z0=PORT_OHMS, ground="free")
        rows.append({
            "h_um": h / UM,
            "f_r_GHz": walls.f_r / 1e9,
            "Q_c": c.Q_c,
            "Q_c_capacitive": c.Q_c_capacitive,
            "Q_c_inductive": c.Q_c_inductive,
            "Q_c_ground_not_tied": cf.Q_c,
            "alpha": dict(walls.alpha),
            "L_geo_pH": walls.L_geo * 1e12,
            "line_Z0_ohm": em.feedline_cross_section(walls.regions, sub.eps_eff).Z0,
            "seconds": time.perf_counter() - t0,
        })
    ext = {}
    for key in ("f_r_GHz", "Q_c_capacitive", "Q_c_inductive", "Q_c_ground_not_tied"):
        ext[key] = em.richardson(hs, [r[key] for r in rows]).value
    ext["Q_c"] = 1.0 / (1.0 / ext["Q_c_capacitive"] + 1.0 / ext["Q_c_inductive"])
    return {"grids": rows, "extrapolated": ext}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("em_validation_cases"))
    parser.add_argument("--quick", action="store_true",
                        help="grids of 2 and 1 µm instead of 1 and 0.5")
    args = parser.parse_args()
    warnings.simplefilter("ignore", em.GeometryWarning)
    hs = (2 * UM, 1 * UM) if args.quick else (1 * UM, 0.5 * UM)
    args.out.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, case in CASES.items():
        layout = em.shapes.lekid(ground_width=GROUND, **case["shape"])
        layers = {k: v for k, v in GDS_LAYERS.items() if k in layout.layer_names}
        layout.to_gds(args.out / f"{name}.gds", layers, cell_name=name)
        x0, y0, x1, y1 = layout.bbox()
        results[name] = {"note": case["note"], "box_um": [(x1 - x0) / UM, (y1 - y0) / UM],
                         "runs": {}}
        for films_by_label in case["films"]:
            (label, films), = films_by_label.items()
            pred = _predict(layout, films, hs)
            results[name]["runs"][label] = {
                "sheet_inductance_pH_per_sq": {f"layer {GDS_LAYERS[k]} ({k})": v
                                               for k, v in films.items()},
                **pred,
            }
            e = pred["extrapolated"]
            print(f"{name:16s} {label:13s}: f_r {e['f_r_GHz']:.4f} GHz, Q_c {e['Q_c']:,.0f} "
                  f"(C {e['Q_c_capacitive']:,.0f}, L {e['Q_c_inductive']:,.0f}; "
                  f"ground not tied {e['Q_c_ground_not_tied']:,.0f})", flush=True)
    meta = {
        "substrate": f"semi-infinite, eps_r = {EPS_R}; metal a zero-thickness sheet on its surface",
        "ports_ohm": PORT_OHMS,
        "ground": "shorted to the box walls where it reaches the layout edge",
        "grids_um": [h / UM for h in hs],
        "extrapolation": "Richardson, first order in h, of f_r and of each Q_c part",
        "cases": results,
    }
    (args.out / "predictions.json").write_text(json.dumps(meta, indent=1))
    (args.out / "README.md").write_text(_readme(meta))
    print(f"wrote {args.out}/")


def _readme(meta: dict) -> str:
    lines = [
        "# Validation cases for mkidtools.em",
        "",
        "GDS files in µm, one cell each. Layer 1 is the main film (resonator, ground and",
        "feedline); layer 2, where present, is the inductor film of the hybrid case.",
        "",
        "## Suggested simulation set-up",
        "",
        f"- Substrate: silicon, ε_r = {EPS_R}, lossless. The predictions assume a semi-infinite",
        "  substrate and unbounded air, so use a thick substrate (≥ 500 µm) and a tall air layer",
        "  (≥ 1 mm), with free-space top and bottom covers if available.",
        "- Metal: zero-thickness sheets with the kinetic inductance listed per run (Sonnet: a",
        "  General metal with Ls in pH/sq, Rdc = Rrf = 0).",
        "- Box: the GDS bounding box, with the ground shorted to the box walls on all sides.",
        "- Ports: on the left and right walls at the feedline (it runs along x across the box),",
        f"  {meta['ports_ohm']:.0f} Ω, de-embedded to the walls. The predictions use",
        f"  Z₀ = {meta['ports_ohm']:.0f} Ω: the box is much shorter than a wavelength, so the",
        "  resonator sees the ports, whatever the line's own impedance (listed for reference).",
        "- Cell: 1 µm or finer (all features are on a 2 µm lattice). Simulator frequencies also",
        "  converge at first order in the cell size; two meshes allow an extrapolation.",
        "- Fit S21 near the resonance for f_r and Q_c (Q_i is infinite without loss).",
        "",
        "The last column is Q_c if the ground is not connected outside the layout (no box",
        "walls, no straps). It differs because the inductive coupling depends on where the",
        "feedline's return current can flow.",
        "",
        "## Cases and predictions",
        "",
        "| Case | Run (pH/sq) | Box [µm] | f_r [GHz] | Q_c | capacitive | inductive | α "
        "| line Z₀ [Ω] | Q_c, ground not tied |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, case in meta["cases"].items():
        bx, by = case["box_um"]
        for label, run in case["runs"].items():
            e = run["extrapolated"]
            fine = run["grids"][-1]
            alpha = ", ".join(f"{k} {v:.3f}" for k, v in fine["alpha"].items())
            lines.append(
                f"| `{name}` | {label} | {bx:.0f} × {by:.0f} | {e['f_r_GHz']:.4f} | "
                f"{e['Q_c']:,.0f} | {e['Q_c_capacitive']:,.0f} | {e['Q_c_inductive']:,.0f} | "
                f"{alpha} | {fine['line_Z0_ohm']:.1f} | {e['Q_c_ground_not_tied']:,.0f} |"
            )
    lines += [
        "",
        "Notes per case:",
        "",
        *[f"- `{n}`: {c['note']}." for n, c in meta["cases"].items()],
        "",
        f"Grids {meta['grids_um']} µm, {meta['extrapolation']}; the values on each grid are in",
        "`predictions.json`. α and the line Z₀ are from the finest grid.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
