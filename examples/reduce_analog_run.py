"""Reduce every photon-pulse run of an analog-readout data root and summarise R per run.

This is the script version of tutorial 5, for full datasets. It

1. inventories the data root with ``build_manifest`` (one sub-folder per data set, files paired
   by timestamp) and keeps the pulse runs that are not excluded and whose tone is one of the
   resonators you name;
2. fits each paired sweep once with ``fit_s21(mixer=True, nonlinear=True, quadratic_gain=True,
   iq_offset=...)`` and caches the resulting ``LoopParams`` as JSON in ``<out>/loops/``, so a
   second run of the script reuses them (``--refit`` fits again);
3. reduces the pulse runs in parallel worker processes with ``reduce_tasks``, writing the
   products of each run to ``<out>/<dataset>/<stamp>.npz`` and ``.json``;
4. calibrates the energies of each operating point (data set, resonator, sweep, attenuation)
   through the median responses of its lines, and writes ``<out>/summary.csv`` with one row per
   run: median response, calibrated median energy, the KDE resolving power R = E/ΔE with a
   bootstrap error, and the noise-limited R of the filter.

For measured data, ``--relative-masks`` scales the mask windows to each run's pulse depth and
noise, and ``--windowed`` keeps a background of events at other energies (dark counts that pass
the masks) out of the line medians and widths.

Example::

    python examples/reduce_analog_run.py /path/to/data_root --resonator A=4.5e9 \
        --out reduced/ --workers 4

Try it on synthetic data first::

    python -c "from mkidtools.simulate import write_analog_run; write_analog_run('demo_root')"
    python examples/reduce_analog_run.py demo_root --resonator A=4.5e9 --out demo_reduced

Run ``python examples/reduce_analog_run.py --help`` for all options. The pulse analysis follows
N. Zobrist's mkidcalculator (https://github.com/zobristnicholas/mkidcalculator). Scripts that
start worker processes must keep their work under ``if __name__ == "__main__":``, as below; see
docs/how-to/parallel.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np

from mkidtools.fitting import fit_s21
from mkidtools.io.analog_readout import build_manifest, read_sweep
from mkidtools.pulses import LoopParams, ReductionSettings, load_products, make_calibration
from mkidtools.pulses.calibration import (
    bootstrap_R,
    kde_fwhm_fast,
    noise_limited_R,
    windowed_medians,
)
from mkidtools.pulses.driver import ReductionTask, reduce_tasks
from mkidtools.pulses.metrics import RelativeMaskRule

SUMMARY_COLUMNS = [
    "dataset", "stamp", "resonator", "wavelength_nm", "energy_eV", "attenuation_dB",
    "T_setpoint_mK", "tone_GHz", "filter", "filter_length", "n_records", "n_masked",
    "median_response", "E_median_eV", "R_kde", "R_kde_err", "R_noise", "calibration",
    "n_lines", "products",
]  # fmt: skip


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("root", type=Path, help="data root: one sub-folder per analog-readout data set")
    ap.add_argument(
        "--resonator",
        action="append",
        required=True,
        metavar="LABEL=FREQ",
        help="resonator label and approximate frequency [Hz], e.g. A=4.5e9 "
        "(repeatable; runs at other tones are skipped)",
    )
    ap.add_argument(
        "--dataset",
        action="append",
        help="only reduce runs of this data-set folder (repeatable; default: all)",
    )
    ap.add_argument(
        "--sweep-dir",
        action="append",
        default=[],
        help="extra folder searched for a run's sweep (build_manifest sweep_dirs)",
    )
    ap.add_argument("--out", type=Path, default=Path("reduced"), help="output directory")
    ap.add_argument("--workers", type=int, default=2, help="worker processes (default 2)")
    ap.add_argument(
        "--filter",
        default="a_phase",
        help="response used for the calibration and R: a_phase, a_2d, b_Xqp, b_2d, ... "
        "(default a_phase)",
    )
    ap.add_argument(
        "--calibration",
        default=None,
        choices=["linear", "quad", "spline", "loglog"],
        help="calibration kind (default: quad with two or more lines, else linear)",
    )
    ap.add_argument(
        "--relative-masks",
        action="store_true",
        help="scale the mask windows to each run's pulse depth and noise "
        "(RelativeMaskRule); use when the pulses are much deeper or shallower "
        "than 0.8-2.5 rad",
    )
    ap.add_argument(
        "--windowed",
        action="store_true",
        help="take each line's median and width only over the events whose calibrated energy "
        "is within [0.53, 1.67] x E of the line (windowed_medians), against a background of "
        "other-energy events (requires two or more lines)",
    )
    ap.add_argument("--chunk", type=int, default=500, help="records per block (memory)")
    ap.add_argument("--n-boot", type=int, default=100, help="bootstrap replicates of R")
    ap.add_argument("--refit", action="store_true", help="fit the sweeps again (ignore the cache)")
    ap.add_argument(
        "--skip-existing",
        action="store_true",
        help="do not reduce runs whose products already exist",
    )
    return ap.parse_args()


def parse_resonators(items: list[str]) -> dict[str, float]:
    out = {}
    for item in items:
        label, sep, freq = item.partition("=")
        if not sep:
            raise SystemExit(f"--resonator expects LABEL=FREQ, got {item!r}")
        out[label.strip()] = float(freq)
    return out


def loop_for_sweep(sweep_path: str, cache_dir: Path, refit: bool) -> LoopParams:
    """Fit the sweep (or read the cached fit) and return its LoopParams."""
    sp = Path(sweep_path)
    cache = cache_dir / f"{sp.parent.name}__{sp.stem}.json"
    if cache.is_file() and not refit:
        d = json.loads(cache.read_text())
        return LoopParams(**d["loop"])
    sw = read_sweep(sp)
    fit = fit_s21(
        sw.to_sweep_data(), mixer=True, nonlinear=True, quadratic_gain=True, iq_offset=sw.iq_offset
    )
    loop = LoopParams.from_package(fit.params, source=f"fit_s21 of {sp.name}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    summary = {"f_r": fit.f_r, "Q_i": fit.Q_i, "Q_c": fit.Q_c, "redchi": fit.redchi,
               "nonlinear": bool(fit.nonlinear), "success": bool(fit.success)}  # fmt: skip
    cache.write_text(json.dumps({"loop": loop.to_dict(), "fit": summary}, indent=1))
    print(f"  fitted {sp.parent.name}/{sp.name}: f_r = {fit.f_r / 1e9:.6f} GHz, "
          f"Q_i = {fit.Q_i:.3g}, Q_c = {fit.Q_c:.3g}, redchi = {fit.redchi:.2f}")  # fmt: skip
    return loop


def plain(value):
    """JSON-friendly Python scalar of a manifest value."""
    if isinstance(value, (np.generic,)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def main() -> None:
    args = parse_args()
    resonators = parse_resonators(args.resonator)
    man = build_manifest(args.root, resonators=resonators, sweep_dirs=args.sweep_dir)
    runs = man[(man.kind == "pulse") & ~man.exclude & (man.resonator != "unknown")]
    if args.dataset:
        runs = runs[runs.dataset.isin(args.dataset)]
    skipped = man[(man.kind == "pulse") & man.exclude]
    for row in skipped.itertuples():
        print(f"skipping {row.dataset}/{row.stamp}: {row.exclude_reason}")
    if runs.empty:
        raise SystemExit("no pulse runs to reduce")
    print(f"{len(runs)} pulse runs to reduce")

    settings = ReductionSettings(
        chunk=args.chunk, mask_rule=RelativeMaskRule() if args.relative_masks else None
    )
    loops = {p: loop_for_sweep(p, args.out / "loops", args.refit) for p in runs.sweep_path.unique()}
    tasks = []
    for row in runs.itertuples():
        stem = args.out / row.dataset / row.stamp
        if args.skip_existing and stem.with_suffix(".npz").is_file():
            continue
        tasks.append(
            ReductionTask(
                key=f"{row.dataset}/{row.stamp}",
                pulse_path=row.pulse_path,
                noise_path=row.noise_path,
                loop=loops[row.sweep_path],
                settings=settings,
                out_stem=str(stem),
                energy_eV=float(row.energy_eV),
                extra_meta={k: plain(v) for k, v in row._asdict().items() if k != "Index"},
            )
        )
    t0 = time.perf_counter()
    for res in reduce_tasks(tasks, n_workers=args.workers):
        status = "ok" if res["ok"] else "FAILED"
        print(f"  {res['key']}: {status} in {res['wall_s']:.1f} s")
        if not res["ok"]:
            print(res["error"])
    print(f"reduced {len(tasks)} runs in {time.perf_counter() - t0:.1f} s")

    set_key, _, filt = args.filter.partition("_")
    rows_out = []
    groups = runs.groupby(["dataset", "resonator", "sweep_path", "attenuation_dB"], sort=True)
    for _, group in groups:
        lines = []
        for row in group.sort_values("energy_eV").itertuples():
            stem = args.out / row.dataset / row.stamp
            if not stem.with_suffix(".npz").is_file():
                print(f"  no products for {row.dataset}/{row.stamp}")
                continue
            prod = load_products(stem)
            a, meta = prod.arrays, prod.meta
            keep = a["mask_final"] & ~a["is_prologue"]
            r = a[f"resp_{args.filter}"][keep].astype(float)
            r = r[np.isfinite(r)]
            var = float(meta["filter_variance"][set_key][filt])
            lines.append((row, r, var, meta, stem))
        lines = [ln for ln in lines if ln[1].size >= 20]
        if not lines:
            continue
        energies = [float(row.energy_eV) for row, *_ in lines]
        kind = args.calibration or ("quad" if len(lines) >= 2 else "linear")
        if args.windowed and len(lines) >= 2:
            medians, windows, _ = windowed_medians([ln[1] for ln in lines], energies, kind=kind)
            lines = [(row, r[w], *rest) for (row, r, *rest), w in zip(lines, windows, strict=True)]
        else:
            medians = [float(np.median(r)) for _, r, *_ in lines]
        cal = make_calibration(kind, medians, energies)
        for (row, r, var, meta, stem), med, e in zip(lines, medians, energies, strict=True):
            en = cal(r)
            R = e / kde_fwhm_fast(en)["fwhm"]
            boot = bootstrap_R(r, cal, e, args.n_boot) if args.n_boot > 0 else np.array([np.nan])
            rows_out.append({
                "dataset": row.dataset, "stamp": row.stamp, "resonator": row.resonator,
                "wavelength_nm": row.wavelength_nm, "energy_eV": e,
                "attenuation_dB": row.attenuation_dB, "T_setpoint_mK": row.T_setpoint_mK,
                "tone_GHz": row.tone_GHz, "filter": args.filter,
                "filter_length": meta["filter_length"], "n_records": meta["n_records"],
                "n_masked": int(r.size), "median_response": float(med),
                "E_median_eV": float(np.median(en)), "R_kde": R,
                "R_kde_err": float(np.nanstd(boot, ddof=1)) if boot.size > 1 else float("nan"),
                "R_noise": noise_limited_R(np.sqrt(var), cal, float(med), e),
                "calibration": kind + (" windowed" if args.windowed else ""),
                "n_lines": len(lines), "products": str(stem.with_suffix(".npz")),
            })  # fmt: skip

    args.out.mkdir(parents=True, exist_ok=True)
    out_csv = args.out / "summary.csv"
    with open(out_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows_out)
    print(f"wrote {out_csv}")
    for r in rows_out:
        print(f"  {r['dataset']}/{r['stamp']} {r['wavelength_nm']:.0f} nm: "
              f"E_med = {r['E_median_eV']:.3f} eV, R = {r['R_kde']:.1f} +/- {r['R_kde_err']:.1f} "
              f"(noise limit {r['R_noise']:.1f})")  # fmt: skip


if __name__ == "__main__":
    main()
