"""Build the optional tutorial-data folder from full measurement directories (read-only).

The tutorials run on simulated data; their optional real-data sections read a small folder
outside git that ``MKIDTOOLS_TUTORIAL_DATA`` points at (see docs/getting-started/tutorial-data.md).
This script builds that folder:

    <dst>/temperature_sweep/   a copy of a VNA temperature(-power) sweep directory, plus
                               ``metadata.yaml`` if ``--temperature-metadata`` is given;
    <dst>/analog_run/          a trimmed analog-readout run: one resonator at one operating point
                               (one sweep with its noise record and reference fit) and pulse runs at
                               several wavelengths, in the data-set folder ``<dataset-name>/``,
                               plus ``metadata.yaml`` (resonator labels and, if given, T_c);
    <dst>/README.txt           provenance: the sources and what was trimmed (assembled from
                               <dst>/.provenance_<dataset>.txt, so rebuilding one dataset
                               keeps the record of the other).

The analog run is trimmed so that it stays small:

- each pulse ``.npy`` keeps its first ``--n-pulses`` records (rewritten with a correct header,
  read through a memory map, never loaded whole), and ``n_pulses`` is rewritten in the pulse
  config yaml and in the npz metadata to match, because ``build_manifest`` excludes runs that
  store fewer pulses than configured (it takes them for aborted runs);
- each noise record keeps its first ``--noise-traces`` traces of ``--noise-samples`` samples
  (the pulse reduction needs rows at least as long as its longest filter, 1000 samples by
  default); the stored acquisition-side PSD is kept unchanged;
- sweeps, configs and the acquisition program's reference fit are copied (configs re-written
  only where ``n_pulses`` changes); logs are not copied.

The selection is automatic unless you pin it: the data set with the most usable pulse runs, the
resonator and operating point (sweep, attenuation) with the most wavelengths, and
``--n-wavelengths`` wavelengths spread over the available range. Nothing is written under the
source directories. Example::

    python tools/make_tutorial_data.py --src-temperature /data/vna_temperature_sweep \
        --src-analog /data/analog_root --dst ~/mkidtools-tutorial-data --n-pulses 2000 \
        --temperature-metadata temperature_metadata.yaml --analog-tc 1.2

Use ``--dry-run`` to print the selection without writing anything.
"""

from __future__ import annotations

import argparse
import datetime
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

from mkidtools.io.analog_readout import (
    AnalogPulseFile,
    build_manifest,
    read_pulse_config,
    read_reference_fit,
)

_PULSE_CFG_RE = re.compile(r"^config_pulse_(\d{6}_\d{6})\.yaml$")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--dst", type=Path, required=True, help="tutorial-data folder to build")
    ap.add_argument("--src-temperature", type=Path, help="VNA temperature-sweep directory to copy")
    ap.add_argument(
        "--temperature-metadata",
        type=Path,
        help="YAML copied to <dst>/temperature_sweep/metadata.yaml (e.g. T_c_K, "
        "input_attenuation_dB)",
    )
    ap.add_argument(
        "--src-analog",
        type=Path,
        help="analog-readout data root (one sub-folder per data set) or one data-set folder",
    )
    ap.add_argument("--n-pulses", type=int, default=2000, help="records kept per pulse run")
    ap.add_argument("--dataset", help="source data-set sub-folder (default: most usable runs)")
    ap.add_argument(
        "--resonator-freq",
        type=float,
        help="approximate frequency [Hz] of the resonator to keep (default: most wavelengths)",
    )
    ap.add_argument("--attenuation", type=float, help="readout attenuation [dB] to keep")
    ap.add_argument("--sweep-file", help="base name of the sweep (operating point) to keep")
    ap.add_argument(
        "--wavelengths",
        type=float,
        nargs="+",
        help="wavelengths [nm] to keep (default: --n-wavelengths spread over the range)",
    )
    ap.add_argument("--n-wavelengths", type=int, default=3, help="wavelengths kept (default 3)")
    ap.add_argument("--noise-traces", type=int, default=10, help="noise traces kept (default 10)")
    ap.add_argument(
        "--noise-samples", type=int, default=100_000, help="samples kept per noise trace"
    )
    ap.add_argument(
        "--dataset-name", default="run1", help="name of the trimmed data-set folder (default run1)"
    )
    ap.add_argument("--label", default="R1", help="resonator label in metadata.yaml (default R1)")
    ap.add_argument("--analog-tc", type=float, help="film T_c [K] written to analog_run/metadata")
    ap.add_argument("--dry-run", action="store_true", help="print the selection, write nothing")
    return ap.parse_args(argv)


# --------------------------------------------------------------------------- helpers
def _inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _human(n: float) -> str:
    """Byte count as a short string in MB (or KB below 0.1 MB)."""
    return f"{n / 1e6:.1f} MB" if n >= 1e5 else f"{n / 1e3:.1f} KB"


def _folder_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as d:
        return {k: d[k] for k in d.files}


def _tones(folder: Path) -> list[float]:
    """Readout tones [Hz] of the pulse runs in a data-set folder (from the config yamls)."""
    out = []
    for p in folder.glob("config_pulse_*.yaml"):
        if _PULSE_CFG_RE.match(p.name):
            out.append(read_pulse_config(p).tone)
    return out


def _resonator_labels(tones: list[float], tol: float = 5e6) -> dict[str, float]:
    """Cluster tones closer than ``tol`` [Hz] into labelled resonators."""
    labels: dict[str, float] = {}
    for f in sorted(tones):
        if not any(abs(f - g) <= tol for g in labels.values()):
            labels[f"R{len(labels) + 1}"] = f
    return labels


def _spread_pick(values: np.ndarray, n: int) -> list[int]:
    """Indices of n values spread evenly in 1/value (energy) between the extremes."""
    order = np.argsort(1.0 / values)
    e = 1.0 / values[order]
    targets = np.linspace(e[0], e[-1], min(n, e.size))
    picked: list[int] = []
    for t in targets:
        for j in np.argsort(np.abs(e - t)):
            if int(order[j]) not in picked:
                picked.append(int(order[j]))
                break
    return picked


# --------------------------------------------------------------------------- selection
def select_analog(args: argparse.Namespace):
    """Choose data set, resonator, operating point and wavelengths; return a selection dict."""
    src = args.src_analog.resolve()
    if any(src.glob("pulse_*.npz")):  # a single data-set folder
        root, datasets = src.parent, [src]
    else:
        root = src
        datasets = (
            [src / args.dataset] if args.dataset else [p for p in src.iterdir() if p.is_dir()]
        )
    tones = [f for ds in datasets for f in _tones(ds)]
    if not tones:
        raise SystemExit(f"no config_pulse_*.yaml found under {src}")
    resonators = _resonator_labels(tones)
    man = build_manifest(root, resonators=resonators)
    names = {ds.name for ds in datasets}
    runs = man[(man.kind == "pulse") & ~man.exclude & man.dataset.isin(names)]
    if args.resonator_freq is not None:
        runs = runs[(runs.tone_GHz * 1e9 - args.resonator_freq).abs() <= 5e6]
    if args.attenuation is not None:
        runs = runs[np.isclose(runs.attenuation_dB, args.attenuation)]
    if args.sweep_file:
        runs = runs[runs.sweep_path.map(lambda p: Path(p).name) == args.sweep_file]
    if runs.empty:
        raise SystemExit("no usable pulse runs match the selection")
    keys = ["dataset", "resonator", "sweep_path", "attenuation_dB"]
    n_wl = runs.groupby(keys).wavelength_nm.nunique().sort_values(ascending=False)
    key = n_wl.index[0]
    group = runs[(runs[keys] == list(key)).all(axis=1)].sort_values("stamp")
    group = group.drop_duplicates("wavelength_nm", keep="last")  # latest run per wavelength
    if args.wavelengths:
        wl = np.asarray(group.wavelength_nm, dtype=float)
        idx = []
        for w in args.wavelengths:
            j = int(np.argmin(np.abs(wl - w)))
            if abs(wl[j] - w) > 1.0:
                raise SystemExit(f"no usable run at {w} nm; available: {sorted(wl.tolist())}")
            idx.append(j)
    else:
        idx = _spread_pick(np.asarray(group.wavelength_nm, dtype=float), args.n_wavelengths)
    chosen = group.iloc[sorted(set(idx))].sort_values("stamp")
    if len(chosen) < 2:
        print("warning: fewer than two wavelengths selected; no energy calibration possible")
    sweeps = man[(man.kind == "sweep") & (man.sweep_path == key[2])]
    return {
        "root": root,
        "dataset_dir": root / key[0],
        "resonator_label": key[1],
        "tone_Hz": float(chosen.tone_GHz.iloc[0]) * 1e9,
        "attenuation_dB": float(key[3]),
        "sweep_row": sweeps.iloc[0],
        "runs": chosen,
        "n_usable": len(group),
    }


# --------------------------------------------------------------------------- writers
def copy_temperature(args: argparse.Namespace, dst: Path, log: list[str]) -> None:
    out = dst / "temperature_sweep"
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in args.src_temperature.iterdir() if p.is_file() and p.suffix == ".npz")
    for p in files:
        shutil.copy2(p, out / p.name)
    log.append(f"  {len(files)} NPZ files copied unchanged from")
    log.append(f"  {args.src_temperature.resolve()}")
    if args.temperature_metadata:
        shutil.copy2(args.temperature_metadata, out / "metadata.yaml")
        log.append(f"  metadata.yaml copied from {args.temperature_metadata.resolve()}")
    elif (out / "metadata.yaml").is_file():
        log.append("  metadata.yaml kept from an earlier build")


def truncate_npy(src: Path, dst: Path, n: int) -> tuple[int, int]:
    """Copy the first n records (axis 1) of a (channel, N, T) .npy via a memory map."""
    mm = np.load(src, mmap_mode="r")
    n_keep = min(int(n), mm.shape[1])
    out = np.lib.format.open_memmap(
        dst, mode="w+", dtype=mm.dtype, shape=(mm.shape[0], n_keep, mm.shape[2])
    )
    step = 500
    for i0 in range(0, n_keep, step):
        out[:, i0 : i0 + step] = mm[:, i0 : min(i0 + step, n_keep)]
    out.flush()
    del out, mm
    return n_keep, int(np.load(src, mmap_mode="r").shape[1])


def truncate_noise(src: Path, dst: Path, n_traces: int, n_samples: int) -> tuple[tuple, tuple]:
    """Copy a noise npz keeping the first traces and samples; returns (old, new) shapes."""
    d = _load_npz(src)
    old = d["noise"].shape
    d["noise"] = np.ascontiguousarray(d["noise"][:, :, :n_traces, :n_samples])
    meta = d["metadata"].item()
    params = meta.get("parameters", {})
    if "time" in params and "sample_rate" in params:
        params["time"] = d["noise"].shape[-1] / (float(params["sample_rate"]) * 1e6)
    if "n_integrations" in params:
        params["n_integrations"] = int(d["noise"].shape[2])
    d["metadata"] = np.array(meta, dtype=object)
    np.savez(dst, **d)
    return old, d["noise"].shape


def write_pulse_run(row, out: Path, args: argparse.Namespace) -> str:
    """Trimmed copy of one pulse run (npy, npz, config yaml, noise); returns a log line."""
    pz = Path(row.pulse_path)
    pf = AnalogPulseFile(pz)
    n_keep, n_total = truncate_npy(pf.npy_path, out / pf.npy_path.name, args.n_pulses)
    d = _load_npz(pz)
    meta = d["metadata"].item()
    meta["parameters"]["n_pulses"] = n_keep
    d["metadata"] = np.array(meta, dtype=object)
    np.savez(out / pz.name, **d)
    cfg_src = Path(row.config_path) if row.config_path else None
    if cfg_src is not None and cfg_src.is_file():
        cfg = yaml.safe_load(cfg_src.read_text())
        cfg["parameters"]["n_pulses"] = n_keep
        (out / cfg_src.name).write_text(yaml.safe_dump(cfg, sort_keys=False))
    noise = Path(row.noise_path)
    old, new = truncate_noise(noise, out / noise.name, args.noise_traces, args.noise_samples)
    return (
        f"  {pz.stem}: {row.wavelength_nm:g} nm, records {n_keep} of {n_total} kept "
        f"(n_pulses rewritten to {n_keep}); {noise.name} noise {old} -> {new}"
    )


def build_analog(args: argparse.Namespace, sel: dict, dst: Path, log: list[str]) -> None:
    run_root = dst / "analog_run"
    out = run_root / args.dataset_name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    ds = sel["dataset_dir"]
    sw = sel["sweep_row"]
    sp = Path(sw.sweep_path)
    shutil.copy2(sp, out / sp.name)
    if sw.config_path:
        shutil.copy2(sw.config_path, out / Path(sw.config_path).name)
    if sw.reference_fit:
        shutil.copy2(sw.reference_fit, out / Path(sw.reference_fit).name)
    log.append(f"  {args.dataset_name}/: trimmed from data set '{ds.name}' of")
    log.append(f"  {sel['root']}")
    tone_ghz, att = sel["tone_Hz"] / 1e9, sel["attenuation_dB"]
    log.append(
        f"  resonator tone {tone_ghz:.6f} GHz, attenuation {att:g} dB, sweep {sp.name} "
        f"({sel['n_usable']} usable wavelengths at this operating point)"
    )
    copied = [sp.name] + [Path(p).name for p in (sw.config_path, sw.reference_fit) if p]
    log.append(f"  copied unchanged: {', '.join(copied)}")
    if not sw.reference_fit:
        log.append("  (the source has no single reference fit for this sweep)")
    if sw.noise_path:
        old, new = truncate_noise(
            Path(sw.noise_path),
            out / Path(sw.noise_path).name,
            args.noise_traces,
            args.noise_samples,
        )
        log.append(f"  {Path(sw.noise_path).name}: noise {old} -> {new}")
    for row in sel["runs"].itertuples():
        log.append(write_pulse_run(row, out, args))
    resonators = {args.label: sel["tone_Hz"]}
    if sw.reference_fit:
        f0 = read_reference_fit(sw.reference_fit).package_params().get("f_r")
        if f0:
            resonators = {args.label: float(f0)}
    meta = {"resonators": resonators}
    if args.analog_tc is not None:
        meta["T_c_K"] = float(args.analog_tc)
    header = (
        "# Values a student needs for the analog_run tutorial data (not in git).\n"
        "# resonators: label -> approximate resonance frequency [Hz] for build_manifest.\n"
        "# T_c_K: critical temperature of the film [K], when known.\n"
    )
    (run_root / "metadata.yaml").write_text(header + yaml.safe_dump(meta, sort_keys=False))
    log.append(f"  analog_run/metadata.yaml: {meta}")


def write_provenance(dst: Path, name: str, log: list[str], argv: list[str]) -> None:
    """Record how one dataset was built, in ``<dst>/.provenance_<name>.txt``."""
    text = [
        f"{name}/ built {datetime.date.today().isoformat()} by tools/make_tutorial_data.py with:",
        "  " + " ".join(argv),
        *log,
    ]
    (dst / f".provenance_{name}.txt").write_text("\n".join(text) + "\n")


def write_readme(dst: Path) -> None:
    """README.txt from the provenance of every dataset built so far (also earlier runs)."""
    text = [
        "mkidtools tutorial data",
        "=======================",
        "",
        "Measured data for the optional real-data sections of the mkidtools tutorials. Point the",
        "environment variable MKIDTOOLS_TUTORIAL_DATA at this folder. Do not commit these data or",
        "results derived from them to the mkidtools repository.",
        "",
    ]
    for prov in sorted(dst.glob(".provenance_*.txt")):
        text += [prov.read_text().rstrip("\n"), ""]
    text.append("Sizes:")
    for sub in sorted(p for p in dst.iterdir() if p.is_dir()):
        text.append(f"  {sub.name}/: {_human(_folder_size(sub))}")
    text.append(f"  total: {_human(_folder_size(dst))}")
    (dst / "README.txt").write_text("\n".join(text) + "\n")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    dst = args.dst.expanduser().resolve()
    for src in (args.src_temperature, args.src_analog):
        if src is not None and (_inside(dst, src) or _inside(src, dst)):
            raise SystemExit(f"--dst {dst} must not overlap the source {src}")
    sel = select_analog(args) if args.src_analog else None
    if sel is not None:
        print(f"data set: {sel['dataset_dir']}")
        print(f"tone {sel['tone_Hz'] / 1e9:.6f} GHz, attenuation {sel['attenuation_dB']:g} dB, "
              f"sweep {Path(sel['sweep_row'].sweep_path).name}")  # fmt: skip
        for row in sel["runs"].itertuples():
            print(f"  {row.stamp}: {row.wavelength_nm:g} nm, {int(row.n_pulses_actual)} records")
    if args.dry_run:
        return 0
    dst.mkdir(parents=True, exist_ok=True)
    command = ["python", "tools/make_tutorial_data.py", *(argv or sys.argv[1:])]
    if args.src_temperature:
        log: list[str] = []
        copy_temperature(args, dst, log)
        write_provenance(dst, "temperature_sweep", log, command)
    if sel is not None:
        log = []
        build_analog(args, sel, dst, log)
        write_provenance(dst, "analog_run", log, command)
    write_readme(dst)
    print((dst / "README.txt").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
