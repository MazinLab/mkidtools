"""Fit a whole VNA temperature (and power) sweep: S21 fits in parallel, then Mattis–Bardeen + TLS.

This is the script version of tutorial 3, for full data sets. It

1. finds the resonators in a directory of NPZ sweep files (one file per temperature, each with
   one S21 array per VNA power, as written by the automated VNA sweeps),
2. fits every (temperature, power) sweep of each resonator with ``fit_s21`` in parallel worker
   processes (``fit_s21_many``),
3. writes the per-sweep results to ``<out>/<resonator>_s21_fits.csv``,
4. fits f_r(T, P) and Q_i(T, P) with ``fit_resonator_sweep`` (Dynes–Mattis–Bardeen + TLS) and
   writes the parameters to ``<out>/<resonator>_temperature_fit.txt`` and a figure to
   ``<out>/<resonator>_temperature_fit.png``.

Example::

    python examples/fit_temperature_sweep.py /path/to/sweep_dir --T-c 1.2 --attenuation 60 \
        --out results/ --workers 8

Run ``python examples/fit_temperature_sweep.py --help`` for all options. Scripts that start
worker processes must keep their work under ``if __name__ == "__main__":``, as below; see
docs/how-to/parallel.md.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.constants import e as E_CHARGE
from scipy.constants import k as K_B

from mkidtools.fitting import fit_resonator_sweep, fit_s21_many
from mkidtools.io import list_resonators, load_temperature_power_directory


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("directory", type=Path, help="directory of NPZ temperature-sweep files")
    ap.add_argument("--T-c", type=float, required=True, help="critical temperature [K]")
    ap.add_argument("--attenuation", type=float, default=0.0,
                    help="input-line attenuation from VNA to device [dB] (default 0)")
    ap.add_argument("--resonator", type=float, action="append",
                    help="resonator frequency [Hz] to fit (repeatable; default: all found)")
    ap.add_argument("--power", type=float, action="append",
                    help="VNA power [dBm] to use (repeatable; default: all powers)")
    ap.add_argument("--nonlinear", action="store_true",
                    help="fit the kinetic-inductance nonlinearity (high readout powers)")
    ap.add_argument("--fit-alpha", action="store_true",
                    help="also fit the kinetic-inductance fraction alpha (default: fixed)")
    ap.add_argument("--workers", type=int, default=None,
                    help="worker processes (default: all cores)")
    ap.add_argument("--out", type=Path, default=Path("results"), help="output directory")
    return ap.parse_args()


def fit_one_resonator(args: argparse.Namespace, f_res: float) -> None:
    label = f"{f_res / 1e9:.4f}GHz"
    multi = load_temperature_power_directory(
        args.directory, input_attenuation_dB=args.attenuation, resonator_freq=f_res
    )
    sweeps = []
    for ms in multi:
        for p in ms.vna_powers:
            if args.power is None or any(np.isclose(p, q) for q in args.power):
                sweeps.append(ms.at_power(p))
    if not sweeps:
        print(f"{label}: no sweeps at the requested powers; skipped")
        return
    print(f"{label}: fitting {len(sweeps)} sweeps ...")
    fit_kwargs = dict(n_workers=args.workers, nonlinear=args.nonlinear, quadratic_gain=True)
    fits = fit_s21_many(sweeps, **fit_kwargs)
    # With the default method="leastsq", a few fits in a hundred converge but lmfit cannot
    # estimate their uncertainties (fit.success is False, every stderr is None; see
    # docs/how-to/fitting-tips.md). Refit those with method="least_squares" and keep the refit
    # if it has uncertainties.
    redo = [i for i, fit in enumerate(fits) if fit is not None and not fit.success]
    if redo:
        refits = fit_s21_many([sweeps[i] for i in redo], method="least_squares", **fit_kwargs)
        for i, fit in zip(redo, refits, strict=True):
            if fit is not None and fit.success:
                fits[i] = fit
        print(f"{label}: refitted {len(redo)} sweeps without uncertainties with least_squares")

    rows = []
    for sweep, fit in zip(sweeps, fits, strict=True):
        if fit is None:
            continue
        summary = fit.param_summary()
        rows.append(
            dict(
                T_K=sweep.temperature,
                P_vna_dbm=sweep.power_vna_dbm,
                f_r_Hz=fit.f_r,
                f_r_err_Hz=summary["f_r"][1],  # None if lmfit could not estimate it
                Q_i=fit.Q_i,
                Q_i_err=summary["Q_i"][1],  # uncertainty of Q_i (not of 1/Q_i)
                Q_c=fit.Q_c,
                redchi=fit.redchi,
                success=fit.success,
            )
        )
    if not rows:
        print(f"{label}: every S21 fit failed; skipped")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / f"{label}_s21_fits.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # Only fits that converged with uncertainties go into the temperature fit. dtype=float turns
    # a missing (None) uncertainty into nan, and the isfinite mask is a second safeguard.
    good = [r for r in rows if r["success"]]
    col = {k: np.array([r[k] for r in good], dtype=float) for k in rows[0]}
    ok = np.isfinite(col["f_r_err_Hz"]) & np.isfinite(col["Q_i_err"])
    col = {k: v[ok] for k, v in col.items()}
    if col["T_K"].size < 5:
        n_ok = col["T_K"].size
        print(f"{label}: only {n_ok} S21 fits with uncertainties; temperature fit skipped")
        return
    result = fit_resonator_sweep(
        col["T_K"], col["f_r_Hz"], col["Q_i"],
        Q_c=col["Q_c"],
        powers_vna_dbm=col["P_vna_dbm"],
        input_attenuation_dB=args.attenuation,
        T_c=args.T_c,
        fit_bcs_ratio=True,
        fit_alpha=args.fit_alpha,
        f_r_err=col["f_r_err_Hz"],
        Q_i_err=col["Q_i_err"] / col["Q_i"] ** 2,  # the fit wants the uncertainty of 1/Q_i
    )  # fmt: skip
    delta0_ueV = result.bcs_ratio * K_B * args.T_c / E_CHARGE * 1e6
    lines = [
        f"resonator {label}, {col['T_K'].size} sweeps, mode {result.mode}",
        f"Delta0 / (k_B T_c) = {result.bcs_ratio:.4f}  ->  Delta0 = {delta0_ueV:.2f} ueV",
        f"Gamma / Delta0     = {result.gamma_ratio:.3g}",
        f"alpha              = {result.alpha:.4f}" + ("" if args.fit_alpha else " (fixed)"),
        f"Q_i floor          = {result.Q_i_floor:.4g}",
        f"F tan(delta)       = {result.F_tan_delta:.3g}",
        f"P_c                = {result.Pc_dbm:.1f} dBm",
        f"reduced chi^2      = {result.redchi:.3g}",
    ]
    if result.params_at_bounds:
        lines.append(f"parameters at a bound: {', '.join(result.params_at_bounds)}")
    (args.out / f"{label}_temperature_fit.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    import matplotlib

    matplotlib.use("Agg")  # write files only; no windows from a batch script
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    T = result.temperatures
    ax1.plot(T * 1e3, (result.f_r_data / result.f_r_data[0] - 1) * 1e6, "o", label="data")
    ax1.plot(T * 1e3, (result.f_r_model / result.f_r_data[0] - 1) * 1e6, ".", label="model")
    ax1.set(xlabel="T [mK]", ylabel=r"$\delta f_r / f_r$ [ppm]")
    ax2.semilogy(T * 1e3, 1 / result.Q_i_data, "o", label="data")
    ax2.semilogy(T * 1e3, 1 / result.Q_i_model, ".", label="model")
    ax2.set(xlabel="T [mK]", ylabel=r"$1/Q_i$")
    ax1.legend()
    fig.suptitle(label)
    fig.savefig(args.out / f"{label}_temperature_fit.png", dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    resonators = args.resonator or list_resonators(args.directory)
    if not resonators:
        raise SystemExit(
            f"no NPZ/CSV sweep files with a frequency in their name in {args.directory}"
        )
    for f_res in resonators:
        fit_one_resonator(args, f_res)


if __name__ == "__main__":
    main()
