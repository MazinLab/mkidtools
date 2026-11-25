"""Diagnostic plots for the joint power-sweep fit.

Run with::

    pytest -m diagnostic --diagnostic tests/diagnostic/test_power_sweep_fit_diagnostic.py

Generates PNGs in ``diagnostic_plots/`` for human review, for a synthetic
KI + heating + TLS sweep (``psf_synth_*``) and, if present, the base-temperature
power sweep of one resonator of the ``temperature_sweep`` tutorial dataset
(``psf_tutorial_*``; marked ``realdata``, skipped unless
``MKIDTOOLS_TUTORIAL_DATA`` points at the tutorial datasets, see
:mod:`mkidtools.datasets`, and the dataset's ``metadata.yaml`` gives ``T_c_K`` and
``input_attenuation_dB``):

- ``*_abs.png``: |S₂₁| of the baseline-calibrated data vs the model per power,
  with model jumps (solid) and candidate data jumps (dashed);
- ``*_iq.png``: the same in the IQ plane;
- ``*_resid.png``: normalised residuals (Re, Im) per power, stacked, with the
  jump-taper weights shaded;
- ``*_qi.png``: Q_i(f) and n̄(f) along each sweep (separate panels);
- ``*_ladder.png``: the model-ladder comparison table.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mkidtools.fitting.power_sweep_fit import (
    LadderResult,
    PowerSweepFitResult,
    fit_power_sweep_ladder,
)
from mkidtools.models.self_consistent import PowerResponseModel
from tests.integration.test_power_sweep_fit import T_C, full_truth, make_sweep

pytestmark = pytest.mark.diagnostic


def _colors(n: int):
    import matplotlib.pyplot as plt

    # Power is a magnitude: one hue, light (low power) -> dark (high power).
    return plt.get_cmap("Blues")(np.linspace(0.4, 1.0, max(n, 2)))[:n]


def _grid(n: int):
    import matplotlib.pyplot as plt

    ncol = min(n, 4)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.6 * nrow), squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    return fig, axes.ravel()


def _plot_fit(r: PowerSweepFitResult, out: Path, tag: str) -> None:
    import matplotlib.pyplot as plt

    n_p = r.s21_data.shape[0]
    fkHz = (r.freqs - r.model.f_r0) / 1e3
    rows = r.per_power_summary()

    fig, axes = _grid(n_p)
    for p, ax in enumerate(axes[:n_p]):
        ax.plot(fkHz, np.abs(r.s21_calibrated[p]), ".", ms=2, color="0.55", label="data")
        ax.plot(fkHz, np.abs(r.s21_resonance[p]), "-", lw=1.2, color="C0", label="model")
        for fj in rows[p]["model_jump_f_Hz"]:
            ax.axvline((fj - r.model.f_r0) / 1e3, color="C3", lw=0.8)
        if np.isfinite(rows[p]["data_jump_f_Hz"]):
            ax.axvline(
                (rows[p]["data_jump_f_Hz"] - r.model.f_r0) / 1e3, color="C3", ls="--", lw=0.8
            )
        ax.set_title(f"{r.powers_vna_dbm[p]:.1f} dBm (VNA)", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0].legend(fontsize=7)
    fig.supxlabel("f − f_r0 [kHz]")
    fig.supylabel("|S21| (baseline removed)")
    fig.suptitle(f"{tag}: {r.spec.name}, redchi = {r.redchi:.3g}")
    fig.tight_layout()
    fig.savefig(out / f"{tag}_abs.png", dpi=130)
    plt.close(fig)

    fig, axes = _grid(n_p)
    for p, ax in enumerate(axes[:n_p]):
        z, m = r.s21_calibrated[p], r.s21_resonance[p]
        ax.plot(z.real, z.imag, ".", ms=2, color="0.55", label="data")
        ax.plot(m.real, m.imag, "-", lw=1.2, color="C0", label="model")
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(f"{r.powers_vna_dbm[p]:.1f} dBm", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0].legend(fontsize=7)
    fig.supxlabel("Re S21")
    fig.supylabel("Im S21")
    fig.tight_layout()
    fig.savefig(out / f"{tag}_iq.png", dpi=130)
    plt.close(fig)

    res = r.weights / r.sigma[:, None] * (r.s21_data - r.s21_model)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 0.45 * n_p + 3), sharey=True)
    step = 8.0 * max(float(np.nanpercentile(np.abs(res.real), 99)), 1.0)
    cols = _colors(n_p)
    for p in range(n_p):
        off = p * step
        for ax, comp in ((a1, res[p].real), (a2, res[p].imag)):
            ax.plot(fkHz, comp + off, lw=0.6, color=cols[p])
            low = r.weights[p] < 1.0
            if low.any():
                ax.fill_between(
                    fkHz, off - step / 2, off + step / 2, where=low, color="C3", alpha=0.15, lw=0
                )
    a1.set_yticks(np.arange(n_p) * step, [f"{P:.0f}" for P in r.powers_vna_dbm], fontsize=7)
    a1.set_ylabel("VNA power [dBm] (offset residuals)")
    a1.set_title("Re residual / σ (taper shaded)")
    a2.set_title("Im residual / σ")
    for ax in (a1, a2):
        ax.set_xlabel("f − f_r0 [kHz]")
    fig.tight_layout()
    fig.savefig(out / f"{tag}_resid.png", dpi=130)
    plt.close(fig)

    sol = r.solution
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 7), sharex=True)
    for p in range(n_p):
        a1.plot(fkHz, sol.Q_i[p], lw=1.0, color=cols[p], label=f"{r.powers_vna_dbm[p]:.0f}")
        a2.semilogy(fkHz, sol.n_bar[p], lw=1.0, color=cols[p])
    a1.set_ylabel("Q_i along the sweep")
    a2.set_ylabel("n̄ (at assumed attenuation)")
    a2.set_xlabel("f − f_r0 [kHz]")
    a1.legend(title="VNA dBm", fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(out / f"{tag}_qi.png", dpi=130)
    plt.close(fig)


def _plot_ladder(lad: LadderResult, out: Path, tag: str) -> None:
    import matplotlib.pyplot as plt

    cols = ["rung", "k", "χ²", "redchi", "BIC", "Δχ² vs parent", "ΔBIC", "p", "seed"]
    cells = []
    for row in lad.table:
        cells.append(
            [
                row["name"] + (" *" if row["name"] == lad.best else ""),
                str(row["k"]),
                f"{row['chisqr']:.6g}",
                f"{row['redchi']:.4g}",
                f"{row['bic']:.6g}",
                "" if not np.isfinite(row["dchi2"]) else f"{row['dchi2']:.4g}",
                f"{row['dbic']:.3g}",
                "" if not np.isfinite(row["p_value"]) else f"{row['p_value']:.3g}",
                row["seed"],
            ]
        )
    fig, ax = plt.subplots(figsize=(13, 0.4 * len(cells) + 1.0))
    ax.axis("off")
    t = ax.table(cellText=cells, colLabels=cols, loc="center", cellLoc="left")
    t.auto_set_font_size(False)
    t.set_fontsize(8)
    t.auto_set_column_width(list(range(len(cols))))
    ax.set_title(f"{tag}: model ladder (* = lowest BIC)")
    fig.tight_layout()
    fig.savefig(out / f"{tag}_ladder.png", dpi=130)
    plt.close(fig)


def test_synthetic_fit_and_ladder_plots(diagnostic_plot_dir):
    model = PowerResponseModel(**full_truth())
    sweep, _ = make_sweep(model, np.logspace(-18, -12.9, 8), seed=1)
    lad = fit_power_sweep_ladder(sweep, T_c=T_C)
    print(lad.format_table())
    _plot_ladder(lad, diagnostic_plot_dir, "psf_synth")
    _plot_fit(lad["tls+ki+heating"], diagnostic_plot_dir, "psf_synth")


@pytest.mark.realdata
def test_tutorial_data_fit_plots(
    diagnostic_plot_dir, temperature_sweep_dir, temperature_sweep_metadata
):
    from mkidtools.io import list_resonators, load_temperature_power_directory

    # Input attenuation [dB] and film T_c [K] (DC transport) from the dataset's metadata.yaml.
    attenuation_db = temperature_sweep_metadata["input_attenuation_dB"]
    T_c = temperature_sweep_metadata["T_c_K"]
    f_res = max(list_resonators(temperature_sweep_dir))
    sweeps = load_temperature_power_directory(
        temperature_sweep_dir, input_attenuation_dB=attenuation_db, resonator_freq=f_res
    )
    sweep = sweeps[0]  # lowest temperature
    lad = fit_power_sweep_ladder(sweep, T_c=T_c)
    print(lad.format_table())
    _plot_ladder(lad, diagnostic_plot_dir, "psf_tutorial")
    _plot_fit(lad.best_result, diagnostic_plot_dir, "psf_tutorial")
    for row in lad.best_result.per_power_summary():
        print(
            f"{row['power_vna_dbm']:6.1f} dBm  n_pk={row['n_peak']:.3g}"
            f"  Q_i={row['Q_i_at_peak']:.4g}"
            f"  nu={row['nu_at_peak']:.3f}  pull={row['pull_at_peak_linewidths']:.3f} lw"
            f"  model jumps={row['model_jump_f_Hz']}  data jump={row['data_jump_f_Hz']:.6g}"
        )
