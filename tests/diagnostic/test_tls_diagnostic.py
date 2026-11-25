"""Diagnostic plots for the MB + TLS resonator-sweep fit.

Run with::

    pytest -m diagnostic --diagnostic

Generates PNGs and PDFs in ``diagnostic_plots/`` for human review.  The two
data-fit plots use the ``temperature_sweep`` tutorial dataset (marked
``realdata``; they skip unless ``MKIDTOOLS_TUTORIAL_DATA`` points at the
tutorial datasets, see :mod:`mkidtools.datasets`).  Each resonator in the
dataset is fitted on its own, with the film T_c and the input attenuation read
from the dataset's ``metadata.yaml``; each PDF has one page per resonator.
"""

from __future__ import annotations

import numpy as np
import pytest

from mkidtools import fit_resonator_sweep, load_temperature_power_directory
from mkidtools.fitting import fit_s21_many
from mkidtools.io import list_resonators
from mkidtools.models.tls import (
    pc_dbm_from_photon_number,
    photon_number,
    tls_frequency_shift,
    tls_inverse_q,
)

pytestmark = pytest.mark.diagnostic


def test_tls_forward_model_shapes(diagnostic_plot_dir):
    """Plot the forward model 1/Q_TLS(T,P) and δf/f_TLS(T,P)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f_probe = 6.5e9
    T = np.linspace(0.005, 0.3, 80)
    P_int_dbm = np.linspace(-130.0, -80.0, 6)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for p in P_int_dbm:
        q = tls_inverse_q(f_probe, T, p, F_tan_delta=1e-5, Pc_dbm=-105.0)
        df = tls_frequency_shift(f_probe, T, p, F_tan_delta=1e-5, Pc_dbm=-105.0)
        axes[0].plot(T * 1e3, q, label=f"P_int = {p:.0f} dBm")
        axes[1].plot(T * 1e3, df, label=f"P_int = {p:.0f} dBm")
    axes[0].set_xlabel("T [mK]")
    axes[0].set_ylabel("1/Q_TLS")
    axes[0].set_yscale("log")
    axes[0].set_title("TLS loss vs T")
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel("T [mK]")
    axes[1].set_ylabel("δf/f from TLS")
    axes[1].set_title("TLS fractional frequency shift")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(diagnostic_plot_dir / "tls_forward_model.png", dpi=130)
    plt.close(fig)


# Exclude the highest and lowest VNA powers of the tutorial dataset: at the highest the
# resonance is close to bifurcation (the linear S21 model used here breaks down), and at the
# lowest the per-sweep fits are noise-limited.
_EXCLUDED_VNA_POWERS = (-80.0, -50.0)

# TLS saturation photon number n_c: start and bounds, converted to P_c at the probe frequency.
_NC_INIT = 10.0
_NC_BOUNDS = (1e-3, 1e5)


def _per_sweep_fit_grid(directory, input_attenuation_dB, resonator_freq):
    """Fit every (T, P) sweep of one resonator; return flat arrays of the good fits."""
    multi = load_temperature_power_directory(
        directory, input_attenuation_dB=input_attenuation_dB, resonator_freq=resonator_freq
    )
    sweeps = [
        mps.at_power(p)
        for mps in multi
        for p in mps.vna_powers
        if not any(np.isclose(p, q) for q in _EXCLUDED_VNA_POWERS)
    ]
    fits = fit_s21_many(sweeps)
    rows = []
    for sweep, fit in zip(sweeps, fits, strict=True):
        if fit is None or not fit.success:
            continue
        if not (np.isfinite(fit.Q_i) and np.isfinite(fit.Q_c) and fit.Q_i > 0 and fit.Q_c > 0):
            continue
        rows.append((sweep.temperature, sweep.power_vna_dbm, fit.f_r, fit.Q_i, fit.Q_c))
    T, P_vna, f_r, Q_i, Q_c = (np.array(col) for col in zip(*rows, strict=True))
    return T, P_vna, f_r, Q_i, Q_c


def _fit_pair(T, P_vna, f_r, Q_i, Q_c, *, T_c, attenuation_dB):
    """MB-only and MB+TLS fits with identical settings.

    The gap ratio is free and alpha is fixed: at fixed T_c the two are strongly correlated.
    Pinning the gap ratio at the BCS value misfits f_r(T) and Q_i(T), and the TLS term then
    absorbs the misfit.
    """
    f_probe = float(np.median(f_r))
    common = dict(
        temperatures=T,
        f_r=f_r,
        Q_i=Q_i,
        Q_c=Q_c,
        powers_vna_dbm=P_vna,
        input_attenuation_dB=attenuation_dB,
        T_c=T_c,
        f_probe=f_probe,
        fit_bcs_ratio=True,
        alpha_init=1.0,
        bcs_ratio_init=1.5,
        gamma_ratio_init=0.01,
    )
    mb_only = fit_resonator_sweep(**common, fit_tls=False)
    mb_tls = fit_resonator_sweep(
        **common,
        fit_tls=True,
        F_tan_delta_init=1e-5,
        Pc_dbm_init=float(pc_dbm_from_photon_number(_NC_INIT, f_probe)),
        Pc_dbm_bounds=tuple(float(pc_dbm_from_photon_number(n, f_probe)) for n in _NC_BOUNDS),
    )
    return mb_only, mb_tls, f_probe


def _resonator_fits(directory, metadata):
    """Yield (f_nominal, mb_only, mb_tls, f_probe) for each resonator in the dataset."""
    for f_nom in list_resonators(directory):
        T, P_vna, f_r, Q_i, Q_c = _per_sweep_fit_grid(
            directory, metadata["input_attenuation_dB"], f_nom
        )
        mb_only, mb_tls, f_probe = _fit_pair(
            T, P_vna, f_r, Q_i, Q_c,
            T_c=metadata["T_c_K"], attenuation_dB=metadata["input_attenuation_dB"],
        )  # fmt: skip
        yield f_nom, mb_only, mb_tls, f_probe


def _bounds_note(result):
    """Title suffix naming parameters that ended at a bound (their values are not fits)."""
    if not result.params_at_bounds:
        return ""
    return " [AT BOUND: " + ", ".join(result.params_at_bounds) + "]"


def _power_colors(P_vna):
    import matplotlib

    powers = np.unique(np.round(P_vna, 3))
    cmap = matplotlib.colormaps["viridis"]
    return {p: cmap(i / max(len(powers) - 1, 1)) for i, p in enumerate(powers)}


def _per_power(ax, result, y_data, y_model_by_fit, colors):
    """Data as markers and each model as lines, one colour per VNA power."""
    P = np.round(result.powers_vna_dbm, 3)
    for p, color in colors.items():
        m = np.isclose(P, p)
        order = np.argsort(result.temperatures[m])
        T_mk = result.temperatures[m][order] * 1e3
        ax.plot(T_mk, y_data[m][order], "o", color=color, ms=4, label=f"{p:.0f} dBm")
        for y_model, style in y_model_by_fit:
            ax.plot(T_mk, y_model[m][order], style, color=color, lw=1.2)


@pytest.mark.realdata
def test_residuals_two_panel(
    diagnostic_plot_dir, temperature_sweep_dir, temperature_sweep_metadata
):
    """Residuals of the MB + TLS fit per power: (f_r − model)/f_r and Δ(1/Q_i), one page per
    resonator.  Saved as PDF."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(diagnostic_plot_dir / "tls_residuals_by_power.pdf") as pdf:
        for f_nom, _, result, f_probe in _resonator_fits(
            temperature_sweep_dir, temperature_sweep_metadata
        ):
            colors = _power_colors(result.powers_vna_dbm)
            df_ppm = (result.f_r_data - result.f_r_model) / result.f_r_model * 1e6
            dqi = 1.0 / result.Q_i_data - 1.0 / result.Q_i_model
            fig, axes = plt.subplots(2, 1, figsize=(8.5, 8), sharex=True)
            _per_power(axes[0], result, df_ppm, [], colors)
            _per_power(axes[1], result, dqi, [], colors)
            for ax in axes:
                ax.axhline(0, color="k", lw=0.6, alpha=0.5)
            axes[0].set(ylabel="(f_r − model)/f_r [ppm]", title="f_r residuals")
            axes[1].set(xlabel="T [mK]", ylabel="Δ(1/Q_i), data − model", title="Loss residuals")
            axes[0].legend(title="VNA power", fontsize=7, ncols=2)
            n_c = float(photon_number(result.Pc_dbm, f_probe))
            fig.suptitle(
                f"{f_nom / 1e9:.3f} GHz, MB + TLS (mode {result.mode}): "
                f"Δ0/k_BT_c={result.bcs_ratio:.3f}, F·tanδ={result.F_tan_delta:.2e}, "
                f"n_c={n_c:.2g}, χ²_red={result.redchi:.2f}{_bounds_note(result)}",
                fontsize=9,
            )
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)


@pytest.mark.realdata
def test_mb_vs_mb_plus_tls_comparison(
    diagnostic_plot_dir, temperature_sweep_dir, temperature_sweep_metadata
):
    """MB-only (dashed) vs MB + TLS (solid) fits on the same data, one page per resonator.

    Left: fractional frequency shift relative to the lowest-temperature data. Right: internal
    loss 1/Q_i. Markers are data, one colour per VNA power. Saved as PDF.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(diagnostic_plot_dir / "tls_mb_only_vs_mb_plus_tls.pdf") as pdf:
        for f_nom, mb_only, mb_tls, f_probe in _resonator_fits(
            temperature_sweep_dir, temperature_sweep_metadata
        ):
            colors = _power_colors(mb_tls.powers_vna_dbm)
            T = mb_tls.temperatures
            f_ref = float(np.max(mb_tls.f_r_data[np.isclose(T, T.min())]))

            def shift_ppm(f, f_ref=f_ref):
                return (f / f_ref - 1.0) * 1e6

            fig, (ax_f, ax_q) = plt.subplots(1, 2, figsize=(13, 5))
            _per_power(
                ax_f, mb_tls, shift_ppm(mb_tls.f_r_data),
                [(shift_ppm(mb_only.f_r_model), "--"), (shift_ppm(mb_tls.f_r_model), "-")],
                colors,
            )  # fmt: skip
            _per_power(
                ax_q, mb_tls, 1.0 / mb_tls.Q_i_data,
                [(1.0 / mb_only.Q_i_model, "--"), (1.0 / mb_tls.Q_i_model, "-")],
                colors,
            )  # fmt: skip
            ax_f.set(xlabel="T [mK]", ylabel="δf_r / f_r [ppm]", title="Frequency shift")
            ax_q.set(xlabel="T [mK]", ylabel="1/Q_i", title="Internal loss", yscale="log")
            ax_f.legend(title="VNA power", fontsize=7, ncols=2)
            n_c = float(photon_number(mb_tls.Pc_dbm, f_probe))
            fig.suptitle(
                f"{f_nom / 1e9:.3f} GHz — markers: data; dashed: MB only "
                f"(Δ0/k_BT_c={mb_only.bcs_ratio:.3f}, χ²_red={mb_only.redchi:.1f}"
                f"{_bounds_note(mb_only)}); "
                f"solid: MB + TLS (Δ0/k_BT_c={mb_tls.bcs_ratio:.3f}, "
                f"F·tanδ={mb_tls.F_tan_delta:.2e}, n_c={n_c:.2g}, χ²_red={mb_tls.redchi:.1f}"
                f"{_bounds_note(mb_tls)})",
                fontsize=9,
            )
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
