"""Diagnostic tests: Mattis-Bardeen model plots for human review.

Run with: pytest -m diagnostic --diagnostic -s
Plots saved to diagnostic_plots/
"""

import numpy as np
import pytest

from mkidtools.models.conductivity import (
    coherence_factors,
    complex_conductivity,
)
from mkidtools.models.gap import BCS_RATIO, K_B, bcs_gap, bcs_gap_reduced
from mkidtools.models.temperature_model import predict_fr_qi

pytestmark = pytest.mark.diagnostic

# Hf-like parameters
_T_C = 0.395  # K
_F_PROBE = 5e9  # Hz
_DELTA_0 = BCS_RATIO * K_B * _T_C
_OMEGA = 2 * np.pi * _F_PROBE


def test_plot_bcs_gap(plot_dir):
    """Plot Δ(T)/Δ₀ vs T/T_c."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t_c = 1.0 / BCS_RATIO
    t_vals = np.linspace(0, t_c * 1.05, 500)
    dr_vals = bcs_gap_reduced(t_vals)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(t_vals / t_c, dr_vals, "b-", lw=2)
    ax.set_xlabel("T / T_c")
    ax.set_ylabel("Δ(T) / Δ₀")
    ax.set_title("BCS gap equation")
    ax.set_xlim(0, 1.05)
    ax.set_ylim(-0.02, 1.02)
    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(1, color="k", lw=0.5, ls="--", label="T_c")
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_dir / "mb_bcs_gap.png", dpi=150)
    plt.close(fig)
    print("Saved mb_bcs_gap.png")


def test_plot_coherence_factors(plot_dir):
    """Plot Re(n(E)), Im(n(E)), Re(p(E)) for several Γ values."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    e = np.linspace(-3, 3, 2000)
    gammas = [1e-8, 0.001, 0.01, 0.1]
    labels = ["Γ/Δ ≈ 0 (BCS)", "Γ/Δ = 0.001", "Γ/Δ = 0.01", "Γ/Δ = 0.1"]
    colors = ["C0", "C1", "C2", "C3"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    for g, label, color in zip(gammas, labels, colors, strict=True):
        n, p = coherence_factors(e, g)
        axes[0].plot(e, n.real, color=color, lw=1.2, label=label)
        axes[1].plot(e, n.imag, color=color, lw=1.2, label=label)
        axes[2].plot(e, p.real, color=color, lw=1.2, label=label)

    axes[0].set_ylabel("Re(n(E))")
    axes[0].set_title("Density of states N(E)/N₀")
    axes[0].set_ylim(-0.5, 5)

    axes[1].set_ylabel("Im(n(E))")
    axes[1].set_title("Im(n(E))")

    axes[2].set_ylabel("Re(p(E))")
    axes[2].set_title("Pair amplitude Re(p(E))")

    for ax in axes:
        ax.set_xlabel("E / Δ")
        ax.legend(fontsize=7)
        ax.axvline(-1, color="k", lw=0.3, ls=":")
        ax.axvline(1, color="k", lw=0.3, ls=":")
        ax.axhline(0, color="k", lw=0.3)

    fig.suptitle("Dynes-broadened coherence factors (Li et al. convention)", fontsize=12)
    fig.tight_layout()
    fig.savefig(plot_dir / "mb_coherence_factors.png", dpi=150)
    plt.close(fig)
    print("Saved mb_coherence_factors.png")


def test_plot_conductivity_vs_temperature(plot_dir):
    """Plot σ₁(T) and σ₂(T) for several Γ values."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    temps = np.linspace(0.010, 0.35, 30)  # 10 mK to 350 mK
    gammas = [1e-6, 0.001, 0.005, 0.01]
    labels = ["Γ/Δ₀ ≈ 0", "Γ/Δ₀ = 0.001", "Γ/Δ₀ = 0.005", "Γ/Δ₀ = 0.01"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for gamma_ratio, label in zip(gammas, labels, strict=True):
        s1_arr, s2_arr = [], []
        Gamma = gamma_ratio * _DELTA_0
        for T in temps:
            Delta = bcs_gap(T, _T_C)
            if Delta <= 0:
                s1_arr.append(np.nan)
                s2_arr.append(np.nan)
                continue
            s1, s2 = complex_conductivity(T, Delta, Gamma, _OMEGA)
            s1_arr.append(s1)
            s2_arr.append(s2)

        axes[0].semilogy(temps * 1e3, s1_arr, "o-", ms=3, lw=1.2, label=label)
        axes[1].plot(temps * 1e3, s2_arr, "o-", ms=3, lw=1.2, label=label)

    axes[0].set_xlabel("Temperature (mK)")
    axes[0].set_ylabel("σ₁ / σ_n")
    axes[0].set_title("Dissipative conductivity")
    axes[0].legend(fontsize=8)

    axes[1].set_xlabel("Temperature (mK)")
    axes[1].set_ylabel("σ₂ / σ_n")
    axes[1].set_title("Reactive conductivity")
    axes[1].legend(fontsize=8)

    fig.suptitle(
        f"Complex conductivity vs T  (T_c = {_T_C*1e3:.0f} mK, f = {_F_PROBE/1e9:.0f} GHz)",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(plot_dir / "mb_conductivity_vs_T.png", dpi=150)
    plt.close(fig)
    print("Saved mb_conductivity_vs_T.png")


def test_plot_fr_qi_model(plot_dir):
    """Plot model f_r(T) and Q_i(T) for several Γ values."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    temps = np.linspace(0.010, 0.30, 25)
    gammas = [1e-6, 0.002, 0.006, 0.01]
    labels = ["Γ/Δ₀ ≈ 0", "Γ/Δ₀ = 0.002", "Γ/Δ₀ = 0.006", "Γ/Δ₀ = 0.01"]

    f_r_base = _F_PROBE
    alpha = 0.96
    Q_i_floor_inv = 1.0 / 200_000

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for gamma_ratio, label in zip(gammas, labels, strict=True):
        f_r_model, Q_i_model = predict_fr_qi(
            temps, _T_C, BCS_RATIO, gamma_ratio,
            _F_PROBE, f_r_base, Q_i_floor_inv, alpha,
        )
        # Fractional frequency shift
        df_f = (f_r_model - f_r_model[0]) / f_r_model[0]
        axes[0].plot(temps * 1e3, df_f * 1e6, "o-", ms=3, lw=1.2, label=label)
        axes[1].semilogy(temps * 1e3, 1.0 / Q_i_model, "o-", ms=3, lw=1.2, label=label)

    axes[0].set_xlabel("Temperature (mK)")
    axes[0].set_ylabel("δf_r / f_r (ppm)")
    axes[0].set_title("Fractional frequency shift")
    axes[0].legend(fontsize=8)

    axes[1].set_xlabel("Temperature (mK)")
    axes[1].set_ylabel("1 / Q_i")
    axes[1].set_title("Internal loss")
    axes[1].legend(fontsize=8)

    fig.suptitle(
        f"Model predictions  (T_c = {_T_C*1e3:.0f} mK, α = {alpha}, f = {_F_PROBE/1e9:.0f} GHz)",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(plot_dir / "mb_fr_qi_model.png", dpi=150)
    plt.close(fig)
    print("Saved mb_fr_qi_model.png")
