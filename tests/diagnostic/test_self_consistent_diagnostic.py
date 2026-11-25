"""Diagnostic plots for the self-consistent power-response solver.

Run with::

    pytest -m diagnostic --diagnostic tests/diagnostic/test_self_consistent_diagnostic.py

Generates PNGs in ``diagnostic_plots/`` for human review:

- ``sc_response_anatomy.png``: n̄ vs x_g on stable / unstable pieces of the
  response curve with the forward and reverse sweep paths and the jumps;
- ``sc_lineshapes.png``: |S₂₁| vs power for KI only, heating only
  (β = 2.5) and both, tuned to the same total frequency pull;
- ``sc_iq_loops.png``: the corresponding IQ loops (heating flattens the
  circle into an "oval");
- ``sc_qi_along_sweep.png``: Q_i(f) along the forward and reverse sweeps;
- ``sc_bistability_map.png``: number of steady states in the (P_g, x_g) plane.

The timing test prints the cost of one full 21-power × 1001-point
evaluation.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from mkidtools.models import self_consistent as scm
from mkidtools.models.self_consistent import (
    PowerResponseModel,
    enumerate_roots,
    s21_self_consistent,
    solve_self_consistent,
)

pytestmark = pytest.mark.diagnostic

F0 = 5e9
L0 = 2e-5  # cold 1/Q_t (Q_t0 = 5e4)
Q_C = 1e5


def _model(mech: str, scale: float = 1.0, beta: float = 2.5) -> PowerResponseModel:
    q0 = 0.45 * L0
    kw = dict(f_r0=F0, Q_c=Q_C, inv_Q_other=L0 - 1.0 / Q_C - q0)
    if mech in ("heat", "both"):
        kw.update(inv_Q_qp0=q0, n_h=3e4 * scale, r=0.0, beta_qp=beta)
    else:
        kw["inv_Q_other"] += q0
    if mech in ("ki", "both"):
        kw["n_KI"] = (3e7 if mech == "ki" else 6e7) * scale
    return PowerResponseModel(**kw)


def _tuned(mech: str, P_max: float, pull: float) -> PowerResponseModel:
    """Scale the photon scales so that δx(n_pk) at P_max equals ``pull``."""
    lo, hi = np.log(1e-6), np.log(1e6)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        dx = scm._peak_params(_model(mech, np.exp(mid)), np.array([P_max]))["dx_pk"][0]
        lo, hi = (mid, hi) if dx > pull else (lo, mid)
    return _model(mech, np.exp(0.5 * (lo + hi)))


def _f(span_lo: float, span_hi: float, n: int = 1201) -> np.ndarray:
    return F0 * (1.0 + np.linspace(span_lo, span_hi, n) * L0)


def test_response_curve_anatomy(diagnostic_plot_dir):
    import matplotlib.pyplot as plt

    m = _tuned("both", 1e-11, 6.0 * L0)
    P = 1e-11
    f = _f(-9.0, 3.0, 1601)
    R = enumerate_roots(f, m, P)
    fw = solve_self_consistent(f, m, P, True)
    rv = solve_self_consistent(f, m, P, False)
    y = R.x_g / L0
    fig, ax = plt.subplots(figsize=(8, 5))
    for k in range(R.n_bar.shape[1]):
        n = R.n_bar[:, k]
        ax.plot(y[R.stable[:, k]], n[R.stable[:, k]], "k.", ms=2)
        uns = ~R.stable[:, k] & np.isfinite(n)
        ax.plot(y[uns], n[uns], ".", color="0.7", ms=2)
    ax.plot(fw.x_g / L0, fw.n_bar, "-", color="tab:blue", lw=1.2, label="forward")
    ax.plot(rv.x_g / L0, rv.n_bar, "--", color="tab:red", lw=1.2, label="reverse")
    for X in fw.fold_x_g:
        ax.axvline(X / L0, color="0.85", lw=0.8, zorder=0)
    ax.set_yscale("log")
    ax.set_xlabel(r"$x_g\,Q_{t0}$")
    ax.set_ylabel(r"$\bar n$")
    ax.set_title("KI + heating: stable (black) / unstable (grey) roots, sweep paths")
    ax.legend()
    fig.tight_layout()
    fig.savefig(diagnostic_plot_dir / "sc_response_anatomy.png", dpi=150)
    plt.close(fig)


def _lineshape_set():
    P = np.logspace(-14, -11, 7)
    pull = 5.0 * L0
    models = {
        "KI only": _tuned("ki", P[-1], pull),
        "heating only (β = 2.5)": _tuned("heat", P[-1], pull),
        "KI + heating": _tuned("both", P[-1], pull),
    }
    return P, models, _f(-9.0, 3.0, 1201)


def test_lineshapes_and_iq(diagnostic_plot_dir):
    import matplotlib.pyplot as plt

    P, models, f = _lineshape_set()
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    colors = plt.cm.viridis(np.linspace(0, 0.9, P.size))
    for j, (name, m) in enumerate(models.items()):
        for fwd, ls in [(True, "-"), (False, "--")]:
            s21, sol = s21_self_consistent(f, m, P, fwd)
            for i in range(P.size):
                lab = f"{10 * np.log10(P[i] * 1e3):.0f} dBm" if fwd else None
                axes[0, j].plot(sol.x_g[i] / L0, np.abs(s21[i]), ls, color=colors[i], label=lab)
                axes[1, j].plot(s21[i].real, s21[i].imag, ls, color=colors[i])
        axes[0, j].set_title(name)
        axes[0, j].set_xlabel(r"$x_g\,Q_{t0}$")
        axes[1, j].set_aspect("equal")
        axes[1, j].set_xlabel("Re S21")
    axes[0, 0].set_ylabel("|S21|")
    axes[1, 0].set_ylabel("Im S21")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Same peak pull (5 linewidths) at the top power; solid forward, dashed reverse")
    fig.tight_layout()
    fig.savefig(diagnostic_plot_dir / "sc_lineshapes.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for j, (name, m) in enumerate(models.items()):
        s21, sol = s21_self_consistent(f, m, P, True)
        for i in range(P.size):
            axes[j].plot(s21[i].real, s21[i].imag, color=colors[i])
        axes[j].set_aspect("equal")
        axes[j].set_title(name)
        axes[j].set_xlabel("Re S21")
    axes[0].set_ylabel("Im S21")
    fig.suptitle("IQ loops (forward sweeps)")
    fig.tight_layout()
    fig.savefig(diagnostic_plot_dir / "sc_iq_loops.png", dpi=150)
    plt.close(fig)


def test_qi_along_sweep(diagnostic_plot_dir):
    import matplotlib.pyplot as plt

    P, models, f = _lineshape_set()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
    colors = plt.cm.viridis(np.linspace(0, 0.9, P.size))
    for j, (name, m) in enumerate(models.items()):
        for fwd, ls in [(True, "-"), (False, "--")]:
            sol = solve_self_consistent(f, m, P, fwd)
            for i in range(P.size):
                axes[j].plot(sol.x_g[i] / L0, sol.Q_i[i], ls, color=colors[i])
        axes[j].set_title(name)
        axes[j].set_xlabel(r"$x_g\,Q_{t0}$")
    axes[0].set_ylabel(r"$Q_i$")
    axes[0].set_yscale("log")
    fig.tight_layout()
    fig.savefig(diagnostic_plot_dir / "sc_qi_along_sweep.png", dpi=150)
    plt.close(fig)


def test_bistability_map(diagnostic_plot_dir):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
    P = np.logspace(-14, -10, 61)
    f = _f(-12.0, 3.0, 601)
    for ax, mech in zip(axes, ["ki", "heat", "both"], strict=True):
        m = _tuned(mech, 1e-11, 5.0 * L0)
        R = enumerate_roots(f, m, P)
        im = ax.pcolormesh(
            (f - F0) / F0 / L0,
            10 * np.log10(P * 1e3),
            R.n_roots,
            shading="auto",
            cmap="Greys",
            vmin=1,
            vmax=3,
        )
        ax.set_title(mech)
        ax.set_xlabel(r"$x_g\,Q_{t0}$")
    axes[0].set_ylabel(r"$P_g$ [dBm]")
    fig.colorbar(im, ax=axes, label="number of steady states")
    fig.savefig(diagnostic_plot_dir / "sc_bistability_map.png", dpi=150)
    plt.close(fig)


def test_timing():
    m = PowerResponseModel(
        f_r0=4e9,
        Q_c=5e4,
        inv_Q_other=5e-6,
        tls_A_eff=5e-6,
        tls_n_sat=30.0,
        tls_beta=0.6,
        inv_Q_qp0=4e-6,
        n_h=3e5,
        r=0.2,
        beta_qp=2.5,
        n_KI=3e7,
    )
    P = np.logspace(-15, -10, 21)
    f = 4e9 * (1 + np.linspace(-6e-5, 3e-5, 1001))
    for _ in range(3):
        solve_self_consistent(f, m, P)
    for label, model in [("KI + heating + TLS", m), ("KI only", _model("ki"))]:
        t = []
        for _ in range(20):
            t0 = time.perf_counter()
            solve_self_consistent(f, model, P)
            t.append(time.perf_counter() - t0)
        print(
            f"\n{label}: 21 powers x 1001 points: median {1e3 * np.median(t):.2f} ms, "
            f"min {1e3 * np.min(t):.2f} ms"
        )
