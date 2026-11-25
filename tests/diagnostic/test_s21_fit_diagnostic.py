"""Diagnostic tests: fit measured S21 at three readout powers and plot for human review.

Run with: pytest -m diagnostic --diagnostic
Plots are saved to diagnostic_plots/

The data are the base-temperature sweep of one resonator of the
``temperature_sweep`` tutorial dataset, at its lowest, middle and highest VNA
power.  The tests are marked ``realdata`` and skip unless
``MKIDTOOLS_TUTORIAL_DATA`` points at the tutorial datasets (see
:mod:`mkidtools.datasets`).
"""

import numpy as np
import pytest

# These tests are skipped unless --diagnostic is passed
pytestmark = [pytest.mark.diagnostic, pytest.mark.realdata]

# Low, medium, high power levels: lowest, middle and highest VNA power in the file
POWER_LEVELS = {
    "low": 0.0,  # nearly linear
    "medium": 0.5,  # moderate nonlinearity
    "high": 1.0,  # strong nonlinearity / near bifurcation
}


@pytest.fixture(scope="module")
def base_temperature_sweep(temperature_sweep_dir):
    """MultiPowerSweep of the highest-frequency resonator at the lowest temperature."""
    from mkidtools.io import list_resonators, load_temperature_power_directory

    f_res = max(list_resonators(temperature_sweep_dir))
    sweeps = load_temperature_power_directory(temperature_sweep_dir, resonator_freq=f_res)
    return sweeps[0]  # sorted by temperature


def _load_sweep(multi, level):
    """Return (sweep, VNA power [dBm]) at the given power level of a MultiPowerSweep."""
    powers = sorted(multi.vna_powers)
    p = powers[int(round(POWER_LEVELS[level] * (len(powers) - 1)))]
    return multi.at_power(p), p


def _plot_fit_result(result, label, plot_dir):
    """Generate a 4-panel diagnostic figure for a single fit result."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f = result.sweep.freqs
    z_data = result.sweep.s21
    z_model = result.s21_model
    z_cal = result.s21_calibrated
    f_r = result.f_r

    # Model resonance circle for comparison
    from mkidtools.models.s21 import resonance
    z_res_model = resonance(
        f, f_r=result.f_r,
        Q_i=result.Q_i, Q_c=result.Q_c,
        x_a=result.params["x_a"].value,
        a=result.params["a"].value,
    )

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Panel 1: |S21| vs frequency
    ax = axes[0, 0]
    f_mhz = (f - f_r) / 1e6
    ax.plot(f_mhz, 20 * np.log10(np.abs(z_data)), ".", ms=1.5, alpha=0.5, label="data")
    ax.plot(f_mhz, 20 * np.log10(np.abs(z_model)), "r-", lw=1.5, label="model")
    ax.set_xlabel(f"Frequency − {f_r/1e9:.6f} GHz (MHz)")
    ax.set_ylabel("|S21| (dB)")
    ax.legend(fontsize=8)
    ax.set_title("|S21| magnitude")

    # Panel 2: Phase vs frequency
    ax = axes[0, 1]
    ax.plot(f_mhz, np.unwrap(np.angle(z_data)), ".", ms=1.5, alpha=0.5, label="data")
    ax.plot(f_mhz, np.unwrap(np.angle(z_model)), "r-", lw=1.5, label="model")
    ax.set_xlabel(f"Frequency − {f_r/1e9:.6f} GHz (MHz)")
    ax.set_ylabel("Phase (rad)")
    ax.legend(fontsize=8)
    ax.set_title("S21 phase")

    # Panel 3: IQ circle (calibrated data)
    ax = axes[1, 0]
    ax.plot(z_cal.real, z_cal.imag, ".", ms=1.5, alpha=0.5, label="data (calibrated)")
    ax.plot(z_res_model.real, z_res_model.imag, "r-", lw=1.5, label="model resonance")
    ax.set_xlabel("Re(S21)")
    ax.set_ylabel("Im(S21)")
    ax.set_aspect("equal")
    ax.legend(fontsize=8)
    ax.set_title("IQ circle")

    # Panel 4: Residuals
    ax = axes[1, 1]
    residual = z_data - z_model
    ax.plot(f_mhz, residual.real * 1e3, ".", ms=1, alpha=0.5, label="Re")
    ax.plot(f_mhz, residual.imag * 1e3, ".", ms=1, alpha=0.5, label="Im")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel(f"Frequency − {f_r/1e9:.6f} GHz (MHz)")
    ax.set_ylabel("Residual (×10³)")
    ax.legend(fontsize=8)
    ax.set_title(f"Residuals (χ²_red = {result.redchi:.2f})")

    # Overall title with fit results
    p = result.params
    a_str = f", a={p['a'].value:.3f}" if p["a"].vary else ""
    fig.suptitle(
        f"{label}\n"
        f"f_r = {result.f_r/1e9:.7f} GHz,  "
        f"Q_i = {result.Q_i:.0f} ± {p['Q_i'].stderr or 0:.0f},  "
        f"Q_c = {result.Q_c:.0f} ± {p['Q_c'].stderr or 0:.0f}"
        f"{a_str}",
        fontsize=11,
    )
    fig.tight_layout()
    return fig


def test_fit_low_power(diagnostic_plot_dir, base_temperature_sweep):
    """Fit at low power (nearly linear) and generate diagnostic plot."""
    from mkidtools.fitting.s21_fit import fit_s21

    sweep, p = _load_sweep(base_temperature_sweep, "low")
    result = fit_s21(sweep, nonlinear=False)

    fig = _plot_fit_result(result, f"Low power ({p:.0f} dBm) — linear fit", diagnostic_plot_dir)
    fig.savefig(diagnostic_plot_dir / "s21_fit_low_power.png", dpi=150)
    print(
        f"\nLow power fit: f_r={result.f_r/1e9:.7f} GHz, Q_i={result.Q_i:.0f}, "
        f"Q_c={result.Q_c:.0f}, redchi={result.redchi:.2f}"
    )


def test_fit_medium_power(diagnostic_plot_dir, base_temperature_sweep):
    """Fit at medium power (moderate nonlinearity) and generate diagnostic plot."""
    from mkidtools.fitting.s21_fit import fit_s21

    sweep, p = _load_sweep(base_temperature_sweep, "medium")

    # Try both linear and nonlinear
    result_lin = fit_s21(sweep, nonlinear=False)
    result_nl = fit_s21(sweep, nonlinear=True)

    a_nl = result_nl.params["a"].value
    fig = _plot_fit_result(
        result_nl,
        f"Medium power ({p:.0f} dBm) — nonlinear fit (a={a_nl:.3f})",
        diagnostic_plot_dir,
    )
    fig.savefig(diagnostic_plot_dir / "s21_fit_medium_power.png", dpi=150)
    print(
        f"\nMedium power: linear redchi={result_lin.redchi:.2f}, "
        f"nonlinear redchi={result_nl.redchi:.2f}, a={a_nl:.3f}"
    )


def test_fit_high_power(diagnostic_plot_dir, base_temperature_sweep):
    """Fit at high power (strong nonlinearity) and generate diagnostic plot."""
    from mkidtools.fitting.s21_fit import fit_s21

    sweep, p = _load_sweep(base_temperature_sweep, "high")
    result = fit_s21(sweep, nonlinear=True)

    a = result.params["a"].value
    fig = _plot_fit_result(
        result,
        f"High power ({p:.0f} dBm) — nonlinear fit (a={a:.3f})",
        diagnostic_plot_dir,
    )
    fig.savefig(diagnostic_plot_dir / "s21_fit_high_power.png", dpi=150)
    print(
        f"\nHigh power fit: f_r={result.f_r/1e9:.7f} GHz, Q_i={result.Q_i:.0f}, "
        f"Q_c={result.Q_c:.0f}, a={a:.3f}, redchi={result.redchi:.2f}"
    )
