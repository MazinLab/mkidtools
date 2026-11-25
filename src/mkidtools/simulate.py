"""Synthetic MKID data with known parameters, for tutorials, tests and checking fits.

Every generator returns data in the same containers the loaders produce
(:class:`~mkidtools.data.SweepData`, :class:`~mkidtools.data.MultiPowerSweep`), together with
the true parameters, so you can run an analysis exactly as on measured data and compare what it
recovers with the truth. This is the quickest way to learn what each fit parameter does, and to
check that a fit setup can recover the parameters you care about before trusting it on real
data.

Generators
----------
- :func:`resonator_s21`: ideal notch-type resonance, no readout chain.
- :func:`make_s21_sweep`: one resonance with gain, cable delay, impedance-mismatch asymmetry,
  optional kinetic-inductance nonlinearity and noise.
- :func:`make_feedline_sweep`: a wide sweep over several resonators on one feedline, with cable
  delay, standing-wave ripple and noise, for resonator finding.
- :func:`make_temperature_sweep`: one resonator measured at several temperatures, with f_r(T)
  and Q_i(T) from the Mattis–Bardeen + TLS model.
- :func:`make_power_sweep`: one resonator at several readout powers from the self-consistent
  power-response model (kinetic-inductance nonlinearity, TLS saturation, readout heating).
- :func:`write_analog_run`: a complete analog-readout run (sweep, noise and photon pulses at
  several wavelengths) written to disk in the mkidcalculator file format that
  :mod:`mkidtools.io.analog_readout` reads; it returns the true parameters and the file paths.

All randomness comes from a ``seed`` argument, so repeated calls return identical data.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mkidtools.data import MultiPowerSweep, SweepData
from mkidtools.models.s21 import baseline, mixer, s21_model
from mkidtools.models.temperature_model import predict_fr_qi
from mkidtools.models.tls import internal_power_dbm

__all__ = [
    "resonator_s21",
    "make_s21_sweep",
    "make_feedline_sweep",
    "make_temperature_sweep",
    "example_power_model",
    "make_power_sweep",
    "write_analog_run",
]


def resonator_s21(freqs: ArrayLike, f_r: float, Q_i: float, Q_c: float) -> NDArray[np.complex128]:
    """Ideal S21 of a notch-type (shunt-coupled) resonator, with no readout chain.

    Parameters
    ----------
    freqs : array_like
        Probe frequencies [Hz].
    f_r : float
        Resonant frequency [Hz].
    Q_i, Q_c : float
        Internal and coupling quality factors.

    Returns
    -------
    ndarray of complex
        ``S21 = 1 - (Q_r/Q_c) / (1 + 2 i Q_r x)`` with ``x = (f - f_r)/f_r`` and
        ``1/Q_r = 1/Q_i + 1/Q_c``. Far from resonance S21 → 1; on resonance its depth is
        ``Q_r/Q_c``.

    Notes
    -----
    See ``docs/background/s21-model.md`` for the full model that
    :func:`~mkidtools.fitting.s21_fit.fit_s21` fits, which adds the readout chain and
    asymmetry.
    """
    f = np.asarray(freqs, dtype=float)
    Q_r = 1.0 / (1.0 / Q_i + 1.0 / Q_c)
    return 1.0 - (Q_r / Q_c) / (1.0 + 2j * Q_r * (f - f_r) / f_r)


def make_s21_sweep(
    f_r: float = 5e9,
    Q_i: float = 1e5,
    Q_c: float = 5e4,
    *,
    g0: float = 0.3,
    g1: float = 0.005,
    g2: float = 0.0,
    phi0: float = 1.0,
    phi1: float = -200.0,
    x_a: float = 0.0,
    a: float = 0.0,
    noise: float = 1e-4,
    n_points: int = 1001,
    bw_factor: float = 10.0,
    temperature: float = 0.01,
    power_vna_dbm: float = -70.0,
    input_attenuation_dB: float = 0.0,
    forward_sweep: bool = True,
    seed: int = 0,
) -> tuple[SweepData, dict[str, float]]:
    """One resonance as a VNA would measure it, with the readout chain and noise.

    The data are drawn from :func:`~mkidtools.models.s21.s21_model`, the same model that
    :func:`~mkidtools.fitting.s21_fit.fit_s21` fits.

    Parameters
    ----------
    f_r : float, optional
        Resonant frequency [Hz] (at low power, if ``a > 0``).
    Q_i, Q_c : float, optional
        Internal and coupling quality factors.
    g0, g1, g2 : float, optional
        Gain polynomial ``g0 + g1 x_m + g2 x_m²`` in the fractional detuning
        ``x_m = (f - f_m)/f_m`` from the sweep centre ``f_m``: amplitude at the centre, slope and
        curvature of the baseline, all three in the units of S21 (additive, not relative to
        ``g0``). ``x_m`` is small (±``bw_factor``/(2 Q_r) at the sweep edges), so a visible
        slope or curvature needs large coefficients: the default ``g1 = 0.005`` changes the
        gain by only ~10⁻⁶, and ``g2 = -5e5`` lowers it by 0.045 at x_m = ±3×10⁻⁴.
    phi0 : float, optional
        Overall phase of the baseline [rad].
    phi1 : float, optional
        Phase slope in ``x_m`` [rad per unit fractional detuning]; a cable delay τ gives
        ``phi1 = -2π f_m τ``.
    x_a : float, optional
        Asymmetry from impedance mismatch (fractional detuning of the S21 asymmetry);
        0 gives a symmetric dip.
    a : float, optional
        Kinetic-inductance nonlinearity parameter (Swenson et al. 2013). The resonance
        bifurcates above ``a = 4√3/9 ≈ 0.77``.
    noise : float, optional
        Standard deviation of the complex Gaussian noise added to S21, relative to ``g0``.
    n_points : int, optional
        Number of frequency points.
    bw_factor : float, optional
        Sweep span in resonator linewidths ``f_r/Q_r``.
    temperature : float, optional
        Bath temperature stored in the sweep [K].
    power_vna_dbm : float, optional
        VNA output power stored in the sweep [dBm].
    input_attenuation_dB : float, optional
        Input-line attenuation stored in the sweep [dB].
    forward_sweep : bool, optional
        Sweep direction, which matters only for a bifurcated (``a > 0.77``) resonance.
    seed : int, optional
        Seed for the noise.

    Returns
    -------
    sweep : SweepData
        The synthetic measurement.
    truth : dict
        The parameters used: ``f_r``, ``Q_i``, ``Q_c``, ``Q_r``, ``g0``, ``phi1``, ``x_a``,
        ``a``.
    """
    Q_r = Q_i * Q_c / (Q_i + Q_c)
    span = f_r / Q_r * bw_factor
    f = np.linspace(f_r - span / 2, f_r + span / 2, n_points)
    f_m = 0.5 * (f[0] + f[-1])
    z = s21_model(
        f, f_r=f_r, Q_i=Q_i, Q_c=Q_c, f_m=f_m, g0=g0, g1=g1, g2=g2,
        phi0=phi0, phi1=phi1, x_a=x_a, a=a, forward_sweep=forward_sweep,
    )  # fmt: skip
    rng = np.random.default_rng(seed)
    z = z + noise * g0 * (rng.standard_normal(f.size) + 1j * rng.standard_normal(f.size))
    sweep = SweepData(
        freqs=f,
        s21=z,
        temperature=temperature,
        power_vna_dbm=power_vna_dbm,
        input_attenuation_dB=input_attenuation_dB,
        resonator_freq_nominal=f_r,
    )
    truth = dict(f_r=f_r, Q_i=Q_i, Q_c=Q_c, Q_r=Q_r, g0=g0, phi1=phi1, x_a=x_a, a=a)
    return sweep, truth


def make_feedline_sweep(
    resonators: Sequence[tuple[float, float, float]],
    f_lo: float = 4.0e9,
    f_hi: float = 4.5e9,
    step: float = 2000.0,
    *,
    delay_s: float = 0.0,
    gain_ripple: float = 0.0,
    ripple_period_hz: float = 20.0e6,
    noise: float = 0.0,
    temperature: float = 0.03,
    power_vna_dbm: float = -60.0,
    seed: int = 0,
) -> SweepData:
    """A wide sweep of a feedline carrying several resonators.

    Parameters
    ----------
    resonators : sequence of (f_r, Q_i, Q_c)
        The resonators [Hz, -, -]. Their S21 multiply, as for resonators sharing a feedline.
    f_lo, f_hi, step : float, optional
        Frequency grid ``numpy.arange(f_lo, f_hi, step)`` [Hz].
    delay_s : float, optional
        Cable delay τ [s], applied as ``exp(-2πi f τ)``. Real setups have tens of ns.
    gain_ripple : float, optional
        Fractional amplitude of a sinusoidal standing-wave ripple in ``|S21|``.
    ripple_period_hz : float, optional
        Period of that ripple [Hz].
    noise : float, optional
        Standard deviation of complex Gaussian noise added to S21.
    temperature : float, optional
        Bath temperature stored in the sweep [K].
    power_vna_dbm : float, optional
        VNA power stored in the sweep [dBm].
    seed : int, optional
        Seed for the noise.

    Returns
    -------
    SweepData
        The feedline sweep. Find the resonators with
        :func:`~mkidtools.resonator_id.find_resonators` or
        :func:`~mkidtools.resonator_id.find_resonators_phase`.
    """
    freqs = np.arange(f_lo, f_hi, step)
    s21 = np.ones_like(freqs, dtype=np.complex128)
    for f_r, q_i, q_c in resonators:
        s21 *= resonator_s21(freqs, f_r, q_i, q_c)
    if gain_ripple:
        s21 *= 1.0 + gain_ripple * np.sin(2.0 * np.pi * freqs / ripple_period_hz)
    if delay_s:
        s21 *= np.exp(-2j * np.pi * freqs * delay_s)
    if noise:
        rng = np.random.default_rng(seed)
        s21 = s21 + noise * (rng.standard_normal(freqs.size) + 1j * rng.standard_normal(freqs.size))
    return SweepData(freqs=freqs, s21=s21, temperature=temperature, power_vna_dbm=power_vna_dbm)


def make_temperature_sweep(
    temperatures: ArrayLike,
    *,
    T_c: float = 1.2,
    bcs_ratio: float = 1.76,
    gamma_ratio: float = 1e-4,
    alpha: float = 0.5,
    f_r_base: float = 5e9,
    Q_c: float = 5e4,
    Q_i_floor: float = 2e5,
    F_tan_delta: float = 0.0,
    Pc_dbm: float = -90.0,
    power_vna_dbm: float | Sequence[float] = -60.0,
    input_attenuation_dB: float = 60.0,
    x_a: float = 0.0,
    noise: float = 1e-4,
    n_points: int = 1001,
    bw_factor: float = 10.0,
    seed: int = 0,
    n_iter: int = 4,
) -> tuple[list[SweepData], dict[str, object]]:
    """One resonator measured at several bath temperatures, and optionally several powers.

    f_r(T, P) and Q_i(T, P) follow :func:`~mkidtools.models.temperature_model.predict_fr_qi`:
    the Dynes-broadened Mattis–Bardeen response of the superconductor, a temperature-independent
    loss floor and, if ``F_tan_delta > 0``, two-level-system (TLS) loss and frequency shift,
    which depend on the internal power. Each (T, P) point's S21 is then generated as in
    :func:`make_s21_sweep`.

    Parameters
    ----------
    temperatures : array_like
        Bath temperatures [K].
    T_c : float, optional
        Critical temperature [K]. The default, 1.2 K, is close to aluminium.
    bcs_ratio : float, optional
        Gap ratio Δ₀/(k_B T_c); 1.76 is the weak-coupling BCS value.
    gamma_ratio : float, optional
        Dynes broadening Γ/Δ₀.
    alpha : float, optional
        Kinetic-inductance fraction L_k/L_total.
    f_r_base : float, optional
        Resonant frequency at the first temperature and first power [Hz].
    Q_c : float, optional
        Coupling quality factor (temperature independent).
    Q_i_floor : float, optional
        Temperature-independent internal quality factor from other losses.
    F_tan_delta : float, optional
        TLS strength F·tanδ (0 disables TLS).
    Pc_dbm : float, optional
        TLS saturation power, internal [dBm].
    power_vna_dbm : float or sequence of float, optional
        VNA output power(s) [dBm]. Give several to simulate a temperature *and* power sweep: all
        (T, P) points come from one model evaluation, so the power dependence of the TLS shift
        and loss is consistent between powers. The power at the device is ``power_vna_dbm -
        input_attenuation_dB``.
    input_attenuation_dB : float, optional
        Input-line attenuation [dB].
    x_a : float, optional
        S21 asymmetry, as in :func:`make_s21_sweep`.
    noise : float, optional
        Relative S21 noise.
    n_points, bw_factor : optional
        Points and span (in linewidths) of each sweep.
    seed : int, optional
        Seed; the sweep at flat index ``i`` uses ``seed + i``.
    n_iter : int, optional
        Internal power depends on Q_i and the TLS part of Q_i depends on internal power; this
        many fixed-point passes make the two consistent.

    Returns
    -------
    sweeps : list of SweepData
        One sweep per (T, P) point, temperature-major: all powers of the first temperature,
        then all powers of the second, and so on. With a single power this is one sweep per
        temperature, in input order.
    truth : dict
        Arrays with one entry per sweep: ``T``, ``P_vna_dbm``, ``f_r``, ``Q_i`` and
        ``P_int_dbm`` (internal power, or None without TLS); and the model parameters
        ``T_c``, ``bcs_ratio``, ``Delta0_J`` (Δ₀ = bcs_ratio·k_B·T_c [J]), ``gamma_ratio``,
        ``alpha``, ``Q_c``, ``Q_i_floor``, ``F_tan_delta``, ``Pc_dbm``.
    """
    from scipy.constants import k as k_B

    T_in = np.atleast_1d(np.asarray(temperatures, dtype=float))
    P_in = np.atleast_1d(np.asarray(power_vna_dbm, dtype=float))
    T_grid, P_grid = np.meshgrid(T_in, P_in, indexing="ij")
    T, P_vna = T_grid.ravel(), P_grid.ravel()
    common = dict(
        T_c=T_c,
        bcs_ratio=bcs_ratio,
        gamma_ratio=gamma_ratio,
        f_probe=f_r_base,
        f_r_base=f_r_base,
        Q_i_floor_inv=1.0 / Q_i_floor,
        alpha=alpha,
    )
    f_r, Q_i = predict_fr_qi(T, **common)
    P_int = None
    if F_tan_delta:
        P_dev = P_vna - input_attenuation_dB
        Q_c_arr = np.full(T.shape, Q_c)
        for _ in range(n_iter):
            P_int = internal_power_dbm(P_dev, Q_i, Q_c_arr)
            f_r, Q_i = predict_fr_qi(
                T, **common, powers_int_dbm=P_int, F_tan_delta=F_tan_delta, Pc_dbm=Pc_dbm
            )
    sweeps = []
    for i, (t, p, fr, qi) in enumerate(zip(T, P_vna, f_r, Q_i, strict=True)):
        sweep, _ = make_s21_sweep(
            f_r=float(fr), Q_i=float(qi), Q_c=Q_c, x_a=x_a, noise=noise, n_points=n_points,
            bw_factor=bw_factor, temperature=float(t), power_vna_dbm=float(p),
            input_attenuation_dB=input_attenuation_dB, seed=seed + i,
        )  # fmt: skip
        sweeps.append(sweep)
    truth: dict[str, object] = dict(
        T=T, P_vna_dbm=P_vna, f_r=np.asarray(f_r), Q_i=np.asarray(Q_i), P_int_dbm=P_int,
        T_c=T_c, bcs_ratio=bcs_ratio, Delta0_J=bcs_ratio * k_B * T_c, gamma_ratio=gamma_ratio,
        alpha=alpha, Q_c=Q_c, Q_i_floor=Q_i_floor, F_tan_delta=F_tan_delta, Pc_dbm=Pc_dbm,
    )  # fmt: skip
    return sweeps, truth


def example_power_model(
    f_r0: float = 4.5e9,
    T_bath: float = 0.015,
    T_c: float = 0.8,
    *,
    Q_c: float = 3.6e4,
    n_KI: float = 1.6e9,
    tls: bool = True,
    heating: bool = True,
):
    """A representative power-response model for :func:`make_power_sweep`.

    Parameters
    ----------
    f_r0 : float, optional
        Low-power resonant frequency [Hz].
    T_bath : float, optional
        Bath temperature [K], used for the quasiparticle response ratio.
    T_c : float, optional
        Critical temperature [K] (with the BCS gap ratio).
    Q_c : float, optional
        Coupling quality factor.
    n_KI : float, optional
        Kinetic-inductance nonlinearity scale, in photons: the stored photon number at which the
        nonlinear frequency shift is one linewidth-sized unit (see
        :class:`~mkidtools.models.self_consistent.PowerResponseModel`).
    tls : bool, optional
        Include saturable TLS loss.
    heating : bool, optional
        Include readout heating of quasiparticles.

    Returns
    -------
    PowerResponseModel
        The model, with ``inv_Q_other = 3e-6`` and, when enabled, TLS loss ``4e-6`` saturating
        at 20 photons and a quasiparticle loss ``2e-6`` heated with scale ``n_h = 1e4``.
    """
    from mkidtools.models.gap import BCS_RATIO, K_B
    from mkidtools.models.mb_response import qp_response_ratio
    from mkidtools.models.self_consistent import PowerResponseModel

    params: dict[str, float] = dict(f_r0=f_r0, Q_c=Q_c, x_a=5e-6, inv_Q_other=3e-6, n_KI=n_KI)
    if tls:
        params.update(tls_A_eff=4e-6, tls_n_sat=20.0, tls_beta=1.0)
    if heating:
        beta = qp_response_ratio(T_bath, BCS_RATIO * K_B * T_c, f_r0)
        params.update(inv_Q_qp0=2e-6, n_h=1e4, r=0.0, beta_qp=beta)
    return PowerResponseModel(**params)


def make_power_sweep(
    model,
    powers_device_dbm: ArrayLike,
    *,
    temperature: float = 0.015,
    input_attenuation_dB: float = 65.0,
    n_f: int = 301,
    span: float = 8e5,
    noise: float = 1e-3,
    phi1: float = -1200.0,
    forward: bool = True,
    seed: int = 0,
):
    """One resonator at several readout powers, from the self-consistent power-response model.

    Each power's S21 is the solution of the self-consistent model (kinetic-inductance
    nonlinearity, TLS saturation and readout heating, as set in ``model``) multiplied by its own
    random complex baseline ``(c0 + c1 x̂) e^{i phi1 x_m}`` and noise, as a real power sweep
    has a different gain at every power.

    Parameters
    ----------
    model : PowerResponseModel
        The resonator, e.g. from :func:`example_power_model`.
    powers_device_dbm : array_like
        Readout powers at the device input [dBm]. The sweep stores them as VNA powers,
        ``powers_device_dbm + input_attenuation_dB``.
    temperature : float, optional
        Bath temperature stored in the sweep [K].
    input_attenuation_dB : float, optional
        Input-line attenuation stored in the sweep [dB].
    n_f : int, optional
        Number of frequency points.
    span : float, optional
        Frequency span [Hz], centred on ``model.f_r0``.
    noise : float, optional
        Relative S21 noise.
    phi1 : float, optional
        Cable-delay phase slope shared by all powers [rad per unit fractional detuning].
    forward : bool, optional
        Sweep direction (matters for bifurcated powers).
    seed : int, optional
        Seed for baselines and noise.

    Returns
    -------
    sweep : MultiPowerSweep
        The synthetic power sweep, keyed by VNA power [dBm].
    solution : SelfConsistentSolution
        The model's internal state at every power and frequency (photon number, detuning,
        quality factors), for comparison with what the fits recover.
    """
    from mkidtools.models.self_consistent import s21_self_consistent

    rng = np.random.default_rng(seed)
    f0 = model.f_r0
    f = np.linspace(f0 - span / 2, f0 + span / 2, n_f)
    P_dev_W = 1e-3 * 10.0 ** (np.asarray(powers_device_dbm, dtype=float) / 10.0)
    R, sol = s21_self_consistent(f, model, P_dev_W, forward)
    f_m = 0.5 * (f[0] + f[-1])
    x_m = (f - f_m) / f_m
    x_hat = x_m / np.abs(x_m).max()
    phase = np.exp(1j * phi1 * x_m)
    data = {}
    for i, p_dev in enumerate(np.asarray(powers_device_dbm, dtype=float)):
        amp = rng.uniform(0.5, 2.0)
        c0 = amp * np.exp(1j * rng.uniform(-np.pi, np.pi))
        c1 = c0 * (rng.normal(0, 0.05) + 1j * rng.normal(0, 0.003))
        z = (c0 + c1 * x_hat) * phase * R[i]
        key = float(np.round(p_dev + input_attenuation_dB, 9))
        data[key] = z + noise * amp * (rng.normal(size=n_f) + 1j * rng.normal(size=n_f))
    sweep = MultiPowerSweep(
        freqs=f,
        s21_by_power=data,
        temperature=temperature,
        input_attenuation_dB=input_attenuation_dB,
        resonator_freq_nominal=f0,
    )
    return sweep, sol


def write_analog_run(
    root: str | os.PathLike,
    *,
    dataset: str = "run1",
    wavelengths_nm: Sequence[float] = (400.0, 550.0, 800.0),
    n_pulses: int = 1000,
    n_samples: int = 4000,
    sample_rate: float = 0.8e6,
    f_r: float = 4.5e9,
    Q_i: float = 1e5,
    Q_c: float = 2.5e4,
    x_a: float = 2e-6,
    a: float = 0.2,
    f_tone: float | None = None,
    g0: float = 0.05,
    g1: float = 20.0,
    g2: float = -1e4,
    phi0: float = 0.8,
    phi1: float = -1500.0,
    alpha: float = 1.15,
    beta: float = 0.2,
    gamma: float = -0.008,
    delta: float = 0.006,
    dx_per_ev: float = 1.0e-5,
    loss_ratio: float = 0.4,
    tau_rise: float = 1.5e-6,
    tau_decay: float = 40e-6,
    amplitude_spread: float = 0.0,
    amp_noise: float = 0.015,
    tls_noise: float = 3e-18,
    sweep_noise: float = 5e-4,
    n_sweep_points: int = 500,
    sweep_span: float = 10.0,
    n_noise_traces: int = 10,
    n_noise_samples: int = 40000,
    bad_fraction: float = 0.03,
    attenuation_dB: float = 50.0,
    temperature_mK: float = 20.0,
    seed: int = 0,
) -> dict[str, object]:
    """Write a synthetic analog-readout run (sweep, noise, photon pulses) to disk.

    One resonator is read out by a homodyne IQ mixer. The run contains one frequency sweep with
    its noise record, and one pulse run per wavelength, each with its own noise record, all
    generated from a single set of true parameters. The files have the names, array layouts and
    metadata that :mod:`mkidtools.io.analog_readout` and
    :class:`~mkidtools.pulses.sources.AnalogPulseSource` read, so a synthetic run goes through
    exactly the analysis of a measured one: :func:`~mkidtools.io.analog_readout.build_manifest`,
    a sweep fit with ``fit_s21(..., mixer=True, iq_offset=...)`` and
    :func:`~mkidtools.pulses.reduce.reduce_pulse_file`.

    Parameters
    ----------
    root : str or path-like
        Data root. The files go into ``root/dataset/`` (created if needed), because
        :func:`~mkidtools.io.analog_readout.build_manifest` treats each sub-folder of the root
        as one data set.
    dataset : str, optional
        Name of the data-set folder. Default ``"run1"``.
    wavelengths_nm : sequence of float, optional
        Photon wavelength of each pulse run [nm]. Default (400, 550, 800) nm, i.e. 3.10, 2.25
        and 1.55 eV.
    n_pulses : int, optional
        Pulse records per run (at least 10). Default 1000 (16 MB per run on disk).
    n_samples : int, optional
        Samples per pulse record. The trigger is at sample ``n_samples // 2``. Default 4000.
    sample_rate : float, optional
        Sampling rate [Hz]. Default 0.8 MHz.
    f_r : float, optional
        Low-power resonance frequency [Hz]. Default 4.5 GHz.
    Q_i, Q_c : float, optional
        Internal and coupling quality factors. Defaults 1e5 and 2.5e4 (Q_r = 2e4).
    x_a : float, optional
        Impedance-mismatch asymmetry of the resonance (fractional detuning). Default 2e-6.
    a : float, optional
        Swenson kinetic-inductance nonlinearity parameter at the readout power (0 = linear;
        bifurcation at 0.77). Default 0.2.
    f_tone : float, optional
        Readout tone [Hz]. Default: the bottom of the nonlinear resonance dip,
        ``f_r (1 - a/Q_r)``.
    g0, g1, g2 : float, optional
        Gain polynomial of the readout chain (raw ADC units), see
        :func:`~mkidtools.models.s21.baseline`. Defaults 0.05, 20, -1e4.
    phi0, phi1 : float, optional
        Baseline phase [rad] and phase slope [rad per unit fractional detuning from the band
        centre]. The default ``phi1 = -1500`` is a cable delay of 53 ns at 4.5 GHz.
    alpha, beta : float, optional
        IQ-mixer amplitude imbalance and phase imbalance [rad] (see
        :func:`~mkidtools.models.s21.mixer`). Defaults 1.15 and 0.2 rad.
    gamma, delta : float, optional
        Mixer DC offsets of I and Q (raw units). They are also written, with a little noise,
        as the sweep's ``z_offset``, whose mean is the ``iq_offset`` the fit needs.
    dx_per_ev : float, optional
        Responsivity: quasiparticle frequency shift per unit photon energy, the peak
        δx_qp = −δf_r/f_r of a pulse divided by the photon energy [1/eV]. Default 1e-5,
        which gives analytic phase depths of about 0.64 rad/eV (1.0 to 2.0 rad for the default
        wavelengths) at the default Q values.
    loss_ratio : float, optional
        δ(1/Q_i)/δx_qp of a pulse (the dissipation response relative to the frequency
        response). Default 0.4.
    tau_rise, tau_decay : float, optional
        Rise and decay times [s] of the double-exponential pulse shape
        (1 - e^(-t/τ_rise)) e^(-t/τ_decay). Defaults 1.5 µs and 40 µs.
    amplitude_spread : float, optional
        Fractional rms scatter of the pulse amplitude from photon to photon at a fixed
        energy (quasiparticle-number fluctuations, position dependence). It limits the
        resolving power to about 1/(2.355·amplitude_spread) however low the noise.
        Default 0: the line width then comes from the noise alone.
    amp_noise : float, optional
        Amplifier noise: standard deviation of white complex noise per quadrature and per
        sample, relative to the baseline amplitude at the tone (calibrated-S21 units).
        Default 0.015.
    tls_noise : float, optional
        Two-level-system frequency noise: one-sided PSD of δf_r/f_r at 1 kHz [1/Hz], falling as
        f^(-1/2) and rolled off above the resonator bandwidth f_r/(2 Q_r). It moves the state
        along the frequency (phase) direction only. Default 3e-18, which makes the phase
        noise several times the dissipation noise at 1 kHz; 0 disables it.
    sweep_noise : float, optional
        Noise of the frequency sweep, relative to the baseline amplitude (a sweep averages
        many samples per point). Default 5e-4.
    n_sweep_points : int, optional
        Points of the frequency sweep. Default 500.
    sweep_span : float, optional
        Sweep span in resonator linewidths f_r/Q_r. Default 10.
    n_noise_traces, n_noise_samples : int, optional
        Shape of each noise record. ``n_noise_samples`` must be at least the longest filter
        or noise-spectrum length used in the reduction (1000 samples by default in
        :class:`~mkidtools.pulses.reduce.ReductionSettings`). Defaults 10 and 40000.
    bad_fraction : float, optional
        Fraction of the records of each run that carry a second photon: half of them a
        pile-up pulse after the trigger, half an extra pulse in the pre-trigger region. The
        reduction masks should reject them. Default 0.03.
    attenuation_dB : float, optional
        Readout attenuator setting recorded in the files [dB]. Default 50.
    temperature_mK : float, optional
        Temperature set point recorded in the files [mK]. Default 20.
    seed : int, optional
        Seed of every random number. Default 0.

    Returns
    -------
    dict
        The truth and the file paths:

        - ``params``: the S21 and mixer parameters in :func:`~mkidtools.fitting.s21_fit.fit_s21`
          names (Hz), ready for :meth:`mkidtools.pulses.loop.LoopParams.from_package`;
          the same values are also top-level keys (``f_r``, ``Q_i``, ``Q_c``, ``x_a``, ``a``,
          ``f_m``, ``g0``, ``g1``, ``g2``, ``phi0``, ``phi1``, ``alpha``, ``beta``,
          ``gamma``, ``delta``);
        - ``Q_r``, ``f_tone`` [Hz], ``x_bias`` (detuning of the tone, Swenson branch),
          ``x_ki_op`` (kinetic-inductance part of it), ``resonators`` (``{"A": f_r}``, a
          mapping for ``build_manifest``);
        - ``wavelengths_nm``, ``energies_eV`` (arrays, one entry per run, in run order);
        - ``dx_per_ev`` [1/eV], ``dqi_inv_per_ev`` (δ(1/Q_i) per eV, = loss_ratio·dx_per_ev);
        - ``phase_depth_rad``, ``dissipation_depth_rad``: depth of the noise-free pulse of
          each line in mkidcalculator's analytic phase and dissipation coordinates at the true
          loop parameters (what the optimal-filter response of set (a) estimates);
        - ``amplitude_spread``, ``amp_noise``, ``tls_noise``, ``tau_rise``, ``tau_decay``,
          ``sample_rate`` [Hz], ``n_samples``, ``n_pulses``;
        - ``bad_records``: list (per run) of the record indices that carry a second photon;
        - ``root``, ``dataset_dir``, ``sweep_path``, ``sweep_noise_path``, ``pulse_paths``,
          ``noise_paths`` (lists, in run order) and ``stamps`` (``"sweep"`` and ``"pulses"``).

    Raises
    ------
    ValueError
        If ``n_pulses < 10``, ``n_noise_samples < 1000`` or ``n_samples < 200``.

    Notes
    -----
    **Pulse model.** A photon of energy E absorbed at time t₀ raises the quasiparticle
    density, which lowers the resonance frequency and adds loss. Both follow the same shape,

        δx_qp(t) = A s(t − t₀),    δ(1/Q_i)(t) = loss_ratio · δx_qp(t),

    with s the double exponential normalised to a peak of 1 and A = dx_per_ev · E ·
    (1 + amplitude_spread · N(0, 1)). The tone sees the generator detuning
    y = x_g + δx_qp + x_KI with x_g = (f_tone − f_r)/f_r. The kinetic-inductance shift x_KI is
    proportional to the stored energy, x_KI = x_KI,op |w_op|²/|w|² with w = 1/Q_i + 1/Q_c + 2iy,
    and is solved self-consistently; at the operating point it equals the Swenson value of
    the sweep, so the sweep and the pulses come from one resonator. The state (1/Q_i, y) is
    mapped to S₂₁ by :func:`~mkidtools.models.iq_inversion.s21_from_state` (the exact,
    steady-state resonance of :func:`~mkidtools.models.s21.resonance_from_detuning`, so the
    exact coordinates of :class:`~mkidtools.pulses.coordinates.ExactCoordinates` invert it),
    and through the baseline and the mixer to raw I/Q by
    :func:`~mkidtools.pulses.synthetic.raw_from_s21`. The resonator ring-down
    (2Q_r/ω ≈ 1.4 µs here) is not modelled beyond the finite rise time.

    **Noise.** TLS noise is added to y (the frequency direction) and amplifier noise to S₂₁
    before the mixer, in the pulse records and in the noise records alike, so the noise is
    stationary as the optimal filter assumes. Pulse and noise records are stored as float16,
    like the acquisition software; the quantisation step is far below the noise.

    **Files** (``<s>`` is a ``YYMMDD_HHMMSS`` stamp): ``sweep_0_0_0_0_0_<s>.npz``,
    ``noise_0_0_0_0_0_<s>.npz`` and ``config_sweep_<s>.yaml`` for the sweep, and per
    wavelength ``pulse_<s>.npz`` + ``pulse_<s>.npy``, ``noise_<s>.npz`` and
    ``config_pulse_<s>.yaml``, with ``n_pulses`` in the metadata equal to the records stored.
    The pulse runs are taken after the sweep and name it as their ``sweep_file``.

    Examples
    --------
    >>> import tempfile
    >>> from mkidtools.io.analog_readout import build_manifest
    >>> root = tempfile.mkdtemp()
    >>> truth = write_analog_run(root, n_pulses=20, n_noise_samples=4000)
    >>> manifest = build_manifest(root, resonators=truth["resonators"])
    >>> int((manifest.kind == "pulse").sum()), bool(manifest.exclude.any())
    (3, False)
    """
    import yaml

    from mkidtools.io.analog_readout import wavelength_to_energy_ev
    from mkidtools.models.iq_inversion import s21_from_state
    from mkidtools.pulses.coordinates import AnalyticCoordinates
    from mkidtools.pulses.loop import LoopParams
    from mkidtools.pulses.synthetic import raw_from_s21

    n_pulses, n_samples = int(n_pulses), int(n_samples)
    if n_pulses < 10:
        raise ValueError(f"n_pulses must be at least 10, got {n_pulses}")
    if n_noise_samples < 1000:
        raise ValueError(
            f"n_noise_samples must be at least 1000 (the default noise-spectrum length), "
            f"got {n_noise_samples}"
        )
    if n_samples < 200:
        raise ValueError(f"n_samples must be at least 200, got {n_samples}")
    rng = np.random.default_rng(seed)
    out_dir = Path(root) / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    win_dir = "C:\\data\\" + dataset  # the acquisition computer's folder, as stored in the files

    # ---------------------------------------------------------------- truth
    Q_r = 1.0 / (1.0 / Q_i + 1.0 / Q_c)
    if f_tone is None:
        f_tone = f_r * (1.0 - a / Q_r)
    f_tone = float(f_tone)
    f_c = float(np.round(f_tone, -4))  # band centre (10 kHz grid), = f_m of the baseline
    params = dict(
        f_r=f_r, Q_i=Q_i, Q_c=Q_c, x_a=x_a, a=a, f_m=f_c, g0=g0, g1=g1, g2=g2,
        phi0=phi0, phi1=phi1, alpha=alpha, beta=beta, gamma=gamma, delta=delta,
    )  # fmt: skip
    params = {k: float(v) for k, v in params.items()}
    loop = LoopParams.from_package(params, source="write_analog_run truth")
    mix = dict(alpha=alpha, beta=beta, gamma=0.0, delta=0.0)  # linear part of the mixer
    wavelengths = np.asarray(wavelengths_nm, dtype=float).ravel()
    energies = np.asarray(wavelength_to_energy_ev(wavelengths), dtype=float)
    t_start = datetime(2024, 1, 1, 12, 0, 0)
    stamps = [t_start + timedelta(minutes=15 * k) for k in range(wavelengths.size + 1)]
    stamp_s = [d.strftime("%y%m%d_%H%M%S") for d in stamps]

    # ---------------------------------------------------------------- sweep
    half = 0.5 * sweep_span * f_r / Q_r
    freqs = np.linspace(f_c - half, f_c + half, int(n_sweep_points))
    bl = baseline(freqs, f_c, g0, g1, g2, phi0, phi1)
    n_sw = freqs.size
    z = s21_model(freqs, **params)
    z = z + mixer(sweep_noise * np.abs(bl) * _complex_normal(rng, n_sw), **mix)
    z_offset = gamma + 1j * delta + 0.1 * sweep_noise * g0 * _complex_normal(rng, 6)
    f_offset = np.linspace(freqs[0], freqs[-1], 6)
    zr = z - np.mean(z_offset.astype(np.complex64))
    noise_bias = np.array(
        [f_tone / 1e9, np.interp(f_tone, freqs, zr.real), np.interp(f_tone, freqs, zr.imag)]
    )
    sweep_name = f"sweep_0_0_0_0_0_{stamp_s[0]}.npz"
    sweep_params = {
        "attenuation": float(attenuation_dB),
        "directory": win_dir,
        "frequency": f_c / 1e9,
        "n_points": int(n_sw),
        "n_samples": 20000,
        "reverse_sweep": False,
        "sample_rate": sample_rate / 1e6,
        "span": 2 * half / 1e6,
        "temperature": float(temperature_mK),
    }
    np.savez(
        out_dir / sweep_name,
        freqs=(freqs / 1e9)[None, :],
        z=z.astype(np.complex64)[None, :],
        z_offset=z_offset.astype(np.complex64)[None, :],
        f_offset=(f_offset / 1e9)[None, :],
        calibration=np.array(None, dtype=object),
        noise_bias=noise_bias,
        metadata=_analog_metadata(sweep_params, stamps[0], sweep_name),
    )
    with open(out_dir / f"config_sweep_{stamp_s[0]}.yaml", "w") as fh:
        yaml.safe_dump(
            {
                "parameters": {sweep_name: sweep_params},
                "sweep": {
                    "directory": win_dir,
                    "frequencies": [f_c / 1e9],
                    "spans": [2 * half / 1e6],
                    "n_atten": 1,
                    "start_atten": float(attenuation_dB),
                    "stop_atten": float(attenuation_dB),
                    "n_temp": 1,
                    "start_temp": float(temperature_mK),
                    "stop_temp": float(temperature_mK),
                },
            },
            fh,
        )

    # ---------------------------------------------------------------- resonator state
    x_g = (f_tone - f_r) / f_r
    x_op = loop.x_bias(f_tone)
    x_ki_op = x_op - x_g
    inv_qi0 = 1.0 / Q_i
    asym = 2.0 * Q_c * x_a
    dt = 1.0 / sample_rate
    t = np.arange(n_samples) * dt
    trig = n_samples // 2
    f_ring = f_r / (2.0 * Q_r)

    def tls_psd(f):
        f = np.asarray(f, dtype=float)
        s = tls_noise * np.sqrt(1e3 / np.maximum(f, 100.0)) / (1.0 + (f / f_ring) ** 2)
        return np.where(f > 0, s, 0.0)

    def s21_records(u, n_rows, n_cols):
        """Noisy calibrated S21 for quasiparticle detuning u (shape (n_rows, n_cols))."""
        y = np.interp(u, u_grid, y_grid)
        if tls_noise > 0:
            y = y + _colored_noise(rng, n_rows, n_cols, sample_rate, tls_psd)
        s21 = s21_from_state(inv_qi0 + loss_ratio * u, y, Q_c, asym)
        return s21 + amp_noise * _complex_normal(rng, (n_rows, n_cols))

    def noise_record(path, name, stamp):
        u0 = np.zeros((int(n_noise_traces), int(n_noise_samples)))
        raw = raw_from_s21(s21_records(u0, *u0.shape), loop, f_tone)
        nparams = {
            "attenuation": float(attenuation_dB),
            "directory": win_dir,
            "frequency": f_tone / 1e9,
            "n_integrations": int(n_noise_traces),
            "off_res": False,
            "sample_rate": sample_rate / 1e6,
            "time": n_noise_samples / sample_rate,
        }
        _write_noise_npz(path, raw, f_tone, sample_rate, _analog_metadata(nparams, stamp, name))

    # amplitudes and second photons of every run first, to size the state table
    runs = []
    for e in energies:
        spread = 1.0 + amplitude_spread * rng.standard_normal(n_pulses)
        amp = np.clip(dx_per_ev * e * spread, 0.0, None)
        t0 = (trig - 1 + rng.uniform(0.0, 1.0, n_pulses)) * dt
        n_bad = int(round(bad_fraction * n_pulses))
        bad = np.sort(rng.choice(n_pulses, size=n_bad, replace=False))
        after = np.arange(n_bad) < (n_bad + 1) // 2
        rng.shuffle(after)
        t2 = np.where(
            after,
            (trig + rng.uniform(20, 1200, n_bad)) * dt,
            (trig - rng.uniform(150, 0.85 * trig, n_bad)) * dt,
        )
        spread2 = 1.0 + amplitude_spread * rng.standard_normal(n_bad)
        amp2 = np.clip(dx_per_ev * e * spread2, 0.0, None)
        runs.append((amp, t0, bad, t2, amp2))
    u_hi = 1.05 * max(r[0].max() + (r[4].max() if r[4].size else 0.0) for r in runs)
    u_grid, y_grid = _ki_state_table(u_hi, x_g, x_op, x_ki_op, inv_qi0, Q_c, loss_ratio)

    ta = AnalyticCoordinates(loop, f_tone)
    peak_u = dx_per_ev * energies
    y_peak = np.interp(peak_u, u_grid, y_grid)
    peak = ta(s21_from_state(inv_qi0 + loss_ratio * peak_u, y_peak, Q_c, asym))

    # ---------------------------------------------------------------- noise of the sweep
    sweep_noise_name = f"noise_0_0_0_0_0_{stamp_s[0]}.npz"
    noise_record(out_dir / sweep_noise_name, sweep_noise_name, stamps[0])

    # ---------------------------------------------------------------- pulse runs
    iq16 = np.dtype([("I", "<f2"), ("Q", "<f2")])
    pulse_paths, noise_paths = [], []
    chunk = 200
    for k, (wl, (amp, t0, bad, t2, amp2)) in enumerate(zip(wavelengths, runs, strict=True)):
        stamp, s = stamps[k + 1], stamp_s[k + 1]
        records = np.empty((1, n_pulses, n_samples), dtype=iq16)
        second = dict(zip(bad.tolist(), zip(t2, amp2, strict=True), strict=True))
        for i0 in range(0, n_pulses, chunk):
            i1 = min(i0 + chunk, n_pulses)
            u = amp[i0:i1, None] * _pulse_shape(t[None, :] - t0[i0:i1, None], tau_rise, tau_decay)
            for i in range(i0, i1):
                if i in second:
                    tt, aa = second[i]
                    u[i - i0] += aa * _pulse_shape(t - tt, tau_rise, tau_decay)
            raw = raw_from_s21(s21_records(u, i1 - i0, n_samples), loop, f_tone)
            records["I"][0, i0:i1] = raw.real
            records["Q"][0, i0:i1] = raw.imag
            del u, raw
        npy_name = f"pulse_{s}.npy"
        np.save(out_dir / npy_name, records)
        del records
        pparams = {
            "attenuation": float(attenuation_dB),
            "dead_time": 0.002,
            "directory": win_dir,
            "frequency": f_tone / 1e9,
            "n_pulses": int(n_pulses),
            "n_trace": int(n_samples),
            "sample_rate": sample_rate / 1e6,
            "sigma": 6.0,
            "source": float(wl),
            "sweep_file": win_dir + "\\" + sweep_name,
        }
        zero = np.zeros(1, dtype=[("I", "<f4"), ("Q", "<f4")])
        zero["I"], zero["Q"] = z_offset[0].real, z_offset[0].imag
        pulse_path = out_dir / f"pulse_{s}.npz"
        np.savez(
            pulse_path,
            freqs=np.array([f_tone / 1e9]),
            pulses=np.array(win_dir + "\\" + npy_name),
            zero=zero,
            metadata=_analog_metadata(pparams, stamp, pulse_path.name),
        )
        with open(out_dir / f"config_pulse_{s}.yaml", "w") as fh:
            yaml.safe_dump({"parameters": pparams}, fh)
        noise_path = out_dir / f"noise_{s}.npz"
        noise_record(noise_path, noise_path.name, stamp)
        pulse_paths.append(pulse_path)
        noise_paths.append(noise_path)

    truth: dict[str, object] = dict(params)
    truth.update(
        params=params,
        Q_r=Q_r,
        f_tone=f_tone,
        x_bias=x_op,
        x_ki_op=x_ki_op,
        resonators={"A": f_r},
        wavelengths_nm=wavelengths,
        energies_eV=energies,
        dx_per_ev=dx_per_ev,
        dqi_inv_per_ev=loss_ratio * dx_per_ev,
        phase_depth_rad=-peak["phase"],
        dissipation_depth_rad=-peak["dissipation"],
        amplitude_spread=amplitude_spread,
        amp_noise=amp_noise,
        tls_noise=tls_noise,
        tau_rise=tau_rise,
        tau_decay=tau_decay,
        sample_rate=sample_rate,
        n_samples=n_samples,
        n_pulses=n_pulses,
        bad_records=[r[2] for r in runs],
        root=Path(root),
        dataset_dir=out_dir,
        sweep_path=out_dir / sweep_name,
        sweep_noise_path=out_dir / sweep_noise_name,
        pulse_paths=pulse_paths,
        noise_paths=noise_paths,
        stamps={"sweep": stamp_s[0], "pulses": stamp_s[1:]},
    )
    return truth


def _complex_normal(rng: np.random.Generator, shape) -> NDArray[np.complex128]:
    """Complex Gaussian noise with unit standard deviation per quadrature."""
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def _pulse_shape(t: NDArray[np.float64], tau_rise: float, tau_decay: float) -> NDArray[np.float64]:
    """(1 − e^(−t/τ_r)) e^(−t/τ_d) for t ≥ 0 (0 before), scaled to a continuous peak of 1.

    The scale is the analytic maximum, at t* = τ_r ln(1 + τ_d/τ_r), so the sampled peak of a
    pulse with a sub-sample onset does not change its amplitude.
    """
    x = np.clip(t, 0.0, None)
    if tau_rise > 0:
        t_pk = tau_rise * np.log1p(tau_decay / tau_rise)
        s_max = -np.expm1(-t_pk / tau_rise) * np.exp(-t_pk / tau_decay)
        y = -np.expm1(-x / tau_rise) * np.exp(-x / tau_decay) / s_max
    else:
        y = np.exp(-x / tau_decay)
    return np.where(t > 0, y, 0.0)


def _colored_noise(
    rng: np.random.Generator, n_rows: int, n: int, fs: float, psd
) -> NDArray[np.float64]:
    """Real Gaussian rows of length n with one-sided PSD ``psd(f)`` [unit²/Hz] at rate fs [Hz]."""
    f = np.fft.rfftfreq(n, 1.0 / fs)
    amp = np.sqrt(psd(f) * n * fs / 4.0)
    c = amp * (rng.standard_normal((n_rows, f.size)) + 1j * rng.standard_normal((n_rows, f.size)))
    c[:, 0] = 0.0
    if n % 2 == 0:
        c[:, -1] = 0.0
    return np.fft.irfft(c, n, axis=1)


def _ki_state_table(
    u_hi: float,
    x_g: float,
    x_op: float,
    x_ki_op: float,
    inv_qi0: float,
    Q_c: float,
    loss_ratio: float,
    n_grid: int = 4097,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Detuning y(u) of the pulse model on a grid of quasiparticle detunings u ∈ [0, u_hi].

    Solves y = x_g + u + x_KI,op |w_op|²/|w|², w = 1/Q_i + 1/Q_c + 2iy with
    1/Q_i = 1/Q_i,0 + loss_ratio·u, by damped fixed-point iteration (a contraction for a
    Swenson parameter below bifurcation).
    """
    u = np.linspace(0.0, u_hi, int(n_grid))
    inv_qr = inv_qi0 + loss_ratio * u + 1.0 / Q_c
    c = x_ki_op * ((inv_qi0 + 1.0 / Q_c) ** 2 + 4.0 * x_op**2)
    y = x_g + u + x_ki_op
    for _ in range(1000):
        y_new = x_g + u + c / (inv_qr**2 + 4.0 * y**2)
        if np.max(np.abs(y_new - y)) < 1e-15:
            y = y_new
            break
        y = 0.5 * (y + y_new)
    resid = np.max(np.abs(y - (x_g + u + c / (inv_qr**2 + 4.0 * y**2))))
    if resid > 1e-12:
        raise RuntimeError(f"pulse-state iteration did not converge (residual {resid:.2e})")
    return u, y


def _analog_metadata(parameters: dict, stamp: datetime, file_name: str) -> NDArray:
    """The pickled ``metadata`` dict of an analog-readout npz (settings + empty thermometry)."""
    nan2 = (np.nan, np.nan)
    thermo = {
        "thermometer": {"channel": np.nan, "temperature": nan2, "resistance": nan2},
        "primary_amplifier": np.nan,
    }
    meta = {
        "parameters": dict(parameters),
        stamp.strftime("%Y%m%d_%H%M%S"): thermo,
        "file_name": file_name,
    }
    return np.array(meta, dtype=object)


def _write_noise_npz(
    path: Path, raw: NDArray[np.complex128], f_tone: float, fs: float, metadata: NDArray
) -> None:
    """Write raw noise rows (n_traces, n_samples) as an analog-readout ``noise_*.npz``."""
    from scipy.signal import welch

    noise = np.empty((1, 1) + raw.shape, dtype=[("I", "<f2"), ("Q", "<f2")])
    noise["I"][0, 0] = raw.real
    noise["Q"][0, 0] = raw.imag
    nper = min(800, raw.shape[1])
    f_psd, p_i = welch(raw.real, fs=fs, nperseg=nper, axis=-1)
    _, p_q = welch(raw.imag, fs=fs, nperseg=nper, axis=-1)
    psd = np.empty((1, 1, f_psd.size), dtype=[("I", "<f4"), ("Q", "<f4")])
    psd["I"][0, 0] = p_i.mean(axis=0)
    psd["Q"][0, 0] = p_q.mean(axis=0)
    np.savez(
        path,
        noise=noise,
        freqs=np.array([[f_tone / 1e9]]),
        f_psd=f_psd[None, :],
        psd=psd,
        metadata=metadata,
    )
