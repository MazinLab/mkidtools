"""Unit tests for mkidtools.pulses.readout (sub-sample readouts of filtered traces)."""

import numpy as np
import pytest

from mkidtools.pulses.filters import circular_responses, make_filter_bank
from mkidtools.pulses.readout import (
    aligned_readout,
    cmax_readout,
    eval_bandlimited,
    filtered_spectrum,
    interp_weights,
    readouts,
    reference_offset,
    template_lag,
)

N = 2000
FS = 0.8e6
L = 256


def _template_full():
    """(2, N) template with a fast rise (narrow filtered peak) at the record centre."""
    t = np.arange(N, dtype=float)
    x = np.clip(t - N // 2, 0, None)
    s = np.where(t >= N // 2, (1 - np.exp(-x / 1.2)) * np.exp(-x / 30.0), 0.0)
    s /= s.max()
    tf = np.array([-s, -0.3 * (1 - np.exp(-x / 1.2)) * np.exp(-x / 12.0) * (t >= N // 2)])
    X = np.fft.rfft(tf, axis=1)
    X[:, -1] = 0.0  # strictly band-limited: a fractional delay is then exact
    return np.fft.irfft(X, N, axis=1)


def _shift(x, delta):
    """Band-limited delay of the last axis by delta samples (x(t) → x(t − δ))."""
    X = np.fft.rfft(x, axis=-1)
    k = np.fft.rfftfreq(x.shape[-1])
    ph = np.exp(-2j * np.pi * np.multiply.outer(np.atleast_1d(delta), k))
    return np.fft.irfft(X[..., None, :] * ph, x.shape[-1], axis=-1)


def _bank():
    tf = _template_full()
    w0 = N // 2 - L // 2
    J = np.zeros((2, 2, L // 2 + 1), dtype=complex)
    J[0, 0] = 1e-4
    J[1, 1] = 2e-4
    return make_filter_bank(tf[:, w0 : w0 + L], J, FS, ("a", "b")), tf


def _events(amp, delta):
    tf = _template_full()
    sh = _shift(tf, delta)  # (2, n, N)
    return {"a": amp[:, None] * sh[0], "b": amp[:, None] * sh[1]}


@pytest.mark.unit
def test_interp_weights_reproduce_samples():
    rng = np.random.default_rng(1)
    for n in (64, 65):
        y = rng.normal(size=(3, n))
        P = np.fft.rfft(y, axis=1)
        assert interp_weights(n).sum() * n == pytest.approx(n)
        for j in (0, 7, n - 1):
            np.testing.assert_allclose(eval_bandlimited(P, j, n), y[:, j], atol=1e-12)


@pytest.mark.unit
def test_cmax_recovers_amplitude_and_subsample_arrival():
    bank, _ = _bank()
    rng = np.random.default_rng(3)
    n = 64
    amp = rng.uniform(0.5, 2.0, n)
    delta = rng.uniform(-0.5, 0.5, n)
    ev = _events(amp, delta)
    spec = {c: np.fft.rfft(v, axis=1) for c, v in ev.items()}
    for key in ("a", "2d"):
        P = filtered_spectrum(spec, bank, key, N)
        r = readouts(P, N, ("max", "vertex", "cmax"))
        cm = r["cmax"] / amp
        mx = r["max"] / amp
        # the band-limited maximum is independent of the sub-sample arrival
        assert np.ptp(cm) < 1e-8
        assert np.ptp(mx) > 1e-3  # the discrete maximum is not
        assert np.all(cm >= mx - 1e-12)
        # position tracks the injected delay exactly (up to a constant lag)
        off = r["cmax_pos"] - delta
        assert np.ptp(off) < 1e-6
        assert np.ptp(r["vertex_pos"] - delta) > 10 * np.ptp(off)
        # max equals circular_responses
        cr = circular_responses(spec, bank, N, which=[key])[key]
        np.testing.assert_array_equal(r["max"], cr["response"])


@pytest.mark.unit
def test_cmax_taylor_equals_direct_newton():
    bank, _ = _bank()
    rng = np.random.default_rng(5)
    amp = rng.uniform(0.5, 2.0, 20)
    ev = _events(amp, rng.uniform(-0.5, 0.5, 20))
    ev = {c: v + 0.02 * rng.normal(size=v.shape) for c, v in ev.items()}
    spec = {c: np.fft.rfft(v, axis=1) for c, v in ev.items()}
    P = filtered_spectrum(spec, bank, "2d", N)
    val, pos = cmax_readout(P, n_samples=N)
    # direct evaluation: parabolic start, then four Newton steps on the band-limited trace
    y = np.fft.irfft(P, N, axis=-1)
    j = np.argmax(y, axis=1)
    r = np.arange(y.shape[0])
    from mkidtools.pulses.filters import parabolic_vertex

    x = j + parabolic_vertex(y[r, (j - 1) % N], y[r, j], y[r, (j + 1) % N])
    kk = np.arange(N // 2 + 1)
    w1 = 2j * np.pi * kk / N
    wts = interp_weights(N)
    for _ in range(4):
        Q = P * np.exp(2j * np.pi * np.multiply.outer(x, kk) / N) * wts
        d1, d2 = (Q @ w1).real, (Q @ (w1 * w1)).real
        step = np.where(d2 < 0, -d1 / np.where(d2 < 0, d2, -1.0), 0.0)
        x = x + np.clip(step, -0.5, 0.5)
    direct = (P * np.exp(2j * np.pi * np.multiply.outer(x, kk) / N) * wts).real.sum(axis=1)
    np.testing.assert_allclose(val, direct, rtol=1e-12)
    np.testing.assert_allclose(pos, x, atol=1e-9)


@pytest.mark.unit
def test_aligned_and_fixed_readouts():
    bank, tf = _bank()
    rng = np.random.default_rng(9)
    amp = rng.uniform(0.5, 2.0, 30)
    delta = rng.uniform(-3, 3, 30)
    ev = _events(amp, delta)
    spec = {c: np.fft.rfft(v, axis=1) for c, v in ev.items()}
    tau_a = template_lag(bank, "a", {"a": tf[0], "b": tf[1]})
    tau_2 = template_lag(bank, "2d", tf)
    P_a = filtered_spectrum(spec, bank, "a", N)
    d_e = reference_offset(P_a, tau_a, N)
    # the parabolic reference offset is close to the true delay (noise-free)
    assert np.max(np.abs(d_e - delta)) < 0.1
    P2 = filtered_spectrum(spec, bank, "2d", N)
    al = aligned_readout(P2, tau_2, delta, N)  # true delay: noise-free value is amp × peak
    tmpl_peak = aligned_readout(
        filtered_spectrum(
            {"a": np.fft.rfft(tf[0])[None], "b": np.fft.rfft(tf[1])[None]}, bank, "2d", N
        ),
        tau_2,
        0.0,
        N,
    )[0]
    np.testing.assert_allclose(al / amp, tmpl_peak, rtol=1e-10)
    np.testing.assert_allclose(
        aligned_readout(P2, tau_2, delta, N), eval_bandlimited(P2, tau_2 + delta, N), rtol=1e-10
    )
    r = readouts(P2, N, ("fixed", "aligned"), tau0=tau_2, delta=d_e)
    np.testing.assert_allclose(r["fixed"], aligned_readout(P2, tau_2, 0.0, N))
    with pytest.raises(ValueError):
        readouts(P2, N, ("aligned",), tau0=tau_2)
    with pytest.raises(ValueError):
        readouts(P2, N, ("bogus",))
