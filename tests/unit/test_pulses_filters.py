"""Unit tests for mkidtools.pulses.filters (noise spectra, optimal filters)."""

import numpy as np
import pytest
from scipy.signal import csd, fftconvolve, lfilter, welch

from mkidtools.pulses.filters import (
    PSDAccumulator,
    circular_responses,
    make_filter_bank,
    welch_spectrum,
)
from mkidtools.pulses.resolution import (
    FWHM_PER_SIGMA,
    gaussian_resolving_power,
    noise_limited_resolving_power,
)

FS = 0.8e6


def _coloured(n, rng, rho=0.9, mix=0.4):
    """Two correlated AR(1) channels plus white noise (stationary, coloured, cross-correlated)."""
    w = rng.normal(size=(3, n))
    a = lfilter([1.0], [1.0, -rho], w[0])
    b = lfilter([1.0], [1.0, -0.5], w[1])
    p = 0.05 * a + 0.03 * w[2]
    d = 0.02 * b + mix * 0.05 * a
    return p, d


def _template(L, c=None):
    t = np.arange(L)
    c = L // 2 if c is None else c
    x = np.clip(t - c, 0, None)
    s = (1 - np.exp(-x / 1.5)) * np.exp(-x / 30.0)
    return np.array([-s / s.max(), -0.25 * (1 - np.exp(-x / 1.5)) * np.exp(-x / 12.0) / s.max()])


@pytest.mark.unit
@pytest.mark.parametrize("L", [64, 127, 1000])
def test_welch_spectrum_matches_scipy(L):
    rng = np.random.default_rng(0)
    p, d = _coloured(200_000, rng)
    _, s_ref = welch(p, nperseg=L, fs=FS)
    _, s = welch_spectrum(p, None, L, FS)
    np.testing.assert_allclose(s, s_ref, rtol=1e-11)
    _, c_ref = csd(d, p, nperseg=L, fs=FS)
    _, c = welch_spectrum(p, d, L, FS)
    np.testing.assert_allclose(c, c_ref, rtol=1e-10, atol=1e-12 * np.abs(c_ref).max())


def _mkc_filters(tmpl, pp, dd, pd):
    """Direct port of mkidcalculator Pulse.make_filters (lstsq per bin, fftconvolve norms)."""

    def pad(x, size):
        back = size // 2
        return np.pad(x, [(0, 0)] * (x.ndim - 1) + [(size - back - 1, back)], "wrap")

    n = tmpl.shape[1]
    S = np.array([[pp, pd], [np.conj(pd), dd]], dtype=complex)
    t = tmpl / np.abs(tmpl[0].min() + tmpl[1].min())
    tf = np.fft.rfft(t)
    ff = np.zeros((2, n // 2 + 1), complex)
    for k in range(1, n // 2 + 1):
        ff[:, k] = np.linalg.lstsq(S[:, :, k].T, np.conj(tf[:, k]), rcond=None)[0]
    of = np.fft.irfft(ff, n)
    var2 = FS * n / (4 * np.sum(ff * tf).real)
    tp = pad(t, n)
    of /= (
        fftconvolve(np.atleast_2d(tp[0]), np.atleast_2d(of[0]), mode="valid")
        + fftconvolve(np.atleast_2d(tp[1]), np.atleast_2d(of[1]), mode="valid")
    ).max()
    t1 = tmpl[0] / np.abs(tmpl[0].min())
    tf1 = np.fft.rfft(t1)
    f1 = np.conj(tf1) / pp
    f1[0] = 0
    var1 = FS * n / (4 * (f1 @ tf1).real)
    f1t = np.fft.irfft(f1, n)
    f1t /= fftconvolve(np.atleast_2d(pad(t1, n)), np.atleast_2d(f1t), mode="valid").max()
    return of, var2, f1t, var1, pad


@pytest.mark.unit
def test_filter_bank_matches_mkidcalculator():
    rng = np.random.default_rng(1)
    L = 200
    p, d = _coloured(400_000, rng)
    acc = PSDAccumulator([("p", "p"), ("d", "d"), ("p", "d")], [L], FS)
    acc.add({"p": p, "d": d})
    J = acc.matrix(L, ("p", "d"))
    tmpl = _template(L)
    bank = make_filter_bank(tmpl, J, FS, ("p", "d"))
    of, var2, f1, var1, pad = _mkc_filters(tmpl, J[0, 0].real, J[1, 1].real, J[0, 1])
    np.testing.assert_allclose(bank.filters["2d"], of, rtol=0, atol=1e-11 * np.abs(of).max())
    np.testing.assert_allclose(bank.filters["p"], f1, rtol=0, atol=1e-11 * np.abs(f1).max())
    assert bank.variance["2d"] == pytest.approx(var2, rel=1e-12)
    assert bank.variance["p"] == pytest.approx(var1, rel=1e-12)
    # application: circular FFT vs wrap-padded fftconvolve, outputs and argmax
    N = 1000
    x = np.array([np.roll(np.pad(tmpl, ((0, 0), (0, N - L))), 300, axis=1)[0] for _ in range(3)])
    x += rng.normal(0, 0.05, x.shape)
    dd = np.array([np.roll(np.pad(tmpl, ((0, 0), (0, N - L))), 300, axis=1)[1] for _ in range(3)])
    ref1 = fftconvolve(pad(x, L), np.atleast_2d(bank.filters["p"]), mode="valid", axes=-1)
    ref2 = fftconvolve(
        pad(x, L), np.atleast_2d(bank.filters["2d"][0]), mode="valid", axes=-1
    ) + fftconvolve(pad(dd, L), np.atleast_2d(bank.filters["2d"][1]), mode="valid", axes=-1)
    spec = {"p": np.fft.rfft(x, axis=1), "d": np.fft.rfft(dd, axis=1)}
    r = circular_responses(spec, bank, N, return_filtered=True)
    np.testing.assert_allclose(r["p"]["filtered"], ref1, atol=1e-12 * np.abs(ref1).max())
    np.testing.assert_allclose(r["2d"]["filtered"], ref2, atol=1e-12 * np.abs(ref2).max())
    assert np.array_equal(r["p"]["argmax"], ref1.argmax(axis=1))
    np.testing.assert_allclose(r["2d"]["response"], ref2.max(axis=1), rtol=1e-12)


@pytest.mark.unit
@pytest.mark.parametrize("key", ["p", "2d"])
def test_optimal_filter_unbiased_and_variance(key):
    """Injected pulses in coloured noise: unbiased amplitude, variance = filter variance, R."""
    rng = np.random.default_rng(3)
    L, N, n_tr, A = 256, 512, 3000, 1.3
    p, d = _coloured(2_000_000, rng)
    acc = PSDAccumulator([("p", "p"), ("d", "d"), ("p", "d")], [L], FS)
    for blk in range(4):
        sl = slice(blk * 500_000, (blk + 1) * 500_000)
        acc.add({"p": p[sl], "d": d[sl]})
    tmpl = _template(L)
    bank = make_filter_bank(tmpl, acc.matrix(L, ("p", "d")), FS, ("p", "d"))
    # traces: independent noise stretches + A x template (phase depth A) at offset 100
    starts = rng.integers(0, p.size - N, n_tr)
    xp = np.array([p[s : s + N] for s in starts])
    xd = np.array([d[s : s + N] for s in starts])
    off = 100
    xp[:, off : off + L] += A * tmpl[0]
    xd[:, off : off + L] += A * tmpl[1]
    spec = {"p": np.fft.rfft(xp, axis=1), "d": np.fft.rfft(xd, axis=1)}
    r = circular_responses(spec, bank, N, which=[key], return_filtered=True)[key]
    # response at the true lag (template start at off → mkc output index off + L//2)
    scale = 1.0 if key == "p" else abs(tmpl[0].min() + tmpl[1].min())  # 2-D response units
    at_lag = r["filtered"][:, off + L // 2] / scale
    sig = np.sqrt(bank.variance[key]) / scale
    assert abs(at_lag.mean() - A) < 4 * sig / np.sqrt(n_tr)
    # The frequency-domain variance assumes noise periodic over the window and the true
    # PSD; real (non-periodic, Welch-estimated) noise gives 0-9 % more (checked with
    # 4000-trace ensembles), so the formula is a slightly optimistic noise limit.
    ratio = at_lag.var(ddof=1) / sig**2
    assert 0.93 < ratio < 1.16
    # measured R (Gaussian core of the max-over-lag responses) vs noise-limited R
    g = gaussian_resolving_power(r["response"])
    th = noise_limited_resolving_power(bank.variance[key], None, 1.0, response_at_line=g["mu"])
    assert g["R"] == pytest.approx(th["R"], rel=0.1)
    assert th["R"] == pytest.approx(g["mu"] / (FWHM_PER_SIGMA * np.sqrt(bank.variance[key])))
