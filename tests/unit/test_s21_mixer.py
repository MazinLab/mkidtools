"""Unit tests for the opt-in IQ-mixer term of the S21 model and calibrate_iq."""

import lmfit
import numpy as np
import pytest

from mkidtools.data import SweepData
from mkidtools.fitting._noise import _estimate_sigma
from mkidtools.fitting.s21_fit import (
    _resolve_sigma,
    guess_mixer_imbalance,
    guess_s21_params,
)
from mkidtools.models.s21 import (
    baseline,
    calibrate_iq,
    mixer,
    mixer_inverse,
    resonance,
    s21_model,
)

# A representative analog (IQ-mixer) sweep with typical loop and mixer parameters, in package
# units.
PARAMS = dict(
    f_r=4.0e9,
    Q_i=7e5,
    Q_c=2.5e4,
    f_m=4.00006e9,
    g0=0.015,
    g1=3.2,
    g2=-700.0,
    phi0=-1.8,
    phi1=-2000.0,
    x_a=-1.3e-5,
    a=0.2,
)
MIX = dict(alpha=1.7, beta=3.4, gamma=-0.009, delta=-0.0045)


def _freqs(n=500):
    return np.linspace(3.99955e9, 4.00055e9, n)


@pytest.mark.unit
class TestMixer:
    def test_identity_at_defaults_bit_exact(self):
        rng = np.random.default_rng(0)
        z = rng.standard_normal(50) + 1j * rng.standard_normal(50)
        assert np.array_equal(mixer(z), z)
        assert np.array_equal(mixer_inverse(z), z)

    def test_formula(self):
        """I_m = I + γ, Q_m = α(I sin β + Q cos β) + δ."""
        z = np.array([0.3 - 0.2j, -1.1 + 0.7j])
        a, b, g, d = 1.4, 0.3, 0.05, -0.02
        out = mixer(z, a, b, g, d)
        assert np.allclose(out.real, z.real + g, rtol=0, atol=1e-15)
        assert np.allclose(
            out.imag, a * (z.real * np.sin(b) + z.imag * np.cos(b)) + d, rtol=0, atol=1e-15
        )

    @pytest.mark.parametrize("beta", [0.2, -0.4, np.pi + 0.23, np.pi - 0.3])
    def test_inverse_round_trip(self, beta):
        rng = np.random.default_rng(1)
        z = rng.standard_normal((4, 30)) + 1j * rng.standard_normal((4, 30))
        back = mixer_inverse(mixer(z, 1.8, beta, 0.1, -0.3), 1.8, beta, 0.1, -0.3)
        assert np.allclose(back, z, rtol=0, atol=1e-12)

    def test_beta_pi_conjugates(self):
        """β = π, α = 1 flips the sign of Q (a conjugated record)."""
        z = np.array([0.4 + 0.9j])
        assert np.allclose(mixer(z, 1.0, np.pi), np.conj(z), atol=1e-15)


@pytest.mark.unit
class TestS21ModelMixer:
    def test_default_unchanged(self):
        """Without mixer arguments the model is baseline × resonance, bit for bit."""
        f = _freqs()
        base = {k: v for k, v in PARAMS.items() if k not in ("x_a", "a")}
        expected = baseline(
            f, base["f_m"], base["g0"], base["g1"], base["g2"], base["phi0"], base["phi1"]
        ) * resonance(f, PARAMS["f_r"], PARAMS["Q_i"], PARAMS["Q_c"], PARAMS["x_a"], PARAMS["a"])
        assert np.array_equal(s21_model(f, **PARAMS), expected)

    def test_mixer_applied(self):
        f = _freqs()
        assert np.allclose(
            s21_model(f, **PARAMS, **MIX), mixer(s21_model(f, **PARAMS), **MIX), rtol=0, atol=0
        )


@pytest.mark.unit
class TestCalibrateIQ:
    def test_inverts_forward_model(self):
        """calibrate_iq(model) = resonance-only S21 (→ 1 off resonance)."""
        f = _freqs()
        z = s21_model(f, **PARAMS, **MIX)
        cal = calibrate_iq(z, f, {**PARAMS, **MIX})
        res = resonance(f, PARAMS["f_r"], PARAMS["Q_i"], PARAMS["Q_c"], PARAMS["x_a"], PARAMS["a"])
        assert np.allclose(cal, res, rtol=0, atol=1e-12)

    def test_scalar_tone_on_records(self):
        """A scalar tone broadcasts over (n_records, n_samples) timestreams."""
        f0 = 3.99988e9
        rng = np.random.default_rng(2)
        s = 0.9 + 0.05 * (rng.standard_normal((3, 40)) + 1j * rng.standard_normal((3, 40)))
        bl = baseline(
            f0,
            PARAMS["f_m"],
            PARAMS["g0"],
            PARAMS["g1"],
            PARAMS["g2"],
            PARAMS["phi0"],
            PARAMS["phi1"],
        )
        z = mixer(s * bl, **MIX)
        cal = calibrate_iq(z, f0, {**PARAMS, **MIX})
        assert cal.shape == (3, 40)
        assert np.allclose(cal, s, rtol=0, atol=1e-12)

    def test_accepts_lmfit_parameters_and_defaults_mixer(self):
        f = _freqs(20)
        p = lmfit.Parameters()
        for k, v in PARAMS.items():
            p.add(k, value=v)
        z = s21_model(f, **PARAMS)  # no mixer → identity defaults
        cal = calibrate_iq(z, f, p)
        res = resonance(f, PARAMS["f_r"], PARAMS["Q_i"], PARAMS["Q_c"], PARAMS["x_a"], PARAMS["a"])
        assert np.allclose(cal, res, rtol=0, atol=1e-12)

    def test_missing_key_raises(self):
        with pytest.raises(KeyError):
            calibrate_iq(np.ones(3), np.ones(3), {"f_m": 1.0, "g0": 1.0})


@pytest.mark.unit
class TestMixerGuess:
    @pytest.mark.parametrize("alpha,beta", [(1.67, 3.373), (1.37, 2.88), (0.8, 0.25), (1.0, 0.0)])
    def test_recovers_imbalance(self, alpha, beta):
        """Ellipse fit + sense of rotation give (α, β) close to the truth."""
        f = _freqs()
        z = s21_model(f, **PARAMS, alpha=alpha, beta=beta, gamma=-0.009, delta=-0.0045)
        a, b = guess_mixer_imbalance(z, complex(-0.009, -0.0045))
        assert abs(a / alpha - 1) < 0.2
        assert abs(b - beta) < 0.12

    def test_guess_params_appends_mixer(self):
        f = _freqs()
        z = s21_model(f, **PARAMS, **MIX)
        sweep = SweepData(freqs=f, s21=z, temperature=0.01, power_vna_dbm=-52.0)
        p = guess_s21_params(sweep, mixer=True, iq_offset=complex(MIX["gamma"], MIX["delta"]))
        assert p["alpha"].vary and p["beta"].vary
        assert not p["gamma"].vary and not p["delta"].vary
        assert p["gamma"].value == MIX["gamma"] and p["delta"].value == MIX["delta"]
        assert np.isclose(p["beta"].max - p["beta"].min, np.pi)

    def test_offset_only_keeps_identity_imbalance(self):
        f = _freqs()
        sweep = SweepData(
            freqs=f, s21=s21_model(f, **PARAMS), temperature=0.01, power_vna_dbm=-52.0
        )
        p = guess_s21_params(sweep, iq_offset=0.001 + 0.002j)
        assert p["alpha"].value == 1.0 and not p["alpha"].vary
        assert p["beta"].value == 0.0 and not p["beta"].vary


@pytest.mark.unit
class TestResolveSigma:
    def test_default_without_mixer_is_legacy_scalar(self):
        rng = np.random.default_rng(3)
        z = rng.standard_normal(400) + 1j * rng.standard_normal(400)
        assert _resolve_sigma(z, None, mixer=False) == _estimate_sigma(z)

    def test_components_with_mixer(self):
        rng = np.random.default_rng(4)
        z = rng.standard_normal(4000) + 3j * rng.standard_normal(4000)
        s_re, s_im = _resolve_sigma(z, None, mixer=True)
        assert abs(s_re - 1) < 0.1 and abs(s_im - 3) < 0.3

    def test_explicit_values(self):
        z = np.zeros(10, complex)
        assert _resolve_sigma(z, 2.0 + 3.0j, mixer=False) == (2.0, 3.0)
        assert _resolve_sigma(z, 0.5, mixer=True) == 0.5
        with pytest.raises(ValueError):
            _resolve_sigma(z, "bogus", mixer=False)
