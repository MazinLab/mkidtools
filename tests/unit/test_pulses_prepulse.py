"""Tests of mkidtools.pulses.prepulse (pre-trigger operating point and correction)."""

import numpy as np
import pytest

from mkidtools.models.iq_inversion import s21_from_state
from mkidtools.pulses import ArrayPulseSource, LoopParams
from mkidtools.pulses.prepulse import (
    PREPULSE_MODELS,
    PrepulseModel,
    apply_model,
    crossval_correct,
    detect_onsets,
    feature_matrix,
    fit_all_lines,
    fit_model,
    invert_operating_point,
    noise_step_sigma,
    operating_point_constants,
    prepulse_features,
    prepulse_windows,
    session_reference,
    step_statistic,
)
from mkidtools.pulses.synthetic import double_exponential

FS = 0.8e6
F0 = 4.0e9
LOOP = LoopParams(
    f_r=F0, Q_i=1e5, Q_c=2e4, x_a=-1e-5, a=0, f_m=F0, g0=1, g1=0, g2=0, phi0=0, phi1=0
)


# --------------------------------------------------------------------------- windows / onsets
@pytest.mark.unit
def test_windows_default_and_short_records():
    w = prepulse_windows(4000)
    assert (w["trigger"], w["w0"], w["w1"], w["far"]) == (2000, 999, 1980, (8, 999))
    np.testing.assert_array_equal(w["quarter_edges"], np.linspace(999, 1980, 5).round().astype(int))
    w2 = prepulse_windows(2000)
    assert (w2["trigger"], w2["w0"], w2["w1"], w2["far"]) == (1000, 0, 980, None)
    w3 = prepulse_windows(2000, trigger=1500)
    assert (w3["w0"], w3["w1"], w3["far"]) == (499, 1480, (8, 499))
    with pytest.raises(ValueError):
        prepulse_windows(100, trigger=10, guard=20)


def _records(T, n, onsets, seed=0, sig=2e-5):
    """Calibrated S21 records of a resonator with earlier pulses at given onsets (−1 = none)."""
    rng = np.random.default_rng(seed)
    t = np.arange(T) / FS
    inv_qi0 = 1 / LOOP.Q_i
    y = np.zeros((n, T))
    dq = np.zeros((n, T))
    for e, k in enumerate(onsets):
        if k >= 0:
            s = double_exponential(t, k / FS, 1e-6, 40e-6)
            y[e] += 4e-6 * s
            dq[e] += 1e-6 * s
    # the triggered pulse itself (after the window)
    s = double_exponential(t, (T // 2) / FS, 1e-6, 40e-6)
    y += 4e-6 * s
    s21 = s21_from_state(inv_qi0 + dq, y, LOOP.Q_c, LOOP.asym)
    s21 = s21 + sig * (rng.normal(size=s21.shape) + 1j * rng.normal(size=s21.shape))
    noise = complex(s21_from_state(inv_qi0, 0.0, LOOP.Q_c, LOOP.asym)) + sig * (
        rng.normal(size=(2, 30000)) + 1j * rng.normal(size=(2, 30000))
    )
    return ArrayPulseSource(s21, noise, F0, FS), s21


@pytest.mark.unit
def test_step_statistic_and_detect_onsets():
    rng = np.random.default_rng(2)
    th = rng.normal(size=(6, 1980)) * 0.01
    th[1, 500:] -= 0.2
    th[2, 300:] -= 0.2
    th[2, 1500:] -= 0.3
    D = step_statistic(th)
    cnt, last, _ = detect_onsets(D, 0.06, 8, 1970)
    assert list(cnt[:3]) == [0, 1, 2]
    assert abs(last[1] - 498) <= 3 and abs(last[2] - 1498) <= 3


@pytest.mark.unit
def test_prepulse_features_window_means_and_onsets():
    """Default windows on 4000-sample records: window means, onsets and the clean window."""
    T = 4000
    onsets = [-1, 300, 1200, -1, 600, -1]
    src, s21 = _records(T, len(onsets), onsets)
    tails = (16, 32, 64, 128, 256)
    out = prepulse_features(src, LOOP, tails=tails, chunk=4)
    assert noise_step_sigma(src, LOOP) == out["sigma_D"]
    W0, W1 = out["window"]
    pre = s21[:, :W1]
    np.testing.assert_allclose(out["s_window"], pre[:, W0:W1].mean(axis=1), rtol=1e-13)
    np.testing.assert_allclose(out["s_far"], pre[:, out["far"][0] : W0].mean(axis=1), rtol=1e-13)
    qb = out["quarter_edges"]
    for q in range(4):
        np.testing.assert_allclose(
            out["s_q"][:, q], pre[:, qb[q] : qb[q + 1]].mean(axis=1), rtol=1e-13
        )
    for q, nt in enumerate(tails):
        np.testing.assert_allclose(
            out["s_tail"][:, q], pre[:, W1 - nt : W1].mean(axis=1), rtol=1e-13
        )
    # the injected earlier pulses are found; the one at 1200 leaves no clean window
    assert list(out["n_on"]) == [0, 1, 1, 0, 1, 0]
    assert np.all(np.abs(out["last_on"][[1, 2, 4]] - np.array([300, 1200, 600])) <= 4)
    assert np.isnan(out["s_clean"][2]) and np.isfinite(out["s_clean"][[0, 1, 3, 4, 5]]).all()
    assert out["n_clean"][1] == W1 - max(W0, out["last_on"][1] + 800)
    assert out["min_clean"] == (W1 - W0) // 4


@pytest.mark.unit
def test_prepulse_features_short_records_and_rows():
    T = 2000
    onsets = [-1, 300, -1, -1]
    src, s21 = _records(T, 4, onsets, seed=4)
    out = prepulse_features(src, LOOP, rows=[3, 1, 0], sigma_D=None)
    np.testing.assert_array_equal(out["record_index"], [0, 1, 3])
    assert out["window"] == (0, 980) and out["far"] is None
    assert np.all(np.isnan(out["s_far"]))
    # any onset before the trigger leaves < min_clean samples after the 1 ms guard
    assert np.isnan(out["s_clean"][1]) and out["n_on"][1] == 1
    np.testing.assert_allclose(out["s_clean"][[0, 2]], s21[[0, 3], :980].mean(axis=1), rtol=1e-13)
    F = feature_matrix(out, LOOP, complex(1 - s21[0, :900].mean()))
    assert set(F) == {"pre", "tail16", "tail32", "tail64", "tail256"}
    assert F["pre"][1].tolist() == [0.0, 0.0]  # unusable window → run reference


# --------------------------------------------------------------------------- inversion
@pytest.mark.unit
def test_invert_operating_point_round_trip():
    zop = complex(1 - s21_from_state(1 / LOOP.Q_i, 3e-6, LOOP.Q_c, LOOP.asym))
    oc = operating_point_constants(LOOP, zop)
    rng = np.random.default_rng(0)
    Y0, X0 = rng.normal(0, 0.02, 50), rng.normal(0, 0.05, 50)
    w = oc["w_op"] + (Y0 + 2j * X0) / oc["Qop"]
    s = 1 - oc["iqc"] / w
    Y, X = invert_operating_point(s, LOOP, zop, reference="none")
    np.testing.assert_allclose(Y, Y0, atol=1e-12)
    np.testing.assert_allclose(X, X0, atol=1e-12)
    s[3] = np.nan
    Yr, Xr = invert_operating_point(s, oc, reference="run")
    ok = np.isfinite(s)
    assert Yr[3] == 0 and Xr[3] == 0
    np.testing.assert_allclose(Yr[ok], Y0[ok] - np.median(Y0[ok]), atol=1e-12)
    Ya, Xa = invert_operating_point(s, oc, reference="session")
    assert Xa[3] == pytest.approx(np.median(X0[ok]))


@pytest.mark.unit
def test_session_reference_is_median_of_run_medians():
    oc = operating_point_constants(LOOP, 1.0)
    rng = np.random.default_rng(1)
    w_runs = [complex(1.2e-5, 2e-6), complex(1.3e-5, 1e-6), complex(1.25e-5, 5e-6)]
    s_runs = []
    for w0 in w_runs:
        w = w0 + 1e-8 * (rng.normal(size=101) + 1j * rng.normal(size=101))
        s_runs.append(1 - oc["iqc"] / w)
    z = session_reference(s_runs, LOOP)
    wm = [
        complex(np.median((oc["iqc"] / (1 - s)).real), np.median((oc["iqc"] / (1 - s)).imag))
        for s in s_runs
    ]
    w_ref = complex(np.median([w.real for w in wm]), np.median([w.imag for w in wm]))
    assert z == pytest.approx(oc["iqc"] / w_ref, rel=1e-14)


# --------------------------------------------------------------------------- regression model
def _lines(n_lines=5, n=4000, beta=(0.3, -0.5), gamma=(0.0, 0.0), noise=0.004, seed=0):
    """Synthetic calibration lines: ln r = ln E + (β + γ ℓ)·(Y, X) + noise, ℓ = ln E − mean ln E."""
    rng = np.random.default_rng(seed)
    E = np.linspace(1.2, 2.4, n_lines)
    lnE = np.log(E)
    L0 = lnE.mean()
    lnr, feats, rows = [], [], []
    for i in range(n_lines):
        F = {
            "pre": np.stack([rng.normal(0, 0.03, n), rng.normal(0, 0.05, n)], axis=1),
            "tail64": np.stack([rng.normal(0, 0.03, n), rng.normal(0, 0.05, n)], axis=1),
        }
        b = np.array(beta) + np.array(gamma) * (lnE[i] - L0)
        lnr.append(lnE[i] + F["pre"] @ b + noise * rng.normal(size=n))
        feats.append(F)
        rows.append(np.arange(n) + 7 * i)
    return lnr, feats, rows, E


@pytest.mark.unit
def test_fit_model_recovers_injected_gain_dependence():
    lnr, feats, rows, E = _lines(beta=(0.3, -0.5))
    lmed = [np.median(x) for x in lnr]
    L0 = float(np.mean(lmed))
    beta = fit_model([(lnr[j], feats[j], lmed[j]) for j in range(5)], "lin_pre", L0)
    np.testing.assert_allclose(beta, [0.3, -0.5], atol=0.01)
    lnr, feats, rows, E = _lines(beta=(0.3, -0.5), gamma=(0.4, 1.0), seed=1)
    lmed = [np.median(x) for x in lnr]
    L0 = float(np.mean(lmed))
    beta = fit_model([(lnr[j], feats[j], lmed[j]) for j in range(5)], "linE_pre", L0)
    np.testing.assert_allclose(beta, [0.3, -0.5, 0.4, 1.0], atol=0.05)
    # the correction removes the operating-point term of each line
    for j in range(5):
        c = apply_model(beta, lnr[j], feats[j], "linE_pre", L0)
        assert np.std(c) < 0.6 * np.std(lnr[j])
    assert fit_model([(lnr[0], feats[0], lmed[0])], "none", L0).size == 0
    np.testing.assert_array_equal(apply_model(np.zeros(0), lnr[0], feats[0], "none", L0), lnr[0])
    assert set(PREPULSE_MODELS) >= {"none", "lin_pre", "linE_pre", "linE_pre_tail64", "linE_tail16"}


@pytest.mark.unit
def test_crossval_never_trains_on_heldout_line():
    lnr, feats, rows, E = _lines(beta=(0.3, -0.5), gamma=(0.2, 0.5), seed=5)
    cv = crossval_correct(lnr, feats, E, "linE_pre", rows_by_line=rows)
    nl = len(lnr)
    for i in range(nl):
        assert i not in cv["train_index"][i] and set(cv["train_index"][i]) == set(range(nl)) - {i}
        for j, idx in cv["train_index"][i].items():
            assert np.all(rows[j][idx] % 2 == 0)
            assert np.intersect1d(idx, cv["apply_index"][j]).size == 0
            assert np.all(np.isin(cv["train_used"][i][j], idx))
        assert np.all(rows[i][cv["apply_index"][i]] % 2 == 1)
        assert np.std(cv["heldout"][i]) < 0.6 * np.std(cv["uncorrected"][i])
    # oracle: in-sample on the held-out line only, other lines untouched
    cvo = crossval_correct(lnr, feats, model="oracle_pre_tail64", rows_by_line=rows)
    assert list(cvo["train_index"][2]) == [2]
    np.testing.assert_array_equal(cvo["corrected"][2][0], cvo["uncorrected"][0])


@pytest.mark.unit
def test_fit_all_lines_applies_to_new_unlabelled_run():
    lnr, feats, rows, E = _lines(beta=(0.3, -0.5), gamma=(0.2, 0.5), seed=7)
    fr = fit_all_lines(lnr, feats, "linE_pre", rows_by_line=rows, parity="even")
    assert fr.n_train.tolist() == [2000] * 5
    np.testing.assert_allclose(fr.beta, [0.3, -0.5, 0.2, 0.5], atol=0.06)
    # a new run mixing two lines, no labels: the interaction uses each event's own ln r
    new, nf, _, _ = _lines(n_lines=5, beta=(0.3, -0.5), gamma=(0.2, 0.5), seed=8)
    mix = np.concatenate([new[1], new[3]])
    fm = {k: np.concatenate([nf[1][k], nf[3][k]]) for k in nf[1]}
    c = fr.apply(mix, fm)
    c2 = fr.apply(mix, fm, n_iter=2)
    for sl in (slice(0, 4000), slice(4000, 8000)):
        assert np.std(c[sl]) < 0.6 * np.std(mix[sl])
        assert np.median(np.abs(c2[sl] - c[sl])) < 1e-3  # a small refinement
    assert fr.to_dict()["feats"] == ["pre"]
    with pytest.raises(ValueError):
        fit_all_lines(lnr, feats, "oracle_pre_tail64")
    custom = PrepulseModel(("pre", "tail64"), inter=False)
    assert fit_all_lines(lnr, feats, custom).beta.size == 4
