"""Pre-trigger operating-point features and a pre-trigger response correction.

The response of a filter to a photon depends on where the resonator sat just before the
photon: near bifurcation the phase responsivity changes steeply with the detuning, and the
detuning wanders (1/f-like) between triggers.  This module measures each event's operating
point from the calibrated S₂₁ before the trigger and removes its linear effect on ln r:

1. :func:`prepulse_features` — streaming pass over the raw records: per event the mean
   calibrated S₂₁ over the pre-trigger window, over the part of it that follows a detected
   earlier pulse by a guard (``pre``), over its quarters, over the last ``tails`` samples before
   the window end, and over the "far" part before the window; the earlier-pulse onsets found
   by a step statistic on the analytic phase θ.
2. :func:`invert_operating_point` — exact inversion of a mean S₂₁ to the loss Y and detuning X
   in linewidths relative to the operating point.
3. :func:`fit_model` / :func:`apply_model` — pooled within-line OLS of ln r on the (Y, X) of the
   chosen windows (:data:`PREPULSE_MODELS`), optionally with energy interactions
   (coefficients linear in ln r), and :func:`crossval_correct` (energy-blind: train on one
   trigger parity of the *other* lines, apply to the other parity) and :func:`fit_all_lines`
   (one frozen model from all calibration lines, for new unlabelled data).

Windows.  Everything is measured backwards from the trigger index t (default
``n_samples // 2``).  The defaults are set in samples; the middle column shows them for
4000-sample records at 0.8 MS/s with the trigger at sample 2000:

=========== ========================================= ======================================
window      default, t = 2000                          general (samples)
=========== ========================================= ======================================
pre         [999, 1980) = −1.25 ms … −25 µs            [max(t − pre_window, 0), t − guard),
                                                       pre_window = 1001, guard = 20
far         [8, 999)                                   [far_start, w₀) if w₀ > far_start
tail N      [1980 − N, 1980)                           [t − guard − N, t − guard)
quarters    edges round(linspace(999, 1980, 5))       round(linspace(w₀, w₁, 5))
onsets      θ over [0, 1980), k ∈ [8, 1980 − 10)       θ over [0, w₁), k ∈ [DK, w₁ − GAP − DK)
clean       starts 800 samples (1 ms) after the       same; needs ≥ min_clean samples
            latest onset; ≥ 245 samples                (default ⌊(w₁ − w₀)/4⌋)
=========== ========================================= ======================================

On 2000-sample records (trigger 1000) the pre window becomes [0, 980), there is no far window
and any onset detected before the trigger leaves fewer than ``min_clean`` samples after the
1 ms guard, so such events have no usable ``pre`` feature (their displacement is set to the run
reference, as for any unusable window).  Pulses that started before the record cannot be
detected by the onset search; their decaying tail shows as a trend across the quarter means
``s_q``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mkidtools.pulses.coordinates import AnalyticCoordinates
from mkidtools.pulses.loop import LoopParams
from mkidtools.pulses.sources import PulseSource

__all__ = [
    "MAD_TO_SIGMA",
    "PrepulseModel",
    "PREPULSE_MODELS",
    "FrozenPrepulseModel",
    "prepulse_windows",
    "step_statistic",
    "detect_onsets",
    "noise_step_sigma",
    "prepulse_features",
    "operating_point_constants",
    "invert_operating_point",
    "session_reference",
    "feature_matrix",
    "design",
    "fit_model",
    "apply_model",
    "crossval_correct",
    "fit_all_lines",
]

#: σ / MAD of a Gaussian, 1 / Φ⁻¹(0.75).
MAD_TO_SIGMA = 1.482602218505602


# --------------------------------------------------------------------------- windows
def prepulse_windows(
    n_samples: int,
    trigger: int | None = None,
    *,
    guard: int = 20,
    pre_window: int = 1001,
    far_start: int = 8,
    quarter_blocks: int = 4,
) -> dict:
    """Sample windows of the pre-trigger features for a record length and trigger index.

    Parameters
    ----------
    n_samples : int
        Record length N [samples].
    trigger : int, optional
        Trigger sample t.  Default N // 2.
    guard : int
        Samples between the window end and the trigger.  Default 20 (25 µs at 0.8 MS/s).
    pre_window : int
        Samples from the window start to the trigger.  Default 1001, i.e. [999, 1980) for
        t = 2000; the start is clipped to the record start.
    far_start : int
        Start of the "far" window.  Default 8.
    quarter_blocks : int
        Number of equal blocks of the window.  Default 4.

    Returns
    -------
    dict
        ``trigger``, ``w0``, ``w1`` (window [w0, w1)), ``far`` ((far_start, w0) or None when
        w0 ≤ far_start), ``quarter_edges`` (int array of quarter_blocks + 1 edges).
    """
    N = int(n_samples)
    t = N // 2 if trigger is None else int(trigger)
    w1 = t - int(guard)
    w0 = max(t - int(pre_window), 0)
    if not 0 <= w0 < w1 <= N:
        raise ValueError(f"empty pre-trigger window [{w0}, {w1}) for N={N}, trigger={t}")
    far = (int(far_start), w0) if w0 > far_start else None
    qb = np.linspace(w0, w1, int(quarter_blocks) + 1).round().astype(int)
    return {"trigger": t, "w0": w0, "w1": w1, "far": far, "quarter_edges": qb}


# --------------------------------------------------------------------------- onsets
def step_statistic(
    theta: NDArray[np.float64], half_length: int = 8, gap: int = 2
) -> NDArray[np.float64]:
    """Step statistic D_k = mean θ[k + gap, k + gap + DK) − mean θ[k − DK, k).

    Parameters
    ----------
    theta : ndarray, shape (..., n)
        Analytic phase [rad] (a photon onset is a drop).
    half_length : int
        DK [samples].  Default 8.
    gap : int
        Samples skipped after k.  Default 2.

    Returns
    -------
    ndarray, shape (..., n)
        D_k for k in [DK, n − gap − DK]; NaN elsewhere.
    """
    DK, GAP = int(half_length), int(gap)
    th = np.asarray(theta, dtype=np.float64)
    n = th.shape[-1]
    c = np.concatenate([np.zeros(th.shape[:-1] + (1,)), np.cumsum(th, axis=-1)], axis=-1)
    k = np.arange(DK, n - GAP - DK + 1)
    after = (c[..., k + GAP + DK] - c[..., k + GAP]) / DK
    before = (c[..., k] - c[..., k - DK]) / DK
    out = np.full(th.shape, np.nan)
    out[..., k] = after - before
    return out


def detect_onsets(
    D: NDArray[np.float64], threshold: float, lo: int, hi: int
) -> tuple[NDArray[np.int16], NDArray[np.int32], NDArray[np.float32]]:
    """Earlier-pulse onsets: runs of D < −threshold within [lo, hi).

    Parameters
    ----------
    D : ndarray, shape (n, m)
        :func:`step_statistic` of each event.
    threshold : float
        Detection threshold [rad] (k σ_D).
    lo, hi : int
        Search range of k.

    Returns
    -------
    count : ndarray of int16, shape (n,)
        Number of separate runs below −threshold.
    last : ndarray of int32, shape (n,)
        Index of the minimum of D in the latest run (−1 if none) [samples].
    depth : ndarray of float32, shape (n,)
        −D/threshold at that index (0 if none).
    """
    seg = D[:, lo:hi]
    below = seg < -threshold
    n = D.shape[0]
    cnt = np.zeros(n, np.int16)
    last = np.full(n, -1, np.int32)
    depth = np.zeros(n, np.float32)
    for r in np.flatnonzero(below.any(axis=1)):
        b = below[r]
        starts = np.flatnonzero(b & ~np.concatenate([[False], b[:-1]]))
        ends = np.flatnonzero(b & ~np.concatenate([b[1:], [False]]))
        cnt[r] = starts.size
        s, e = starts[-1], ends[-1]
        j = s + int(np.argmin(seg[r, s : e + 1]))
        last[r] = lo + j
        depth[r] = float(-seg[r, j] / threshold)
    return cnt, last, depth


def noise_step_sigma(
    source: PulseSource,
    loop: LoopParams,
    *,
    half_length: int = 8,
    gap: int = 2,
    max_samples: int = 200_000,
) -> float:
    """Robust σ_D of the step statistic on the run's noise capture.

    Parameters
    ----------
    source : PulseSource
        Its ``noise_rows()`` at ``f_bias_noise``.
    loop : LoopParams
    half_length, gap : int
        :func:`step_statistic` settings.
    max_samples : int
        Samples used from the start of each noise row.  Default 200 000.

    Returns
    -------
    float
        MAD σ (× :data:`MAD_TO_SIGMA`) of D over all rows [rad].
    """
    ta = AnalyticCoordinates(loop, source.f_bias_noise)
    dvals = []
    for r in source.noise_rows():
        s21 = loop.calibrate(r[: min(r.size, int(max_samples))], source.f_bias_noise)
        D = step_statistic(ta(s21)["phase"][None, :], half_length, gap)[0]
        dvals.append(D[np.isfinite(D)])
    d = np.concatenate(dvals)
    return float(MAD_TO_SIGMA * np.median(np.abs(d - np.median(d))))


# --------------------------------------------------------------------------- features
def prepulse_features(
    source: PulseSource,
    loop: LoopParams,
    *,
    trigger: int | None = None,
    guard: int = 20,
    pre_window: int = 1001,
    far_start: int = 8,
    tails: Sequence[int] = (16, 32, 64, 256),
    quarter_blocks: int = 4,
    onset_threshold_sigma: float = 6.0,
    onset_guard: int = 800,
    min_clean: int | None = None,
    step_half_length: int = 8,
    step_gap: int = 2,
    sigma_D: float | None = None,
    rows: ArrayLike | None = None,
    chunk: int = 500,
    start: int = 0,
    stop: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Pre-trigger operating-point features of every event (one streaming pass).

    Parameters
    ----------
    source : PulseSource
        The run (pulse records and its noise capture for σ_D).
    loop : LoopParams
        The run's loop calibration.
    trigger, guard, pre_window, far_start, quarter_blocks : int
        Windows, see :func:`prepulse_windows` (defaults: those of the module table).
    tails : sequence of int
        Lengths N of the tail windows [w₁ − N, w₁) [samples] (each ≤ w₁).
    onset_threshold_sigma : float
        Onset threshold in units of σ_D.  Default 6.
    onset_guard : int
        Samples after the latest detected onset before the clean window may start.
        Default 800 (1 ms at 0.8 MS/s).
    min_clean : int, optional
        Minimum clean samples (default ⌊(w₁ − w₀)/4⌋, 245 for the default windows).
    step_half_length, step_gap : int
        :func:`step_statistic` settings.  Defaults 8 and 2.
    sigma_D : float, optional
        σ_D of the step statistic; default :func:`noise_step_sigma` of this run's noise
        capture.
    rows : array_like of int, optional
        Absolute record indices to process (default all of [start, stop)).
    chunk, start, stop : int
        Records per block and the record range.
    progress : callable, optional
        Called with short status strings.

    Returns
    -------
    dict
        Per event (``record_index``): complex calibrated-S₂₁ means ``s_window`` (whole window),
        ``s_clean`` (the ``pre`` feature: the window after the latest onset + guard; NaN when
        fewer than ``min_clean`` samples remain), ``s_q`` (n, quarter_blocks), ``s_far`` (NaN if
        there is no far window), ``s_tail`` (n, len(tails)); ``n_clean`` (int), ``n_on``
        (onsets detected in θ[0, w₁)), ``last_on`` (latest onset sample, −1 if none),
        ``depth_on`` (its depth in thresholds).  Scalars: ``tails``, ``sigma_D``,
        ``threshold_D`` [rad], ``window`` (w₀, w₁), ``trigger``, ``far`` and ``quarter_edges``.

    Notes
    -----
    The window means are of the calibrated, resonator-only S₂₁ (``loop.calibrate``); they
    feed :func:`invert_operating_point`.
    """
    say = progress or (lambda msg: None)
    T = int(source.n_samples)
    win = prepulse_windows(
        T,
        trigger,
        guard=guard,
        pre_window=pre_window,
        far_start=far_start,
        quarter_blocks=quarter_blocks,
    )
    w0, w1, qb, far = win["w0"], win["w1"], win["quarter_edges"], win["far"]
    tails = tuple(int(v) for v in tails)
    if any(v < 1 or v > w1 for v in tails):
        raise ValueError(f"tail lengths must be in [1, {w1}]")
    mc = (w1 - w0) // 4 if min_clean is None else int(min_clean)
    if sigma_D is None:
        sigma_D = noise_step_sigma(source, loop, half_length=step_half_length, gap=step_gap)
    thr = float(onset_threshold_sigma) * float(sigma_D)
    stop = source.n_pulses if stop is None else min(int(stop), source.n_pulses)
    start = max(int(start), 0)
    if rows is None:
        rows_ = np.arange(start, stop, dtype=np.int64)
    else:
        rows_ = np.unique(np.asarray(rows, dtype=np.int64))
        rows_ = rows_[(rows_ >= start) & (rows_ < stop)]
    n = rows_.size
    if n == 0:
        raise ValueError("no records selected")
    nan_c = np.nan + 0j
    s_win = np.full(n, nan_c)
    s_clean = np.full(n, nan_c)
    n_clean = np.zeros(n, np.int32)
    s_q = np.full((n, qb.size - 1), nan_c)
    s_far = np.full(n, nan_c)
    s_tail = np.full((n, len(tails)), nan_c)
    n_on = np.zeros(n, np.int16)
    last_on = np.full(n, -1, np.int32)
    depth_on = np.zeros(n, np.float32)
    lo_i, hi_i = int(rows_[0]), int(rows_[-1]) + 1
    want = np.zeros(hi_i - lo_i, bool)
    want[rows_ - lo_i] = True
    pos = np.full(hi_i - lo_i, -1, np.int64)
    pos[rows_ - lo_i] = np.arange(n)
    ta = AnalyticCoordinates(loop, source.f_bias)
    jj = np.arange(w1)
    DK, GAP = int(step_half_length), int(step_gap)
    for i0, raw in source.iter_chunks(chunk, lo_i, hi_i):
        sel = np.flatnonzero(want[i0 - lo_i : i0 - lo_i + raw.shape[0]])
        if sel.size == 0:
            continue
        pi = pos[i0 - lo_i + sel]
        pre = loop.calibrate(raw[sel, :w1], source.f_bias)
        del raw
        s_win[pi] = pre[:, w0:w1].mean(axis=1)
        for q in range(qb.size - 1):
            s_q[pi, q] = pre[:, qb[q] : qb[q + 1]].mean(axis=1)
        if far is not None:
            s_far[pi] = pre[:, far[0] : far[1]].mean(axis=1)
        for q, nt in enumerate(tails):
            s_tail[pi, q] = pre[:, w1 - nt : w1].mean(axis=1)
        D = step_statistic(ta(pre)["phase"], DK, GAP)
        c_, l_, d_ = detect_onsets(D, thr, DK, w1 - GAP - DK)
        n_on[pi], last_on[pi], depth_on[pi] = c_, l_, d_
        st = np.where(l_ >= 0, np.maximum(w0, l_ + int(onset_guard)), w0)
        ok = (w1 - st) >= mc
        m = (jj[None, :] >= st[:, None]) & ok[:, None]
        cnt = m.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            sc = np.where(m, pre, 0).sum(axis=1) / cnt
        s_clean[pi] = np.where(ok, sc, nan_c)
        n_clean[pi] = np.where(ok, w1 - st, 0)
        del pre, D
        say(f"records {i0}-{i0 + sel.size} done")
    return {
        "record_index": rows_,
        "s_window": s_win,
        "s_clean": s_clean,
        "n_clean": n_clean,
        "s_q": s_q,
        "s_far": s_far,
        "s_tail": s_tail,
        "tails": np.array(tails),
        "n_on": n_on,
        "last_on": last_on,
        "depth_on": depth_on,
        "sigma_D": float(sigma_D),
        "threshold_D": thr,
        "window": (w0, w1),
        "trigger": win["trigger"],
        "far": far,
        "quarter_edges": qb,
        "min_clean": mc,
    }


# --------------------------------------------------------------------------- inversion
def operating_point_constants(loop_or_constants: LoopParams | Mapping, zeta_op: complex) -> dict:
    """Constants of the exact inversion of S₂₁ at an operating point.

    Parameters
    ----------
    loop_or_constants : LoopParams or mapping
        Loop parameters (``Q_c`` and ``x_a`` are used), or a mapping with ``Q_c`` and ``x_a``.
    zeta_op : complex
        Operating point ζ_op = mean of 1 − S₂₁ (noise capture, or a session reference).

    Returns
    -------
    dict
        ``zop`` (ζ_op), ``iqc`` = (1 − i·2Q_c x_a)/Q_c, ``w_op`` = iqc/ζ_op,
        ``Qop`` = 1/Re w_op (loaded Q at the operating point), ``m`` = w_op(1 − ζ_op)/ζ_op
        (δw per unit multiplicative δS₂₁ = δ·S₂₁), ``M`` (2×2 map (ε, φ) → (Y, X) in
        linewidths) and ``y_op_lw`` = ½ Q_op Im w_op.
    """
    if isinstance(loop_or_constants, LoopParams):
        Q_c, x_a = loop_or_constants.Q_c, loop_or_constants.x_a
    else:
        Q_c, x_a = float(loop_or_constants["Q_c"]), float(loop_or_constants["x_a"])
    zop = complex(zeta_op)
    asym = 2 * Q_c * x_a
    iqc = complex(1.0, -asym) / Q_c
    w_op = iqc / zop
    Qop = 1.0 / w_op.real
    m = w_op * (1 - zop) / zop
    M = np.array([[Qop * m.real, -Qop * m.imag], [0.5 * Qop * m.imag, 0.5 * Qop * m.real]])
    return {
        "zop": zop,
        "iqc": iqc,
        "w_op": w_op,
        "Qop": Qop,
        "m": m,
        "M": M,
        "y_op_lw": 0.5 * Qop * w_op.imag,
    }


def invert_operating_point(
    s21_mean: ArrayLike,
    loop_or_constants: LoopParams | Mapping,
    zeta_op: complex | None = None,
    *,
    reference: str = "run",
    mask: ArrayLike | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Loss Y and detuning X (linewidths) of mean pre-trigger S₂₁ relative to the operating point.

    Parameters
    ----------
    s21_mean : array_like, complex
        Calibrated (resonator-only) mean S₂₁ of each event's window.
    loop_or_constants : LoopParams or mapping
        Loop parameters (``Q_c``, ``x_a``), or :func:`operating_point_constants` output (then
        ``zeta_op`` is ignored).
    zeta_op : complex, optional
        Operating point ζ_op of the run (or the session reference ζ_ref).
    reference : {"run", "session", "none"}
        ``"run"`` (default): subtract the median over ``mask`` of the finite values
        and set non-finite (unusable windows) to 0.  ``"session"``: no subtraction (the frame
        of ``zeta_op``, e.g. :func:`session_reference`); non-finite values get the run median.
        ``"none"``: raw values, NaN kept.
    mask : array_like of bool, optional
        Events defining the median (e.g. those passing the selection cuts).  Default all.

    Returns
    -------
    Y, X : ndarray
        Y = Q_op Re w (loss, in linewidths f_r/Q_op), X = ½ Q_op Im w (detuning, in
        linewidths: X = Q_op δf/f along the resonance), with w = (1/Q̂_c)/(1 − s) − w_op,
        1/Q̂_c = (1 − 2i Q_c x_a)/Q_c, w_op = (1/Q̂_c)/ζ_op and Q_op = 1/Re w_op.
        Dimensionless.

    Notes
    -----
    Exact inversion of the asymmetric shunt-coupled resonator, S₂₁ = 1 − (1/Q̂_c)/w with
    w = 1/Q_r + 2i y.  Q_op Re w is the change
    of 1/Q_r in units of 1/Q_op; ½ Q_op Im w is the change of the detuning y in half-linewidths
    times ½, i.e. in linewidths.
    """
    if isinstance(loop_or_constants, Mapping) and "iqc" in loop_or_constants:
        oc = loop_or_constants
    else:
        if zeta_op is None:
            raise ValueError("zeta_op is required with loop parameters")
        oc = operating_point_constants(loop_or_constants, zeta_op)
    s = np.asarray(s21_mean, dtype=np.complex128)
    with np.errstate(invalid="ignore", divide="ignore"):
        w = oc["iqc"] / (1.0 - s) - oc["w_op"]
    Y = oc["Qop"] * w.real
    X = 0.5 * oc["Qop"] * w.imag
    if reference == "none":
        return Y, X
    sel = np.ones(s.shape, bool) if mask is None else np.asarray(mask, bool)
    ok = sel & np.isfinite(Y) & np.isfinite(X)
    my, mx = np.median(Y[ok]), np.median(X[ok])
    fin = np.isfinite(Y) & np.isfinite(X)
    if reference == "run":
        return np.where(fin, Y - my, 0.0), np.where(fin, X - mx, 0.0)
    if reference == "session":
        return np.where(fin, Y, my), np.where(fin, X, mx)
    raise ValueError(f"reference must be 'run', 'session' or 'none', not {reference!r}")


def session_reference(
    s21_means_by_run: Sequence[ArrayLike],
    loop_or_constants: LoopParams | Mapping,
    masks: Sequence[ArrayLike] | None = None,
) -> complex:
    """Session reference operating point ζ_ref from several runs' pre-trigger means.

    Parameters
    ----------
    s21_means_by_run : sequence of array_like, complex
        Per run: the events' mean pre-trigger S₂₁ (the ``pre`` feature, ``s_clean``).
    loop_or_constants : LoopParams or mapping
        The shared loop calibration (``Q_c``, ``x_a``).
    masks : sequence of array_like of bool, optional
        Per run: the events used (e.g. those passing the selection cuts).  Default all.

    Returns
    -------
    complex
        ζ_ref = (1/Q̂_c)/w_ref, w_ref the median over runs of the run medians of
        w = (1/Q̂_c)/(1 − s) (real and imaginary parts separately).  Use it as ``zeta_op``
        of :func:`invert_operating_point` with ``reference="session"`` for every run.

    Notes
    -----
    Valid when the runs share one loop calibration (only ζ_op differs between them).
    """
    iqc = operating_point_constants(loop_or_constants, 1.0)["iqc"]
    wmed = []
    for r, s in enumerate(s21_means_by_run):
        s = np.asarray(s, dtype=np.complex128)
        if masks is not None:
            s = s[np.asarray(masks[r], bool)]
        w = iqc / (1.0 - s[np.isfinite(s)])
        wmed.append(complex(np.median(w.real), np.median(w.imag)))
    w_ref = complex(np.median([w.real for w in wmed]), np.median([w.imag for w in wmed]))
    return iqc / w_ref


def feature_matrix(
    features: Mapping,
    loop_or_constants: LoopParams | Mapping,
    zeta_op: complex | None = None,
    *,
    windows: Sequence[str] | None = None,
    reference: str = "run",
    mask: ArrayLike | None = None,
) -> dict[str, NDArray[np.float64]]:
    """(Y, X) feature arrays of the named windows of :func:`prepulse_features` output.

    Parameters
    ----------
    features : mapping
        :func:`prepulse_features` output.
    loop_or_constants, zeta_op, reference, mask
        As :func:`invert_operating_point`.
    windows : sequence of str, optional
        Names among ``pre`` (= ``s_clean``), ``window`` (= ``s_window``), ``far`` and
        ``tail<N>`` for N in ``features['tails']``.  Default: ``pre``, every tail and ``far``
        if present.

    Returns
    -------
    dict
        Window name → ndarray (n, 2) of (Y, X) [linewidths].
    """
    tails = [int(t) for t in features["tails"]]
    src = {"pre": features["s_clean"], "window": features["s_window"]}
    for i, t in enumerate(tails):
        src[f"tail{t}"] = features["s_tail"][:, i]
    if features.get("far") is not None:
        src["far"] = features["s_far"]
    names = list(windows) if windows is not None else [k for k in src if k != "window"]
    out = {}
    for k in names:
        if k not in src:
            raise KeyError(f"no feature window {k!r}; available {sorted(src)}")
        Y, X = invert_operating_point(
            src[k], loop_or_constants, zeta_op, reference=reference, mask=mask
        )
        out[k] = np.stack([Y, X], axis=1)
    return out


# --------------------------------------------------------------------------- models
@dataclass(frozen=True)
class PrepulseModel:
    """A pre-trigger correction model.

    Attributes
    ----------
    feats : tuple of str
        Feature windows (keys of the feature dict), each contributing (Y, X).
    inter : bool
        Energy interactions: coefficients linear in ln r (columns Y·ℓ, X·ℓ, ℓ = ln r − L₀).
    quad : bool
        Quadratic detuning term X² (and X²·ℓ with ``inter``).
    oracle : bool
        Per-line in-sample fit (an upper bound, not energy-blind).
    """

    feats: tuple[str, ...] = ()
    inter: bool = False
    quad: bool = False
    oracle: bool = False


#: Named correction models.  ``none``: no correction; ``lin_pre``: linear in the (Y, X) of the
#: ``pre`` window; ``linE_*``: with energy interactions; ``quadE_*``: also the X² term;
#: ``*_tail<N>``: the last N samples before the window end; ``oracle_*``: per-line in-sample
#: fit (an upper bound, not energy-blind).  See :class:`PrepulseModel`.
PREPULSE_MODELS: dict[str, PrepulseModel] = {
    "none": PrepulseModel(()),
    "lin_pre": PrepulseModel(("pre",)),
    "linE_pre": PrepulseModel(("pre",), inter=True),
    "quadE_pre": PrepulseModel(("pre",), inter=True, quad=True),
    "linE_tail16": PrepulseModel(("tail16",), inter=True),
    "linE_tail32": PrepulseModel(("tail32",), inter=True),
    "linE_tail64": PrepulseModel(("tail64",), inter=True),
    "linE_pre_tail64": PrepulseModel(("pre", "tail64"), inter=True),
    "oracle_pre_tail64": PrepulseModel(("pre", "tail64"), quad=True, oracle=True),
}


def _model(model: str | PrepulseModel) -> PrepulseModel:
    return PREPULSE_MODELS[model] if isinstance(model, str) else model


def design(
    F: Mapping[str, NDArray[np.float64]],
    feats: Sequence[str],
    ell: NDArray[np.float64],
    inter: bool,
    quad: bool,
) -> NDArray[np.float64]:
    """Design matrix of the correction (no intercept).

    Parameters
    ----------
    F : mapping
        Window → (n, 2) array of (Y, X).
    feats : sequence of str
        Windows used.
    ell : ndarray, shape (n,)
        ℓ = ln r − L₀ (training: the line median; application: the event's ln r).
    inter, quad : bool
        See :class:`PrepulseModel`.

    Returns
    -------
    ndarray, shape (n, p)
        Columns per window: Y, X, [X²], [Y ℓ, X ℓ, [X² ℓ]].
    """
    cols = []
    for k in feats:
        Y, X = F[k][:, 0], F[k][:, 1]
        cols += [Y, X]
        if quad:
            cols += [X * X]
        if inter:
            cols += [Y * ell, X * ell]
            if quad:
                cols += [X * X * ell]
    if not cols:
        return np.zeros((np.size(ell), 0))
    return np.stack(cols, axis=1)


def _fit(
    train: Sequence[tuple],
    model: PrepulseModel,
    L0: float,
    sel_half: float,
    clip: float,
    n_rounds: int,
) -> tuple[NDArray[np.float64], list[NDArray[np.int64]]]:
    """fit_model and the indices (per training set) of the events within ±sel_half."""
    Zs, ys, used = [], [], []
    for lr, F, lmed in train:
        lr = np.asarray(lr, dtype=np.float64)
        sel = np.isfinite(lr) & (np.abs(lr - lmed) < sel_half)
        used.append(np.flatnonzero(sel))
        ell = np.full(sel.sum(), lmed - L0)
        Z = design({k: F[k][sel] for k in model.feats}, model.feats, ell, model.inter, model.quad)
        y = lr[sel]
        Zs.append(Z - Z.mean(axis=0))
        ys.append(y - y.mean())
    Z = np.concatenate(Zs)
    y = np.concatenate(ys)
    if Z.shape[1] == 0:
        return np.zeros(0), used
    keep = np.ones(y.size, bool)
    beta = np.zeros(Z.shape[1])
    for _ in range(int(n_rounds)):
        beta = np.linalg.lstsq(Z[keep], y[keep], rcond=None)[0]
        res = y - Z @ beta
        s = MAD_TO_SIGMA * np.median(np.abs(res[keep] - np.median(res[keep])))
        keep = np.abs(res) < clip * s
    return beta, used


def fit_model(
    train: Sequence[tuple[NDArray, Mapping[str, NDArray], float]],
    model: str | PrepulseModel,
    L0: float,
    *,
    sel_half: float = 0.15,
    clip: float = 4.0,
    n_rounds: int = 3,
) -> NDArray[np.float64]:
    """Pooled within-line OLS of ln r on the pre-trigger features, with per-line intercepts.

    Parameters
    ----------
    train : sequence of (lnr, F, lnr_line_median)
        One entry per line: ln r of its training events (n,), their features (window →
        (n, 2)) and the line's median ln r.
    model : str or PrepulseModel
        Key of :data:`PREPULSE_MODELS` or a model.
    L0 : float
        Reference ln r of the interactions (e.g. the mean of the training lines' medians, as
        :func:`crossval_correct` and :func:`fit_all_lines` use).
    sel_half : float
        Training events are those within ±sel_half of their line's median ln r (0.15).
    clip : float
        Clipping threshold in robust σ of the residuals (4).
    n_rounds : int
        Fit / clip rounds (3; the returned β is the last round's fit).

    Returns
    -------
    ndarray, shape (p,)
        Coefficients of :func:`design`'s columns (empty for ``none``).

    Notes
    -----
    Per line the design and ln r are centred (per-line intercepts), so only within-run
    variation fits β and no wavelength label enters; in the interactions ℓ is the line median
    minus L₀ (constant within a line).  Each round is an ordinary least-squares fit to the
    events kept by the previous round's ``clip`` cut.
    """
    return _fit(train, _model(model), L0, sel_half, clip, n_rounds)[0]


def apply_model(
    beta: NDArray[np.float64],
    lnr: ArrayLike,
    F: Mapping[str, NDArray[np.float64]],
    model: str | PrepulseModel,
    L0: float,
    *,
    n_iter: int = 0,
) -> NDArray[np.float64]:
    """Corrected ln r' = ln r − Z(F, ℓ) β with ℓ = ln r − L₀ of each event.

    Parameters
    ----------
    beta : ndarray
        :func:`fit_model` coefficients.
    lnr : array_like
        ln r of the events (natural log of the filter response).
    F : mapping
        Their features (window → (n, 2)), in the same frame as the training features.
    model : str or PrepulseModel
    L0 : float
        The training's L₀.
    n_iter : int, optional
        0 (default): the interactions use the event's own uncorrected ln r as the energy
        proxy.  k > 0: re-evaluate ℓ at the corrected ln r' k times (a fixed-point
        refinement; it changes ln r' by about γ·F·(ln r − ln r'), the interaction
        coefficient times the feature times the first correction).

    Returns
    -------
    ndarray
        ln r'.
    """
    m = _model(model)
    lr = np.asarray(lnr, dtype=np.float64)
    if np.size(beta) == 0:
        return lr.copy()
    out = lr - design(F, m.feats, lr - L0, m.inter, m.quad) @ beta
    for _ in range(int(n_iter) if m.inter else 0):
        out = lr - design(F, m.feats, out - L0, m.inter, m.quad) @ beta
    return out


def _parity_split(rows: NDArray[np.int64], parity_train: str) -> tuple[NDArray, NDArray]:
    if parity_train not in ("even", "odd"):
        raise ValueError("parity_train must be 'even' or 'odd'")
    p = (np.asarray(rows) % 2).astype(int)
    tr = 0 if parity_train == "even" else 1
    return np.flatnonzero(p == tr), np.flatnonzero(p != tr)


def crossval_correct(
    lnr_by_line: Sequence[ArrayLike],
    feats_by_line: Sequence[Mapping[str, NDArray[np.float64]]],
    energies: ArrayLike | None = None,
    model: str | PrepulseModel = "linE_pre",
    *,
    rows_by_line: Sequence[ArrayLike] | None = None,
    parity_train: str = "even",
    sel_half: float = 0.15,
    clip: float = 4.0,
    n_rounds: int = 3,
) -> dict:
    """Energy-blind, cross-validated pre-trigger correction.

    For each held-out line i the model is fitted on the ``parity_train`` triggers of the *other*
    lines (L₀ = mean of their median ln r) and applied to the other-parity triggers of every
    line; the held-out line's corrected events are those of line i.  An ``oracle`` model is
    instead fitted in-sample on line i's training parity and applied to line i only.

    Parameters
    ----------
    lnr_by_line : sequence of array_like
        Per line: ln r of every selected event.
    feats_by_line : sequence of mapping
        Per line: window → (n, 2) features of the same events.
    energies : array_like, optional
        Line energies; only stored in the output (the correction uses no energy label).
    model : str or PrepulseModel
    rows_by_line : sequence of array_like of int, optional
        Per line: absolute record (trigger) numbers, whose parity splits training and
        application.  Default: the position within the line.
    parity_train : {"even", "odd"}
        Training parity.  Default ``"even"``.
    sel_half, clip, n_rounds
        :func:`fit_model` settings.

    Returns
    -------
    dict
        ``beta`` (list per held-out line), ``L0`` (per held-out line), ``line_median`` (median
        training-parity ln r per line), ``train_index`` (per held-out i: {j: indices into line
        j of its training-parity events}), ``train_used`` (same, the events within ±sel_half),
        ``apply_index`` (per line: indices of its application-parity events), ``corrected``
        (``corrected[i][j]``: ln r' of line j's application events under the model of held-out i;
        for an oracle, j ≠ i are uncorrected), ``heldout`` (``corrected[i][i]``), ``uncorrected``
        (per line, application events) and ``energies``.
    """
    m = _model(model)
    nl = len(lnr_by_line)
    if len(feats_by_line) != nl:
        raise ValueError("one feature mapping per line is required")
    lr = [np.asarray(x, dtype=np.float64) for x in lnr_by_line]
    rows = (
        [np.arange(x.size) for x in lr]
        if rows_by_line is None
        else [np.asarray(r, dtype=np.int64) for r in rows_by_line]
    )
    split = [_parity_split(r, parity_train) for r in rows]
    tr_idx = [s[0] for s in split]
    ap_idx = [s[1] for s in split]
    lr_t = [lr[j][tr_idx[j]] for j in range(nl)]
    lr_a = [lr[j][ap_idx[j]] for j in range(nl)]
    F_t = [{k: feats_by_line[j][k][tr_idx[j]] for k in m.feats} for j in range(nl)]
    F_a = [{k: feats_by_line[j][k][ap_idx[j]] for k in m.feats} for j in range(nl)]
    lmed = np.array([np.median(x) for x in lr_t])
    out = {
        "beta": [],
        "L0": [],
        "line_median": lmed,
        "train_index": [],
        "train_used": [],
        "apply_index": ap_idx,
        "corrected": [],
        "heldout": [],
        "uncorrected": lr_a,
        "energies": None if energies is None else np.asarray(energies, dtype=np.float64),
    }
    for i in range(nl):
        if m.oracle:
            L0 = float(lmed[i])
            beta, used = _fit([(lr_t[i], F_t[i], lmed[i])], m, L0, sel_half, clip, n_rounds)
            train_j = [i]
            corr = [
                lr_a[j] if j != i else apply_model(beta, lr_a[i], F_a[i], m, L0) for j in range(nl)
            ]
        else:
            train_j = [j for j in range(nl) if j != i]
            L0 = float(np.mean(lmed[train_j]))
            beta, used = _fit(
                [(lr_t[j], F_t[j], lmed[j]) for j in train_j], m, L0, sel_half, clip, n_rounds
            )
            corr = [apply_model(beta, lr_a[j], F_a[j], m, L0) for j in range(nl)]
        out["beta"].append(beta)
        out["L0"].append(L0)
        out["train_index"].append({j: tr_idx[j] for j in train_j})
        out["train_used"].append({j: tr_idx[j][u] for j, u in zip(train_j, used, strict=True)})
        out["corrected"].append(corr)
        out["heldout"].append(corr[i])
    return out


@dataclass(frozen=True)
class FrozenPrepulseModel:
    """A pre-trigger correction fitted on calibration lines, for new data.

    Attributes
    ----------
    model : PrepulseModel
    beta : ndarray
        :func:`fit_model` coefficients.
    L0 : float
        Reference ln r of the interactions.
    line_median : ndarray
        Median training ln r of each calibration line.
    n_train : ndarray
        Training events per line (before the ±sel_half selection).
    """

    model: PrepulseModel
    beta: NDArray[np.float64]
    L0: float
    line_median: NDArray[np.float64] = field(default_factory=lambda: np.zeros(0))
    n_train: NDArray[np.int64] = field(default_factory=lambda: np.zeros(0, np.int64))

    def apply(
        self, lnr: ArrayLike, F: Mapping[str, NDArray[np.float64]], *, n_iter: int = 0
    ) -> NDArray[np.float64]:
        """Corrected ln r' of new events (:func:`apply_model`)."""
        return apply_model(self.beta, lnr, F, self.model, self.L0, n_iter=n_iter)

    def to_dict(self) -> dict:
        """JSON-serialisable summary."""
        return {
            "feats": list(self.model.feats),
            "inter": self.model.inter,
            "quad": self.model.quad,
            "beta": np.asarray(self.beta).tolist(),
            "L0": float(self.L0),
            "line_median": np.asarray(self.line_median).tolist(),
            "n_train": np.asarray(self.n_train).tolist(),
        }


def fit_all_lines(
    lnr_by_line: Sequence[ArrayLike],
    feats_by_line: Sequence[Mapping[str, NDArray[np.float64]]],
    model: str | PrepulseModel = "linE_pre",
    *,
    rows_by_line: Sequence[ArrayLike] | None = None,
    parity: str = "all",
    sel_half: float = 0.15,
    clip: float = 4.0,
    n_rounds: int = 3,
) -> FrozenPrepulseModel:
    """Freeze one correction trained on all calibration lines (for new, unlabelled data).

    Parameters
    ----------
    lnr_by_line, feats_by_line, rows_by_line
        As :func:`crossval_correct`.
    model : str or PrepulseModel
        Not an oracle model.
    parity : {"all", "even", "odd"}
        Training triggers (``"even"`` keeps the odd triggers of the calibration lines
        out-of-sample).
    sel_half, clip, n_rounds
        :func:`fit_model` settings.

    Returns
    -------
    FrozenPrepulseModel
        ``.apply(lnr, F)`` corrects new events.

    Notes
    -----
    **Energy interactions on unlabelled data.**  With an ``E`` model the coefficients depend
    on ℓ = ln r − L₀; in training ℓ is each line's median, and on application it is the
    event's own (uncorrected) ln r, exactly as in :func:`crossval_correct` (a proxy for the
    energy that uses no label).  So no line label or energy calibration is needed to correct
    a new spectrum (e.g. a fluorescence spectrum with several lines): the first-pass energy
    estimate *is* the uncorrected response.  ``apply(..., n_iter=k)`` optionally re-evaluates
    ℓ at the corrected ln r' (:func:`crossval_correct` does not).  The features of the new
    data must be in the same frame as the training features (``reference="run"``: each run's
    own median; ``"session"``: the same ζ_ref and loop calibration).  The model is valid only
    within the ln r range spanned by the calibration lines' medians.
    """
    m = _model(model)
    if m.oracle:
        raise ValueError("an oracle model cannot be frozen for new data")
    nl = len(lnr_by_line)
    lr = [np.asarray(x, dtype=np.float64) for x in lnr_by_line]
    rows = (
        [np.arange(x.size) for x in lr]
        if rows_by_line is None
        else [np.asarray(r, dtype=np.int64) for r in rows_by_line]
    )
    if parity == "all":
        idx = [np.arange(x.size) for x in lr]
    else:
        idx = [_parity_split(r, parity)[0] for r in rows]
    lr_t = [lr[j][idx[j]] for j in range(nl)]
    F_t = [{k: feats_by_line[j][k][idx[j]] for k in m.feats} for j in range(nl)]
    lmed = np.array([np.median(x) for x in lr_t])
    L0 = float(np.mean(lmed))
    beta = fit_model(
        [(lr_t[j], F_t[j], lmed[j]) for j in range(nl)],
        m,
        L0,
        sel_half=sel_half,
        clip=clip,
        n_rounds=n_rounds,
    )
    return FrozenPrepulseModel(
        model=m,
        beta=beta,
        L0=L0,
        line_median=lmed,
        n_train=np.array([i.size for i in idx], dtype=np.int64),
    )
