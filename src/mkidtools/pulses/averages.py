"""Streaming averages of aligned pulse traces on full and logarithmic time grids.

For fits of the pulse time dependence (e.g. quasiparticle recombination kinetics) the
engine needs, per selection (photopeak, dark counts), the mean
aligned trace of every coordinate at full resolution and on ~25 logarithmic time bins after
the onset, with a covariance of the binned means.  Traces are never stored: per trace the
binned values v_i = B x_i (B the bin-averaging matrix of :func:`log_bin_matrix`) are folded
into running sums, and the covariance is estimated two ways:

- the sample covariance of the mean, Ĉ = [Σ v vᵀ − N m mᵀ]/(N(N − 1));
- a streaming Poisson bootstrap: each trace carries B_boot weights w_ib ~ Poisson(1)
  (drawn once per file from a seeded generator and indexed by trace number, so the result
  does not depend on the chunking); replicate b's mean is Σ_i w_ib v_i / Σ_i w_ib and the
  bootstrap covariance is the covariance over replicates.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

__all__ = ["log_bin_edges", "log_bin_matrix", "log_bin_coverage", "AverageAccumulator"]


def log_bin_edges(t_min: float, t_max: float, n_bins: int) -> NDArray[np.float64]:
    """Geometric bin edges [s] from ``t_min`` to ``t_max`` after the onset.

    Parameters
    ----------
    t_min, t_max : float
        First and last edge [s] after the onset (both > 0).
    n_bins : int
        Number of bins.

    Returns
    -------
    ndarray, shape (n_bins + 1,)
        ``numpy.geomspace(t_min, t_max, n_bins + 1)`` [s].
    """
    return np.geomspace(float(t_min), float(t_max), int(n_bins) + 1)


def log_bin_matrix(
    n_samples: int, dt: float, onset: float, edges: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Bin-averaging matrix B (n_bins, n_samples) for times relative to the onset.

    Parameters
    ----------
    n_samples : int
        Trace length.
    dt : float
        Sample spacing [s].
    onset : float
        Onset position in (fractional) samples.
    edges : ndarray
        Bin edges [s] relative to the onset.

    Returns
    -------
    ndarray
        Each sample k stands for the interval [t_k − dt/2, t_k + dt/2), t_k = (k − onset)dt;
        B[b, k] is its overlap with bin b divided by the part of the bin covered by the
        record, so B @ x is the time average of the sample-and-hold signal over the covered
        part of each bin (every row with any coverage sums to 1).  A bin that runs past the
        end of the record is averaged over its covered part only; see
        :func:`log_bin_coverage`.
    """
    ov = _overlap(n_samples, dt, onset, edges)
    cov = ov.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cov > 0, ov / cov, 0.0)


def log_bin_coverage(
    n_samples: int, dt: float, onset: float, edges: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Fraction of each log bin covered by the record (1 for bins fully inside).

    Parameters
    ----------
    n_samples : int
        Trace length.
    dt : float
        Sample spacing [s].
    onset : float
        Onset position in (fractional) samples.
    edges : ndarray
        Bin edges [s] relative to the onset.

    Returns
    -------
    ndarray, shape (len(edges) − 1,)
        Covered time of each bin divided by its width (dimensionless, 0 … 1), with each
        sample k standing for [t_k − dt/2, t_k + dt/2) as in :func:`log_bin_matrix`.
    """
    return _overlap(n_samples, dt, onset, edges).sum(axis=1) / np.diff(edges)


def _overlap(n_samples: int, dt: float, onset: float, edges: NDArray[np.float64]) -> NDArray:
    t = (np.arange(n_samples) - float(onset)) * dt
    lo = t - dt / 2
    hi = t + dt / 2
    e0 = edges[:-1, None]
    e1 = edges[1:, None]
    return np.clip(np.minimum(hi[None, :], e1) - np.maximum(lo[None, :], e0), 0.0, None)


class AverageAccumulator:
    """Running full-resolution and log-binned averages of one trace selection.

    Parameters
    ----------
    channels : sequence of str
        Channel names (all traces must provide them).
    n_samples : int
        Trace length.
    bin_matrix : ndarray, shape (n_bins, n_samples)
        :func:`log_bin_matrix`.
    boot_weights : ndarray of int, shape (n_traces_total, n_boot), optional
        Poisson(1) weights indexed by absolute trace index (None: no bootstrap).
    """

    def __init__(
        self,
        channels: Sequence[str],
        n_samples: int,
        bin_matrix: NDArray[np.float64],
        boot_weights: NDArray | None = None,
    ) -> None:
        self.channels = list(channels)
        self.C = len(self.channels)
        self.T = int(n_samples)
        self.B = np.asarray(bin_matrix, dtype=np.float64)
        self.nb = self.B.shape[0]
        self.sum = np.zeros((self.C, self.T))
        self.sum2 = np.zeros((self.C, self.T))
        D = self.C * self.nb
        self.vsum = np.zeros(D)
        self.vv = np.zeros((D, D))
        self.n = 0
        self.w = boot_weights
        if boot_weights is not None:
            self.nboot = boot_weights.shape[1]
            self.bsum = np.zeros((self.nboot, D))
            self.bw = np.zeros(self.nboot)

    def add(self, traces: dict[str, NDArray[np.float64]], index: NDArray[np.integer]) -> None:
        """Add aligned, baseline-subtracted traces (dict channel → (n, T)) with indices."""
        n = len(index)
        if n == 0:
            return
        v = np.empty((n, self.C * self.nb))
        for ci, c in enumerate(self.channels):
            x = traces[c]
            self.sum[ci] += x.sum(axis=0)
            self.sum2[ci] += (x * x).sum(axis=0)
            v[:, ci * self.nb : (ci + 1) * self.nb] = x @ self.B.T
        self.vsum += v.sum(axis=0)
        self.vv += v.T @ v
        self.n += n
        if self.w is not None:
            w = self.w[np.asarray(index)].astype(np.float64)  # (n, nboot)
            self.bsum += w.T @ v
            self.bw += w.sum(axis=0)

    def result(self) -> dict[str, NDArray]:
        """Means, standard errors and covariances (empty selection → NaN arrays)."""
        n = self.n
        D = self.C * self.nb
        if n == 0:
            nan = np.full((self.C, self.T), np.nan)
            out = {
                "n": 0,
                "mean": nan,
                "sem": nan.copy(),
                "log_mean": np.full((self.C, self.nb), np.nan),
                "log_cov": np.full((D, D), np.nan),
            }
            if self.w is not None:
                out["log_boot"] = np.full((self.nboot, D), np.nan)
                out["log_cov_boot"] = np.full((D, D), np.nan)
            return out
        mean = self.sum / n
        var = (self.sum2 - n * mean * mean) / max(n - 1, 1)
        sem = np.sqrt(np.clip(var, 0, None) / n)
        m = self.vsum / n
        cov = (self.vv - n * np.outer(m, m)) / max(n - 1, 1) / n
        out = {
            "n": n,
            "mean": mean,
            "sem": sem,
            "log_mean": m.reshape(self.C, self.nb),
            "log_cov": cov,
        }
        if self.w is not None:
            with np.errstate(invalid="ignore", divide="ignore"):
                reps = self.bsum / self.bw[:, None]
            out["log_boot"] = reps
            out["log_cov_boot"] = np.cov(reps, rowvar=False)
        return out
