"""Deterministic synthetic photon-line samples shared by the pulses calibration/lineshape tests.

All samples come from seeded NumPy random generators. They were also used (once, offline) to
compute the hard-coded reference values in those tests, so any change here invalidates them.
"""

from __future__ import annotations

import numpy as np

#: Line energies [eV] (high energy first, the order the calibration chain uses).
LINE_E = np.array([2.2, 1.8, 1.5, 1.25, 1.05])
#: True response curve: ln r = C0 + C1 ln E + C2 (ln E)^2 (monotone over the lines).
LN_R_COEF = (0.05, 0.85, np.log(0.8))  # numpy.polyval order


def r_true(E):
    """Noise-free response of energy E [eV]."""
    return np.exp(np.polyval(LN_R_COEF, np.log(np.asarray(E, dtype=np.float64))))


def line_responses(R=12.0, n=800, f_bg=0.08, seed=7, energies=LINE_E):
    """Responses of each line: Gaussian in energy with resolving power R plus a background.

    A fraction ``f_bg`` of the events sits in a fixed low-energy population uniform in
    [0.3, 0.7] eV (a ~0.5 eV background), the rest are N(E, (E/(2.355 R))^2).
    """
    rng = np.random.default_rng(seed)
    out = []
    for E in energies:
        n_bg = int(round(f_bg * n))
        e = np.concatenate(
            [rng.normal(E, E / (2.3548200450309493 * R), n - n_bg), rng.uniform(0.3, 0.7, n_bg)]
        )
        rng.shuffle(e)
        out.append(r_true(e))
    return out


def emg_sample(n=1500, mu=1.0, sigma=0.02, lam=30.0, f_tail=0.3, f_bg=0.1, a=0.85, b=1.15, seed=3):
    """u-samples of the EMG line model on [a, b] (core, left EMG tail, flat background)."""
    rng = np.random.default_rng(seed)
    out = []
    while sum(x.size for x in out) < n:
        m = 4 * n
        c = rng.uniform(size=m)
        x = rng.normal(mu, sigma, m)
        tail = c < f_tail
        x[tail] -= rng.exponential(1.0 / lam, tail.sum())
        bg = c >= 1 - f_bg
        x[bg] = rng.uniform(a, b, bg.sum())
        out.append(x[(x >= a) & (x <= b)])
    return np.concatenate(out)[:n]


def two_gaussian_sample(n=3000, seed=11, a=0.85, b=1.15):
    """u-samples: main N(1.0, 0.025), shoulder N(0.93, 0.02) (25 %), flat background (10 %)."""
    rng = np.random.default_rng(seed)
    out = []
    while sum(x.size for x in out) < n:
        m = 4 * n
        c = rng.uniform(size=m)
        x = rng.normal(1.0, 0.025, m)
        sh = c < 0.25
        x[sh] = rng.normal(0.93, 0.02, sh.sum())
        bg = c >= 0.9
        x[bg] = rng.uniform(a, b, bg.sum())
        out.append(x[(x >= a) & (x <= b)])
    return np.concatenate(out)[:n]
