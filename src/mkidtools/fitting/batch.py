"""Fit many S21 sweeps in parallel.

:func:`fit_s21_many` runs :func:`~mkidtools.fitting.s21_fit.fit_s21` on a list of sweeps using a
pool of worker processes. It works the same from a script and from a Jupyter notebook, because
the worker function lives in this module rather than in the caller's code (see
``docs/how-to/parallel.md``).

Typical use, fitting every temperature of a sweep::

    from mkidtools.fitting import fit_s21_many

    fits = fit_s21_many(sweeps, nonlinear=True, quadratic_gain=True)
    f_r = [fit.f_r for fit in fits]

For analog-readout (IQ mixer) data, each sweep has its own measured IQ offset; pass those with
``per_sweep_kwargs``::

    fits = fit_s21_many(
        [sw.to_sweep_data() for sw in analog_sweeps],
        per_sweep_kwargs=[{"iq_offset": sw.iq_offset} for sw in analog_sweeps],
        nonlinear=True, quadratic_gain=True, mixer=True,
    )
"""

from __future__ import annotations

import traceback
import warnings
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from typing import Any, Literal

from mkidtools.data import SweepData
from mkidtools.fitting.s21_fit import S21FitResult, fit_s21
from mkidtools.utils.parallel import default_n_workers, single_threaded_blas

__all__ = ["fit_s21_many"]


def _fit_one(
    index: int, sweep: SweepData, kwargs: dict[str, Any]
) -> tuple[int, S21FitResult | None, str | None]:
    """Worker: fit one sweep and return ``(index, result or None, error text or None)``."""
    try:
        return index, fit_s21(sweep, **kwargs), None
    except Exception as exc:  # report every failure to the parent instead of losing it
        detail = "".join(traceback.format_exception_only(type(exc), exc)).strip()
        return index, None, detail


def fit_s21_many(
    sweeps: Sequence[SweepData],
    n_workers: int | None = None,
    per_sweep_kwargs: Sequence[Mapping[str, Any]] | None = None,
    *,
    errors: Literal["warn", "raise"] = "warn",
    **fit_kwargs: Any,
) -> list[S21FitResult | None]:
    """Fit a list of S21 sweeps with :func:`~mkidtools.fitting.s21_fit.fit_s21` in parallel.

    Parameters
    ----------
    sweeps : sequence of SweepData
        The sweeps to fit, e.g. one per temperature or per readout power.
    n_workers : int, optional
        Number of worker processes. Default: the number of CPU cores, but no more than
        ``len(sweeps)``. ``n_workers=1`` fits in the calling process without starting any
        workers, which is easiest for debugging.
    per_sweep_kwargs : sequence of dict, optional
        Keyword arguments for individual sweeps, one mapping per sweep (same length as
        ``sweeps``). They are merged over ``fit_kwargs``, so a per-sweep value wins. Use this for
        arguments that differ between sweeps, such as the measured ``iq_offset`` of
        analog-readout data or per-sweep starting ``params``.
    errors : {"warn", "raise"}, optional
        What to do when a fit raises an exception. ``"warn"`` (default) puts ``None`` in that
        sweep's place in the output and issues a :class:`RuntimeWarning` naming the sweep and
        the error; ``"raise"`` raises a :class:`RuntimeError` after all fits have finished,
        listing every failure.
    **fit_kwargs
        Keyword arguments passed to :func:`~mkidtools.fitting.s21_fit.fit_s21` for every sweep,
        e.g. ``nonlinear=True, quadratic_gain=True``.

    Returns
    -------
    list of S21FitResult or None
        One entry per input sweep, in input order. A failed fit gives ``None`` (with
        ``errors="warn"``). A fit that ran but did not converge is still returned; check
        ``result.lmfit_result.success`` and the residuals.

    Notes
    -----
    Workers are started with the ``spawn`` method on all platforms and use one BLAS thread each
    (see :func:`mkidtools.utils.parallel.single_threaded_blas`). The fits are independent, so
    the results are identical to calling ``fit_s21`` in a loop. Starting the workers costs about
    a second, which pays off from a few dozen sweeps upward; for a handful of sweeps a plain
    loop is just as fast.

    Each sweep and each result is pickled to move it between processes, so the sweeps should
    hold only the frequency points you want fitted (window wide feedline sweeps around each
    resonator first, e.g. with :func:`mkidtools.resonator_id.find_resonators`).
    """
    sweeps = list(sweeps)
    n = len(sweeps)
    if per_sweep_kwargs is None:
        per_sweep = [{} for _ in range(n)]
    else:
        per_sweep = [dict(kw) for kw in per_sweep_kwargs]
        if len(per_sweep) != n:
            raise ValueError(
                f"per_sweep_kwargs has {len(per_sweep)} entries but there are {n} sweeps"
            )
    if errors not in ("warn", "raise"):
        raise ValueError(f"errors must be 'warn' or 'raise', got {errors!r}")
    jobs = [(i, sweeps[i], {**fit_kwargs, **per_sweep[i]}) for i in range(n)]
    if n == 0:
        return []

    workers = default_n_workers(n) if n_workers is None else max(1, int(n_workers))
    if workers == 1:
        outcomes = [_fit_one(*job) for job in jobs]
    else:
        # The BLAS variables must stay set until the pool has shut down: the context managers
        # exit in reverse order, so the pool closes first.
        with (
            single_threaded_blas(),
            ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as ex,
        ):
            futures = [ex.submit(_fit_one, *job) for job in jobs]
            outcomes = [f.result() for f in futures]

    results: list[S21FitResult | None] = [None] * n
    failures: list[str] = []
    for index, result, error in outcomes:
        results[index] = result
        if error is not None:
            failures.append(f"sweep {index}: {error}")
    if failures:
        if errors == "raise":
            raise RuntimeError(
                f"{len(failures)} of {n} S21 fits failed:\n" + "\n".join(failures)
            )
        for message in failures:
            warnings.warn(f"fit_s21_many: {message}", RuntimeWarning, stacklevel=2)
    return results
