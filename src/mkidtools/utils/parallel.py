"""Helpers for running analysis steps in parallel worker processes.

Worker processes are started with the ``spawn`` method on every platform. A spawned worker is a
fresh Python interpreter that imports the worker function by name, so the function must live in
an importable module (as here), not in a Jupyter notebook cell or a script's ``__main__``. See
``docs/how-to/parallel.md``.

Each worker should use a single BLAS thread: with ``n`` workers each starting one BLAS thread
per core, the machine would otherwise be oversubscribed ``n``-fold. Spawned workers inherit the
parent's environment variables at start-up, so :func:`single_threaded_blas` sets the usual
thread-count variables in the parent for as long as the worker pool exists, and restores them
afterwards.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager

__all__ = ["BLAS_ENV", "default_n_workers", "single_threaded_blas"]

#: Environment variables that limit the BLAS / OpenMP thread pools of numpy and scipy to one
#: thread (OpenBLAS, Accelerate/vecLib, MKL, OpenMP, numexpr).
BLAS_ENV: dict[str, str] = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}


def default_n_workers(n_tasks: int) -> int:
    """Number of worker processes to use for ``n_tasks`` independent tasks.

    Parameters
    ----------
    n_tasks : int
        Number of tasks to run.

    Returns
    -------
    int
        ``min(n_tasks, number of CPU cores)``, and at least 1.
    """
    return max(1, min(int(n_tasks), os.cpu_count() or 1))


@contextmanager
def single_threaded_blas() -> Iterator[None]:
    """Set :data:`BLAS_ENV` in ``os.environ`` for the duration of a ``with`` block.

    Create the worker pool inside the block, and let the pool finish (leave its own ``with``
    block) before this one ends: workers started while the variables are set run with one BLAS
    thread each. On exit, variables that existed before are restored to their old values and
    the others are removed, so the calling process (e.g. a Jupyter kernel) is left unchanged.

    Yields
    ------
    None
    """
    previous = {k: os.environ.get(k) for k in BLAS_ENV}
    os.environ.update(BLAS_ENV)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
