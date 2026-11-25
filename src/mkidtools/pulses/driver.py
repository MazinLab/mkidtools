"""Process-pool driver: reduce many pulse runs in parallel with bounded resources.

Workers are started with the ``spawn`` method (a fresh interpreter per worker, no inherited
BLAS thread pools) and ``maxtasksperchild=1`` (one file per process, so peak RSS is per
file and nothing accumulates).  The BLAS/OpenMP thread variables are set to 1 in the
parent before the pool is created, so every spawned interpreter inherits them before it
imports numpy, and again by :func:`init_worker` (with ``threadpoolctl`` when available).
:func:`reduce_tasks` restores the parent's previous values of these variables when the pool
is closed (when the generator is exhausted or closed), so an interactive session such as a
Jupyter kernel is left as it was.

Peak memory is read with the Unix-only :mod:`resource` module.  It is imported optionally, so
the module also imports on Windows, where :func:`peak_rss_bytes` returns None.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import sys
import time
import traceback
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

try:
    import resource
except ImportError:  # pragma: no cover - Windows has no ``resource`` module
    resource = None

__all__ = [
    "BLAS_ENV",
    "ReductionTask",
    "init_worker",
    "run_task",
    "reduce_tasks",
    "peak_rss_bytes",
    "peak_footprint_bytes",
]

#: Thread-count variables pinned to 1 in every worker.
BLAS_ENV: dict[str, str] = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}


def init_worker() -> None:
    """Pool initialiser: pin BLAS/OpenMP threads to 1 in the worker."""
    os.environ.update(BLAS_ENV)
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(1)
    except ImportError:  # pragma: no cover - optional dependency
        pass


def peak_footprint_bytes() -> int | None:
    """Lifetime peak physical footprint of this process [bytes] (macOS only, else None).

    ``ri_lifetime_max_phys_footprint`` of ``proc_pid_rusage(RUSAGE_INFO_V4)``: the memory the
    kernel charges the process (dirty + compressed pages).  Unlike ``ru_maxrss`` it excludes
    clean file-backed pages and freed blocks parked in the allocator's cache.
    """
    if sys.platform != "darwin":
        return None
    import ctypes
    import struct

    try:
        lib = ctypes.CDLL("libSystem.dylib")
        buf = ctypes.create_string_buffer(512)
        if lib.proc_pid_rusage(os.getpid(), 4, buf) != 0:
            return None
        return int(struct.unpack_from("<Q", buf.raw, 240)[0])
    except OSError:  # pragma: no cover
        return None


def peak_rss_bytes() -> int | None:
    """Peak resident set size of this process [bytes] (``ru_maxrss``), or None.

    None where the :mod:`resource` module is unavailable (Windows).
    """
    if resource is None:
        return None
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(r if sys.platform == "darwin" else r * 1024)


@dataclass
class ReductionTask:
    """One pulse run to reduce.

    Attributes
    ----------
    key : str
        Identifier (e.g. ``"run1/250101_120000"``).
    pulse_path, noise_path : str
        ``pulse_<stamp>.npz`` and ``noise_<stamp>.npz``.
    loop : LoopParams
        Calibration / coordinate parameters of the paired sweep.
    settings : ReductionSettings
    out_stem : str
        Output path stem (``.npz`` and ``.json`` are written).
    energy_eV : float, optional
        Photon energy.
    extra_meta : dict
        Stored in the products' metadata (e.g. the manifest row).
    transform_b : callable, optional
        Set-(b) coordinate factory passed to ``reduce_pulse_file(transform_b=...)``.  It is
        pickled to the spawned worker, so it must be a module-level function (or another
        picklable callable).  Default None (the engine's default exact coordinates).
    """

    key: str
    pulse_path: str
    noise_path: str
    loop: object
    settings: object
    out_stem: str
    energy_eV: float | None = None
    extra_meta: dict = field(default_factory=dict)
    transform_b: object = None


def run_task(task: ReductionTask) -> dict:
    """Reduce one run and save its products (executed in a worker).

    Returns
    -------
    dict
        ``key``, ``ok``, ``wall_s``, ``peak_rss_bytes``, ``npz_bytes``, ``json_bytes``,
        ``out_stem``, ``timing_s`` and ``error`` (traceback text on failure).
        ``peak_rss_bytes`` is None where :func:`peak_rss_bytes` is unavailable (Windows),
        and ``peak_footprint_bytes`` is None except on macOS.
    """
    from mkidtools.pulses.reduce import reduce_pulse_file, save_products
    from mkidtools.pulses.sources import AnalogPulseSource

    t0 = time.perf_counter()
    out = {"key": task.key, "out_stem": task.out_stem, "pid": os.getpid()}
    try:
        src = AnalogPulseSource(task.pulse_path, task.noise_path)
        prod = reduce_pulse_file(
            src,
            task.loop,
            task.settings,
            energy_eV=task.energy_eV,
            extra_meta=task.extra_meta,
            transform_b=task.transform_b,
        )
        prod.meta["run"] = {
            "wall_s": time.perf_counter() - t0,
            "peak_rss_bytes": peak_rss_bytes(),
            "peak_footprint_bytes": peak_footprint_bytes(),
        }
        npz, js = save_products(prod, task.out_stem)
        out.update(
            {
                "ok": True,
                "npz_bytes": npz.stat().st_size,
                "json_bytes": js.stat().st_size,
                "timing_s": prod.meta["timing_s"],
                "n_records": prod.meta["n_records"],
            }
        )
    except Exception:  # noqa: BLE001 - report and continue with the other files
        out.update({"ok": False, "error": traceback.format_exc()})
    out["wall_s"] = time.perf_counter() - t0
    out["peak_rss_bytes"] = peak_rss_bytes()
    out["peak_footprint_bytes"] = peak_footprint_bytes()
    return out


def reduce_tasks(tasks: Iterable[ReductionTask], n_workers: int = 2) -> Iterator[dict]:
    """Run tasks on a spawn-context process pool, yielding results as they finish.

    Parameters
    ----------
    tasks : iterable of ReductionTask
    n_workers : int, optional
        Worker processes (each single-threaded).  Default 2.

    Yields
    ------
    dict
        :func:`run_task` results (unordered).

    Notes
    -----
    The :data:`BLAS_ENV` variables are set in this process's ``os.environ`` while the pool is
    open, because ``maxtasksperchild=1`` respawns workers throughout the run and each new
    interpreter must inherit them.  Their previous values are restored (variables that were
    unset are removed again) when the pool is closed: when the generator is exhausted, closed
    or garbage-collected, or raises.  As with any generator, nothing runs (and the
    environment is untouched) until the first result is requested.
    """
    tasks = list(tasks)
    previous = {k: os.environ.get(k) for k in BLAS_ENV}
    os.environ.update(BLAS_ENV)
    try:
        for t in tasks:
            Path(t.out_stem).parent.mkdir(parents=True, exist_ok=True)
        ctx = mp.get_context("spawn")
        with ctx.Pool(
            processes=int(n_workers), initializer=init_worker, maxtasksperchild=1
        ) as pool:
            yield from pool.imap_unordered(run_task, tasks)
    finally:
        for k, v in previous.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
