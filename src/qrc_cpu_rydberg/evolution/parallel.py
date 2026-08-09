from __future__ import annotations

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from .rydberg import BatchedExactEvolver


_WORKER_EVOLVER: BatchedExactEvolver | None = None
_WORKER_THREAD_LIMIT: Any = None


def available_cpu_count() -> int:
    """Return CPUs available to this process, respecting Linux affinity."""
    if hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)))
    return max(1, os.cpu_count() or 1)


def resolve_n_jobs(requested: int, n_samples: int) -> int:
    if requested == 0 or requested < -1:
        raise ValueError("n_jobs must be -1 or a positive integer")
    available = available_cpu_count()
    desired = available if requested == -1 else requested
    return max(1, min(desired, available, n_samples))


def _initialize_worker(config: dict[str, object], blas_threads: int) -> None:
    # Keep the controller alive for the worker lifetime. This prevents every
    # process from starting its own full OpenBLAS/MKL team.
    from threadpoolctl import threadpool_limits

    from .rydberg import BatchedExactEvolver

    global _WORKER_EVOLVER, _WORKER_THREAD_LIMIT
    _WORKER_THREAD_LIMIT = threadpool_limits(limits=blas_threads, user_api="blas")
    _WORKER_EVOLVER = BatchedExactEvolver.from_config(
        {**config, "n_jobs": 1, "blas_threads_per_worker": blas_threads}
    )


def _evolve_worker(detunings: np.ndarray) -> np.ndarray:
    if _WORKER_EVOLVER is None:
        raise RuntimeError("parallel evolution worker was not initialized")
    return _WORKER_EVOLVER._evolve_vectorized(detunings)


def evolve_in_processes(
    evolver: BatchedExactEvolver, detunings: np.ndarray
) -> np.ndarray:
    """Split independent samples across isolated, single-BLAS-thread workers."""
    workers = resolve_n_jobs(evolver.n_jobs, len(detunings))
    if workers == 1:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(
            limits=evolver.blas_threads_per_worker, user_api="blas"
        ):
            return evolver._evolve_vectorized(detunings)

    n_chunks = min(len(detunings), workers * evolver.chunks_per_worker)
    chunks = [chunk for chunk in np.array_split(detunings, n_chunks) if len(chunk)]
    options: dict[str, object] = {}
    if evolver.start_method is not None:
        options["mp_context"] = multiprocessing.get_context(evolver.start_method)
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_initialize_worker,
        initargs=(evolver.physics_config(), evolver.blas_threads_per_worker),
        **options,
    ) as executor:
        outputs = list(executor.map(_evolve_worker, chunks))
    return np.concatenate(outputs, axis=0)
