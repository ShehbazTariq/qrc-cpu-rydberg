from __future__ import annotations

import multiprocessing
import os
from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

if TYPE_CHECKING:
    from .rydberg import BatchedExactEvolver


_WORKER_EVOLVER: BatchedExactEvolver | None = None
_WORKER_THREAD_LIMIT: Any = None


@dataclass(frozen=True, slots=True)
class ExecutionPlan:
    """Resolved wall-time execution decision for one input batch."""

    backend: Literal["serial", "thread", "process"]
    workers: int
    chunks: int
    estimated_work: int
    reason: str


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


def plan_execution(evolver: BatchedExactEvolver, n_samples: int) -> ExecutionPlan:
    """Minimize expected wall time while preserving the exact kernel."""
    workers = resolve_n_jobs(evolver.n_jobs, max(1, n_samples))
    estimated_work = n_samples * evolver.system.dimension**3
    if workers == 1 or n_samples <= 1:
        return ExecutionPlan(
            "serial", 1, 1, estimated_work, "only one useful worker is available"
        )
    if evolver.parallel_backend == "auto":
        if estimated_work < evolver.min_parallel_work:
            return ExecutionPlan(
                "serial",
                1,
                1,
                estimated_work,
                "estimated work is below parallel dispatch break-even",
            )
        backend: Literal["thread", "process"] = "thread"
        reason = "NumPy releases the GIL; shared-memory threads avoid serialization"
    else:
        backend = evolver.parallel_backend
        reason = f"explicit {backend} backend"
    chunks = min(n_samples, workers * evolver.chunks_per_worker)
    return ExecutionPlan(backend, workers, chunks, estimated_work, reason)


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


def _replace_executor(
    evolver: BatchedExactEvolver,
    backend: Literal["thread", "process"],
    workers: int,
) -> Executor:
    if (
        evolver._executor is not None
        and evolver._executor_backend == backend
        and evolver._executor_workers == workers
    ):
        return evolver._executor
    close_executor(evolver)
    if backend == "thread":
        executor: Executor = ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="qrc-rydberg"
        )
    else:
        options: dict[str, object] = {}
        if evolver.start_method is not None:
            options["mp_context"] = multiprocessing.get_context(evolver.start_method)
        executor = ProcessPoolExecutor(
            max_workers=workers,
            initializer=_initialize_worker,
            initargs=(evolver.physics_config(), evolver.blas_threads_per_worker),
            **options,
        )
    evolver._executor = executor
    evolver._executor_backend = backend
    evolver._executor_workers = workers
    return executor


def close_executor(evolver: BatchedExactEvolver) -> None:
    if evolver._executor is not None:
        evolver._executor.shutdown(wait=True, cancel_futures=True)
    evolver._executor = None
    evolver._executor_backend = None
    evolver._executor_workers = 0


def evolve_with_plan(
    evolver: BatchedExactEvolver,
    detunings: np.ndarray,
    plan: ExecutionPlan,
) -> np.ndarray:
    if plan.backend == "serial":
        from threadpoolctl import threadpool_limits

        with threadpool_limits(
            limits=evolver.blas_threads_per_worker, user_api="blas"
        ):
            return evolver._evolve_vectorized(detunings)
    chunks = [chunk for chunk in np.array_split(detunings, plan.chunks) if len(chunk)]
    executor = _replace_executor(evolver, plan.backend, plan.workers)
    if plan.backend == "thread":
        from threadpoolctl import threadpool_limits

        with threadpool_limits(
            limits=evolver.blas_threads_per_worker, user_api="blas"
        ):
            outputs = list(executor.map(evolver._evolve_vectorized, chunks))
    else:
        outputs = list(executor.map(_evolve_worker, chunks))
    return np.concatenate(outputs, axis=0)


def evolve_in_processes(
    evolver: BatchedExactEvolver, detunings: np.ndarray
) -> np.ndarray:
    """Backward-compatible explicit process execution helper."""
    workers = resolve_n_jobs(evolver.n_jobs, len(detunings))
    plan = ExecutionPlan(
        "process",
        workers,
        min(len(detunings), workers * evolver.chunks_per_worker),
        len(detunings) * evolver.system.dimension**3,
        "explicit process backend",
    )
    return evolve_with_plan(evolver, detunings, plan)
