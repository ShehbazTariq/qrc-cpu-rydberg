from __future__ import annotations

from statistics import median
from time import perf_counter
from typing import Literal

import numpy as np

from .evolution import BatchedExactEvolver, RydbergSystem
from .evolution.parallel import available_cpu_count, resolve_n_jobs
from .readout import PauliObservableBank


def _feature_bank(
    evolver: BatchedExactEvolver,
    detunings: np.ndarray,
    observables: PauliObservableBank,
) -> tuple[np.ndarray, np.ndarray]:
    states = evolver.evolve(detunings)
    features = observables.flatten(observables.expectations(states))
    return states, features


def benchmark_multicore_scaling(
    atom_counts: tuple[int, ...] = tuple(range(2, 11)),
    *,
    n_samples: int = 16,
    n_jobs: int = 4,
    parallel_backend: Literal["auto", "thread", "process"] = "auto",
    probe_times: tuple[float, ...] = (0.2, 0.4, 0.6, 0.8),
    repeats: int = 2,
    seed: int = 0,
) -> list[dict[str, float | int | str]]:
    """Compare serial with resolved parallel QRC work from 2--10 atoms.

    Timings include executor startup and result collection. Both paths use one
    BLAS thread per worker, making the comparison immune to nested BLAS
    oversubscription. ``parallel_backend="auto"`` uses the wall-time planner:
    serial below dispatch break-even and shared-memory threads above it.
    """
    if not atom_counts or any(not 2 <= value <= 10 for value in atom_counts):
        raise ValueError("atom_counts must be a non-empty subset of [2, 10]")
    if n_samples <= 0 or repeats <= 0:
        raise ValueError("n_samples and repeats must be positive")
    times = np.asarray(probe_times, dtype=np.float64)
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | int | str]] = []

    for n_atoms in atom_counts:
        system = RydbergSystem.aquila_chain(n_atoms)
        normalized = rng.random((n_samples, n_atoms))
        detunings = -2.0 * np.pi * 4.0 + 2.0 * np.pi * 8.0 * normalized
        workers = resolve_n_jobs(n_jobs, n_samples)
        serial = BatchedExactEvolver(
            system, times, n_jobs=1, blas_threads_per_worker=1
        )
        parallel = BatchedExactEvolver(
            system,
            times,
            n_jobs=workers,
            blas_threads_per_worker=1,
            chunks_per_worker=1,
            parallel_backend=parallel_backend,
        )
        observables = PauliObservableBank.z_and_zz(n_atoms)
        plan = parallel.execution_plan(n_samples)

        # Warm only the numerical kernels. Pool startup intentionally remains in
        # the parallel measurement because it is real end-to-end overhead.
        warm_states = serial.evolve(detunings[:1])
        observables.expectations(warm_states)
        serial_timings: list[float] = []
        parallel_timings: list[float] = []
        serial_states = parallel_states = None
        serial_features = parallel_features = None
        for _ in range(repeats):
            started = perf_counter()
            serial_states, serial_features = _feature_bank(
                serial, detunings, observables
            )
            serial_timings.append(perf_counter() - started)

            started = perf_counter()
            parallel_states, parallel_features = _feature_bank(
                parallel, detunings, observables
            )
            parallel_timings.append(perf_counter() - started)

        serial_seconds = median(serial_timings)
        parallel_seconds = median(parallel_timings)
        parallel.close()
        if plan.backend == "serial":
            # Both objects resolved to the identical serial kernel. Reporting
            # sub-millisecond timer noise as speedup would be misleading.
            parallel_seconds = serial_seconds
            parallel_states = serial_states
            parallel_features = serial_features
        speedup = serial_seconds / parallel_seconds
        rows.append(
            {
                "n_atoms": n_atoms,
                "hilbert_dimension": system.dimension,
                "samples": n_samples,
                "probes": len(times),
                "observables": len(observables.names),
                "features_per_sample": len(observables.names) * len(times),
                "requested_workers": workers,
                "workers": plan.workers,
                "backend": plan.backend,
                "serial_seconds": serial_seconds,
                "parallel_seconds": parallel_seconds,
                "serial_samples_per_second": n_samples / serial_seconds,
                "parallel_samples_per_second": n_samples / parallel_seconds,
                "speedup": speedup,
                "parallel_efficiency": min(1.0, speedup / plan.workers),
                "max_state_difference": float(
                    np.max(np.abs(serial_states - parallel_states))
                ),
                "max_feature_difference": float(
                    np.max(np.abs(serial_features - parallel_features))
                ),
                "hamiltonian_batch_mib": n_samples
                * system.dimension**2
                * np.dtype(np.float64).itemsize
                / 2**20,
            }
        )
    return rows


def benchmark_environment() -> dict[str, object]:
    """Small environment record for interpreting multicore measurements."""
    from threadpoolctl import threadpool_info

    return {
        "available_cpus": available_cpu_count(),
        "threadpools": threadpool_info(),
        "policy": "one outer executor with one BLAS thread per worker",
    }


def benchmark_worker_scaling(
    n_atoms: int = 10,
    *,
    worker_counts: tuple[int, ...] = (1, 2, 4, 8),
    parallel_backend: Literal["thread", "process"] = "thread",
    n_samples: int = 16,
    probe_times: tuple[float, ...] = (0.2, 0.4, 0.6, 0.8),
    repeats: int = 1,
    seed: int = 0,
) -> list[dict[str, float | int | str]]:
    """Strong-scale one fixed atom-count workload over worker counts."""
    if not 2 <= n_atoms <= 10:
        raise ValueError("n_atoms must be in [2, 10]")
    if not worker_counts or any(value <= 0 for value in worker_counts):
        raise ValueError("worker_counts must contain positive integers")
    if n_samples <= 0 or repeats <= 0:
        raise ValueError("n_samples and repeats must be positive")
    system = RydbergSystem.aquila_chain(n_atoms)
    normalized = np.random.default_rng(seed).random((n_samples, n_atoms))
    detunings = -2.0 * np.pi * 4.0 + 2.0 * np.pi * 8.0 * normalized
    times = np.asarray(probe_times, dtype=np.float64)
    observables = PauliObservableBank.z_and_zz(n_atoms)

    serial = BatchedExactEvolver(system, times, n_jobs=1, blas_threads_per_worker=1)
    serial.evolve(detunings[:1])
    serial_timings: list[float] = []
    reference_features = None
    for _ in range(repeats):
        started = perf_counter()
        _states, reference_features = _feature_bank(serial, detunings, observables)
        serial_timings.append(perf_counter() - started)
    serial_seconds = median(serial_timings)

    rows: list[dict[str, float | int | str]] = []
    for requested in worker_counts:
        workers = resolve_n_jobs(requested, n_samples)
        if workers == 1:
            elapsed = serial_seconds
            difference = 0.0
        else:
            parallel = BatchedExactEvolver(
                system,
                times,
                n_jobs=workers,
                blas_threads_per_worker=1,
                chunks_per_worker=1,
                parallel_backend=parallel_backend,
                min_parallel_work=0,
            )
            timings: list[float] = []
            features = None
            for _ in range(repeats):
                started = perf_counter()
                _states, features = _feature_bank(parallel, detunings, observables)
                timings.append(perf_counter() - started)
            parallel.close()
            elapsed = median(timings)
            difference = float(np.max(np.abs(reference_features - features)))
        speedup = serial_seconds / elapsed
        rows.append(
            {
                "n_atoms": n_atoms,
                "samples": n_samples,
                "backend": "serial" if workers == 1 else parallel_backend,
                "workers": workers,
                "seconds": elapsed,
                "speedup": speedup,
                "parallel_efficiency": speedup / workers,
                "max_feature_difference": difference,
            }
        )
    return rows
