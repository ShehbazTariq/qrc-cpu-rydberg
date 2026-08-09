from __future__ import annotations

from dataclasses import asdict, dataclass
from statistics import median
from time import perf_counter
from typing import Literal

import numpy as np

from .evolution import BatchedExactEvolver, available_cpu_count
from .evolution.parallel import resolve_n_jobs

Backend = Literal["serial", "thread", "process"]


@dataclass(frozen=True, slots=True)
class ExecutionObjective:
    """Balanced wall-time/efficiency objective with a hard accuracy constraint.

    ``J = wall/serial + efficiency_weight * (1 - speedup/workers)``.
    Lower is better. Candidates with numerical error above
    ``accuracy_tolerance`` are infeasible regardless of speed.
    """

    efficiency_weight: float = 0.5
    accuracy_tolerance: float = 1e-12

    def __post_init__(self) -> None:
        values = (self.efficiency_weight, self.accuracy_tolerance)
        if not all(np.isfinite(value) and value >= 0.0 for value in values):
            raise ValueError("objective weights and tolerance must be finite and non-negative")

    def score(
        self,
        *,
        wall_seconds: float,
        serial_seconds: float,
        workers: int,
        max_abs_difference: float,
    ) -> float:
        if (
            not np.isfinite(wall_seconds)
            or not np.isfinite(serial_seconds)
            or wall_seconds <= 0.0
            or serial_seconds <= 0.0
            or workers <= 0
        ):
            raise ValueError("timings must be finite and timings/workers must be positive")
        if max_abs_difference < 0.0:
            raise ValueError("max_abs_difference must be non-negative")
        if (
            not np.isfinite(max_abs_difference)
            or max_abs_difference > self.accuracy_tolerance
        ):
            return float("inf")
        speedup = serial_seconds / wall_seconds
        efficiency = min(1.0, speedup / workers)
        return wall_seconds / serial_seconds + self.efficiency_weight * (1.0 - efficiency)


@dataclass(frozen=True, slots=True)
class ExecutionTrial:
    backend: Backend
    workers: int
    wall_seconds: float
    speedup: float
    parallel_efficiency: float
    max_abs_difference: float
    objective: float
    feasible: bool


@dataclass(frozen=True, slots=True)
class ExecutionTuningResult:
    best: ExecutionTrial
    trials: tuple[ExecutionTrial, ...]
    tuning_seconds: float
    n_samples: int
    dimension: int

    def apply(self, evolver: BatchedExactEvolver) -> BatchedExactEvolver:
        """Apply the measured optimum to an equivalent evolver."""
        evolver.close()
        evolver.n_jobs = self.best.workers
        evolver.parallel_backend = (
            "auto" if self.best.backend == "serial" else self.best.backend
        )
        evolver.min_parallel_work = (
            int(np.iinfo(np.int64).max) if self.best.backend == "serial" else 0
        )
        return evolver

    def as_dict(self) -> dict[str, object]:
        return {
            "best": asdict(self.best),
            "trials": [asdict(trial) for trial in self.trials],
            "tuning_seconds": self.tuning_seconds,
            "n_samples": self.n_samples,
            "dimension": self.dimension,
        }


def _default_worker_candidates(n_samples: int) -> tuple[int, ...]:
    limit = min(16, available_cpu_count(), n_samples)
    powers = [1]
    while powers[-1] * 2 <= limit:
        powers.append(powers[-1] * 2)
    if powers[-1] != limit:
        powers.append(limit)
    return tuple(powers)


def tune_execution(
    evolver: BatchedExactEvolver,
    detunings: np.ndarray,
    *,
    candidate_workers: tuple[int, ...] | None = None,
    candidate_backends: tuple[Literal["thread", "process"], ...] = ("thread",),
    repeats: int = 1,
    objective: ExecutionObjective | None = None,
) -> ExecutionTuningResult:
    """Measure feasible execution plans and return the minimum objective.

    Tuning is intentionally explicit because benchmarking candidates costs real
    work. Run it on a representative batch, persist ``result.as_dict()``, and
    reuse the selected plan for repeated feature generation.
    """
    controls = np.asarray(detunings, dtype=np.float64)
    if controls.ndim != 2 or controls.shape[1] != evolver.system.n_atoms:
        raise ValueError("detunings do not match the evolver atom count")
    if len(controls) == 0 or repeats <= 0:
        raise ValueError("tuning needs a non-empty batch and positive repeats")
    workers_requested = candidate_workers or _default_worker_candidates(len(controls))
    if not workers_requested or any(value <= 0 for value in workers_requested):
        raise ValueError("candidate_workers must contain positive integers")
    if not candidate_backends:
        raise ValueError("candidate_backends must be non-empty")
    metric = objective or ExecutionObjective()
    tuning_started = perf_counter()

    serial = BatchedExactEvolver.from_config(
        {
            **evolver.physics_config(),
            "n_jobs": 1,
            "blas_threads_per_worker": evolver.blas_threads_per_worker,
        }
    )
    # Warm lazy NumPy/LAPACK initialization without creating any executor.
    serial.evolve(controls[:1])
    serial_times: list[float] = []
    reference = None
    for _ in range(repeats):
        started = perf_counter()
        reference = serial.evolve(controls)
        serial_times.append(perf_counter() - started)
    serial_seconds = median(serial_times)
    trials = [
        ExecutionTrial(
            backend="serial",
            workers=1,
            wall_seconds=serial_seconds,
            speedup=1.0,
            parallel_efficiency=1.0,
            max_abs_difference=0.0,
            objective=metric.score(
                wall_seconds=serial_seconds,
                serial_seconds=serial_seconds,
                workers=1,
                max_abs_difference=0.0,
            ),
            feasible=True,
        )
    ]

    resolved_workers = sorted(
        {resolve_n_jobs(value, len(controls)) for value in workers_requested} - {1}
    )
    for backend in candidate_backends:
        for workers in resolved_workers:
            candidate = BatchedExactEvolver.from_config(
                {
                    **evolver.physics_config(),
                    "n_jobs": workers,
                    "blas_threads_per_worker": evolver.blas_threads_per_worker,
                    "chunks_per_worker": evolver.chunks_per_worker,
                    "parallel_backend": backend,
                    "min_parallel_work": 0,
                    "start_method": evolver.start_method,
                }
            )
            timings: list[float] = []
            output = None
            for _ in range(repeats):
                started = perf_counter()
                output = candidate.evolve(controls)
                timings.append(perf_counter() - started)
            candidate.close()
            wall_seconds = median(timings)
            difference = float(np.max(np.abs(reference - output)))
            speedup = serial_seconds / wall_seconds
            efficiency = speedup / workers
            score = metric.score(
                wall_seconds=wall_seconds,
                serial_seconds=serial_seconds,
                workers=workers,
                max_abs_difference=difference,
            )
            trials.append(
                ExecutionTrial(
                    backend=backend,
                    workers=workers,
                    wall_seconds=wall_seconds,
                    speedup=speedup,
                    parallel_efficiency=efficiency,
                    max_abs_difference=difference,
                    objective=score,
                    feasible=bool(np.isfinite(score)),
                )
            )
    feasible = [trial for trial in trials if trial.feasible]
    best = min(feasible, key=lambda trial: (trial.objective, trial.wall_seconds))
    return ExecutionTuningResult(
        best=best,
        trials=tuple(trials),
        tuning_seconds=perf_counter() - tuning_started,
        n_samples=len(controls),
        dimension=evolver.system.dimension,
    )
