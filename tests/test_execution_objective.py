import json

import numpy as np

from qrc_cpu_rydberg import (
    BatchedExactEvolver,
    ExecutionObjective,
    RydbergSystem,
    tune_execution,
)


def test_objective_enforces_accuracy_and_rewards_efficiency() -> None:
    objective = ExecutionObjective(efficiency_weight=0.5, accuracy_tolerance=1e-12)
    efficient = objective.score(
        wall_seconds=0.3,
        serial_seconds=1.0,
        workers=4,
        max_abs_difference=1e-14,
    )
    inefficient = objective.score(
        wall_seconds=0.3,
        serial_seconds=1.0,
        workers=8,
        max_abs_difference=1e-14,
    )
    assert efficient < inefficient
    assert np.isinf(
        objective.score(
            wall_seconds=0.1,
            serial_seconds=1.0,
            workers=4,
            max_abs_difference=1e-6,
        )
    )
    assert np.isinf(
        objective.score(
            wall_seconds=0.1,
            serial_seconds=1.0,
            workers=4,
            max_abs_difference=float("nan"),
        )
    )


def test_tuner_returns_and_applies_an_exact_feasible_plan() -> None:
    system = RydbergSystem.aquila_chain(3)
    evolver = BatchedExactEvolver(system, np.asarray([0.1, 0.2]), n_jobs=2)
    controls = np.random.default_rng(3).normal(size=(8, 3))
    result = tune_execution(
        evolver,
        controls,
        candidate_workers=(1, 2),
        candidate_backends=("thread",),
    )
    assert result.best.feasible
    assert all(trial.max_abs_difference <= 1e-12 for trial in result.trials)
    json.dumps(result.as_dict())
    result.apply(evolver)
    assert evolver.n_jobs == result.best.workers
