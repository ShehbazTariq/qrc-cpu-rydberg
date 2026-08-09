import numpy as np
import pytest

from qrc_cpu_rydberg.encoding import LocalDetuningEncoder
from qrc_cpu_rydberg.evolution import BatchedExactEvolver, RydbergSystem


def test_local_detuning_encoding_is_physical_and_strict() -> None:
    encoder = LocalDetuningEncoder(
        n_atoms=2,
        delta_global=-2.0,
        delta_local_max=4.0,
        global_limit=10.0,
        local_limit=5.0,
    )
    encoded = encoder.fit_transform(np.asarray([[0.0, 1.0], [0.25, 0.5]]))
    np.testing.assert_allclose(encoded, [[-2.0, 2.0], [-1.0, 0.0]])
    with pytest.raises(ValueError, match="expects shape"):
        encoder.transform(np.ones((2, 3)))


def test_batched_evolution_is_hermitian_unitary_and_has_analytic_one_atom_z() -> None:
    omega = 1.7
    system = RydbergSystem(positions=np.asarray([[0.0]]), omega=omega, c6=1.0)
    times = np.asarray([0.1, 0.4, 0.9])
    detunings = np.zeros((3, 1))
    matrices = system.hamiltonians(detunings)
    np.testing.assert_allclose(matrices, matrices.swapaxes(-1, -2))

    states = BatchedExactEvolver(system, times).evolve(detunings)
    np.testing.assert_allclose(np.linalg.norm(states, axis=-1), 1.0, atol=1e-12)
    z_expectation = np.abs(states[..., 0]) ** 2 - np.abs(states[..., 1]) ** 2
    expected = np.broadcast_to(np.cos(omega * times), z_expectation.shape)
    np.testing.assert_allclose(z_expectation, expected, atol=1e-12)


def test_process_parallel_evolution_matches_single_process() -> None:
    system = RydbergSystem(
        positions=np.asarray([[0.0], [2.5]]), omega=1.3, c6=12.0
    )
    controls = np.random.default_rng(4).uniform(-1.0, 1.0, size=(8, 2))
    times = np.asarray([0.1, 0.3, 0.7])
    serial = BatchedExactEvolver(system, times, n_jobs=1).evolve(controls)
    with BatchedExactEvolver(
        system,
        times,
        n_jobs=2,
        parallel_backend="process",
        min_parallel_work=0,
    ) as evolver:
        parallel = evolver.evolve(controls)
    np.testing.assert_allclose(parallel, serial, atol=1e-12)


def test_thread_parallel_evolution_matches_single_process() -> None:
    system = RydbergSystem.aquila_chain(6)
    controls = np.random.default_rng(8).uniform(-1.0, 1.0, size=(16, 6))
    times = np.asarray([0.1, 0.3])
    serial = BatchedExactEvolver(system, times, n_jobs=1).evolve(controls)
    with BatchedExactEvolver(
        system,
        times,
        n_jobs=2,
        parallel_backend="thread",
        min_parallel_work=0,
    ) as evolver:
        parallel = evolver.evolve(controls)
    np.testing.assert_allclose(parallel, serial, atol=1e-12)


def test_auto_plan_avoids_dispatch_below_break_even() -> None:
    system = RydbergSystem.aquila_chain(6)
    evolver = BatchedExactEvolver(system, np.asarray([0.1]), n_jobs=4)
    assert evolver.execution_plan(4).backend == "serial"
    plan = evolver.execution_plan(64)
    assert plan.backend == "thread"
    assert plan.workers == 4


def test_parallel_settings_do_not_change_physics_identity() -> None:
    system = RydbergSystem(
        positions=np.asarray([[0.0], [2.5]]), omega=1.3, c6=12.0
    )
    times = np.asarray([0.1, 0.3])
    serial = BatchedExactEvolver(system, times, n_jobs=1)
    parallel = BatchedExactEvolver(system, times, n_jobs=4, chunks_per_worker=2)
    assert serial.physics_config() == parallel.physics_config()
    assert serial.to_config() != parallel.to_config()
