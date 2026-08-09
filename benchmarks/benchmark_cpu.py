"""Small repeatable throughput benchmark; no GPU libraries are imported."""

from __future__ import annotations

from time import perf_counter

import numpy as np

from qrc_cpu_rydberg import (
    BatchedExactEvolver,
    LocalDetuningEncoder,
    PauliObservableBank,
    RydbergSystem,
)


def main() -> None:
    samples = 2_000
    atoms = 3
    system = RydbergSystem.aquila_chain(atoms)
    encoder = LocalDetuningEncoder(
        atoms,
        delta_global=-2.0 * np.pi * 4.0,
        delta_local_max=2.0 * np.pi * 8.0,
    )
    controls = encoder.fit_transform(np.random.default_rng(0).random((samples, atoms)))
    evolver = BatchedExactEvolver(system, np.linspace(0.1, 0.8, 8))
    observables = PauliObservableBank.all(atoms)
    started = perf_counter()
    states = evolver.evolve(controls)
    features = observables.flatten(observables.expectations(states))
    elapsed = perf_counter() - started
    print(
        {
            "samples": samples,
            "atoms": atoms,
            "observables": len(observables.names),
            "probes": len(evolver.probe_times),
            "features": features.shape[1],
            "seconds": round(elapsed, 4),
            "samples_per_second": round(samples / elapsed, 1),
        }
    )


if __name__ == "__main__":
    main()
