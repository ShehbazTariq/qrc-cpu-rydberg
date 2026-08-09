# Architecture

The stable data contract is deliberately small.

| Stage | Object | Input | Output |
| --- | --- | --- | --- |
| preprocessing | `SantaFePreprocessor` | `(timesteps, channels)` | chronological `ForecastingDataset` |
| encoding | `LocalDetuningEncoder` | `(samples, atoms)` in `[0,1]` | detunings `(samples, atoms)` in rad/µs |
| evolution | `BatchedExactEvolver` | detunings | states `(samples, probes, 2**atoms)` |
| readouts | `PauliObservableBank` | states | grid `(samples, observables, probes)` |
| readouts | `RidgeReadout` | observable-major flattened grid | forecast `(samples, targets)` |

`QRCPipeline` wires the stages together, but it does not own their numerical
implementation. Each stage can be tested or replaced independently.

## Physics convention

The Hamiltonian, in angular-frequency units, is

```text
H = (Ω/2) Σ_i X_i + Σ_{i<j} [C6 / r_ij^6] n_i n_j - Σ_i Δ_i n_i,
n_i = (I - Z_i) / 2.
```

The computational basis is little endian: atom 0 is the least-significant bit.
The ground product state is basis index 0.

## Vectorized evolution

For a batch of static sample Hamiltonians, `np.linalg.eigh` returns batched
eigenpairs. Expanding the initial state in each eigenbasis once gives every
probe state by broadcasting

```text
exp(-i * probe_times[:, None] * eigenvalues[None, :]).
```

This avoids repeated matrix exponentials and remains exactly unitary up to
floating-point error.

`BatchedExactEvolver(n_jobs>1)` splits only the independent sample axis across
processes. Each worker retains the same vectorized sample/probe kernel and is
pinned to `blas_threads_per_worker` threads (one by default). Worker count is
capped by CPU affinity and sample count. Output chunks are concatenated in
input order, and single/parallel parity is tested.

Performance-only settings (`n_jobs`, worker BLAS threads, chunk count, and
process start method) are stored in checkpoints but excluded from feature
cache identity because they cannot change the numerical feature definition.

## Feature identity

Feature cache keys cover encoded array content, encoding parameters, physical
positions and constants, probe times, initial state, observable codes, and
flatten order. Cache payloads carry their descriptor and feature SHA-256.
Checkpoint manifests additionally store fitted preprocessing and ridge state.
