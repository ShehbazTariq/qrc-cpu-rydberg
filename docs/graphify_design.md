# Graphify design audit

Before implementation, the original `quantum-reservoir` code graph was
refreshed with Graphify 0.9.12:

```bash
graphify extract src/qreservoir --code-only --out .
```

The design query was:

> What existing Rydberg QRC call paths, physics conventions, data shapes, and
> cache/provenance contracts must a new CPU-only repository preserve to support
> preprocessing, local-detuning encoding, vectorized multi-time evolution,
> all-Pauli observable readout, and Santa Fe forecasting without CUDA-Q or
> unrelated backends?

Graphify routed the answer through the following original components:

- `LocalDetuningEncoder` for explicit input-to-control ownership;
- `NumberOperatorRydbergHamiltonian` for the physical sign convention and the
  cached static Hamiltonian idea;
- `RydbergReservoir._static_diagonals`, `_assemble_hamiltonians`, and
  `eigh_probe_states` for sample-batched exact evolution;
- `basis_bits`, `compile_pauli_specs`, and `pauli_expectations_state` for
  operator-free observable evaluation;
- `ObservableSet` and observable-major reshaping for measurement contracts;
- manifest fingerprints and cache provenance validation for reproducibility;
- train-only preprocessing and forecasting modules for leakage-safe evaluation.

The report also identified `RydbergReservoir` and `ReservoirEngine` as highly
connected core nodes. That is useful in the multi-platform project, but it
would couple unrelated concerns here. The new implementation therefore keeps
four stage objects and uses a thin `QRCPipeline` only for orchestration.

Two original performance lessons were retained explicitly:

1. Batch independent samples and probe times in NumPy kernels.
2. Chunk a potentially exponential observable bank to bound peak memory; do
   not confuse removal of every Python loop with better end-to-end efficiency.

Graphify output is intentionally not committed because it is a generated local
agent index.
