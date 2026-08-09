# Multicore execution guide

Rydberg samples are independent after encoding, so outer CPU parallelism can
reduce wall time. It is not automatically a win: dispatch, result collection,
and memory traffic must be smaller than the compute time saved. NumPy releases
the GIL during the batched eigensolve, so shared-memory threads are the preferred
backend here; explicit processes remain available for isolation.

## Resource policy

Use exactly one planned level of CPU parallelism:

- For many independent dense eigensolves, use multiple outer threads and one
  BLAS thread per worker.
- For one large linear-algebra operation, use one process and benchmark a
  tuned BLAS thread count.
- Do not combine many processes with the default full OpenBLAS/MKL team in
  every process. That nested oversubscription is a common source of regressions.

`BatchedExactEvolver` follows the first policy:

```python
evolver = BatchedExactEvolver(
    system,
    probe_times,
    n_jobs=4,
    blas_threads_per_worker=1,
    chunks_per_worker=1,
    parallel_backend="auto",
)
states = evolver.evolve(detunings)
evolver.close()
```

`n_jobs=-1` uses all CPUs visible through OS affinity. An explicit worker count
is preferable on an interactive laptop so the OS remains responsive. In Slurm
or a container, affinity prevents the package from escaping its CPU allocation.
Affinity-visible does not mean currently idle: sampling system utilization is
racy and can fight unrelated work. Industry practice is to use an explicit
worker budget or the CPU count granted by a scheduler, not to chase transient
"free core" readings inside a numerical library.

## When it helps

The executed `multicore_scaling_n2_n10.ipynb` uses 16 samples, four probes, and
the hardware-direct Z/ZZ bank. It includes executor startup in wall time. On
the recorded host:

| Atoms | Hilbert dimension | Four-worker speedup |
| ---: | ---: | ---: |
| 2–6 | 4–64 | automatic serial fallback, 1x |
| 7 | 128 | about 1.8x |
| 8 | 256 | about 2.8x |
| 9 | 512 | about 3.3x |
| 10 | 1024 | about 3.5x |

At fixed `N=10`, evolution-plus-readout speedups were roughly 1.9x, 3.5x, and
6.3x for 2, 4, and 8 threads. The separate objective notebook measured the
evolution kernel at 6.6x with eight threads and 82.7% efficiency, compared with
4.7x and 58.2% for eight processes. Serial, thread, and process outputs were
identical on this run under the `1e-12` constraint.

The crossover moves with batch size and hardware. Larger feature banks amortize
startup better; tiny interactive calls should stay serial. Measure the actual
machine rather than dispatching only from atom count.

## Empirical wall-time objective

For repeated production work, tune once on a representative encoded batch:

```python
from qrc_cpu_rydberg import ExecutionObjective, tune_execution

result = tune_execution(
    evolver,
    detunings,
    candidate_workers=(1, 2, 4, 8),
    candidate_backends=("thread", "process"),
    objective=ExecutionObjective(
        efficiency_weight=0.5,
        accuracy_tolerance=1e-12,
    ),
)
result.apply(evolver)
```

The objective is
`wall/serial + efficiency_weight * (1 - speedup/workers)`. Any candidate above
the accuracy tolerance is infeasible. Set `efficiency_weight=0` to optimize
wall time alone. Persist `result.as_dict()` and reuse it for the same machine
and workload class rather than paying tuning cost for every call.

## Memory and reproducibility

A dense real Hamiltonian batch alone requires
`samples * (2**N)**2 * 8` bytes, before eigenvectors and workspaces. Concurrent
workers reduce wall time but do not remove exponential storage or computation.
Use fewer samples per chunk when memory is the limiting resource.

The parallel path preserves input order and has exact numerical parity with the
single-process path for the tested real-symmetric solver. Performance settings
are excluded from feature-cache hashes, so a cache built with one worker is
valid when later requested with four workers.
