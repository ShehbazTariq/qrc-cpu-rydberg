# Multicore execution guide

Rydberg samples are independent after encoding, so process-level parallelism is
a sound way to reduce wall time. It is not automatically a win: process
startup, data transfer, result collection, and memory bandwidth must be smaller
than the compute time saved.

## Resource policy

Use exactly one planned level of CPU parallelism:

- For many independent dense eigensolves, use multiple worker processes and
  one BLAS thread per worker.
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
)
states = evolver.evolve(detunings)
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
the hardware-direct Z/ZZ bank. It includes pool startup in wall time. On the
recorded host:

| Atoms | Hilbert dimension | Four-worker speedup |
| ---: | ---: | ---: |
| 2–8 | 4–256 | below 1x; serial wins |
| 9 | 512 | about 2.1x |
| 10 | 1024 | about 3.1x |

At fixed `N=10`, measured speedups were roughly 1.8x, 3.1x, and 4.25x for 2,
4, and 8 workers. Efficiency falls with worker count, as expected from Amdahl's
law and memory/process overhead.

The crossover moves with batch size and hardware. Larger feature banks amortize
startup better; tiny interactive calls should stay serial. Measure the actual
machine rather than dispatching only from atom count.

## Memory and reproducibility

A dense real Hamiltonian batch alone requires
`samples * (2**N)**2 * 8` bytes, before eigenvectors and workspaces. Concurrent
workers reduce wall time but do not remove exponential storage or computation.
Use fewer samples per chunk when memory is the limiting resource.

The parallel path preserves input order and has exact numerical parity with the
single-process path for the tested real-symmetric solver. Performance settings
are excluded from feature-cache hashes, so a cache built with one worker is
valid when later requested with four workers.
