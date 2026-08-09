# QRC CPU Rydberg

Fast, modular, CPU-only quantum reservoir computing for small neutral-atom
Rydberg systems. The numerical core uses batched real-symmetric
eigendecompositions and vectorized Pauli expectations. There is no CUDA-Q,
Torch, JAX, GPU runtime, or GPU fallback.

The package is intentionally organized as four independent stages:

```text
raw time series
  -> 1. preprocessing (train-only scale + vectorized windows)
  -> 2. encoding      (windows -> physical local detunings)
  -> 3. evolution     (batched exact Rydberg probe states)
  -> 4. readouts      (Pauli features -> validated ridge forecast)
```

## Why this repository exists

The larger `quantum-reservoir` project supports several physical platforms,
CUDA-Q backends, noise models, and research tasks. This repository extracts one
clear path: ideal closed-system Rydberg QRC on ordinary CPUs. A refreshed
Graphify code graph of the original project identified the contracts worth
preserving:

- the hardware number-operator convention
  `H = Ω/2 ΣX + ΣV_ij n_i n_j - ΣΔ_i n_i`;
- µm, µs, and rad/µs physical units;
- training-only preprocessing and chronological splits;
- feature grids shaped `(samples, observables, probes)`;
- observable-major flattening;
- content-addressed feature caches and explicit checkpoint provenance.

See [docs/graphify_design.md](docs/graphify_design.md) for the design audit.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[notebook,dev]"
```

The core runtime dependency is NumPy only.

## Minimal example

```python
import numpy as np

from qrc_cpu_rydberg import (
    BatchedExactEvolver,
    FeatureCache,
    LocalDetuningEncoder,
    PauliObservableBank,
    QRCPipeline,
    RidgeReadout,
    RydbergSystem,
    SantaFePreprocessor,
    load_santa_fe,
)

n_atoms = 3
series = load_santa_fe(cache_dir=".cache/data", n_timesteps=1_500)
system = RydbergSystem.aquila_chain(n_atoms)

pipeline = QRCPipeline(
    preprocessing=SantaFePreprocessor(window=n_atoms),
    encoding=LocalDetuningEncoder(
        n_atoms=n_atoms,
        delta_global=-2 * np.pi * 4.0,
        delta_local_max=2 * np.pi * 8.0,
    ),
    evolution=BatchedExactEvolver(system, probe_times=np.linspace(0.1, 0.8, 8)),
    readouts=(PauliObservableBank.all(n_atoms), RidgeReadout()),
)

run = pipeline.fit(series, cache=FeatureCache(".cache/features"))
print(run.metrics("test"))
pipeline.save_checkpoint("artifacts/santa_fe_qrc.npz")
```

The complete, executed walkthrough is
[notebooks/santa_fe_end_to_end.ipynb](notebooks/santa_fe_end_to_end.ipynb). It
explains the experimental parameters, probes every configured time, simulates
all `4**N` Pauli observables, ranks observable importance, demonstrates a cache
hit, saves/restores a checkpoint, and evaluates the chronological test split.

## Performance model

- Samples are batched into one `np.linalg.eigh` call.
- Probe times are a broadcasted phase axis; there is no sample or time loop.
- Hamiltonian construction is a broadcast plus a vectorized diagonal update.
- Pauli expectations use bit flips and phases rather than dense operators.
- A bounded loop over observable chunks prevents an unbounded
  `(samples, probes, observables, 2**N)` temporary. All numerical axes inside a
  chunk are vectorized.
- Ridge penalties are evaluated together from one SVD.
- Feature caches use SHA-256 identities, an interprocess lock, validation after
  load, and atomic rename.

Dense exact simulation still scales exponentially. The default cap is 10 atoms;
the full Pauli bank scales as `4**N` and is intended for small diagnostic
examples. For larger `N`, use `PauliObservableBank.z_and_zz(N)`.

Run the local throughput benchmark with:

```bash
python benchmarks/benchmark_cpu.py
```

## Hardware interpretation

`AquilaHardware` records the Aquila-scale limits used in Kornjača et al.,
arXiv:2407.02553: `C6 = 2π × 862690 MHz µm⁶`, `Ω <= 2π × 2.5 MHz`, local
detuning amplitude up to `2π × 8 MHz`, minimum spacing `4 µm`, and evolution
up to `4 µs`.

The simulator can evaluate every Pauli string. Current analog neutral-atom
hardware directly measures Z-basis strings. X/Y-containing strings require
additional basis rotations or a compatible experimental protocol; they should
be treated as ideal-simulator diagnostics, not direct Aquila measurements.

## Development

```bash
python -m ruff check src tests benchmarks
python -m pytest -q
python -m json.tool notebooks/santa_fe_end_to_end.ipynb >/dev/null
```

Released under the MIT License.
