"""CLI for the laptop-friendly N=2..10 wall-time scaling study."""

from __future__ import annotations

from qrc_cpu_rydberg import available_cpu_count, benchmark_multicore_scaling


def main() -> None:
    workers = min(4, available_cpu_count())
    rows = benchmark_multicore_scaling(n_jobs=workers)
    for row in rows:
        print(
            f"N={row['n_atoms']:2d} dim={row['hilbert_dimension']:4d} "
            f"serial={row['serial_seconds']:.4f}s "
            f"parallel={row['parallel_seconds']:.4f}s "
            f"speedup={row['speedup']:.2f}x backend={row['backend']} "
            f"workers={row['workers']}"
        )


if __name__ == "__main__":
    main()
