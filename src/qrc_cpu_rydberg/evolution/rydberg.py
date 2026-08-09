from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

if TYPE_CHECKING:
    from .parallel import ExecutionPlan


@dataclass(frozen=True, slots=True)
class AquilaHardware:
    """Aquila-scale constraints in µm, µs, and rad/µs.

    Values follow the neutral-atom parameters used by Kornjača et al.
    (arXiv:2407.02553): C6 = 2π × 862690 MHz µm⁶, Ω <= 2π × 2.5 MHz,
    |global detuning| <= 2π × 20 MHz, local amplitude <= 2π × 8 MHz,
    minimum spacing 4 µm, and total evolution time <= 4 µs.
    """

    c6: float = 2.0 * np.pi * 862_690.0
    rabi_max: float = 2.0 * np.pi * 2.5
    global_detuning_max: float = 2.0 * np.pi * 20.0
    local_detuning_max: float = 2.0 * np.pi * 8.0
    min_spacing: float = 4.0
    max_time: float = 4.0

    def blockade_radius(self, omega: float) -> float:
        if not 0.0 < omega <= self.rabi_max:
            raise ValueError("omega is outside the Aquila-scale range")
        return float((self.c6 / omega) ** (1.0 / 6.0))

    def universal_spacing(self, omega: float, ratio: float = 0.98) -> float:
        if ratio <= 0.0:
            raise ValueError("blockade-to-spacing ratio must be positive")
        return self.blockade_radius(omega) / ratio


@dataclass(slots=True)
class RydbergSystem:
    """Static physical Rydberg Hamiltonian components for CPU simulation.

    The angular-frequency Hamiltonian is
    ``H = Ω/2 ΣX_i + Σ_{i<j} C6/r_ij^6 n_i n_j - Σ_i Δ_i n_i``.
    Only the diagonal depends on an encoded sample.
    """

    positions: np.ndarray
    omega: float
    c6: float
    max_dense_atoms: int = 10
    bits: np.ndarray = field(init=False, repr=False)
    interaction_matrix: np.ndarray = field(init=False, repr=False)
    interaction_diagonal: np.ndarray = field(init=False, repr=False)
    drive_matrix: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        coordinates = np.asarray(self.positions, dtype=np.float64)
        if coordinates.ndim == 1:
            coordinates = coordinates[:, None]
        if coordinates.ndim != 2 or coordinates.shape[0] == 0:
            raise ValueError("positions must have shape (atoms, dimensions)")
        if len(coordinates) > self.max_dense_atoms:
            raise ValueError(
                f"dense exact CPU evolution is capped at {self.max_dense_atoms} atoms"
            )
        if self.omega <= 0.0 or self.c6 <= 0.0:
            raise ValueError("omega and c6 must be positive")
        separation = coordinates[:, None, :] - coordinates[None, :, :]
        distances = np.linalg.norm(separation, axis=-1)
        duplicates = (distances == 0.0) & ~np.eye(len(coordinates), dtype=bool)
        if np.any(duplicates):
            raise ValueError("positions must not contain duplicate atoms")
        with np.errstate(divide="ignore", invalid="ignore"):
            interaction = self.c6 / distances**6
        np.fill_diagonal(interaction, 0.0)
        self.positions = coordinates
        self.interaction_matrix = interaction

        n_atoms = len(coordinates)
        dim = 2**n_atoms
        basis = np.arange(dim, dtype=np.int64)
        sites = np.arange(n_atoms, dtype=np.int64)
        self.bits = ((basis[:, None] >> sites) & 1).astype(np.float64)
        upper = np.triu(interaction, k=1)
        self.interaction_diagonal = np.einsum(
            "bi,ij,bj->b", self.bits, upper, self.bits, optimize=True
        )
        rows = np.repeat(basis, n_atoms)
        columns = (basis[:, None] ^ (1 << sites)[None, :]).reshape(-1)
        drive = np.zeros((dim, dim), dtype=np.float64)
        drive[rows, columns] = self.omega / 2.0
        self.drive_matrix = drive

    @property
    def n_atoms(self) -> int:
        return len(self.positions)

    @property
    def dimension(self) -> int:
        return 2**self.n_atoms

    @classmethod
    def aquila_chain(
        cls,
        n_atoms: int,
        *,
        omega: float = 2.0 * np.pi * 2.5,
        spacing: float | None = None,
        hardware: AquilaHardware | None = None,
    ) -> RydbergSystem:
        device = hardware or AquilaHardware()
        resolved_spacing = device.universal_spacing(omega) if spacing is None else spacing
        if resolved_spacing < device.min_spacing:
            raise ValueError("spacing is below the Aquila hardware minimum")
        positions = np.arange(n_atoms, dtype=np.float64)[:, None] * resolved_spacing
        return cls(positions=positions, omega=omega, c6=device.c6)

    def hamiltonians(self, detunings: np.ndarray) -> np.ndarray:
        controls = np.asarray(detunings, dtype=np.float64)
        if controls.ndim != 2 or controls.shape[1] != self.n_atoms:
            raise ValueError(f"detunings must have shape (samples, {self.n_atoms})")
        diagonals = self.interaction_diagonal[None, :] - controls @ self.bits.T
        matrices = np.broadcast_to(
            self.drive_matrix, (len(controls), self.dimension, self.dimension)
        ).copy()
        indices = np.arange(self.dimension)
        matrices[:, indices, indices] = diagonals
        return matrices

    def to_config(self) -> dict[str, object]:
        return {
            "positions": self.positions.tolist(),
            "omega": self.omega,
            "c6": self.c6,
            "max_dense_atoms": self.max_dense_atoms,
        }

    @classmethod
    def from_config(cls, config: dict[str, object]) -> RydbergSystem:
        return cls(
            positions=np.asarray(config["positions"], dtype=np.float64),
            omega=float(config["omega"]),
            c6=float(config["c6"]),
            max_dense_atoms=int(config["max_dense_atoms"]),
        )


@dataclass(slots=True)
class BatchedExactEvolver:
    """Evolve every sample and probe time with batched Hermitian algebra.

    One real-symmetric eigendecomposition is performed per sample. Every probe
    time is then evaluated in a single broadcasted phase tensor; there is no
    Python loop over samples or times.
    """

    system: RydbergSystem
    probe_times: np.ndarray
    initial_state: np.ndarray | None = None
    n_jobs: int = 1
    blas_threads_per_worker: int = 1
    chunks_per_worker: int = 1
    parallel_backend: Literal["auto", "thread", "process"] = "auto"
    min_parallel_work: int = 8_000_000
    start_method: str | None = None
    _executor: Any = field(default=None, init=False, repr=False)
    _executor_backend: str | None = field(default=None, init=False, repr=False)
    _executor_workers: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        times = np.asarray(self.probe_times, dtype=np.float64).reshape(-1)
        if len(times) == 0 or np.any(times <= 0.0) or np.any(np.diff(times) <= 0.0):
            raise ValueError("probe_times must be positive and strictly increasing")
        if times[-1] > 4.0:
            raise ValueError("probe times exceed the 4 µs Aquila evolution window")
        self.probe_times = times
        if self.n_jobs == 0 or self.n_jobs < -1:
            raise ValueError("n_jobs must be -1 or a positive integer")
        if self.blas_threads_per_worker <= 0 or self.chunks_per_worker <= 0:
            raise ValueError("BLAS threads and chunks per worker must be positive")
        if self.parallel_backend not in {"auto", "thread", "process"}:
            raise ValueError("parallel_backend must be auto, thread, or process")
        if self.min_parallel_work < 0:
            raise ValueError("min_parallel_work must be non-negative")
        if self.start_method not in {None, "fork", "forkserver", "spawn"}:
            raise ValueError("unsupported multiprocessing start method")
        if self.initial_state is None:
            state = np.zeros(self.system.dimension, dtype=np.complex128)
            state[0] = 1.0
            self.initial_state = state
        else:
            state = np.asarray(self.initial_state, dtype=np.complex128).reshape(-1)
            if state.shape != (self.system.dimension,):
                raise ValueError("initial_state dimension does not match the system")
            norm = np.linalg.norm(state)
            if not np.isclose(norm, 1.0):
                raise ValueError("initial_state must be normalized")
            self.initial_state = state

    def evolve(self, detunings: np.ndarray) -> np.ndarray:
        controls = np.asarray(detunings, dtype=np.float64)
        if controls.ndim != 2 or controls.shape[1] != self.system.n_atoms:
            raise ValueError(
                f"detunings must have shape (samples, {self.system.n_atoms})"
            )
        if len(controls) == 0:
            return np.empty(
                (0, len(self.probe_times), self.system.dimension), dtype=np.complex128
            )
        from .parallel import evolve_with_plan, plan_execution

        return evolve_with_plan(self, controls, plan_execution(self, len(controls)))

    def execution_plan(self, n_samples: int) -> ExecutionPlan:
        """Explain the resolved serial/thread/process wall-time plan."""
        if n_samples < 0:
            raise ValueError("n_samples must be non-negative")
        from .parallel import plan_execution

        return plan_execution(self, n_samples)

    def close(self) -> None:
        """Release a persistent thread/process pool, if one was created."""
        from .parallel import close_executor

        close_executor(self)

    def __enter__(self) -> BatchedExactEvolver:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()

    def _evolve_vectorized(self, detunings: np.ndarray) -> np.ndarray:
        """Numerical kernel used by the parent process and isolated workers."""
        matrices = self.system.hamiltonians(detunings)
        eigenvalues, eigenvectors = np.linalg.eigh(matrices)
        coefficients = np.einsum(
            "bji,j->bi", eigenvectors.conj(), self.initial_state, optimize=True
        )
        phases = np.exp(
            -1j * self.probe_times[None, :, None] * eigenvalues[:, None, :]
        )
        return np.einsum(
            "bij,btj->bti", eigenvectors, phases * coefficients[:, None, :], optimize=True
        )

    def physics_config(self) -> dict[str, object]:
        """Numerical-result identity, excluding performance-only settings."""
        return {
            "system": self.system.to_config(),
            "probe_times": self.probe_times.tolist(),
            "initial_state_real": np.real(self.initial_state).tolist(),
            "initial_state_imag": np.imag(self.initial_state).tolist(),
        }

    def to_config(self) -> dict[str, object]:
        return {
            **self.physics_config(),
            "n_jobs": self.n_jobs,
            "blas_threads_per_worker": self.blas_threads_per_worker,
            "chunks_per_worker": self.chunks_per_worker,
            "parallel_backend": self.parallel_backend,
            "min_parallel_work": self.min_parallel_work,
            "start_method": self.start_method,
        }

    @classmethod
    def from_config(cls, config: dict[str, object]) -> BatchedExactEvolver:
        initial = np.asarray(config["initial_state_real"], dtype=np.float64) + 1j * np.asarray(
            config["initial_state_imag"], dtype=np.float64
        )
        return cls(
            system=RydbergSystem.from_config(config["system"]),
            probe_times=np.asarray(config["probe_times"], dtype=np.float64),
            initial_state=initial,
            n_jobs=int(config.get("n_jobs", 1)),
            blas_threads_per_worker=int(config.get("blas_threads_per_worker", 1)),
            chunks_per_worker=int(config.get("chunks_per_worker", 1)),
            parallel_backend=cast(
                Literal["auto", "thread", "process"],
                config.get("parallel_backend", "auto"),
            ),
            min_parallel_work=int(config.get("min_parallel_work", 8_000_000)),
            start_method=cast(str | None, config.get("start_method")),
        )
