from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

_SYMBOLS = np.asarray(("I", "X", "Y", "Z"))


@dataclass(slots=True)
class PauliObservableBank:
    """Compiled Pauli strings evaluated without dense operator matrices.

    Codes use 0=I, 1=X, 2=Y, 3=Z and columns follow little-endian atom order.
    Returned feature grids have shape ``(samples, observables, probes)``.
    """

    n_atoms: int
    codes: np.ndarray
    max_workspace_mb: int = 256
    names: tuple[str, ...] = field(init=False)
    flip_masks: np.ndarray = field(init=False, repr=False)
    phases: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        codes = np.asarray(self.codes, dtype=np.int8)
        if codes.ndim != 2 or codes.shape[1] != self.n_atoms:
            raise ValueError(f"codes must have shape (observables, {self.n_atoms})")
        if np.any((codes < 0) | (codes > 3)):
            raise ValueError("Pauli codes must be in [0, 3]")
        if self.max_workspace_mb <= 0:
            raise ValueError("max_workspace_mb must be positive")
        self.codes = codes
        self.names = tuple("".join(_SYMBOLS[row]) for row in codes)

        basis = np.arange(2**self.n_atoms, dtype=np.int64)
        bits = ((basis[:, None] >> np.arange(self.n_atoms)) & 1).astype(np.float64)
        flips = (codes == 1) | (codes == 2)
        self.flip_masks = np.sum(
            flips.astype(np.int64) * (1 << np.arange(self.n_atoms))[None, :], axis=1
        )
        bit_sign = 1.0 - 2.0 * bits[None, :, :]
        code_view = codes[:, None, :]
        local_phase = np.where(
            code_view == 2,
            1j * bit_sign,
            np.where(code_view == 3, bit_sign, 1.0),
        )
        self.phases = np.prod(local_phase, axis=-1, dtype=np.complex128)

    @classmethod
    def all(
        cls,
        n_atoms: int,
        *,
        include_identity: bool = True,
        max_workspace_mb: int = 256,
    ) -> PauliObservableBank:
        """Return all ``4**n_atoms`` tensor-product Pauli observables."""
        if n_atoms <= 0:
            raise ValueError("n_atoms must be positive")
        identifiers = np.arange(4**n_atoms, dtype=np.int64)
        powers = 4 ** np.arange(n_atoms, dtype=np.int64)
        codes = ((identifiers[:, None] // powers[None, :]) % 4).astype(np.int8)
        if not include_identity:
            codes = codes[1:]
        return cls(n_atoms=n_atoms, codes=codes, max_workspace_mb=max_workspace_mb)

    @classmethod
    def z_and_zz(cls, n_atoms: int, *, max_workspace_mb: int = 256) -> PauliObservableBank:
        """Hardware-direct single-Z and pair-Z bank for larger atom counts."""
        singles = np.eye(n_atoms, dtype=np.int8) * 3
        pair_rows = np.zeros((n_atoms * (n_atoms - 1) // 2, n_atoms), dtype=np.int8)
        upper_i, upper_j = np.triu_indices(n_atoms, k=1)
        pair_rows[np.arange(len(pair_rows))[:, None], np.column_stack((upper_i, upper_j))] = 3
        return cls(
            n_atoms=n_atoms,
            codes=np.vstack((singles, pair_rows)),
            max_workspace_mb=max_workspace_mb,
        )

    def expectations(self, states: np.ndarray) -> np.ndarray:
        """Evaluate all observables at all probes using bounded vectorized chunks."""
        psi = np.asarray(states, dtype=np.complex128)
        expected_dim = 2**self.n_atoms
        if psi.ndim != 3 or psi.shape[-1] != expected_dim:
            raise ValueError("states must have shape (samples, probes, 2**n_atoms)")
        n_samples, n_probes, dim = psi.shape
        bytes_per_observable = max(1, n_samples * n_probes * dim * 16 * 2)
        chunk = max(
            1,
            min(len(self.codes), (self.max_workspace_mb * 2**20) // bytes_per_observable),
        )
        result = np.empty((n_samples, len(self.codes), n_probes), dtype=np.float64)
        basis = np.arange(dim, dtype=np.int64)
        # This is a bounded workspace loop over observable blocks only. Samples,
        # probes, basis states, and every observable within a block are vectorized.
        for start in range(0, len(self.codes), chunk):
            stop = min(start + chunk, len(self.codes))
            shifted = basis[None, :] ^ self.flip_masks[start:stop, None]
            products = (
                np.conjugate(psi[..., shifted])
                * self.phases[start:stop][None, None, :, :]
                * psi[..., None, :]
            )
            result[:, start:stop, :] = np.real(products.sum(axis=-1)).transpose(0, 2, 1)
        return result

    def flatten(self, grid: np.ndarray) -> np.ndarray:
        values = np.asarray(grid, dtype=np.float64)
        if values.ndim != 3 or values.shape[1] != len(self.codes):
            raise ValueError("grid must have shape (samples, observables, probes)")
        return values.reshape(len(values), -1)

    def to_config(self) -> dict[str, object]:
        return {
            "n_atoms": self.n_atoms,
            "codes": self.codes.tolist(),
            "max_workspace_mb": self.max_workspace_mb,
        }

    @classmethod
    def from_config(cls, config: dict[str, object]) -> PauliObservableBank:
        return cls(
            n_atoms=int(config["n_atoms"]),
            codes=np.asarray(config["codes"], dtype=np.int8),
            max_workspace_mb=int(config["max_workspace_mb"]),
        )
