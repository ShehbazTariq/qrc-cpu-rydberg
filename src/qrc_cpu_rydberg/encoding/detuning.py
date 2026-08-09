from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(slots=True)
class LocalDetuningEncoder:
    """Map normalized windows to per-atom detunings in rad/µs.

    ``Delta_i = delta_global + delta_local_max * u_i`` with ``u_i`` in [0, 1].
    The input width must equal the atom count; no silent padding or truncation
    is performed.
    """

    n_atoms: int
    delta_global: float
    delta_local_max: float
    global_limit: float = 2.0 * np.pi * 20.0
    local_limit: float = 2.0 * np.pi * 8.0
    clip_inputs: bool = True
    fitted_: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.n_atoms <= 0:
            raise ValueError("n_atoms must be positive")
        if self.delta_local_max <= 0.0:
            raise ValueError("delta_local_max must be positive")
        if abs(self.delta_global) > self.global_limit:
            raise ValueError("global detuning exceeds the configured hardware limit")
        if self.delta_local_max > self.local_limit:
            raise ValueError("local detuning amplitude exceeds the configured hardware limit")

    def fit(self, x: np.ndarray) -> LocalDetuningEncoder:
        self._validate_input(x)
        self.fitted_ = True
        return self

    def _validate_input(self, x: np.ndarray) -> np.ndarray:
        values = np.asarray(x, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != self.n_atoms:
            raise ValueError(f"encoder expects shape (samples, {self.n_atoms})")
        if not np.all(np.isfinite(values)):
            raise ValueError("encoder input must contain only finite values")
        return values

    def transform(self, x: np.ndarray) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("encoder must be fitted before transform()")
        values = self._validate_input(x)
        controls = np.clip(values, 0.0, 1.0) if self.clip_inputs else values
        return self.delta_global + self.delta_local_max * controls

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)

    def to_config(self) -> dict[str, object]:
        return {
            "n_atoms": self.n_atoms,
            "delta_global": self.delta_global,
            "delta_local_max": self.delta_local_max,
            "global_limit": self.global_limit,
            "local_limit": self.local_limit,
            "clip_inputs": self.clip_inputs,
            "fitted": self.fitted_,
        }

    @classmethod
    def from_config(cls, config: dict[str, object]) -> LocalDetuningEncoder:
        instance = cls(
            n_atoms=int(config["n_atoms"]),
            delta_global=float(config["delta_global"]),
            delta_local_max=float(config["delta_local_max"]),
            global_limit=float(config["global_limit"]),
            local_limit=float(config["local_limit"]),
            clip_inputs=bool(config["clip_inputs"]),
        )
        instance.fitted_ = bool(config.get("fitted", False))
        return instance
