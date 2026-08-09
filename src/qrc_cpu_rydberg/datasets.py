from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

SANTA_FE_URL = (
    "https://raw.githubusercontent.com/reservoirpy/reservoirpy/"
    "1fc11351bfba7f4b9a35464a1b99d804a5d6ccea/"
    "reservoirpy/datasets/santafe_laser.npy"
)
SANTA_FE_SHA256 = "8c07281200935596f8e28bc94e1bb25e9964ab7d7f63c5e27ac87b810ac3b33a"


def _valid_file(path: Path) -> bool:
    if not path.exists():
        return False
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest == SANTA_FE_SHA256


def load_santa_fe(
    *,
    cache_dir: str | Path | None = None,
    n_timesteps: int | None = None,
) -> np.ndarray:
    """Load the checksum-pinned 10,093-step Santa Fe laser series.

    The source is ReservoirPy's MIT-licensed copy of the McNames laboratory
    benchmark. It is downloaded once and then reused from ``cache_dir``.
    """
    directory = (
        Path(cache_dir)
        if cache_dir is not None
        else Path.home() / ".cache" / "qrc-cpu-rydberg"
    )
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / "santafe_laser.npy"
    if not _valid_file(destination):
        with tempfile.NamedTemporaryFile(
            prefix=".santafe-", suffix=".npy", dir=directory, delete=False
        ) as handle:
            temporary = Path(handle.name)
        try:
            with urllib.request.urlopen(SANTA_FE_URL, timeout=30) as response:
                payload = response.read()
            if hashlib.sha256(payload).hexdigest() != SANTA_FE_SHA256:
                raise OSError("downloaded Santa Fe dataset failed its SHA-256 check")
            temporary.write_bytes(payload)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
    values = np.asarray(
        np.load(destination, allow_pickle=False), dtype=np.float64
    ).reshape(-1, 1)
    if n_timesteps is not None:
        if not 1 <= n_timesteps <= len(values):
            raise ValueError(f"n_timesteps must be in [1, {len(values)}]")
        values = values[:n_timesteps]
    return values
