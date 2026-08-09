from __future__ import annotations

import fcntl
import hashlib
import json
import os
import tempfile
from collections.abc import Callable
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np

CACHE_SCHEMA = "qrc-cpu-rydberg-features-v1"


def _canonicalize(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return _canonicalize(asdict(value))
    if isinstance(value, np.ndarray):
        return {
            "dtype": value.dtype.str,
            "shape": list(value.shape),
            "sha256": array_sha256(value),
        }
    if isinstance(value, np.generic):
        return _canonicalize(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _canonicalize(value[key]) for key in sorted(value, key=str)}
    if isinstance(value, (list, tuple)):
        return [_canonicalize(item) for item in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        if isinstance(value, float) and not np.isfinite(value):
            raise ValueError("cache descriptors must contain finite values")
        return value
    raise TypeError(f"cannot canonicalize cache value of type {type(value).__name__}")


def canonical_json(value: Any) -> str:
    return json.dumps(
        _canonicalize(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )


def array_sha256(values: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(values))
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(canonical_json(list(array.shape)).encode("ascii"))
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def fingerprint(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


class FeatureCache:
    """Content-addressed, locked, and atomically written NumPy feature cache."""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def descriptor(self, *, inputs: np.ndarray, stages: dict[str, Any]) -> dict[str, Any]:
        return {
            "schema": CACHE_SCHEMA,
            "inputs": {
                "shape": list(np.asarray(inputs).shape),
                "dtype": np.asarray(inputs).dtype.str,
                "sha256": array_sha256(inputs),
            },
            "stages": _canonicalize(stages),
        }

    def load_or_compute(
        self,
        descriptor: dict[str, Any],
        builder: Callable[[], np.ndarray],
    ) -> tuple[np.ndarray, bool, str]:
        descriptor_json = canonical_json(descriptor)
        key = fingerprint(descriptor)
        destination = self.directory / f"{key}.npz"
        lock_path = self.directory / f"{key}.lock"
        with lock_path.open("a+b") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            cached = self._load(destination, descriptor_json)
            if cached is not None:
                return cached, True, key
            features = np.ascontiguousarray(builder(), dtype=np.float64)
            metadata = {
                "descriptor": json.loads(descriptor_json),
                "feature_sha256": array_sha256(features),
            }
            self._atomic_save(
                destination,
                features=features,
                metadata=np.asarray(canonical_json(metadata)),
            )
            return features, False, key

    @staticmethod
    def _load(path: Path, descriptor_json: str) -> np.ndarray | None:
        if not path.exists():
            return None
        try:
            with np.load(path, allow_pickle=False) as archive:
                features = np.asarray(archive["features"], dtype=np.float64)
                metadata = json.loads(str(archive["metadata"].item()))
            if canonical_json(metadata["descriptor"]) != descriptor_json:
                return None
            if metadata["feature_sha256"] != array_sha256(features):
                return None
            return features
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            return None

    @staticmethod
    def _atomic_save(path: Path, **arrays: np.ndarray) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            prefix=f".{path.stem}-", suffix=".npz", dir=path.parent, delete=False
        ) as handle:
            temporary = Path(handle.name)
        try:
            np.savez_compressed(temporary, **arrays)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
