from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .cache import FeatureCache, canonical_json
from .encoding import LocalDetuningEncoder
from .evolution import BatchedExactEvolver
from .preprocessing import ForecastingDataset, SantaFePreprocessor
from .readout import PauliObservableBank, RidgeReadout

CHECKPOINT_SCHEMA = "qrc-cpu-rydberg-checkpoint-v1"


@dataclass(frozen=True, slots=True)
class PipelineRun:
    dataset: ForecastingDataset
    encoded: np.ndarray
    features: np.ndarray
    predictions: np.ndarray
    cache_hit: bool
    cache_key: str | None

    def metrics(self, split: str = "test") -> dict[str, float]:
        mask = {
            "train": self.dataset.train_mask,
            "validation": self.dataset.validation_mask,
            "test": self.dataset.test_mask,
        }[split]
        truth = self.dataset.y[mask]
        prediction = self.predictions[mask]
        residual = truth - prediction
        variance = np.sum((truth - truth.mean(axis=0)) ** 2)
        r2 = 1.0 - np.sum(residual**2) / variance if variance > 0.0 else float("nan")
        return {
            "rmse_scaled": float(np.sqrt(np.mean(residual**2))),
            "nrmse_range": float(
                np.sqrt(np.mean(residual**2)) / max(float(np.ptp(truth)), 1e-12)
            ),
            "r2": float(r2),
        }


@dataclass(slots=True)
class QRCPipeline:
    """Thin orchestrator for the four independent QRC stages."""

    preprocessing: SantaFePreprocessor
    encoding: LocalDetuningEncoder
    evolution: BatchedExactEvolver
    readouts: tuple[PauliObservableBank, RidgeReadout]

    def __post_init__(self) -> None:
        observable_bank, _readout = self.readouts
        n_atoms = self.evolution.system.n_atoms
        if self.encoding.n_atoms != n_atoms or observable_bank.n_atoms != n_atoms:
            raise ValueError(
                "encoding, evolution, and observables must use the same atom count"
            )
        if self.preprocessing.window != n_atoms:
            raise ValueError("univariate forecasting window must equal the atom count")

    @property
    def observable_bank(self) -> PauliObservableBank:
        return self.readouts[0]

    @property
    def readout(self) -> RidgeReadout:
        return self.readouts[1]

    def _stage_descriptor(self) -> dict[str, object]:
        return {
            "encoding": self.encoding.to_config(),
            # Worker count and BLAS thread policy change wall time, not features.
            "evolution": self.evolution.physics_config(),
            "observables": self.observable_bank.to_config(),
            "flatten_order": "observable-major",
        }

    def _features(
        self,
        encoded: np.ndarray,
        cache: FeatureCache | None,
    ) -> tuple[np.ndarray, bool, str | None]:
        def build() -> np.ndarray:
            states = self.evolution.evolve(encoded)
            grid = self.observable_bank.expectations(states)
            return self.observable_bank.flatten(grid)

        if cache is None:
            return build(), False, None
        descriptor = cache.descriptor(inputs=encoded, stages=self._stage_descriptor())
        return cache.load_or_compute(descriptor, build)

    def fit(self, series: np.ndarray, *, cache: FeatureCache | None = None) -> PipelineRun:
        dataset = self.preprocessing.fit_transform(series)
        self.encoding.fit(dataset.x[dataset.train_mask])
        encoded = self.encoding.transform(dataset.x)
        features, cache_hit, key = self._features(encoded, cache)
        self.readout.fit(
            features[dataset.train_mask],
            dataset.y[dataset.train_mask],
            features[dataset.validation_mask],
            dataset.y[dataset.validation_mask],
        )
        predictions = self.readout.predict(features)
        return PipelineRun(dataset, encoded, features, predictions, cache_hit, key)

    def predict(self, series: np.ndarray, *, cache: FeatureCache | None = None) -> PipelineRun:
        if (
            not self.preprocessing.is_fitted
            or not self.encoding.fitted_
            or not self.readout.is_fitted
        ):
            raise RuntimeError("pipeline must be fitted or restored before predict()")
        dataset = self.preprocessing.transform(series)
        encoded = self.encoding.transform(dataset.x)
        features, cache_hit, key = self._features(encoded, cache)
        predictions = self.readout.predict(features)
        return PipelineRun(dataset, encoded, features, predictions, cache_hit, key)

    def checkpoint_manifest(self) -> dict[str, object]:
        return {
            "schema": CHECKPOINT_SCHEMA,
            "preprocessing": self.preprocessing.to_config(),
            "encoding": self.encoding.to_config(),
            "evolution": self.evolution.to_config(),
            "observables": self.observable_bank.to_config(),
            "readout": self.readout.to_config(),
            "feature_layout": "observable-major",
        }

    def save_checkpoint(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        arrays = self.readout.arrays()
        arrays["manifest"] = np.asarray(canonical_json(self.checkpoint_manifest()))
        with tempfile.NamedTemporaryFile(
            prefix=f".{destination.stem}-",
            suffix=".npz",
            dir=destination.parent,
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
        try:
            np.savez_compressed(temporary, **arrays)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        return destination

    @classmethod
    def load_checkpoint(cls, path: str | Path) -> QRCPipeline:
        with np.load(Path(path), allow_pickle=False) as archive:
            manifest = json.loads(str(archive["manifest"].item()))
            arrays = {
                name: np.asarray(archive[name])
                for name in (
                    "readout_feature_mean",
                    "readout_feature_scale",
                    "readout_target_mean",
                    "readout_coef",
                    "readout_validation_mse",
                )
            }
        if manifest.get("schema") != CHECKPOINT_SCHEMA:
            raise ValueError("unsupported QRC checkpoint schema")
        return cls(
            preprocessing=SantaFePreprocessor.from_config(manifest["preprocessing"]),
            encoding=LocalDetuningEncoder.from_config(manifest["encoding"]),
            evolution=BatchedExactEvolver.from_config(manifest["evolution"]),
            readouts=(
                PauliObservableBank.from_config(manifest["observables"]),
                RidgeReadout.from_checkpoint(manifest["readout"], arrays),
            ),
        )
