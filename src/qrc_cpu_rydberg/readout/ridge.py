from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(slots=True)
class RidgeReadout:
    """SVD ridge regression with vectorized validation over all penalties."""

    alphas: np.ndarray = field(default_factory=lambda: np.logspace(-10, 2, 17))
    feature_mean_: np.ndarray | None = field(default=None, init=False, repr=False)
    feature_scale_: np.ndarray | None = field(default=None, init=False, repr=False)
    target_mean_: np.ndarray | None = field(default=None, init=False, repr=False)
    coef_: np.ndarray | None = field(default=None, init=False, repr=False)
    alpha_: float | None = field(default=None, init=False)
    validation_mse_: np.ndarray | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.alphas = np.asarray(self.alphas, dtype=np.float64).reshape(-1)
        if len(self.alphas) == 0 or np.any(self.alphas <= 0.0):
            raise ValueError("alphas must be a non-empty array of positive values")

    @property
    def is_fitted(self) -> bool:
        return self.coef_ is not None

    @staticmethod
    def _as_targets(y: np.ndarray) -> np.ndarray:
        values = np.asarray(y, dtype=np.float64)
        if values.ndim == 1:
            values = values[:, None]
        if values.ndim != 2:
            raise ValueError("targets must be one- or two-dimensional")
        return values

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_validation: np.ndarray,
        y_validation: np.ndarray,
    ) -> RidgeReadout:
        train = np.asarray(x_train, dtype=np.float64)
        validation = np.asarray(x_validation, dtype=np.float64)
        targets = self._as_targets(y_train)
        validation_targets = self._as_targets(y_validation)
        if train.ndim != 2 or validation.ndim != 2 or train.shape[1] != validation.shape[1]:
            raise ValueError("training and validation features must share a 2D width")
        if len(train) != len(targets) or len(validation) != len(validation_targets):
            raise ValueError("feature and target row counts must match")

        self.feature_mean_ = train.mean(axis=0)
        feature_std = train.std(axis=0)
        self.feature_scale_ = np.where(feature_std > 1e-12, feature_std, 1.0)
        self.target_mean_ = targets.mean(axis=0)
        standardized = (train - self.feature_mean_) / self.feature_scale_
        centered_targets = targets - self.target_mean_
        u_matrix, singular, vt_matrix = np.linalg.svd(standardized, full_matrices=False)
        projected_targets = u_matrix.T @ centered_targets
        gains = singular[None, :] / (singular[None, :] ** 2 + self.alphas[:, None])
        candidates = np.einsum(
            "fr,ar,ro->afo", vt_matrix.T, gains, projected_targets, optimize=True
        )
        standardized_validation = (
            validation - self.feature_mean_
        ) / self.feature_scale_
        predictions = np.einsum(
            "vf,afo->avo", standardized_validation, candidates, optimize=True
        ) + self.target_mean_[None, None, :]
        self.validation_mse_ = np.mean(
            (predictions - validation_targets[None, :, :]) ** 2, axis=(1, 2)
        )
        choice = int(np.argmin(self.validation_mse_))
        self.alpha_ = float(self.alphas[choice])
        self.coef_ = candidates[choice]
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if (
            self.coef_ is None
            or self.feature_mean_ is None
            or self.feature_scale_ is None
            or self.target_mean_ is None
        ):
            raise RuntimeError("readout must be fitted before predict()")
        values = np.asarray(x, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != len(self.feature_mean_):
            raise ValueError("feature width does not match the fitted readout")
        standardized = (values - self.feature_mean_) / self.feature_scale_
        return standardized @ self.coef_ + self.target_mean_

    def observable_importance(
        self,
        observable_names: tuple[str, ...],
        n_probes: int,
    ) -> list[dict[str, object]]:
        """Rank standardized readout weight by observable, aggregating probes."""
        if self.coef_ is None:
            raise RuntimeError("readout must be fitted before importance analysis")
        expected = len(observable_names) * n_probes
        if self.coef_.shape[0] != expected:
            raise ValueError("observable/probe shape does not match readout width")
        grouped = self.coef_.reshape(len(observable_names), n_probes, -1)
        scores = np.linalg.norm(grouped, axis=(1, 2))
        order = np.argsort(scores)[::-1]
        return [
            {
                "rank": rank,
                "observable": observable_names[index],
                "importance": float(scores[index]),
            }
            for rank, index in enumerate(order, start=1)
        ]

    def arrays(self) -> dict[str, np.ndarray]:
        if not self.is_fitted:
            raise RuntimeError("readout must be fitted before checkpointing")
        return {
            "readout_feature_mean": self.feature_mean_,
            "readout_feature_scale": self.feature_scale_,
            "readout_target_mean": self.target_mean_,
            "readout_coef": self.coef_,
            "readout_validation_mse": self.validation_mse_,
        }

    def to_config(self) -> dict[str, object]:
        return {
            "alphas": self.alphas.tolist(),
            "alpha": self.alpha_,
            "fitted": self.is_fitted,
        }

    @classmethod
    def from_checkpoint(
        cls, config: dict[str, object], arrays: dict[str, np.ndarray]
    ) -> RidgeReadout:
        instance = cls(alphas=np.asarray(config["alphas"], dtype=np.float64))
        if bool(config.get("fitted", False)):
            instance.alpha_ = float(config["alpha"])
            instance.feature_mean_ = arrays["readout_feature_mean"]
            instance.feature_scale_ = arrays["readout_feature_scale"]
            instance.target_mean_ = arrays["readout_target_mean"]
            instance.coef_ = arrays["readout_coef"]
            instance.validation_mse_ = arrays["readout_validation_mse"]
        return instance
