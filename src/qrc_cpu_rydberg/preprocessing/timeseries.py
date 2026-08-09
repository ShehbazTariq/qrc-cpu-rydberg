from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SplitName = Literal["train", "validation", "test"]


@dataclass(frozen=True, slots=True)
class ForecastingDataset:
    """Supervised chronological windows in scaled coordinates."""

    x: np.ndarray
    y: np.ndarray
    target_indices: np.ndarray
    train_mask: np.ndarray
    validation_mask: np.ndarray
    test_mask: np.ndarray

    def split(self, name: SplitName) -> tuple[np.ndarray, np.ndarray]:
        mask = {
            "train": self.train_mask,
            "validation": self.validation_mask,
            "test": self.test_mask,
        }[name]
        return self.x[mask], self.y[mask]


@dataclass(slots=True)
class SantaFePreprocessor:
    """Leakage-safe scaling and windowing for chronological forecasting.

    Scaling statistics are fitted only on the raw training prefix. Window
    construction uses NumPy views, so no Python loop is used over timesteps.
    """

    window: int
    horizon: int = 1
    train_fraction: float = 0.60
    validation_fraction: float = 0.20
    stride: int = 1
    clip: bool = True
    data_min_: np.ndarray | None = field(default=None, init=False, repr=False)
    data_scale_: np.ndarray | None = field(default=None, init=False, repr=False)
    train_end_: int | None = field(default=None, init=False)
    validation_end_: int | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if self.window <= 0 or self.horizon <= 0 or self.stride <= 0:
            raise ValueError("window, horizon, and stride must be positive")
        if not 0.0 < self.train_fraction < 1.0:
            raise ValueError("train_fraction must be in (0, 1)")
        if not 0.0 < self.validation_fraction < 1.0:
            raise ValueError("validation_fraction must be in (0, 1)")
        if self.train_fraction + self.validation_fraction >= 1.0:
            raise ValueError("train and validation fractions must leave a test split")

    @staticmethod
    def _as_series(series: np.ndarray) -> np.ndarray:
        values = np.asarray(series, dtype=np.float64)
        if values.ndim == 1:
            values = values[:, None]
        if values.ndim != 2 or values.shape[0] == 0:
            raise ValueError("series must have shape (timesteps,) or (timesteps, channels)")
        if not np.all(np.isfinite(values)):
            raise ValueError("series must contain only finite values")
        return values

    def fit(self, series: np.ndarray) -> SantaFePreprocessor:
        values = self._as_series(series)
        n_steps = len(values)
        minimum = self.window + self.horizon + 2
        if n_steps < minimum:
            raise ValueError(f"series requires at least {minimum} timesteps")
        self.train_end_ = int(n_steps * self.train_fraction)
        self.validation_end_ = int(
            n_steps * (self.train_fraction + self.validation_fraction)
        )
        if self.train_end_ < self.window + self.horizon:
            raise ValueError("training split is too short for the requested window")
        training = values[: self.train_end_]
        self.data_min_ = training.min(axis=0)
        span = training.max(axis=0) - self.data_min_
        self.data_scale_ = np.where(span > 0.0, span, 1.0)
        return self

    @property
    def is_fitted(self) -> bool:
        return self.data_min_ is not None

    def scale(self, series: np.ndarray) -> np.ndarray:
        if self.data_min_ is None or self.data_scale_ is None:
            raise RuntimeError("preprocessor must be fitted before scale()")
        values = self._as_series(series)
        scaled = (values - self.data_min_) / self.data_scale_
        return np.clip(scaled, 0.0, 1.0) if self.clip else scaled

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        if self.data_min_ is None or self.data_scale_ is None:
            raise RuntimeError("preprocessor must be fitted before inverse_transform()")
        data = np.asarray(values, dtype=np.float64)
        return data * self.data_scale_ + self.data_min_

    def transform(self, series: np.ndarray) -> ForecastingDataset:
        if self.train_end_ is None or self.validation_end_ is None:
            raise RuntimeError("preprocessor must be fitted before transform()")
        scaled = self.scale(series)
        n_windows = len(scaled) - self.window - self.horizon + 1
        if n_windows <= 0:
            raise ValueError("series is too short for the fitted window and horizon")
        # sliding_window_view appends the window axis after channels.
        view = sliding_window_view(scaled, self.window, axis=0)[:n_windows]
        windows = np.moveaxis(view, -1, 1).reshape(n_windows, -1)
        target_indices = np.arange(n_windows) + self.window + self.horizon - 1
        targets = scaled[target_indices]
        selected = np.arange(0, n_windows, self.stride)
        windows = np.ascontiguousarray(windows[selected])
        targets = np.ascontiguousarray(targets[selected])
        target_indices = target_indices[selected]
        return ForecastingDataset(
            x=windows,
            y=targets,
            target_indices=target_indices,
            train_mask=target_indices < self.train_end_,
            validation_mask=(target_indices >= self.train_end_)
            & (target_indices < self.validation_end_),
            test_mask=target_indices >= self.validation_end_,
        )

    def fit_transform(self, series: np.ndarray) -> ForecastingDataset:
        return self.fit(series).transform(series)

    def to_config(self) -> dict[str, object]:
        return {
            "window": self.window,
            "horizon": self.horizon,
            "train_fraction": self.train_fraction,
            "validation_fraction": self.validation_fraction,
            "stride": self.stride,
            "clip": self.clip,
            "data_min": None if self.data_min_ is None else self.data_min_.tolist(),
            "data_scale": None if self.data_scale_ is None else self.data_scale_.tolist(),
            "train_end": self.train_end_,
            "validation_end": self.validation_end_,
        }

    @classmethod
    def from_config(cls, config: dict[str, object]) -> SantaFePreprocessor:
        instance = cls(
            window=int(config["window"]),
            horizon=int(config["horizon"]),
            train_fraction=float(config["train_fraction"]),
            validation_fraction=float(config["validation_fraction"]),
            stride=int(config["stride"]),
            clip=bool(config["clip"]),
        )
        if config.get("data_min") is not None:
            instance.data_min_ = np.asarray(config["data_min"], dtype=np.float64)
            instance.data_scale_ = np.asarray(config["data_scale"], dtype=np.float64)
            instance.train_end_ = int(config["train_end"])
            instance.validation_end_ = int(config["validation_end"])
        return instance
