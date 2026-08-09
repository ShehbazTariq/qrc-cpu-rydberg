"""Fast CPU-only Rydberg quantum reservoir computing."""

from .cache import FeatureCache
from .datasets import load_santa_fe
from .encoding import LocalDetuningEncoder
from .evolution import AquilaHardware, BatchedExactEvolver, RydbergSystem
from .pipeline import PipelineRun, QRCPipeline
from .preprocessing import ForecastingDataset, SantaFePreprocessor
from .readout import PauliObservableBank, RidgeReadout

__all__ = [
    "AquilaHardware",
    "BatchedExactEvolver",
    "FeatureCache",
    "ForecastingDataset",
    "LocalDetuningEncoder",
    "PauliObservableBank",
    "PipelineRun",
    "QRCPipeline",
    "RidgeReadout",
    "RydbergSystem",
    "SantaFePreprocessor",
    "load_santa_fe",
]

__version__ = "0.1.0"
