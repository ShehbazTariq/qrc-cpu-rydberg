"""Fast CPU-only Rydberg quantum reservoir computing."""

from .benchmarks import (
    benchmark_environment,
    benchmark_multicore_scaling,
    benchmark_worker_scaling,
)
from .cache import FeatureCache
from .datasets import load_santa_fe
from .encoding import LocalDetuningEncoder
from .evolution import (
    AquilaHardware,
    BatchedExactEvolver,
    ExecutionPlan,
    RydbergSystem,
    available_cpu_count,
)
from .execution_objective import (
    ExecutionObjective,
    ExecutionTrial,
    ExecutionTuningResult,
    tune_execution,
)
from .pipeline import PipelineRun, QRCPipeline
from .preprocessing import ForecastingDataset, SantaFePreprocessor
from .readout import PauliObservableBank, RidgeReadout

__all__ = [
    "AquilaHardware",
    "BatchedExactEvolver",
    "ExecutionPlan",
    "ExecutionObjective",
    "ExecutionTrial",
    "ExecutionTuningResult",
    "FeatureCache",
    "ForecastingDataset",
    "LocalDetuningEncoder",
    "PauliObservableBank",
    "PipelineRun",
    "QRCPipeline",
    "RidgeReadout",
    "RydbergSystem",
    "SantaFePreprocessor",
    "available_cpu_count",
    "benchmark_environment",
    "benchmark_multicore_scaling",
    "benchmark_worker_scaling",
    "load_santa_fe",
    "tune_execution",
]

__version__ = "0.1.0"
