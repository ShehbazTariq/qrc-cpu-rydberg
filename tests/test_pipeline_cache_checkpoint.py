import sys

import numpy as np

from qrc_cpu_rydberg import (
    BatchedExactEvolver,
    FeatureCache,
    LocalDetuningEncoder,
    PauliObservableBank,
    QRCPipeline,
    RidgeReadout,
    RydbergSystem,
    SantaFePreprocessor,
)


def _pipeline() -> QRCPipeline:
    atoms = 2
    system = RydbergSystem(
        positions=np.asarray([[0.0], [2.5]]), omega=1.2, c6=10.0
    )
    return QRCPipeline(
        preprocessing=SantaFePreprocessor(
            window=atoms, train_fraction=0.6, validation_fraction=0.2
        ),
        encoding=LocalDetuningEncoder(
            atoms,
            delta_global=-1.0,
            delta_local_max=2.0,
            global_limit=5.0,
            local_limit=5.0,
        ),
        evolution=BatchedExactEvolver(system, np.asarray([0.2, 0.5])),
        readouts=(
            PauliObservableBank.all(atoms, max_workspace_mb=2),
            RidgeReadout(np.logspace(-6, 0, 5)),
        ),
    )


def test_pipeline_cache_and_checkpoint_round_trip(tmp_path) -> None:
    time = np.linspace(0.0, 10.0, 140)
    series = (np.sin(time) + 0.2 * np.sin(2.7 * time))[:, None]
    cache = FeatureCache(tmp_path / "cache")
    pipeline = _pipeline()
    first = pipeline.fit(series, cache=cache)
    assert not first.cache_hit
    second = pipeline.predict(series, cache=cache)
    assert second.cache_hit
    np.testing.assert_allclose(first.features, second.features)
    np.testing.assert_allclose(first.predictions, second.predictions)

    checkpoint = pipeline.save_checkpoint(tmp_path / "model.npz")
    restored = QRCPipeline.load_checkpoint(checkpoint)
    restored_run = restored.predict(series, cache=cache)
    assert restored_run.cache_hit
    np.testing.assert_allclose(restored_run.predictions, first.predictions, atol=1e-12)
    assert 0.0 < restored.readout.alpha_ <= 1.0


def test_core_import_does_not_load_gpu_frameworks() -> None:
    assert "torch" not in sys.modules
    assert "cudaq" not in sys.modules
    assert "jax" not in sys.modules
