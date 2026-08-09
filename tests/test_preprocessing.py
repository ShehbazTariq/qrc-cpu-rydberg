import numpy as np

from qrc_cpu_rydberg.preprocessing import SantaFePreprocessor


def test_train_only_scaling_and_vectorized_windows() -> None:
    series = np.arange(100, dtype=np.float64)
    preprocessor = SantaFePreprocessor(
        window=3, train_fraction=0.6, validation_fraction=0.2
    )
    dataset = preprocessor.fit_transform(series)

    assert preprocessor.data_min_[0] == 0.0
    assert preprocessor.data_scale_[0] == 59.0
    assert dataset.x.shape == (97, 3)
    assert dataset.y.shape == (97, 1)
    np.testing.assert_array_equal(dataset.x[0], [0.0, 1.0 / 59.0, 2.0 / 59.0])
    assert dataset.target_indices[0] == 3
    assert dataset.train_mask.sum() == 57
    assert dataset.validation_mask.sum() == 20
    assert dataset.test_mask.sum() == 20
    # Values beyond the fitted training range are clipped, not leaked into fit.
    assert dataset.y[-1, 0] == 1.0


def test_inverse_transform_round_trip_inside_training_range() -> None:
    series = np.linspace(-2.0, 2.0, 80)
    preprocessor = SantaFePreprocessor(window=2).fit(series)
    scaled = preprocessor.scale(series[:30])
    np.testing.assert_allclose(preprocessor.inverse_transform(scaled), series[:30, None])
