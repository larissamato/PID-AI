from pathlib import Path

import numpy as np
import pytest

from src.evaluation.examples import cross_validate, held_out_folds
from src.evaluation.metrics import regression_metrics
from src.preprocessing.datasets import DATASETS, load_dataset
from src.rna.training import TrainingConfig


RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


@pytest.mark.parametrize(("filename", "classification", "fold_count"), [
    ("supervisionado_1.txt", True, 3), ("supervisionado_2.txt", False, 5),
])
def test_auxiliary_cross_validation_covers_every_sample_once(filename, classification, fold_count):
    dataset = load_dataset(RAW / filename, DATASETS[filename])
    x, y = dataset.inputs.to_numpy(), dataset.targets.to_numpy()
    config = TrainingConfig(max_epochs=1, seed=42)
    predictions, results = cross_validate(x, y, classification=classification, config=config)

    assert predictions.shape == y.shape and np.isfinite(predictions).all()
    assert len(results) == fold_count
    np.testing.assert_array_equal(
        np.sort(np.concatenate([fold.test_indices for fold in results])), np.arange(len(y))
    )
    expected_folds = held_out_folds(y, classification=classification, seed=config.seed)
    for fold, expected in zip(results, expected_folds):
        np.testing.assert_array_equal(fold.test_indices, expected)
        assert not np.intersect1d(fold.train_indices, fold.test_indices).size
        assert len(fold.train_indices) + len(fold.test_indices) == len(y)
        if classification:
            assert y[fold.test_indices].sum(axis=0).min() >= 1
    if classification:
        np.testing.assert_allclose(predictions.sum(axis=1), 1)


def test_regression_correlation_is_undefined_for_constant_predictions():
    result = regression_metrics(np.array([[1.], [2.]]), np.array([[1.], [1.]]))
    assert result == {"mse": 0.5, "rmse": np.sqrt(0.5), "mae": 0.5, "r": None, "r2": -1.0}
