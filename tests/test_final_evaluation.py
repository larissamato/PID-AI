from hashlib import sha256
import json

import numpy as np
import pandas as pd
import pytest

from src.evaluation.final import select_full_models, test_partition as load_test_partition
from src.evaluation.metrics import classification_metrics, per_class_metrics, regression_metrics


def test_pearson_and_coefficient_of_determination_are_distinct():
    actual = np.array([1., 2., 3.])
    predicted = actual + 3
    metrics = regression_metrics(actual, predicted)
    assert metrics["r"] == pytest.approx(1)
    assert metrics["r2"] == pytest.approx(-12.5)
    assert metrics["mse"] == 9
    constant = regression_metrics(np.ones(3), np.zeros(3))
    assert constant["r"] is None and constant["r2"] is None


def test_majority_baseline_undefined_precision_and_zero_f1():
    targets = np.eye(2)[[0, 0, 1]]
    predictions = np.eye(2)[[0, 0, 0]]
    metrics, confusion = classification_metrics(targets, predictions)
    np.testing.assert_array_equal(confusion, [[2, 0], [1, 0]])
    assert metrics["accuracy"] == pytest.approx(2 / 3)
    measures = per_class_metrics(confusion)
    np.testing.assert_allclose(measures["precision"], [2 / 3, np.nan])
    np.testing.assert_allclose(measures["recall"], [1, 0])
    np.testing.assert_allclose(measures["f1"], [0.8, 0])


def test_full_gate_rejects_absent_or_incomplete_benchmark(tmp_path):
    with pytest.raises(ValueError, match="Full ausente"):
        select_full_models(tmp_path, "regression")
    pd.DataFrame(columns=[
        "id", "mode", "task", "hidden_size", "learning_rate", "momentum", "hidden_activation", "seed",
    ]).to_csv(tmp_path / "runs.csv", index=False)
    with pytest.raises(ValueError, match="incompleta"):
        select_full_models(tmp_path, "regression")


def test_baseline_uses_only_training_targets_and_returns_test_ids(tmp_path):
    directory = tmp_path / "supervised"
    directory.mkdir()
    manifest = directory / "splits.csv"
    table = directory / "pid_supervised.csv"
    source = tmp_path / "pid_dataset.csv"
    source.write_text("seed\n42\n")
    (directory / "preprocessing.json").write_text("{}")
    ids = ["a", "b", "c", "d"]
    splits = ["train", "train", "validation", "test"]
    pd.DataFrame({"sample_id": ids, "split": splits, "usable": True}).to_csv(manifest, index=False)
    pd.DataFrame({
        "sample_id": ids, "split": splits, "kp_zscore": [0, 0, 0, 1],
        "ki_zscore": [0, 0, 0, 2], "kd_zscore": [0, 0, 0, 3],
        "quality_score": [0.5, 0.7, 0.9, 0.95],
        "class_adequado": [1, 1, 0, 0], "class_inadequado": [0, 0, 1, 1],
    }).to_csv(table, index=False)
    data = {"input_columns": ["kp", "ki", "kd"], "preprocessing": {}}
    for name, path in (("manifest", manifest), ("supervised", table), ("source", source)):
        data[f"{name}_sha256"] = sha256(path.read_bytes()).hexdigest()
    for task, expected in (("regression", [[0.6]]), ("classification", [[1, 0]])):
        ids, x, _, baseline = load_test_partition(tmp_path, task, [{"data": data}])
        np.testing.assert_array_equal(ids, ["d"])
        np.testing.assert_array_equal(x, [[1, 2, 3]])
        np.testing.assert_allclose(baseline, expected)
