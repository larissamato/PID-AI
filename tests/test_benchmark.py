import json

import numpy as np
import pytest

from src.evaluation import benchmark
from src.rna.pid_training import PIDTrainingData


@pytest.fixture
def data():
    x = np.zeros((2, 3))
    y = np.full((2, 1), 0.75)
    return PIDTrainingData(x, y, x, y, {"split_seed": 42})


def test_grid_counts_and_repetitions(data):
    for mode, count in (("quick", 12), ("full", 270)):
        specs = benchmark.run_specs(mode, "regression", data)
        assert len(specs) == len({spec["id"] for spec in specs}) == count
        assert {spec["seed"] for spec in specs} == {42, 73, 101}
    regression = benchmark.run_specs("quick", "regression", data)
    classification = benchmark.run_specs("quick", "classification", data)
    assert {row["id"] for row in regression}.isdisjoint(row["id"] for row in classification)


def test_checkpoint_resumes_interrupted_run_and_skips_completed(data, tmp_path, monkeypatch):
    spec = benchmark.run_specs("quick", "regression", data)[0]
    train = benchmark.train_pid_model

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(benchmark, "train_pid_model", interrupt)
    with pytest.raises(KeyboardInterrupt):
        benchmark.run_one(spec, data, tmp_path)
    checkpoint = tmp_path / f"{spec['id']}.json"
    assert json.loads(checkpoint.read_text())["status"] == "interrupted"

    monkeypatch.setattr(benchmark, "train_pid_model", train)
    completed = benchmark.run_one(spec, data, tmp_path)
    assert completed["status"] == "completed"
    assert (tmp_path / f"{spec['id']}.npz").is_file()

    monkeypatch.setattr(benchmark, "train_pid_model", interrupt)
    assert benchmark.run_one(spec, data, tmp_path) == completed


def test_ranking_uses_validation_and_requires_three_completed_repetitions(data):
    records = benchmark.run_specs("quick", "regression", data)[:9]
    for i, row in enumerate(records):
        row.update(status="completed", train_mse=0.1 if i < 3 else 0.3,
                   validation_mse=0.4 if i < 3 else 0.2, best_epoch=3, epochs=5,
                   training_seconds=1, metrics={"rmse": 0.5, "r": None})
    records[-1]["status"] = "failed"
    runs, ranked = benchmark.summarize(records)
    assert len(runs) == 9
    assert ranked["rank"].tolist() == [1, 2]
    np.testing.assert_allclose(ranked["validation_mse_mean"], [0.2, 0.4])
    np.testing.assert_allclose(ranked["validation_mse_std"], [0, 0])


def test_failed_runs_keep_metric_columns_for_comparison(data):
    record = {**benchmark.run_specs("quick", "regression", data)[0], "status": "failed"}
    runs, ranking = benchmark.summarize([record])
    assert runs.loc[0, "status"] == "failed"
    assert np.isnan(runs.loc[0, "validation_mse"])
    assert ranking.empty
