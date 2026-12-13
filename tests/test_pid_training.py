from hashlib import sha256
import json

import numpy as np
import pandas as pd
import pytest

from src.rna.backpropagation import mean_squared_error
from src.rna.feedforward import FeedforwardNetwork
from src.rna.pid_training import load_training_data, train_pid_model
from src.rna.training import TrainingConfig


@pytest.fixture
def processed(tmp_path):
    splits = np.repeat(["train", "validation", "test"], [700, 150, 150])
    ids = [f"full-{i:04d}" for i in range(1000)]
    source = tmp_path / "pid_dataset.csv"
    pd.DataFrame({"seed": np.full(1000, 42)}).to_csv(source, index=False)
    directory = tmp_path / "supervised"
    directory.mkdir()
    pd.DataFrame({"sample_id": ids, "split": splits, "usable": True}).to_csv(
        directory / "splits.csv", index=False
    )
    table = pd.DataFrame({
        "sample_id": ids, "split": splits, "kp_zscore": 0.25, "ki_zscore": 0.1,
        "kd_zscore": -0.25, "quality_score": 0.6, "class_adequado": 1, "class_inadequado": 0,
    })
    # Se o carregador tentar converter valores de teste em float, a execução falha.
    for column in table.columns[2:]:
        table[column] = table[column].astype(object)
        table.loc[table["split"].eq("test"), column] = "isolado"
    table.to_csv(directory / "pid_supervised.csv", index=False)
    (directory / "preprocessing.json").write_text(json.dumps({
        "mode": "full", "source_sha256": sha256(source.read_bytes()).hexdigest(),
        "input_columns": ["kp", "ki", "kd"], "class_order": ["adequado", "inadequado"],
        "split_seed": 42, "scalers": {"input_zscore": {"offset": [0, 0, 0], "scale": [1, 1, 1]}},
    }))
    return tmp_path


@pytest.mark.parametrize(("task", "outputs"), [("regression", 1), ("classification", 2)])
def test_train_uses_only_training_and_validation_and_exports_best(processed, task, outputs):
    data = load_training_data(processed, task)
    assert data.inputs.shape == (700, 3) and data.validation_inputs.shape == (150, 3)
    assert data.targets.shape == (700, outputs) and data.validation_targets.shape == (150, outputs)
    model, history, seconds = train_pid_model(
        data, task, config=TrainingConfig(max_epochs=2, patience=1, seed=9)
    )
    assert seconds > 0 and model.hidden_size == 10 and model.hidden_activation == "sigmoid"
    archive = processed / "model.npz"
    model.save(archive)
    restored = FeedforwardNetwork.load(archive)
    loss = mean_squared_error(restored.predict(data.validation_inputs), data.validation_targets)
    assert loss == pytest.approx(min(epoch.validation_mse for epoch in history.epochs))


def test_rejects_stale_preprocessing(processed):
    with (processed / "pid_dataset.csv").open("a") as source:
        source.write("100\n")
    with pytest.raises(ValueError, match="CSV PID mudou"):
        load_training_data(processed, "regression")
