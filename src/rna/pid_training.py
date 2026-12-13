"""Integração da RNA manual com as partições supervisionadas do PID."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.rna.feedforward import FeedforwardNetwork
from src.rna.training import TrainingConfig, TrainingHistory, train


Task = Literal["regression", "classification"]
TARGETS = {
    "regression": ("quality_score",),
    "classification": ("class_adequado", "class_inadequado"),
}
OUTPUT_ACTIVATION = {"regression": "linear", "classification": "softmax"}
SPLIT_COUNTS = {"train": 700, "validation": 150, "test": 150}
QUICK_SPLIT_COUNTS = {"train": 14, "validation": 3, "test": 3}


@dataclass(frozen=True)
class PIDTrainingData:
    inputs: NDArray[np.float64]
    targets: NDArray[np.float64]
    validation_inputs: NDArray[np.float64]
    validation_targets: NDArray[np.float64]
    provenance: dict


def load_training_data(
    processed: Path, task: Task, *, data_mode: Literal["full", "quick"] = "full"
) -> PIDTrainingData:
    """Carregue os valores de treino e validação do banco indicado."""
    if data_mode == "quick":
        processed /= "quick"
    directory = processed / "supervised"
    preprocessing = json.loads((directory / "preprocessing.json").read_text())
    if preprocessing["mode"] != data_mode:
        raise ValueError(f"O treinamento requer o pré-processamento {data_mode}")

    source = processed / "pid_dataset.csv"
    source_bytes = source.read_bytes()
    if sha256(source_bytes).hexdigest() != preprocessing["source_sha256"]:
        raise ValueError("O CSV PID mudou. Execute make preprocess novamente.")
    seeds = pd.read_csv(source, usecols=["seed"])["seed"].unique()
    if len(seeds) != 1:
        raise ValueError("O dataset deve registrar uma única semente de geração")

    manifest_path = directory / "splits.csv"
    manifest = pd.read_csv(manifest_path)
    counts_by_split = QUICK_SPLIT_COUNTS if data_mode == "quick" else SPLIT_COUNTS
    if manifest["sample_id"].duplicated().any() or manifest["split"].value_counts().to_dict() != counts_by_split:
        raise ValueError(f"O manifesto {data_mode} deve conter IDs únicos e as contagens {counts_by_split}")

    feature_names = ("kp", "ki", "kd")
    if tuple(preprocessing["input_columns"]) != feature_names:
        raise ValueError("A ordem das entradas deve ser Kp, Ki e Kd")
    target_names = TARGETS[task]
    if task == "classification" and tuple(preprocessing["class_order"]) != ("adequado", "inadequado"):
        raise ValueError("Ordem de classes incompatível com os alvos one-hot")
    columns = [f"{name}_zscore" for name in feature_names]
    table_path = directory / "pid_supervised.csv"
    table = pd.read_csv(table_path, usecols=["sample_id", "split", *columns, *target_names])
    arrays = []
    counts = {}
    for split in ("train", "validation"):
        expected = manifest.loc[manifest["split"].eq(split) & manifest["usable"], "sample_id"]
        subset = table.loc[table["split"].eq(split)].set_index("sample_id")
        if subset.index.has_duplicates or subset.empty or set(subset.index) != set(expected):
            raise ValueError(f"IDs da partição {split} divergem do manifesto")
        subset = subset.loc[expected]
        x = subset[columns].to_numpy(dtype=float)
        y = subset[list(target_names)].to_numpy(dtype=float)
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError(f"Valores não finitos na partição {split}")
        if task == "classification" and (
            not np.isin(y, [0, 1]).all() or not np.all(y.sum(axis=1) == 1)
        ):
            raise ValueError(f"Alvos one-hot inválidos na partição {split}")
        arrays.extend((x, y))
        counts[split] = len(subset)

    scaler = preprocessing["scalers"]["input_zscore"]
    return PIDTrainingData(*arrays, {
        "dataset_seed": int(seeds[0]),
        "split_seed": preprocessing["split_seed"],
        "used_samples": counts,
        "source_sha256": preprocessing["source_sha256"],
        "manifest_sha256": sha256(manifest_path.read_bytes()).hexdigest(),
        "supervised_sha256": sha256(table_path.read_bytes()).hexdigest(),
        "input_columns": feature_names,
        "target_columns": target_names,
        "normalization": {"method": "zscore", **scaler},
        "preprocessing": preprocessing,
    })


def train_pid_model(
    data: PIDTrainingData, task: Task, *,
    config: TrainingConfig, network_seed: int = 42,
    hidden_size: int = 10, hidden_activation: str = "sigmoid",
) -> tuple[FeedforwardNetwork, TrainingHistory, float]:
    """Treine uma das tarefas e devolva a rede restaurada e seu histórico."""
    model = FeedforwardNetwork(
        3, hidden_size, len(TARGETS[task]), hidden_activation=hidden_activation,
        output_activation=OUTPUT_ACTIVATION[task], seed=network_seed,
    )
    start = perf_counter()
    history = train(
        model, data.inputs, data.targets, config=config,
        validation=(data.validation_inputs, data.validation_targets),
    )
    return model, history, perf_counter() - start
