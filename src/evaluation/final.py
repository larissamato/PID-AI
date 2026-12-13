"""Seleção congelada pelo benchmark e leitura da partição de teste."""

from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.benchmark import Hyperparameters, SEEDS, configurations, summarize
from src.rna.pid_training import TARGETS, Task


HYPERPARAMETERS = tuple(Hyperparameters.__dataclass_fields__)


def select_full_models(directory: Path, task: Task) -> list[dict]:
    """Selecione pelo menor MSE médio de validação e conserve todas as sementes."""
    return select_models(directory, task, mode="full")


def select_models(directory: Path, task: Task, *, mode: str) -> list[dict]:
    """Selecione usando a grade completa do modo solicitado."""
    label = mode.capitalize()
    path = directory / "runs.csv"
    if not path.is_file():
        command = "make benchmark" if mode == "full" else "make benchmark-quick BENCHMARK_DATA_MODE=quick"
        raise ValueError(f"Benchmark {label} ausente para {task}. Execute {command} antes da avaliação.")
    runs = pd.read_csv(path, dtype={"id": str})
    expected = {(*vars(config).values(), seed) for config, seed in product(configurations(mode), SEEDS)}
    actual = set(runs[[*HYPERPARAMETERS, "seed"]].itertuples(index=False, name=None))
    if (len(runs) != len(expected) or actual != expected or runs["id"].duplicated().any()
            or not runs["mode"].eq(mode).all() or not runs["task"].eq(task).all()):
        raise ValueError(f"A grade {label} de {task} está incompleta ou incompatível")

    records = []
    for row in runs.to_dict("records"):
        checkpoint = directory / "checkpoints" / f"{row['id']}.json"
        record = json.loads(checkpoint.read_text())
        if any(record[key] != row[key] for key in (
            "id", "mode", "task", "seed", "status", *HYPERPARAMETERS
        )):
            raise ValueError(f"Checkpoint incompatível com a grade {label}: {row['id']}")
        records.append(record)
    if any(record["status"] not in {"completed", "failed"} for record in records):
        raise ValueError(f"A grade {label} de {task} contém execuções em aberto")
    _, ranking = summarize(records)
    if ranking.empty:
        raise ValueError(f"Nenhuma configuração de {task} tem as três repetições concluídas")
    winner = ranking.iloc[0]
    selected = [row for row in records if row["status"] == "completed"
                and all(row[key] == winner[key] for key in HYPERPARAMETERS)]
    return sorted(selected, key=lambda row: row["seed"])


def test_partition(processed: Path, task: Task, selection: list[dict]):
    """Retorne teste oficial e o baseline estimado apenas pelos alvos do treino."""
    supervised = processed / "supervised"
    manifest_path = supervised / "splits.csv"
    table_path = supervised / "pid_supervised.csv"
    paths = {
        "manifest_sha256": manifest_path,
        "supervised_sha256": table_path,
        "source_sha256": processed / "pid_dataset.csv",
    }
    hashes = {name: sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    preprocessing = json.loads((supervised / "preprocessing.json").read_text())
    for record in selection:
        data = record["data"]
        if data["preprocessing"] != preprocessing or any(data[key] != value for key, value in hashes.items()):
            raise ValueError("Dados incompatíveis com os checkpoints selecionados")

    manifest = pd.read_csv(manifest_path)
    source = pd.read_csv(table_path).set_index("sample_id")
    names = TARGETS[task]
    partitions = {}
    for split in ("train", "test"):
        ids = manifest.loc[manifest["split"].eq(split) & manifest["usable"], "sample_id"]
        if ids.empty or ids.duplicated().any():
            raise ValueError(f"Manifesto inválido para {split}")
        rows = source.loc[ids]
        if len(rows) != len(ids) or not rows["split"].eq(split).all():
            raise ValueError(f"IDs supervisionados incompatíveis com {split}")
        partitions[split] = rows

    evaluation = partitions["test"]
    training_targets = partitions["train"].loc[:, list(names)].to_numpy(dtype=float)
    if task == "regression":
        baseline = np.full((len(evaluation), 1), training_targets.mean())
    else:
        majority = training_targets.sum(axis=0).argmax()
        baseline = np.zeros((len(evaluation), len(names)))
        baseline[:, majority] = 1.0

    columns = [f"{name}_zscore" for name in selection[0]["data"]["input_columns"]]
    return (evaluation.index.to_numpy(), evaluation[columns].to_numpy(dtype=float),
            evaluation.loc[:, list(names)].to_numpy(dtype=float), baseline)
