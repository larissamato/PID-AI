"""Grade reproduzível e retomável de hiperparâmetros da RNA PID."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import pandas as pd

from src.evaluation.metrics import classification_metrics, regression_metrics
from src.rna.pid_training import OUTPUT_ACTIVATION, TARGETS, PIDTrainingData, Task, train_pid_model
from src.rna.training import TrainingConfig


SEEDS = (42, 73, 101)
BUDGETS = {"quick": (20, 10), "full": (1000, 40)}
PROTOCOL_VERSION = 1


@dataclass(frozen=True)
class Hyperparameters:
    hidden_size: int
    learning_rate: float
    momentum: float
    hidden_activation: str


def configurations(mode: str) -> list[Hyperparameters]:
    if mode == "quick":
        return [
            Hyperparameters(3, 0.001, 0.0, "sigmoid"),
            Hyperparameters(10, 0.01, 0.5, "sigmoid"),
            Hyperparameters(10, 0.01, 0.5, "tanh"),
            Hyperparameters(20, 0.05, 0.9, "tanh"),
        ]
    return [Hyperparameters(*values) for values in product(
        (3, 5, 10, 15, 20), (0.001, 0.01, 0.05), (0.0, 0.5, 0.9), ("sigmoid", "tanh")
    )]


def run_specs(mode: str, task: Task, data: PIDTrainingData) -> list[dict]:
    max_epochs, patience = BUDGETS[mode]
    specs = []
    for hyper, seed in product(configurations(mode), SEEDS):
        spec = {
            **asdict(hyper),
            "task": task, "mode": mode, "seed": seed,
            "shuffle_seed": seed, "max_epochs": max_epochs,
            "patience": patience, "tolerance": 1e-6, "protocol_version": PROTOCOL_VERSION,
            "input_size": 3, "output_size": len(TARGETS[task]),
            "output_activation": OUTPUT_ACTIVATION[task],
            "data": data.provenance,
        }
        identity = json.dumps(spec, sort_keys=True).encode()
        specs.append({"id": sha256(identity).hexdigest()[:24], **spec})
    return specs


def save_checkpoint(path: Path, record: dict) -> None:
    """Publique o registro inteiro em uma substituição atômica."""
    payload = json.dumps(record, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete_on_close=False) as file:
        file.write(payload)
        file.close()
        Path(file.name).replace(path)


def run_one(
    spec: dict, data: PIDTrainingData, directory: Path, *, retry_failed: bool = False
) -> dict:
    identifier = spec["id"]
    checkpoint = directory / f"{identifier}.json"
    archive = directory / f"{identifier}.npz"
    if checkpoint.is_file():
        previous = json.loads(checkpoint.read_text())
        if previous["status"] == "completed" and archive.is_file():
            return previous
        if previous["status"] == "failed" and "training_seconds" in previous and not retry_failed:
            return previous

    record = {**spec, "status": "running"}
    save_checkpoint(checkpoint, record)
    start = perf_counter()
    try:
        config = TrainingConfig(
            learning_rate=spec["learning_rate"], momentum=spec["momentum"],
            max_epochs=spec["max_epochs"], patience=spec["patience"],
            tolerance=spec["tolerance"], seed=spec["shuffle_seed"],
        )
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            model, history, seconds = train_pid_model(
                data, spec["task"], config=config, network_seed=spec["seed"],
                hidden_size=spec["hidden_size"], hidden_activation=spec["hidden_activation"],
            )
        predictions = model.predict(data.validation_inputs)
        best = history.epochs[history.best_epoch]
        if spec["task"] == "regression":
            metrics = regression_metrics(data.validation_targets, predictions)
        else:
            metrics, confusion = classification_metrics(data.validation_targets, predictions)
            metrics["confusion"] = confusion.tolist()
        model.save(archive)
        pd.DataFrame([asdict(epoch) for epoch in history.epochs]).to_csv(
            directory / f"{identifier}.history.csv", index=False
        )
        record.update(
            status="completed", train_mse=best.train_mse, validation_mse=best.validation_mse,
            best_epoch=best.epoch, epochs=history.epochs[-1].epoch,
            training_seconds=seconds, stop_reason=history.stop_reason, metrics=metrics,
        )
    except KeyboardInterrupt:
        save_checkpoint(checkpoint, {**record, "status": "interrupted"})
        raise
    except (FloatingPointError, ValueError) as error:
        record.update(
            status="failed", error=f"{type(error).__name__}: {error}",
            training_seconds=perf_counter() - start,
        )
    save_checkpoint(checkpoint, record)
    return record


def summarize(records: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Consolide execuções e agregue apenas configurações com as três repetições."""
    rows = []
    for record in records:
        row = {key: value for key, value in record.items() if key not in {"data", "metrics"}}
        row.update({f"validation_{key}": value for key, value in record.get("metrics", {}).items()
                    if key not in {"mse", "confusion"}})
        rows.append(row)
    table = pd.DataFrame(rows)
    for name in ("train_mse", "validation_mse", "best_epoch", "epochs", "training_seconds"):
        if name not in table:
            table[name] = np.nan
    completed = table.loc[table["status"].eq("completed")]
    if completed.empty:
        return table, pd.DataFrame()
    metrics = ["train_mse", "validation_mse", "best_epoch", "epochs", "training_seconds",
               *(name for name in completed if name in (
                   "validation_accuracy", "validation_rmse", "validation_mae", "validation_r", "validation_r2"
               ))]
    keys = list(Hyperparameters.__dataclass_fields__)
    grouped = completed.groupby(keys, as_index=False)
    summary = grouped[metrics].agg(["mean", "std"])
    summary.columns = ["_".join(filter(None, names)) for names in summary.columns]
    summary["repetitions"] = grouped.size()["size"].to_numpy()
    summary = summary.loc[summary["repetitions"].eq(len(SEEDS))]
    summary = summary.sort_values(["validation_mse_mean", *keys], ignore_index=True)
    summary.insert(0, "rank", np.arange(1, len(summary) + 1))
    return table, summary
