"""Treine a RNA manual nos dados PID para regressão ou classificação."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.rna.pid_training import TARGETS, load_training_data, train_pid_model
from src.rna.training import TrainingConfig, TrainingHistory


def plot_convergence(history: TrainingHistory, output: Path) -> None:
    figure, axis = plt.subplots(figsize=(7, 4), layout="constrained")
    try:
        epochs = [values.epoch for values in history.epochs]
        axis.plot(epochs, [values.train_mse for values in history.epochs], label="Treino")
        axis.plot(epochs, [values.validation_mse for values in history.epochs], label="Validação")
        axis.axvline(history.best_epoch, linestyle="--", color="0.35", label="Melhor época")
        axis.set(xlabel="Época", ylabel="Erro quadrático médio")
        axis.legend()
        figure.savefig(output, dpi=140)
    finally:
        plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=(*TARGETS, "all"))
    parser.add_argument("--network-seed", type=int, default=42)
    parser.add_argument("--shuffle-seed", type=int, default=42)
    parser.add_argument("--max-epochs", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--data-mode", choices=("full", "quick"), default="full")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    processed = root / "data" / "processed"
    config = TrainingConfig(
        learning_rate=0.01, momentum=0.5, tolerance=1e-6,
        max_epochs=args.max_epochs, patience=args.patience, seed=args.shuffle_seed,
    )
    for task in TARGETS if args.task == "all" else (args.task,):
        data = load_training_data(processed, task, data_mode=args.data_mode)
        print(f"Treinando {task}...", flush=True)
        model, history, seconds = train_pid_model(data, task, config=config, network_seed=args.network_seed)
        output = root / "results" / ("pid-training-quick" if args.data_mode == "quick" else "pid-training") / task
        output.mkdir(parents=True, exist_ok=True)
        best = history.epochs[history.best_epoch]
        metadata = {
            "task": task,
            "topology": [model.input_size, model.hidden_size, model.output_size],
            "hidden_activation": model.hidden_activation,
            "output_activation": model.output_activation,
            "network_seed": model.seed,
            "training": asdict(config),
            "optimizer": "sgd_with_momentum",
            "loss": "mse",
            "initial_errors": asdict(history.epochs[0]),
            "best_errors": asdict(best),
            "best_epoch": history.best_epoch,
            "epochs_completed": history.epochs[-1].epoch,
            "stop_reason": history.stop_reason,
            "training_seconds": seconds,
            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "pandas": pd.__version__},
            "data": data.provenance,
        }

        with TemporaryDirectory(dir=output) as temporary:
            stage = Path(temporary)
            model.save(stage / "model.npz")
            pd.DataFrame([asdict(epoch) for epoch in history.epochs]).to_csv(
                stage / "history.csv", index=False
            )
            plot_convergence(history, stage / "convergence.png")
            (stage / "metadata.json").write_text(
                json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            for name in ("model.npz", "history.csv", "convergence.png", "metadata.json"):
                (stage / name).replace(output / name)
        print(f"{task} | época {best.epoch} | MSE de validação {best.validation_mse:.8g} "
              f"| {seconds:.2f} s | {output.relative_to(root)}", flush=True)


if __name__ == "__main__":
    main()
