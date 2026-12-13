"""Execute um dos experimentos supervisionados com os dados do professor."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.examples import cross_validate
from src.evaluation.metrics import classification_metrics, regression_metrics
from src.preprocessing.datasets import DATASETS, load_dataset
from src.rna.training import TrainingConfig
from src.visualization.examples import plot_confusion, plot_regression


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("supervised-1", "supervised-2"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    classification = args.experiment == "supervised-1"

    root = Path(__file__).resolve().parents[1]
    filename = "supervisionado_1.txt" if classification else "supervisionado_2.txt"
    dataset = load_dataset(root / "data" / "raw" / filename, DATASETS[filename])
    output = root / "results" / "examples" / args.experiment
    output.mkdir(parents=True, exist_ok=True)

    inputs, targets = dataset.inputs.to_numpy(), dataset.targets.to_numpy()
    config = TrainingConfig(
        learning_rate=0.03, momentum=0.6, max_epochs=100, tolerance=0,
        patience=None, seed=args.seed,
    )
    hidden_size = 4
    predicted, folds = cross_validate(inputs, targets, classification=classification,
                                      config=config, hidden_size=hidden_size)

    rows = pd.DataFrame({"sample": np.arange(1, len(inputs) + 1)})
    history = []
    manifest = []
    for number, fold in enumerate(folds, start=1):
        rows.loc[fold.test_indices, "fold"] = number
        manifest.append({
            "fold": number, "network_seed": args.seed + number,
            "train_samples": (fold.train_indices + 1).tolist(),
            "held_out_samples": (fold.test_indices + 1).tolist(),
        })
        history.extend({"fold": number, **asdict(epoch)} for epoch in fold.history.epochs)
    rows["fold"] = rows["fold"].astype(int)
    labels = dataset.targets.columns.to_list()
    for index, label in enumerate(labels):
        rows[f"desired_{label}"] = targets[:, index]
        rows[f"predicted_{label}"] = predicted[:, index]

    if classification:
        metrics, confusion = classification_metrics(targets, predicted)
        rows["desired_class"] = np.asarray(labels)[targets.argmax(axis=1)]
        rows["predicted_class"] = np.asarray(labels)[predicted.argmax(axis=1)]
        pd.DataFrame(confusion, index=labels, columns=labels).to_csv(
            output / "confusion.csv", index_label="desired"
        )
        plot_confusion(confusion, labels, output / "confusion.png")
    else:
        metrics = regression_metrics(targets, predicted)
        plot_regression(targets[:, 0], predicted[:, 0], pd.DataFrame(history), output)

    rows.to_csv(output / "predictions.csv", index=False)
    pd.DataFrame(history)[["fold", "epoch", "train_mse"]].to_csv(output / "history.csv", index=False)
    report = {
        "dataset": filename, "samples": len(inputs), "metrics": metrics,
        "input_scaling": "zscore_per_fold_training_only",
        "training": asdict(config), "hidden_size": hidden_size,
        "hidden_activation": "tanh", "output_activation": "softmax" if classification else "linear",
        "numpy_version": np.__version__, "folds": manifest,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{filename} | {metrics} | {output.relative_to(root)}")


if __name__ == "__main__":
    main()
