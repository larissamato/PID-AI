"""Avalie no teste reservado os modelos selecionados pelo benchmark Full."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.final import select_full_models, select_models, test_partition
from src.evaluation.metrics import classification_metrics, per_class_metrics, regression_metrics
from src.rna.feedforward import FeedforwardNetwork
from src.rna.pid_training import TARGETS
from src.visualization.evaluation import plot_history, plot_test_confusion, plot_test_regression


def render_plots(output: Path, task: str) -> None:
    if task == "regression":
        plot_test_regression(pd.read_csv(output / "predictions.csv"), output)
    else:
        for file in sorted(output.glob("confusion-*.csv")):
            plot_test_confusion(pd.read_csv(file, index_col=0), output / file.stem)
    for file in sorted(output.glob("history-seed-*.csv")):
        history = pd.read_csv(file)
        best = history.loc[history["validation_mse"].idxmin(), "epoch"]
        plot_history(history, int(best), output / file.stem.replace("history-", "convergence-"))


def evaluate_task(root: Path, task: str, selection: list[dict], *, data_mode: str = "full") -> None:
    smoke = data_mode == "quick"
    benchmark = "pid-benchmark-smoke" if smoke else "pid-benchmark"
    checkpoint_dir = root / "results" / benchmark / data_mode / task / "checkpoints"
    archives = [checkpoint_dir / f"{run['id']}.npz" for run in selection]
    models = [FeedforwardNetwork.load(path) for path in archives]
    for model, run in zip(models, selection):
        architecture = (model.input_size, model.hidden_size, model.output_size,
                        model.hidden_activation, model.output_activation, model.seed)
        expected = tuple(run[key] for key in (
            "input_size", "hidden_size", "output_size", "hidden_activation", "output_activation", "seed"
        ))
        if architecture != expected:
            raise ValueError(f"Rede incompatível com checkpoint {run['id']}")

    processed = root / "data" / "processed"
    if smoke:
        processed /= "quick"
    ids, inputs, actual, baseline = test_partition(processed, task, selection)
    outputs = {f"seed-{run['seed']}": model.predict(inputs) for run, model in zip(selection, models)}
    outputs["baseline"] = baseline
    output = root / "results" / ("pid-evaluation-smoke" if smoke else "pid-evaluation") / task
    output.mkdir(parents=True, exist_ok=True)
    model_metadata = []
    for run, archive in zip(selection, archives):
        history = checkpoint_dir / f"{run['id']}.history.csv"
        if history.is_file():
            pd.read_csv(history).to_csv(output / f"history-seed-{run['seed']}.csv", index=False)
        model_metadata.append({
            "id": run["id"], "seed": run["seed"], "validation_mse": run["validation_mse"],
            "model_sha256": sha256(archive.read_bytes()).hexdigest(),
        })
    metrics_rows, pred_rows, class_rows = [], [], []
    for name, prediction in outputs.items():
        rows = pd.DataFrame({"sample_id": ids, "model": name})
        if task == "regression":
            metrics = regression_metrics(actual, prediction)
            rows["actual"], rows["predicted"] = actual[:, 0], prediction[:, 0]
            rows["residual"] = rows["actual"] - rows["predicted"]
        else:
            metrics, confusion = classification_metrics(actual, prediction)
            classes = ("adequado", "inadequado")
            pd.DataFrame(confusion, index=classes, columns=classes).to_csv(
                output / f"confusion-{name}.csv", index_label="actual"
            )
            per_class = pd.DataFrame(per_class_metrics(confusion))
            for metric in ("precision", "recall", "f1"):
                metrics[f"macro_{metric}"] = per_class[metric].mean()
            per_class.insert(0, "class", classes)
            per_class.insert(0, "model", name)
            class_rows.append(per_class)
            for i, label in enumerate(classes):
                rows[f"actual_{label}"], rows[f"predicted_{label}"] = actual[:, i], prediction[:, i]
            rows["actual_class"] = np.asarray(classes)[actual.argmax(axis=1)]
            rows["predicted_class"] = np.asarray(classes)[prediction.argmax(axis=1)]
        pred_rows.append(rows)
        metrics_rows.append({"model": name, **metrics})

    statistics = pd.DataFrame(metrics_rows)
    statistics.to_csv(output / "metrics.csv", index=False)
    statistics.loc[statistics["model"].ne("baseline")].drop(columns="model").agg(
        ["mean", "std"]
    ).to_csv(output / "repetition-summary.csv", index_label="statistic")
    pd.concat(pred_rows, ignore_index=True).to_csv(output / "predictions.csv", index=False)
    if class_rows:
        pd.concat(class_rows, ignore_index=True).to_csv(output / "per-class.csv", index=False)
    selection_data = {"task": task, "data_mode": data_mode, "test_count": len(ids), "models": model_metadata,
                      "data": selection[0]["data"]}
    (output / "selection.json").write_text(json.dumps(selection_data, indent=2) + "\n")
    title = "Avaliação de integração Quick" if smoke else "Avaliação final"
    lines = [f"# {title} de {task}", "",
             f"{len(ids)} exemplares no teste reservado. A seleção foi congelada pelo MSE médio de validação.",
             "O baseline usa os alvos do treino para estimar a média ou a classe majoritária.", "",
             "| " + " | ".join(statistics.columns) + " |",
             "| " + " | ".join(["---"] * len(statistics.columns)) + " |"]
    for row in statistics.itertuples(index=False, name=None):
        fields = [row[0], *("—" if pd.isna(value) else f"{value:.6g}" for value in row[1:])]
        lines.append("| " + " | ".join(fields) + " |")
    if class_rows:
        lines.extend(["", "As métricas por classe estão em [per-class.csv](per-class.csv)."])
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    render_plots(output, task)
    print(f"Avaliação de {task} em {output.relative_to(root)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plots-only", action="store_true")
    parser.add_argument("--data-mode", choices=("full", "quick"), default="full")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    smoke = args.data_mode == "quick"
    if args.plots_only:
        for task in TARGETS:
            output = root / "results" / ("pid-evaluation-smoke" if smoke else "pid-evaluation") / task
            if (output / "selection.json").is_file():
                render_plots(output, task)
        return

    try:
        benchmark = root / "results" / ("pid-benchmark-smoke" if smoke else "pid-benchmark") / args.data_mode
        selected = {task: (select_models(benchmark / task, task, mode="quick") if smoke
                           else select_full_models(benchmark / task, task)) for task in TARGETS}
        for task, selection in selected.items():
            evaluate_task(root, task, selection, data_mode=args.data_mode)
    except (ValueError, FileNotFoundError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
