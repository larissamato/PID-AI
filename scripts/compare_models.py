"""Compare todas as execuções consolidadas do benchmark por validação."""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.evaluation.final import HYPERPARAMETERS
from src.rna.pid_training import TARGETS
from src.visualization.evaluation import plot_factor, plot_history


def compare_task(root: Path, mode: str, task: str, *, data_mode: str = "full") -> None:
    suffix = "-smoke" if data_mode == "quick" else ""
    benchmark = root / "results" / f"pid-benchmark{suffix}" / mode / task
    runs = pd.read_csv(benchmark / "runs.csv", dtype={"id": str})
    output = root / "results" / f"pid-comparison{suffix}" / mode / task
    output.mkdir(parents=True, exist_ok=True)
    groups = runs.groupby(list(HYPERPARAMETERS), sort=True, dropna=False)
    runs.insert(0, "configuration", groups.ngroup() + 1)
    runs.to_csv(output / "runs.csv", index=False)
    completed = runs["status"].eq("completed")
    failed = runs["status"].eq("failed")
    configurations = runs.assign(
        completed=completed, failed=failed, validation_mse=runs["validation_mse"].where(completed)
    ).groupby(["configuration", *HYPERPARAMETERS], as_index=False).agg(
        attempts=("status", "size"), completed=("completed", "sum"), failed=("failed", "sum"),
        validation_mse_mean=("validation_mse", "mean"),
        validation_mse_std=("validation_mse", "std"),
    )
    configurations.to_csv(output / "configurations.csv", index=False)
    for factor, label in (
        ("hidden_size", "Neurônios intermediários"), ("hidden_activation", "Ativação"),
        ("learning_rate", "Taxa de aprendizagem"), ("momentum", "Momento"),
        ("configuration", "Configuração (ID em configurations.csv)"),
    ):
        plot_factor(runs, factor, label, "validation_mse", "MSE de validação", output / factor)
    plot_factor(runs, "hidden_size", "Neurônios intermediários", "training_seconds",
                "Tempo registrado (s)", output / "training-time")

    report = [
        f"# Comparação de {task} ({mode})", "",
        f"{len(runs)} execuções registradas, {completed.sum()} concluídas e {failed.sum()} falhas.",
        "Os gráficos usam exclusivamente o MSE de validação. Cada ponto representa uma repetição.",
        "Os efeitos marginais misturam os níveis dos demais fatores e são descritivos.", "",
        "A tabela inclui todas as configurações. Traços indicam estatísticas indisponíveis.", "",
        "| ID | Neurônios | Ativação | Taxa | Momento | Concluídas | Falhas | MSE médio | DP |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in configurations.itertuples():
        mean = f"{row.validation_mse_mean:.6g}" if pd.notna(row.validation_mse_mean) else "—"
        deviation = f"{row.validation_mse_std:.6g}" if pd.notna(row.validation_mse_std) else "—"
        report.append(f"| {row.configuration} | {row.hidden_size} | {row.hidden_activation} | "
                      f"{row.learning_rate:g} | {row.momentum:g} | {row.completed} | "
                      f"{row.failed} | {mean} | {deviation} |")
    (output / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Comparação de {task} em {output.relative_to(root)}")


def plot_initial_training(root: Path) -> None:
    output = root / "results" / "pid-comparison" / "initial-training"
    for task in TARGETS:
        folder = root / "results" / "pid-training" / task
        if (folder / "metadata.json").is_file() and (folder / "history.csv").is_file():
            output.mkdir(parents=True, exist_ok=True)
            metadata = json.loads((folder / "metadata.json").read_text())
            plot_history(pd.read_csv(folder / "history.csv"), metadata["best_epoch"], output / task)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    parser.add_argument("--data-mode", choices=("full", "quick"), default="full")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    for task in TARGETS:
        compare_task(root, args.mode, task, data_mode=args.data_mode)
    if args.data_mode == "full":
        plot_initial_training(root)


if __name__ == "__main__":
    main()
