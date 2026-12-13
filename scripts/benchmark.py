"""Execute e consolide o benchmark das duas tarefas do PID."""

import argparse
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import sha256
import json
from pathlib import Path

import matplotlib.pyplot as plt

from src.evaluation.benchmark import run_one, run_specs, summarize
from src.rna.pid_training import TARGETS, load_training_data


def plot_comparison(summary, output: Path) -> None:
    figure, axis = plt.subplots(figsize=(9, 5), layout="constrained")
    try:
        if summary.empty:
            axis.text(0.5, 0.5, "Nenhuma configuração com três repetições concluídas",
                      transform=axis.transAxes, ha="center", va="center")
            axis.set_axis_off()
            figure.savefig(output, dpi=140)
            return
        best = summary.head(10).iloc[::-1]
        labels = [
            f"{row.hidden_size} neur. · {row.hidden_activation} · η={row.learning_rate:g} · μ={row.momentum:g}"
            for row in best.itertuples()
        ]
        axis.barh(labels, best["validation_mse_mean"], xerr=best["validation_mse_std"],
                  capsize=3, color="tab:blue")
        axis.set(xlabel="MSE médio de validação ± desvio-padrão")
        figure.savefig(output, dpi=140)
    finally:
        plt.close(figure)


def benchmark_task(root: Path, mode: str, task: str, *, retry_failed: bool,
                   filters: dict | None = None, data_mode: str = "full") -> int:
    data = load_training_data(root / "data" / "processed", task, data_mode=data_mode)
    specs = run_specs(mode, task, data)
    output = root / "results" / "pid-benchmark" / mode / task
    if data_mode == "quick":
        output = root / "results" / "pid-benchmark-smoke" / mode / task
    if filters is not None:
        specs = [spec for spec in specs if all(spec[key] in values for key, values in filters.items())]
        token = sha256(json.dumps(filters, sort_keys=True).encode()).hexdigest()[:12]
        output = root / "results" / "pid-benchmark-ui" / mode / task / token
    if not specs:
        raise SystemExit("Nenhuma configuração do modo escolhido corresponde aos filtros.")
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)

    with (output / ".lock").open("a") as lock:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Benchmark já em execução para {mode}/{task}") from None
        records = []
        completed = failures = 0
        seconds = 0.0
        for index, spec in enumerate(specs, start=1):
            record = run_one(spec, data, checkpoints, retry_failed=retry_failed)
            records.append(record)
            if record["status"] == "completed":
                completed += 1
                seconds += record["training_seconds"]
            else:
                failures += 1
            eta = f"{(len(specs) - index) * seconds / completed:.1f} s" if completed else "indisponível"
            print(
                f"{mode}/{task} | {completed}/{len(specs)} concluídos, {failures} falhas "
                f"| {spec['id']} {record['status']} | tempo restante estimado {eta}",
                flush=True,
            )

        table, summary = summarize(records)
        table.to_csv(output / "runs.csv", index=False)
        summary.to_csv(output / "ranking.csv", index=False)
        plot_comparison(summary, output / "comparison.png")
        if not summary.empty:
            best = summary.iloc[0]
            print(f"{mode}/{task} | menor MSE médio de validação {best.validation_mse_mean:.8g}")
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("quick", "full"), required=True)
    parser.add_argument("--task", choices=(*TARGETS, "all"), default="all")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--filters", type=json.loads, help="grade filtrada em pasta independente")
    parser.add_argument("--data-mode", choices=("full", "quick"), default="full")
    args = parser.parse_args()
    if args.data_mode == "quick" and (args.mode != "quick" or args.filters is not None):
        parser.error("A base Quick está disponível para a grade Quick de integração.")
    root = Path(__file__).resolve().parents[1]
    tasks = TARGETS if args.task == "all" else (args.task,)
    failures = sum(benchmark_task(root, args.mode, task, retry_failed=args.retry_failed,
                                  filters=args.filters, data_mode=args.data_mode)
                   for task in tasks)
    if failures:
        print(f"Benchmark concluído com {failures} falhas registradas nos checkpoints.")


if __name__ == "__main__":
    main()
