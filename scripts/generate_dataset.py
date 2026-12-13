"""Gere o dataset PID e os gráficos exploratórios do modo escolhido."""

import argparse
from pathlib import Path

from src.pid.dataset import GAIN_COLUMNS, METRIC_COLUMNS, SAMPLE_COUNTS, generate_dataset
from src.visualization.datasets import has_variation, plot_correlation, plot_distributions
from src.visualization.pid import plot_step_responses


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=SAMPLE_COUNTS, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    def progress(done: int, total: int) -> None:
        if done % 25 == 0 or done == total:
            print(f"Simulações: {done}/{total}", flush=True)

    summary = generate_dataset(
        root / "data" / "processed", mode=args.mode, seed=args.seed, on_sample=progress
    )
    plots = root / "results" / "pid-dataset" / args.mode
    plots.mkdir(parents=True, exist_ok=True)

    table = summary.table
    gains = table.loc[:, list(GAIN_COLUMNS)]
    plot_distributions(gains, plots / "gain-distributions.png")
    available = table.loc[:, list(METRIC_COLUMNS)].astype(float).dropna(axis=1, how="all")
    if not available.empty:
        plot_distributions(available, plots / "metric-distributions.png")
        varying = table.loc[:, list(GAIN_COLUMNS) + available.columns.tolist()].astype(float)
        varying = varying.loc[:, varying.apply(has_variation)]
        plot_correlation(varying.corr(), plots / "correlations.png")
    if summary.examples:
        plot_step_responses(summary.examples, plots / "step-examples.png", steady_state=1.0)

    failures = table["numerical_failure"].notna().sum()
    settled = table["settling_status"].eq("settled").sum()
    print(f"Modo {args.mode} | semente {args.seed} | {len(table)} exemplares")
    print(f"Acomodaram em 6 s: {settled} | falhas numéricas: {failures}")
    print(f"Gráficos em {plots.relative_to(root)}")


if __name__ == "__main__":
    main()
