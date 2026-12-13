"""Gere relatórios reproduzíveis dos datasets didáticos."""

from pathlib import Path

import pandas as pd

from src.preprocessing.datasets import (
    DATASETS,
    correlation_matrix,
    descriptive_statistics,
    duplicate_groups,
    load_dataset,
)
from src.visualization.datasets import plot_correlation, plot_distributions


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    raw = root / "data" / "raw"
    output = root / "results" / "data-inspection"

    datasets = {
        filename: load_dataset(raw / filename, spec)
        for filename, spec in DATASETS.items()
    }
    for filename, dataset in datasets.items():
        destination = output / Path(filename).stem
        destination.mkdir(parents=True, exist_ok=True)

        frame = dataset.inputs
        if dataset.targets is not None:
            frame = pd.concat([frame, dataset.targets], axis=1)
        groups = duplicate_groups(frame)
        correlations = correlation_matrix(frame)
        descriptive_statistics(frame).to_csv(destination / "statistics.csv")
        correlations.to_csv(destination / "correlation.csv")
        duplicates = [
            {"grupo": group_number, "amostra": sample}
            for group_number, group in enumerate(groups, start=1)
            for sample in group
        ]
        pd.DataFrame(duplicates, columns=["grupo", "amostra"]).to_csv(
            destination / "duplicates.csv", index=False
        )
        plot_distributions(dataset.inputs, destination / "distributions.png")
        plot_correlation(correlations, destination / "correlation.png")

        target_count = 0 if dataset.targets is None else dataset.targets.shape[1]
        print(
            f"{filename}: {len(frame)} amostras, {dataset.inputs.shape[1]} entradas, "
            f"{target_count} alvos. Grupos duplicados: {groups or 'nenhum'}."
        )
    print(f"Relatórios em {output.relative_to(root)}")


if __name__ == "__main__":
    main()
