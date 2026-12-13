"""Inspecione os quatro atributos do exemplo sem saídas desejadas."""

from pathlib import Path

import pandas as pd

from src.preprocessing.datasets import (
    DATASETS, correlation_matrix, descriptive_statistics, duplicate_groups, load_dataset,
)
from src.preprocessing.supervised import fit_scaling
from src.visualization.datasets import plot_correlation, plot_distributions


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    name = "nao_supervisionado.txt"
    inputs = load_dataset(root / "data" / "raw" / name, DATASETS[name]).inputs
    output = root / "results" / "examples" / "unsupervised"
    output.mkdir(parents=True, exist_ok=True)

    descriptive_statistics(inputs).to_csv(output / "statistics.csv")
    correlation = correlation_matrix(inputs)
    correlation.to_csv(output / "correlation.csv")
    plot_correlation(correlation, output / "correlation.png")
    groups = duplicate_groups(inputs)
    duplicates = [(group, sample) for group, positions in enumerate(groups, start=1)
                  for sample in positions]
    pd.DataFrame(duplicates, columns=["group", "sample"]).to_csv(
        output / "duplicates.csv", index=False
    )
    plot_distributions(inputs, output / "distributions.png")
    values = inputs.to_numpy()
    for method in ("minmax", "zscore"):
        scaled = pd.DataFrame(fit_scaling(values, method).transform(values), columns=inputs.columns)
        scaled.index = scaled.index + 1
        scaled.to_csv(output / f"{method}.csv", index_label="sample")
        plot_distributions(scaled, output / f"{method}-distributions.png")

    print(f"{name} | {len(inputs)} amostras | duplicatas: {groups} | {output.relative_to(root)}")


if __name__ == "__main__":
    main()
