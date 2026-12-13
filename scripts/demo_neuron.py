"""Demonstre a propagação direta de um neurônio nas entradas de dados_00.txt."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.preprocessing.datasets import DATASETS, load_dataset
from src.rna.neuron import (
    forward, linear, linear_derivative, sigmoid, sigmoid_derivative,
    tanh, tanh_derivative,
)


WEIGHTS = (0.5, -0.75, 0.25)
BIAS = -0.2
ACTIVATIONS = (
    ("Sigmoide logística", sigmoid, sigmoid_derivative),
    ("Tangente hiperbólica", tanh, tanh_derivative),
    ("Linear", linear, linear_derivative),
)


def plot_activations(output: Path) -> None:
    potentials = np.linspace(-6, 6, 601)
    for index, filename, ylabel in (
        (1, "activations.png", "Ativação"),
        (2, "activation-derivatives.png", "Derivada"),
    ):
        figure, axes = plt.subplots(1, 3, figsize=(10, 3.2), layout="constrained")
        try:
            for axis, activation in zip(axes, ACTIVATIONS):
                axis.plot(potentials, activation[index](potentials))
                axis.set(title=activation[0], xlabel="Potencial z", ylabel=ylabel)
                axis.grid(alpha=0.25)
            figure.savefig(output / filename, dpi=140)
        finally:
            plt.close(figure)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    filename = "dados_00.txt"
    dataset = load_dataset(root / "data" / "raw" / filename, DATASETS[filename])
    inputs = dataset.inputs.to_numpy()
    response = forward(inputs, WEIGHTS, BIAS, sigmoid)
    table = dataset.inputs.assign(
        weighted_sum=response.weighted_sum,
        potential=response.potential,
        sigmoid=response.output,
        tanh=tanh(response.potential),
        linear=linear(response.potential),
    )
    table.insert(0, "sample", np.arange(1, len(table) + 1))

    processed = root / "data" / "processed" / "neuron"
    processed.mkdir(parents=True, exist_ok=True)
    table.to_csv(processed / "forward.csv", index=False)
    output = root / "results" / "neuron"
    output.mkdir(parents=True, exist_ok=True)
    plot_activations(output)
    figure, axis = plt.subplots(figsize=(7, 4), layout="constrained")
    try:
        axis.plot(table["sample"], table["sigmoid"], "o-", label="Sigmoide")
        axis.plot(table["sample"], table["tanh"], "s-", label="Tangente hiperbólica")
        axis.set(xlabel="Amostra", ylabel="Saída", xticks=table["sample"])
        axis.legend()
        figure.savefig(output / "sample-comparison.png", dpi=140)
    finally:
        plt.close(figure)
    print(f"Pesos {WEIGHTS} e bias {BIAS}")
    print(table.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"CSV em {processed.relative_to(root)} e gráficos em {output.relative_to(root)}")


if __name__ == "__main__":
    main()
