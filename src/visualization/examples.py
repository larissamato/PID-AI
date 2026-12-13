"""Figuras dos experimentos supervisionados didáticos."""

from pathlib import Path

import matplotlib.pyplot as plt
from numpy.typing import NDArray
import pandas as pd
import seaborn as sns


def plot_confusion(matrix: NDArray, labels: list[str], output: Path) -> None:
    figure, axis = plt.subplots(figsize=(5, 4), layout="constrained")
    try:
        sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=labels, yticklabels=labels, ax=axis)
        axis.set(xlabel="Classe prevista", ylabel="Classe desejada")
        figure.savefig(output, dpi=140)
    finally:
        plt.close(figure)


def plot_regression(desired: NDArray, predicted: NDArray, history: pd.DataFrame, output: Path) -> None:
    figure, axis = plt.subplots(figsize=(5, 4), layout="constrained")
    try:
        low = min(desired.min(), predicted.min())
        high = max(desired.max(), predicted.max())
        axis.plot([low, high], [low, high], "--", color="0.5")
        axis.scatter(desired, predicted)
        axis.set(xlabel="Valor desejado", ylabel="Previsão fora da amostra")
        figure.savefig(output / "desired-vs-predicted.png", dpi=140)
    finally:
        plt.close(figure)

    figure, axis = plt.subplots(figsize=(6, 4), layout="constrained")
    try:
        for fold, trace in history.groupby("fold"):
            axis.plot(trace["epoch"], trace["train_mse"], label=f"Dobra {fold}")
        axis.set(xlabel="Época", ylabel="MSE de treino")
        axis.legend()
        figure.savefig(output / "training-error.png", dpi=140)
    finally:
        plt.close(figure)
