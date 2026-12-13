"""Figuras exportáveis para a comparação e a avaliação do PID."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def save_figure(figure, output: Path) -> None:
    try:
        figure.savefig(output.with_suffix(".png"), dpi=300)
        figure.savefig(output.with_suffix(".pdf"))
    finally:
        plt.close(figure)


def plot_history(history: pd.DataFrame, best_epoch: int, output: Path) -> None:
    figure, axis = plt.subplots(figsize=(7, 4), layout="constrained")
    axis.plot(history["epoch"], history["train_mse"], label="Treino")
    axis.plot(history["epoch"], history["validation_mse"], label="Validação")
    axis.axvline(best_epoch, linestyle=":", color="0.25", label="Época selecionada")
    axis.set(xlabel="Época", ylabel="MSE")
    axis.legend()
    save_figure(figure, output)


def plot_test_regression(predictions: pd.DataFrame, output: Path) -> None:
    figure, axis = plt.subplots(figsize=(6, 5), layout="constrained")
    bounds = predictions[["actual", "predicted"]].to_numpy()
    axis.axline((bounds.min(), bounds.min()), slope=1, linestyle="--", color="0.5")
    for model, values in predictions.groupby("model", sort=False):
        axis.scatter(values["actual"], values["predicted"], label=model, alpha=0.45, s=14)
    axis.set(xlabel="Escore real", ylabel="Escore previsto")
    axis.legend()
    save_figure(figure, output / "actual-vs-predicted")

    figure, axis = plt.subplots(figsize=(7, 4), layout="constrained")
    errors = predictions["residual"].to_numpy()
    bins = np.histogram_bin_edges(errors, bins=20)
    for model, values in predictions.groupby("model", sort=False):
        axis.hist(values["residual"], bins=bins, histtype="step", label=model)
    axis.set(xlabel="Resíduo (real − previsto)", ylabel="Frequência")
    axis.legend()
    save_figure(figure, output / "residuals")


def plot_test_confusion(matrix: pd.DataFrame, output: Path) -> None:
    figure, axis = plt.subplots(figsize=(5, 4), layout="constrained")
    values = matrix.to_numpy()
    image = axis.imshow(values, cmap="Blues", vmin=0)
    figure.colorbar(image, ax=axis)
    for (row, column), value in np.ndenumerate(values):
        axis.text(column, row, str(value), ha="center", va="center",
                  color="white" if value > values.max() / 2 else "black")
    axis.set(xlabel="Classe prevista", ylabel="Classe real",
             xticks=range(len(matrix.columns)), xticklabels=matrix.columns,
             yticks=range(len(matrix.index)), yticklabels=matrix.index)
    save_figure(figure, output)


def plot_factor(table: pd.DataFrame, factor: str, label: str, metric: str,
                ylabel: str, output: Path) -> None:
    figure, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ticks = []
    for position, (level, runs) in enumerate(table.groupby(factor, sort=True), start=1):
        valid = runs[metric].dropna()
        if metric != "training_seconds":
            valid = runs.loc[runs["status"].eq("completed"), metric].dropna()
        if not valid.empty:
            axis.boxplot(valid.to_numpy(), positions=[position], widths=0.45,
                         showfliers=False)
            axis.scatter(np.linspace(position - 0.11, position + 0.11, len(valid)), valid,
                         s=11, alpha=0.55, color="tab:blue")
        failures = runs["status"].eq("failed").sum()
        ticks.append(f"{level}\nfalhas: {failures}")
    axis.set(xlabel=label, ylabel=ylabel, xticks=range(1, len(ticks) + 1), xticklabels=ticks)
    if len(ticks) > 15:
        axis.set(xticks=np.arange(1, len(ticks) + 1, 10))
    save_figure(figure, output)
