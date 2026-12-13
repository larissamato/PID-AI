"""Gráficos exploratórios para as tabelas numéricas."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def has_variation(series: pd.Series) -> bool:
    """Distinga variação numérica de diferenças na escala do arredondamento."""
    return not series.dropna().empty and not np.isclose(
        series.min(), series.max(), rtol=1e-12, atol=1e-14
    )


def plot_distributions(frame: pd.DataFrame, output: Path) -> None:
    """Salve histogramas individuais dos atributos em um único PNG."""
    columns = min(3, len(frame.columns))
    rows = (len(frame.columns) + columns - 1) // columns
    figure, axes = plt.subplots(
        rows, columns, figsize=(4 * columns, 3 * rows), squeeze=False,
        layout="constrained",
    )
    try:
        for attribute, axis in zip(frame.columns, axes.flat):
            bins = "auto" if has_variation(frame[attribute]) else 1
            sns.histplot(data=frame, x=attribute, bins=bins, ax=axis)
            axis.set_ylabel("Amostras")
        for axis in list(axes.flat)[len(frame.columns):]:
            axis.set_visible(False)
        figure.savefig(output, dpi=140)
    finally:
        plt.close(figure)


def plot_correlation(matrix: pd.DataFrame, output: Path) -> None:
    """Salve um mapa de correlação com escala comum de -1 a 1."""
    size = len(matrix.columns)
    figure, axis = plt.subplots(
        figsize=(max(7, 0.75 * size), max(5, 0.65 * size)), layout="constrained"
    )
    try:
        sns.heatmap(
            matrix, annot=True, fmt=".2f", vmin=-1, vmax=1, center=0,
            cmap="vlag", ax=axis,
        )
        axis.set_title("Correlação de Pearson")
        figure.savefig(output, dpi=140)
    finally:
        plt.close(figure)


def plot_supervised_targets(
    table: pd.DataFrame, output: Path, *, splits: tuple[str, ...], classes: tuple[str, ...]
) -> None:
    """Salve histogramas do escore e contagens de classes por partição."""
    output.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(7, 4), layout="constrained")
    try:
        bins = np.linspace(0, 1, 21)
        for name in splits:
            scores = table.loc[table["split"].eq(name), "quality_score"]
            axis.hist(scores, bins=bins, label=name, histtype="step", linewidth=1.7)
        axis.set(xlabel="Escore de qualidade", ylabel="Exemplares", xlim=(0, 1))
        axis.legend()
        figure.savefig(output / "score-distribution.png", dpi=140)
    finally:
        plt.close(figure)

    columns = [f"class_{name}" for name in classes]
    counts = table.groupby("split")[columns].sum().reindex(splits, fill_value=0)
    counts.columns = classes
    figure, axis = plt.subplots(figsize=(7, 4), layout="constrained")
    try:
        counts.plot.bar(ax=axis, rot=0)
        axis.set(xlabel="Partição", ylabel="Exemplares")
        axis.legend(title="Desempenho")
        figure.savefig(output / "class-balance.png", dpi=140)
    finally:
        plt.close(figure)
