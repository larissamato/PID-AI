"""Validação cruzada dos exemplos supervisionados originais."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.preprocessing.supervised import fit_scaling
from src.rna.feedforward import FeedforwardNetwork
from src.rna.training import TrainingConfig, TrainingHistory, train


@dataclass(frozen=True)
class FoldResult:
    train_indices: NDArray[np.intp]
    test_indices: NDArray[np.intp]
    history: TrainingHistory


def held_out_folds(
    targets: NDArray[np.float64], *, classification: bool, seed: int
) -> list[NDArray[np.intp]]:
    """Use três dobras estratificadas para classes ou cinco aleatórias para regressão."""
    rng = np.random.default_rng(seed)
    indices = np.arange(len(targets))
    if not classification:
        return list(np.array_split(rng.permutation(indices), 5))

    classes = targets.argmax(axis=1)
    by_class = [
        np.array_split(rng.permutation(indices[classes == label]), 3)
        for label in range(targets.shape[1])
    ]
    return [np.sort(np.concatenate(group)) for group in zip(*by_class)]


def cross_validate(
    inputs: NDArray[np.float64], targets: NDArray[np.float64], *,
    classification: bool, config: TrainingConfig, hidden_size: int = 4,
) -> tuple[NDArray[np.float64], list[FoldResult]]:
    """Treine do zero por dobra e preveja uma vez cada amostra excluída do treino."""
    predictions = np.empty_like(targets, dtype=float)
    folds = []
    for number, test_indices in enumerate(
        held_out_folds(targets, classification=classification, seed=config.seed), start=1
    ):
        train_indices = np.setdiff1d(np.arange(len(inputs)), test_indices)
        scaler = fit_scaling(inputs[train_indices], "zscore")
        model = FeedforwardNetwork(
            inputs.shape[1], hidden_size, targets.shape[1],
            output_activation="softmax" if classification else "linear",
            seed=config.seed + number,
        )
        history = train(model, scaler.transform(inputs[train_indices]), targets[train_indices], config=config)
        predictions[test_indices] = model.predict(scaler.transform(inputs[test_indices]))
        folds.append(FoldResult(train_indices, test_indices, history))

    return predictions, folds
