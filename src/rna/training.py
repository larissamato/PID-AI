"""Treinamento estocástico com momento e seleção pela validação."""

from dataclasses import dataclass
from collections.abc import Callable
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.rna.backpropagation import (
    ParameterArrays, _backward, mean_squared_error, parameters,
)
from src.rna.feedforward import FeedforwardNetwork


@dataclass(frozen=True)
class TrainingConfig:
    learning_rate: float = 0.05
    momentum: float = 0.9
    max_epochs: int = 200
    tolerance: float = 1e-6
    patience: int | None = 20
    seed: int = 42

    def __post_init__(self) -> None:
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("A taxa de aprendizagem deve ser finita e positiva")
        if not 0 <= self.momentum < 1:
            raise ValueError("O momento deve pertencer a [0, 1)")
        if not np.isfinite(self.tolerance) or self.tolerance < 0:
            raise ValueError("A tolerância deve ser finita e não negativa")
        if not isinstance(self.max_epochs, (int, np.integer)) or self.max_epochs < 1:
            raise ValueError("max_epochs deve ser um inteiro positivo")
        if self.patience is not None and (
            not isinstance(self.patience, (int, np.integer)) or self.patience < 1
        ):
            raise ValueError("patience deve ser None ou um inteiro positivo")
        if not isinstance(self.seed, (int, np.integer)) or self.seed < 0:
            raise ValueError("A semente deve ser um inteiro não negativo")


@dataclass(frozen=True)
class EpochMetrics:
    epoch: int
    train_mse: float
    validation_mse: float | None


@dataclass(frozen=True)
class TrainingHistory:
    epochs: tuple[EpochMetrics, ...]
    best_epoch: int | None
    stop_reason: Literal["tolerance", "early_stopping", "max_epochs"]


def momentum_update(
    parameter: NDArray[np.float64],
    gradient: NDArray[np.float64],
    previous_delta: NDArray[np.float64],
    *, learning_rate: float,
    momentum: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Aplique a mesma atualização a pesos ou biases e retorne o novo incremento."""
    delta = -learning_rate * gradient + momentum * previous_delta
    return parameter + delta, delta


def sgd_step(
    network: FeedforwardNetwork, gradients: ParameterArrays,
    deltas: ParameterArrays, *, learning_rate: float, momentum: float,
) -> ParameterArrays:
    """Atualize todos os parâmetros simultaneamente, carregando o momento anterior."""
    current = parameters(network)
    if any(p.shape != g.shape or p.shape != d.shape for p, g, d in zip(current, gradients, deltas)):
        raise ValueError("Gradientes e incrementos devem ter as dimensões dos parâmetros")
    updated, increments = zip(*(
        momentum_update(p, g, d, learning_rate=learning_rate, momentum=momentum)
        for p, g, d in zip(current, gradients, deltas)
    ))
    network.set_parameters(*updated)
    return ParameterArrays(*increments)


def _training_arrays(
    network: FeedforwardNetwork, inputs: ArrayLike, targets: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    x = np.asarray(inputs, dtype=float)
    y = np.asarray(targets, dtype=float)
    if x.ndim != 2 or x.shape[1] != network.input_size or not len(x):
        raise ValueError("As entradas devem ser uma matriz não vazia com uma linha por amostra")
    if y.shape != (len(x), network.output_size):
        raise ValueError("Os alvos devem ter forma (amostras, número de saídas)")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Entradas e alvos devem ser finitos")
    return x, y


def train(
    network: FeedforwardNetwork,
    inputs: ArrayLike,
    targets: ArrayLike,
    *,
    config: TrainingConfig = TrainingConfig(),
    validation: tuple[ArrayLike, ArrayLike] | None = None,
    on_epoch: Callable[[EpochMetrics], None] | None = None,
) -> TrainingHistory:
    """Treine com um passo por amostra e restaure a melhor época de validação."""
    x, y = _training_arrays(network, inputs, targets)
    val = _training_arrays(network, *validation) if validation is not None else None
    rng = np.random.default_rng(config.seed)
    deltas = ParameterArrays(*(np.zeros_like(value) for value in parameters(network)))
    train_error = mean_squared_error(network.predict(x), y)
    val_error = mean_squared_error(network.predict(val[0]), val[1]) if val is not None else None
    history = [EpochMetrics(0, train_error, val_error)]
    if on_epoch is not None:
        on_epoch(history[-1])
    if train_error <= config.tolerance:
        return TrainingHistory(tuple(history), 0 if val is not None else None, "tolerance")

    best_epoch = None
    best_error = val_error
    best_parameters = None
    if val is not None:
        best_epoch = 0
        best_parameters = ParameterArrays(*(value.copy() for value in parameters(network)))

    stop_reason = "max_epochs"
    for epoch in range(1, config.max_epochs + 1):
        for sample in rng.permutation(len(x)):
            cache = network._forward(x[sample])
            prediction_gradient = 2 * (cache.output - y[sample]) / network.output_size
            gradients = _backward(network, cache, prediction_gradient)
            deltas = sgd_step(
                network, gradients, deltas,
                learning_rate=config.learning_rate, momentum=config.momentum,
            )
        train_error = mean_squared_error(network.predict(x), y)
        if val is not None:
            val_error = mean_squared_error(network.predict(val[0]), val[1])
            if val_error < best_error:
                best_error = val_error
                best_epoch = epoch
                best_parameters = ParameterArrays(*(value.copy() for value in parameters(network)))
        history.append(EpochMetrics(epoch, train_error, val_error))
        if on_epoch is not None:
            on_epoch(history[-1])

        if train_error <= config.tolerance:
            stop_reason = "tolerance"
            break
        if best_epoch is not None and config.patience is not None and epoch - best_epoch >= config.patience:
            stop_reason = "early_stopping"
            break

    if best_parameters is not None:
        network.set_parameters(*best_parameters)
    return TrainingHistory(tuple(history), best_epoch, stop_reason)
