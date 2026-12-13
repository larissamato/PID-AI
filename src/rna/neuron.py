"""Propagação direta de um neurônio artificial em NumPy."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


def xavier_weights(
    input_count: int, output_count: int, rng: np.random.Generator
) -> NDArray[np.float64]:
    """Gere uma matriz Xavier uniforme com uma linha por entrada."""
    if input_count < 1 or output_count < 1:
        raise ValueError("A camada precisa de pelo menos uma entrada e uma saída")
    limit = np.sqrt(6.0 / (input_count + output_count))
    return rng.uniform(-limit, limit, size=(input_count, output_count))


def initialize_weights(input_count: int, *, seed: int) -> NDArray[np.float64]:
    """Inicialize os pesos com Xavier uniforme para um neurônio de saída."""
    return xavier_weights(input_count, 1, np.random.default_rng(seed))[:, 0]


def weighted_sum(inputs: ArrayLike, weights: ArrayLike) -> np.float64 | NDArray[np.float64]:
    """Calcule x · w para um vetor ou para uma matriz com uma amostra por linha."""
    values = np.asarray(inputs, dtype=float)
    synapses = np.asarray(weights, dtype=float)
    if (
        values.ndim not in (1, 2) or synapses.ndim != 1 or not synapses.size
        or values.shape[-1] != synapses.size
    ):
        raise ValueError("As entradas devem ter uma coluna por peso sináptico")
    return values @ synapses


def sigmoid(potential: ArrayLike) -> NDArray[np.float64]:
    """Calcule a sigmoide com argumento exponencial sempre não positivo."""
    z = np.asarray(potential, dtype=float)
    with np.errstate(under="ignore"):
        q = np.exp(-np.abs(z))
    return np.where(z >= 0, 1 / (1 + q), q / (1 + q))


def sigmoid_derivative(potential: ArrayLike) -> np.float64 | NDArray[np.float64]:
    """Calcule a derivada diretamente a partir do potencial."""
    z = np.asarray(potential, dtype=float)
    with np.errstate(under="ignore"):
        q = np.exp(-np.abs(z))
        return q / (1 + q) ** 2


def tanh(potential: ArrayLike) -> np.float64 | NDArray[np.float64]:
    return np.tanh(np.asarray(potential, dtype=float))


def tanh_derivative(potential: ArrayLike) -> np.float64 | NDArray[np.float64]:
    """Evite a perda de precisão de 1 - tanh(z)² na saturação."""
    z = np.asarray(potential, dtype=float)
    with np.errstate(under="ignore"):
        q = np.exp(-np.abs(z))
        return (4 * q) * q / (1 + q**2) ** 2


def linear(potential: ArrayLike) -> NDArray[np.float64]:
    return np.asarray(potential, dtype=float)


def linear_derivative(potential: ArrayLike) -> NDArray[np.float64]:
    return np.ones_like(linear(potential))


@dataclass(frozen=True)
class NeuronResponse:
    weighted_sum: np.float64 | NDArray[np.float64]
    potential: np.float64 | NDArray[np.float64]
    output: np.float64 | NDArray[np.float64]


def forward(
    inputs: ArrayLike, weights: ArrayLike, bias: float,
    activation: Callable[[ArrayLike], np.float64 | NDArray[np.float64]],
) -> NeuronResponse:
    """Exponha a soma ponderada, o potencial com bias e a saída."""
    total = weighted_sum(inputs, weights)
    potential = total + bias
    return NeuronResponse(total, potential, activation(potential))
