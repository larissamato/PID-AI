"""Gradientes manuais para o erro quadrático médio da rede feedforward."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.rna.feedforward import FeedforwardNetwork, ForwardPass
from src.rna.neuron import linear_derivative, sigmoid_derivative, tanh_derivative


DERIVATIVES = {
    "linear": linear_derivative,
    "sigmoid": sigmoid_derivative,
    "tanh": tanh_derivative,
}


class ParameterArrays(NamedTuple):
    hidden_weights: NDArray[np.float64]
    hidden_bias: NDArray[np.float64]
    output_weights: NDArray[np.float64]
    output_bias: NDArray[np.float64]


def parameters(network: FeedforwardNetwork) -> ParameterArrays:
    """Retorne referências aos parâmetros na ordem aceita por set_parameters."""
    return ParameterArrays(
        network.hidden_weights, network.hidden_bias,
        network.output_weights, network.output_bias,
    )


def _residual(predictions: ArrayLike, targets: ArrayLike) -> NDArray[np.float64]:
    predictions = np.asarray(predictions, dtype=float)
    targets = np.asarray(targets, dtype=float)
    if predictions.shape != targets.shape or not predictions.size:
        raise ValueError("Predições e alvos devem ter a mesma forma não vazia")
    if not np.isfinite(predictions).all() or not np.isfinite(targets).all():
        raise ValueError("Predições e alvos devem ser finitos")
    return predictions - targets


def mean_squared_error(predictions: ArrayLike, targets: ArrayLike) -> float:
    """Calcule a média dos erros quadráticos sobre amostras e saídas."""
    return float(np.mean(_residual(predictions, targets) ** 2))


def mse_derivative(predictions: ArrayLike, targets: ArrayLike) -> NDArray[np.float64]:
    """Derive o MSE em relação a cada componente da predição."""
    residual = _residual(predictions, targets)
    return 2 * residual / residual.size


def output_deltas(
    prediction_gradient: NDArray[np.float64],
    potentials: NDArray[np.float64],
    activations: NDArray[np.float64],
    activation_name: str,
) -> NDArray[np.float64]:
    """Transporte a derivada da saída para o espaço dos potenciais."""
    if activation_name == "softmax":
        projection = np.sum(prediction_gradient * activations, axis=-1, keepdims=True)
        return activations * (prediction_gradient - projection)
    return prediction_gradient * DERIVATIVES[activation_name](potentials)


def hidden_deltas(
    deltas: NDArray[np.float64], weights: NDArray[np.float64],
    potentials: NDArray[np.float64], activation_name: str,
) -> NDArray[np.float64]:
    """Retropropague os deltas da saída para a camada intermediária."""
    return (deltas @ weights.T) * DERIVATIVES[activation_name](potentials)


def weight_gradients(
    inputs: NDArray[np.float64], deltas: NDArray[np.float64]
) -> NDArray[np.float64]:
    return np.atleast_2d(inputs).T @ np.atleast_2d(deltas)


def bias_gradients(deltas: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.atleast_2d(deltas).sum(axis=0)


def compute_gradients(
    network: FeedforwardNetwork, inputs: ArrayLike, targets: ArrayLike
) -> ParameterArrays:
    """Faça uma passagem direta seguida da derivação analítica do MSE."""
    cache = network.forward(inputs)
    return _backward(network, cache, mse_derivative(cache.output, targets))


def _backward(
    network: FeedforwardNetwork, cache: ForwardPass, prediction_gradient: NDArray[np.float64]
) -> ParameterArrays:
    delta_out = output_deltas(
        prediction_gradient, cache.output_potential,
        cache.output, network.output_activation,
    )
    delta_hidden = hidden_deltas(
        delta_out, network.output_weights, cache.hidden_potential, network.hidden_activation
    )
    return ParameterArrays(
        weight_gradients(cache.inputs, delta_hidden), bias_gradients(delta_hidden),
        weight_gradients(cache.hidden_activation, delta_out), bias_gradients(delta_out),
    )


@dataclass(frozen=True)
class GradientCheck:
    analytic: ParameterArrays
    numerical: ParameterArrays
    max_absolute_error: float
    passed: bool


def check_gradients(
    network: FeedforwardNetwork, inputs: ArrayLike, targets: ArrayLike, *,
    epsilon: float = 1e-5, atol: float = 1e-8, rtol: float = 1e-5,
) -> GradientCheck:
    """Compare todos os gradientes com diferenças centrais e restaure os parâmetros."""
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Epsilon deve ser finito e positivo")
    analytic = compute_gradients(network, inputs, targets)
    numerical = []
    for parameter in parameters(network):
        approximations = np.empty_like(parameter)
        for index in np.ndindex(parameter.shape):
            value = parameter[index]
            try:
                parameter[index] = value + epsilon
                above = mean_squared_error(network.predict(inputs), targets)
                parameter[index] = value - epsilon
                below = mean_squared_error(network.predict(inputs), targets)
                approximations[index] = (above - below) / (2 * epsilon)
            finally:
                parameter[index] = value
        numerical.append(approximations)

    pairs = list(zip(analytic, numerical))
    return GradientCheck(
        analytic=analytic,
        numerical=ParameterArrays(*numerical),
        max_absolute_error=max(float(np.max(np.abs(a - n))) for a, n in pairs),
        passed=all(np.allclose(a, n, atol=atol, rtol=rtol) for a, n in pairs),
    )
