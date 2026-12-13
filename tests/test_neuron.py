import numpy as np
import pytest

from src.rna.neuron import (
    forward,
    initialize_weights,
    linear,
    linear_derivative,
    sigmoid,
    sigmoid_derivative,
    tanh,
    tanh_derivative,
    weighted_sum,
)


def test_analytical_forward_and_bias():
    inputs = [2, -1, 4]
    weights = [0.5, 1, 0.25]
    bias = np.log(3) - 1

    assert weighted_sum(inputs, weights) == 1
    for activation, expected in ((sigmoid, 0.75), (tanh, 0.8), (linear, np.log(3))):
        result = forward(inputs, weights, bias, activation)
        assert result.weighted_sum == 1
        assert result.potential == pytest.approx(np.log(3))
        assert result.output == pytest.approx(expected)


def test_batch_forward():
    result = forward([[2, 1], [0, -1]], [3, 4], -2, linear)
    np.testing.assert_array_equal(result.weighted_sum, [10, -4])
    np.testing.assert_array_equal(result.potential, [8, -6])
    np.testing.assert_array_equal(result.output, [8, -6])


@pytest.mark.parametrize(("derivative", "expected"), [
    (sigmoid_derivative, [3 / 16, 1 / 4, 3 / 16]),
    (tanh_derivative, [0.36, 1, 0.36]),
    (linear_derivative, [1, 1, 1]),
])
def test_analytical_derivatives(derivative, expected):
    np.testing.assert_allclose(derivative([-np.log(3), 0, np.log(3)]), expected)


def test_exponential_stability_and_small_derivatives():
    extreme = np.array([-np.finfo(float).max, -1000., 0., 1000., np.finfo(float).max])
    with np.errstate(all="raise"):
        np.testing.assert_array_equal(sigmoid(extreme), [0, 0, 0.5, 1, 1])
        np.testing.assert_array_equal(sigmoid_derivative(extreme), [0, 0, 0.25, 0, 0])
        np.testing.assert_array_equal(tanh(extreme), [-1, -1, 0, 1, 1])
        np.testing.assert_array_equal(tanh_derivative(extreme), [0, 0, 1, 0, 0])
    assert sigmoid_derivative(50) == pytest.approx(np.exp(-50), abs=0)
    assert tanh_derivative(50) == pytest.approx(4 * np.exp(-100), abs=0)


def test_xavier_initialization_with_seed():
    weights = initialize_weights(3, seed=42)
    assert weights.shape == (3,)
    assert (np.abs(weights) <= np.sqrt(6 / 4)).all()
    np.testing.assert_array_equal(weights, initialize_weights(3, seed=42))
    assert not np.array_equal(weights, initialize_weights(3, seed=21))
    with pytest.raises(ValueError, match="pelo menos uma entrada"):
        initialize_weights(0, seed=42)


@pytest.mark.parametrize(("inputs", "weights"), [
    ([1, 2], [1]), (1, [1]), ([1], [[1]]), ([], []),
])
def test_incompatible_dimensions(inputs, weights):
    with pytest.raises(ValueError, match="coluna por peso"):
        weighted_sum(inputs, weights)
