import numpy as np
import pytest

from src.rna.backpropagation import (
    ParameterArrays, check_gradients, compute_gradients, mean_squared_error,
    mse_derivative, parameters,
)
from src.rna.feedforward import FeedforwardNetwork
from src.rna.training import TrainingConfig, sgd_step, train


def test_mse_and_derivative_average_over_samples_and_outputs():
    predictions = [[2, 1], [-1, 2]]
    targets = [[0, 0], [0, 3]]
    assert mean_squared_error(predictions, targets) == pytest.approx(7 / 4)
    np.testing.assert_array_equal(mse_derivative(predictions, targets), [[1, 0.5], [-0.5, -0.5]])
    with pytest.raises(ValueError, match="mesma forma"):
        mean_squared_error(predictions, [0, 0])


def test_manual_deltas_and_parameter_gradients():
    network = FeedforwardNetwork(1, 1, 1, hidden_activation="linear")
    network.set_parameters([[3]], [1], [[4]], [-2])
    gradients = compute_gradients(network, [2], [20])
    for actual, expected in zip(gradients, ([[96]], [48], [[84]], [12])):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(("hidden", "output", "output_size"), [
    ("tanh", "linear", 1), ("sigmoid", "softmax", 3),
    ("linear", "sigmoid", 2), ("tanh", "tanh", 2),
])
def test_gradient_check_all_parameter_groups(hidden, output, output_size):
    network = FeedforwardNetwork(
        2, 3, output_size, hidden_activation=hidden, output_activation=output, seed=7
    )
    inputs = [[0.2, -0.4], [0.3, 0.1]]
    targets = np.eye(output_size)[np.arange(2) % output_size]
    original = [p.copy() for p in parameters(network)]
    result = check_gradients(network, inputs, targets)
    assert result.passed
    assert result.max_absolute_error < 1e-8
    for before, after in zip(original, parameters(network)):
        np.testing.assert_array_equal(before, after)


def test_sgd_updates_weights_and_biases_and_carries_momentum():
    network = FeedforwardNetwork(1, 1, 1)
    network.set_parameters([[1]], [2], [[3]], [4])
    gradients = ParameterArrays(np.array([[2.]]), np.array([4.]), np.array([[6.]]), np.array([8.]))
    increments = ParameterArrays(*(np.zeros_like(g) for g in gradients))
    increments = sgd_step(network, gradients, increments, learning_rate=0.125, momentum=0.5)
    assert [p.item() for p in parameters(network)] == [0.75, 1.5, 2.25, 3]
    assert [delta.item() for delta in increments] == [-0.25, -0.5, -0.75, -1]
    increments = sgd_step(network, gradients, increments, learning_rate=0.125, momentum=0.5)
    assert [p.item() for p in parameters(network)] == [0.375, 0.75, 1.125, 1.5]
    assert [delta.item() for delta in increments] == [-0.375, -0.75, -1.125, -1.5]


def test_sgd_reduces_error_and_hits_tolerance():
    network = FeedforwardNetwork(1, 2, 1, hidden_activation="linear", seed=7)
    x = np.array([[-1.], [-0.5], [0.], [0.5], [1.]])
    targets = 0.5 * x + 0.25
    history = train(network, x, targets, config=TrainingConfig(
        learning_rate=0.05, momentum=0.4, max_epochs=100, tolerance=1e-7, seed=2,
    ))
    assert history.stop_reason == "tolerance"
    assert history.epochs[-1].train_mse < history.epochs[0].train_mse
    assert mean_squared_error(network.predict(x), targets) <= 1e-7


def test_early_stopping_restores_best_epoch():
    network = FeedforwardNetwork(1, 1, 1, hidden_activation="linear")
    network.set_parameters([[0]], [0], [[0]], [0])
    history = train(
        network, [[0]], [[1]], validation=([[0]], [[0.5]]),
        config=TrainingConfig(learning_rate=0.25, momentum=0, max_epochs=20, patience=2),
    )
    assert history.stop_reason == "early_stopping"
    assert history.best_epoch == 1
    assert [epoch.epoch for epoch in history.epochs] == [0, 1, 2, 3]
    assert history.epochs[1].validation_mse == 0
    assert history.epochs[-1].validation_mse > 0
    np.testing.assert_array_equal(network.predict([[0]]), [[0.5]])


def test_validation_can_restore_initial_parameters():
    network = FeedforwardNetwork(1, 1, 1, hidden_activation="linear")
    network.set_parameters([[0]], [0], [[0]], [0])
    history = train(
        network, [[0]], [[1]], validation=([[0]], [[0]]),
        config=TrainingConfig(learning_rate=0.25, momentum=0, max_epochs=1, patience=None),
    )
    assert history.stop_reason == "max_epochs" and history.best_epoch == 0
    np.testing.assert_array_equal(network.predict([[0]]), [[0]])


def test_training_reproducibility_depends_on_shuffle_seed():
    x = [[0], [1], [2], [3]]
    y = [[1], [0], [1], [0]]

    def run(seed):
        model = FeedforwardNetwork(1, 3, 1, seed=99)
        history = train(model, x, y, config=TrainingConfig(
            seed=seed, max_epochs=5, tolerance=0, learning_rate=0.025, momentum=0.5,
        ))
        return history, model.predict(x)

    first, predictions = run(42)
    repeat, same_predictions = run(42)
    different, _ = run(73)
    assert first == repeat and first != different
    np.testing.assert_array_equal(predictions, same_predictions)
