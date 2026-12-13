import numpy as np
import pytest

from src.rna.feedforward import FeedforwardNetwork, softmax


def test_manual_regression_forward_preserves_layer_values():
    network = FeedforwardNetwork(2, 2, 1, hidden_activation="sigmoid")
    network.set_parameters(
        [[1, 0], [0, 1]], [np.log(3) - 1, -2], [[2], [-1]], [0.25]
    )
    result = network.forward([1, 2])
    np.testing.assert_array_equal(result.inputs, [1, 2])
    np.testing.assert_allclose(result.hidden_potential, [np.log(3), 0])
    np.testing.assert_allclose(result.hidden_activation, [0.75, 0.5])
    np.testing.assert_allclose(result.output_potential, [1.25])
    np.testing.assert_allclose(result.output, [1.25])
    assert network.predict([1, 2]).shape == (1,)


def test_manual_multiclass_batch_forward_matches_individual_predictions():
    network = FeedforwardNetwork(2, 2, 3, hidden_activation="linear", output_activation="softmax")
    network.set_parameters(
        [[1, 0], [0, 1]], [1, 0], [[np.log(2), 0, 0], [0, np.log(3), 0]], [0, 0, 0]
    )
    batch = [[0, 1], [1, 0]]
    result = network.forward(batch)
    np.testing.assert_array_equal(result.hidden_potential, [[1, 1], [2, 0]])
    np.testing.assert_array_equal(result.hidden_activation, [[1, 1], [2, 0]])
    np.testing.assert_allclose(
        result.output_potential, [[np.log(2), np.log(3), 0], [np.log(4), 0, 0]]
    )
    np.testing.assert_allclose(result.output, [[2 / 6, 3 / 6, 1 / 6], [4 / 6, 1 / 6, 1 / 6]])
    np.testing.assert_allclose(result.output, [network.predict(sample) for sample in batch])


def test_softmax_is_stable_for_large_and_separated_potentials():
    limit = np.finfo(float).max
    with np.errstate(all="raise"):
        actual = softmax([[limit, -limit], [1000, 1000]])
    np.testing.assert_array_equal(actual, [[1, 0], [0.5, 0.5]])


def test_seeded_xavier_uses_dimensions_of_each_layer():
    first = FeedforwardNetwork(3, 4, 2, seed=17)
    second = FeedforwardNetwork(3, 4, 2, seed=17)
    another = FeedforwardNetwork(3, 4, 2, seed=19)
    for name, inputs, outputs in (("hidden", 3, 4), ("output", 4, 2)):
        attribute = f"{name}_weights"
        weights = getattr(first, attribute)
        assert weights.shape == (inputs, outputs)
        assert np.all(np.abs(weights) <= np.sqrt(6 / (inputs + outputs)))
        np.testing.assert_array_equal(weights, getattr(second, attribute))
        assert not np.array_equal(weights, getattr(another, attribute))
        np.testing.assert_array_equal(getattr(first, f"{name}_bias"), np.zeros(outputs))


@pytest.mark.parametrize(("activation", "output_size"), [("linear", 1), ("softmax", 3)])
def test_export_and_load_keep_edited_parameters(tmp_path, activation, output_size):
    model = FeedforwardNetwork(2, 3, output_size, seed=23, output_activation=activation)
    model.hidden_bias[:] = [0.1, -0.5, 0.3]
    model.output_bias[:] = 0.25
    model.output_weights[0, 0] = -0.81
    path = tmp_path / "model.npz"
    model.save(path)
    resumed = FeedforwardNetwork.load(path)
    assert resumed.seed == 23
    assert resumed.hidden_activation == "tanh" and resumed.output_activation == activation
    assert (resumed.input_size, resumed.hidden_size, resumed.output_size) == (2, 3, output_size)
    for name in ("hidden_weights", "hidden_bias", "output_weights", "output_bias"):
        np.testing.assert_array_equal(getattr(model, name), getattr(resumed, name))
    np.testing.assert_array_equal(resumed.predict([[1, 2], [0, -1]]), model.predict([[1, 2], [0, -1]]))


def test_invalid_configuration_inputs_and_parameters():
    with pytest.raises(ValueError, match="inteiros positivos"):
        FeedforwardNetwork(2, 0, 1)
    with pytest.raises(ValueError, match="Ativação"):
        FeedforwardNetwork(2, 2, 1, hidden_activation="softmax")
    network = FeedforwardNetwork(2, 2, 1)
    with pytest.raises(ValueError, match="entradas por amostra"):
        network.predict([[1, 2, 3]])
    with pytest.raises(ValueError, match="finitas"):
        network.predict([np.nan, 1])
    with pytest.raises(ValueError, match="Dimensões"):
        network.set_parameters([[1, 2]], [0, 0], [[1], [2]], [0])


def test_reject_unknown_file_version(tmp_path):
    path = tmp_path / "network.npz"
    np.savez_compressed(path, format_version=999)
    with pytest.raises(ValueError, match="Versão"):
        FeedforwardNetwork.load(path)
